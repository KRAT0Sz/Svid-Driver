#include "vk_shader_compiler.h"
#include "k2_bridge.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

#include <unknwn.h>
#include <dxc/dxcapi.h>

namespace fs = std::filesystem;

namespace hon_vk {

extern K2Bridge g_k2;

namespace {

std::wstring ToLowerW(std::wstring s) {
    std::transform(s.begin(), s.end(), s.begin(), [](wchar_t ch) {
        return static_cast<wchar_t>(::towlower(ch));
    });
    return s;
}

std::string ReadTextFile(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void ReplaceAll(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

uint32_t AlignUp(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

} // namespace

bool VkShaderCompiler::Init(VkDevice device, const std::wstring& primaryShaderRoot) {
    m_device = device;
    m_searchRoots.clear();

    auto tryAddRoot = [&](const fs::path& p) {
        std::error_code ec;
        if (!p.empty() && fs::exists(p, ec) && fs::is_directory(p, ec)) {
            m_searchRoots.push_back(p.wstring());
        }
    };
    if (!primaryShaderRoot.empty()) tryAddRoot(primaryShaderRoot);
    tryAddRoot(L"game\\core\\shaders");
    tryAddRoot(L"..\\game\\core\\shaders");
    tryAddRoot(L"base\\core\\shaders");

    m_hDxc = ::LoadLibraryW(L"dxcompiler.dll");
    if (!m_hDxc) {
        wchar_t sdkEnv[512]{};
        if (::GetEnvironmentVariableW(L"VULKAN_SDK", sdkEnv, static_cast<DWORD>(std::size(sdkEnv))) > 0) {
            fs::path dxcPath = fs::path(sdkEnv) / L"Bin" / L"dxcompiler.dll";
            m_hDxc = ::LoadLibraryW(dxcPath.c_str());
        }
    }
    if (!m_hDxc) {
        m_hDxc = ::LoadLibraryW(L"C:\\VulkanSDK\\1.4.341.1\\Bin\\dxcompiler.dll");
    }
    if (!m_hDxc) {
        g_k2.LogWarning(L"dxcompiler.dll not found; runtime .vsh/.psh compilation disabled");
    }
    return true;
}

void VkShaderCompiler::Shutdown() {
    if (m_device != VK_NULL_HANDLE) {
        for (auto& s : m_vsShaders) {
            if (s.module != VK_NULL_HANDLE) ::vkDestroyShaderModule(m_device, s.module, nullptr);
        }
        for (auto& s : m_psShaders) {
            if (s.module != VK_NULL_HANDLE) ::vkDestroyShaderModule(m_device, s.module, nullptr);
        }
    }
    m_vsShaders.clear();
    m_psShaders.clear();
    m_vsCache.clear();
    m_psCache.clear();
    m_pairs.clear();
    if (m_hDxc) {
        ::FreeLibrary(m_hDxc);
        m_hDxc = nullptr;
    }
}

bool VkShaderCompiler::FindShaderFile(const std::wstring& shaderRelPath, bool isPixel,
                                      std::wstring& outFullPath, std::wstring& outRoot) const {
    fs::path raw(shaderRelPath);
    std::wstring clean = raw.filename().wstring();
    std::wstring stem = raw.stem().wstring();
    const wchar_t* ext = isPixel ? L".psh" : L".vsh";
    const wchar_t* sub3 = isPixel ? L"ps_3_0" : L"vs_3_0";
    const wchar_t* sub2 = isPixel ? L"ps_2_0" : L"vs_2_0";
    const std::wstring fileWithExt = stem + ext;

    std::wstring norm = shaderRelPath;
    std::replace(norm.begin(), norm.end(), L'/', L'\\');
    while (!norm.empty() && norm.front() == L'\\') norm.erase(norm.begin());
    const std::wstring prefix = L"core\\shaders\\";
    std::wstring lower = ToLowerW(norm);
    const size_t pIdx = lower.find(prefix);
    if (pIdx != std::wstring::npos) {
        norm = norm.substr(pIdx + prefix.size());
    }

    for (const auto& root : m_searchRoots) {
        fs::path r(root);
        fs::path candidates[] = {
            r / sub3 / fileWithExt,
            r / norm,
            r / sub2 / fileWithExt,
            r / sub3 / clean,
            r / sub2 / clean,
        };
        std::error_code ec;
        for (const auto& c : candidates) {
            if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) {
                outFullPath = c.wstring();
                outRoot = root;
                return true;
            }
        }
    }
    return false;
}

bool VkShaderCompiler::ExpandIncludes(const std::wstring& filePath, const std::wstring& rootDir,
                                      std::string& outSource, int depth) const {
    if (depth > 16) return false;
    std::string raw = ReadTextFile(fs::path(filePath));
    if (raw.empty()) return false;

    const fs::path curDir = fs::path(filePath).parent_path();
    const fs::path commonDir = fs::path(rootDir) / L"common";
    std::istringstream iss(raw);
    std::ostringstream out;
    std::string line;
    static const std::regex incRe(R"(^\s*#include\s+\"([^\"]+)\")");

    while (std::getline(iss, line)) {
        std::smatch m;
        if (std::regex_search(line, m, incRe)) {
            std::string incRel = m[1].str();
            fs::path incPath = (curDir / incRel).lexically_normal();
            std::error_code ec;
            if (!fs::exists(incPath, ec)) {
                incPath = (commonDir / fs::path(incRel).filename()).lexically_normal();
            }
            if (fs::exists(incPath, ec)) {
                std::string incBody;
                if (ExpandIncludes(incPath.wstring(), rootDir, incBody, depth + 1)) {
                    out << incBody << "\n";
                    continue;
                }
            }
        }
        out << line << "\n";
    }
    outSource = out.str();
    return true;
}

std::string VkShaderCompiler::NormalizeSm3ToSpirvHlsl(const std::string& expandedSrc, bool isPixel) {
    std::string src = expandedSrc;

    // Two-level token paste so #include "inc_texcoord.h" advances TEXCOORD0..N in Clang/DXC.
    ReplaceAll(src, "#define TEXCOORDC(c)\tTEXCOORD##c",
               "#define TEXCOORDC_(c) TEXCOORD##c\n#define TEXCOORDC(c) TEXCOORDC_(c)");
    ReplaceAll(src, "#define TEXCOORDC(c) TEXCOORD##c",
               "#define TEXCOORDC_(c) TEXCOORD##c\n#define TEXCOORDC(c) TEXCOORDC_(c)");

    {
        static const std::regex vsOutRe(R"(struct\s+VS_OUTPUT\s*\{[\s\S]*?\};)");
        static const std::regex posRe(R"(:\s*POSITION\b)");
        std::string patched;
        std::sregex_iterator it(src.begin(), src.end(), vsOutRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            patched.append(src, last, static_cast<size_t>(it->position()) - last);
            patched.append(std::regex_replace(it->str(), posRe, ": SV_Position"));
            last = static_cast<size_t>(it->position() + it->length());
        }
        patched.append(src, last, src.size() - last);
        src = std::move(patched);
    }
    if (isPixel) {
        static const std::regex psOutRe(R"(struct\s+PS_OUTPUT\s*\{[\s\S]*?\};)");
        static const std::regex colRe(R"(:\s*COLOR([0-3])?\b)");
        std::string patched;
        std::sregex_iterator it(src.begin(), src.end(), psOutRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            patched.append(src, last, static_cast<size_t>(it->position()) - last);
            patched.append(std::regex_replace(it->str(), colRe, ": SV_Target$1"));
            last = static_cast<size_t>(it->position() + it->length());
        }
        patched.append(src, last, src.size() - last);
        src = std::move(patched);
        ReplaceAll(src, ": SV_Target;", ": SV_Target0;");
        static const std::regex vposRe(R"(:\s*VPOS\b)");
        src = std::regex_replace(src, vposRe, ": SV_Position");

        const bool hasVNormal = (src.find("vNormal") != std::string::npos);
        const bool hasInNormal = (src.find("In.Normal") != std::string::npos);
        if (hasVNormal || hasInNormal) {
            const std::string dbgNormalExpr = hasVNormal
                ? "\n#ifdef VULKAN_DEBUG_NORMALS\n\tOut.Color.rgb = saturate(vNormal * 0.5f + 0.5f);\n#endif\n\treturn Out;"
                : "\n#ifdef VULKAN_DEBUG_NORMALS\n\tOut.Color.rgb = saturate(normalize(In.Normal) * 0.5f + 0.5f);\n#endif\n\treturn Out;";
            ReplaceAll(src, "return Out;", dbgNormalExpr);
        }
    }

    std::set<std::string> cubeSamplers, volSamplers;
    {
        static const std::regex cubeRe(R"(\btexCUBE\w*\s*\(\s*([A-Za-z_]\w*))");
        for (std::sregex_iterator it(src.begin(), src.end(), cubeRe), end; it != end; ++it) {
            cubeSamplers.insert((*it)[1].str());
        }
        static const std::regex volRe(R"(\btex3D\w*\s*\(\s*([A-Za-z_]\w*))");
        for (std::sregex_iterator it(src.begin(), src.end(), volRe), end; it != end; ++it) {
            volSamplers.insert((*it)[1].str());
        }
    }

    static const std::regex smpLineRe(R"(^[ \t]*(sampler(?:2D|CUBE|3D)?)[ \t]+([A-Za-z_]\w*)[ \t]*;[ \t]*\r?$)");
    std::istringstream iss(src);
    std::ostringstream smpOut;
    uint32_t bindIdx = 0;
    std::string line;
    while (std::getline(iss, line)) {
        std::smatch sm;
        if (std::regex_match(line, sm, smpLineRe)) {
            const std::string stype = sm[1].str();
            const std::string name = sm[2].str();
            const char* texType = "Texture2D<float4>";
            if (stype == "samplerCUBE" || cubeSamplers.count(name)) texType = "TextureCube<float4>";
            else if (stype == "sampler3D" || volSamplers.count(name)) texType = "Texture3D<float4>";
            smpOut << "[[vk::combinedImageSampler]][[vk::binding(" << bindIdx << ", 1)]] " << texType << " " << name << "; "
                   << "[[vk::combinedImageSampler]][[vk::binding(" << bindIdx << ", 1)]] SamplerState " << name << "__smp;\n";
            ++bindIdx;
        } else {
            smpOut << line << "\n";
        }
    }

    static const char* kMacros =
        "#define tex2D(s, uv) (s).Sample(s##__smp, (uv))\n"
        "#define tex2Dbias(s, uv) (s).SampleBias(s##__smp, (uv).xy, (uv).w)\n"
        "#define tex2Dlod(s, uv) (s).SampleLevel(s##__smp, (uv).xy, (uv).w)\n"
        "#define tex2Dproj(s, uv) (s).Sample(s##__smp, (uv).xy / (uv).w)\n"
        "#define texCUBE(s, uvw) (s).Sample(s##__smp, (uvw))\n"
        "#define texCUBElod(s, uv) (s).SampleLevel(s##__smp, (uv).xyz, (uv).w)\n"
        "#define tex3D(s, uvw) (s).Sample(s##__smp, (uvw))\n"
        "float  hon_smoothstep(float a, float b, float x) { float d = b - a; float t = saturate((x - a) / ((d >= 0.0f) ? max(d, 1e-6f) : min(d, -1e-6f))); return t * t * (3.0f - 2.0f * t); }\n"
        "float2 hon_smoothstep(float2 a, float2 b, float2 x) { float2 d = b - a; float2 sd = float2(d.x >= 0.0f ? max(d.x, 1e-6f) : min(d.x, -1e-6f), d.y >= 0.0f ? max(d.y, 1e-6f) : min(d.y, -1e-6f)); float2 t = saturate((x - a) / sd); return t * t * (3.0f - 2.0f * t); }\n"
        "float3 hon_smoothstep(float3 a, float3 b, float3 x) { return float3(hon_smoothstep(a.x, b.x, x.x), hon_smoothstep(a.y, b.y, x.y), hon_smoothstep(a.z, b.z, x.z)); }\n"
        "float4 hon_smoothstep(float4 a, float4 b, float4 x) { return float4(hon_smoothstep(a.x, b.x, x.x), hon_smoothstep(a.y, b.y, x.y), hon_smoothstep(a.z, b.z, x.z), hon_smoothstep(a.w, b.w, x.w)); }\n"
        "float2 hon_smoothstep(float a, float b, float2 x) { return hon_smoothstep(float2(a, a), float2(b, b), x); }\n"
        "float3 hon_smoothstep(float a, float b, float3 x) { return hon_smoothstep(float3(a, a, a), float3(b, b, b), x); }\n"
        "float4 hon_smoothstep(float a, float b, float4 x) { return hon_smoothstep(float4(a, a, a, a), float4(b, b, b, b), x); }\n"
        "#define smoothstep hon_smoothstep\n";
    return std::string(kMacros) + smpOut.str();
}

bool VkShaderCompiler::CompileHoNShaderToSpirv(const std::wstring& shaderPath, bool isPixel,
                                               std::vector<uint32_t>& outSpirv,
                                               const std::vector<std::wstring>& extraDefines,
                                               bool quiet) const {
    std::wstring fullPath, rootDir;
    if (!FindShaderFile(shaderPath, isPixel, fullPath, rootDir)) return false;

    std::string expanded;
    if (!ExpandIncludes(fullPath, rootDir, expanded, 0)) return false;

    const std::string hlsl = NormalizeSm3ToSpirvHlsl(expanded, isPixel);
    return CompileHlslToSpirv(hlsl, isPixel ? L"ps_6_0" : L"vs_6_0",
                              isPixel ? L"PS" : L"VS", isPixel, outSpirv, extraDefines, quiet);
}

bool VkShaderCompiler::CompileHlslToSpirv(const std::string& hlslSource, const wchar_t* targetProfile,
                                            const wchar_t* entryPoint, bool shiftPSGlobals,
                                            std::vector<uint32_t>& outSpirv,
                                            const std::vector<std::wstring>& extraDefines,
                                            bool quiet) const {
    if (!m_hDxc) return false;
    auto pfnCreate = reinterpret_cast<DxcCreateInstanceProc>(::GetProcAddress(m_hDxc, "DxcCreateInstance"));
    if (!pfnCreate) return false;

    IDxcCompiler3* compiler = nullptr;
    if (FAILED(pfnCreate(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))) || !compiler) {
        return false;
    }

    auto hasExtraDefPrefix = [&](const wchar_t* defNameWithEq) -> bool {
        const size_t n = std::wcslen(defNameWithEq);
        for (const auto& ed : extraDefines) {
            if (ed.size() >= n && ed.compare(0, n, defNameWithEq) == 0) return true;
        }
        return false;
    };

    std::vector<const wchar_t*> args = {
        L"-spirv",
        L"-Zpr",
        L"-T", targetProfile,
        L"-E", entryPoint,
        L"-fvk-use-dx-layout",
    };
    auto pushDefaultDef = [&](const wchar_t* prefixEq, const wchar_t* defArg) {
        if (!hasExtraDefPrefix(prefixEq)) {
            args.push_back(defArg);
        }
    };
    pushDefaultDef(L"-DLIGHTING_QUALITY=", L"-DLIGHTING_QUALITY=0");
    pushDefaultDef(L"-DFALLOFF_QUALITY=", L"-DFALLOFF_QUALITY=0");
    pushDefaultDef(L"-DFOG_QUALITY=", L"-DFOG_QUALITY=0");
    pushDefaultDef(L"-DFOG_TYPE=", L"-DFOG_TYPE=0");
    pushDefaultDef(L"-DSHADOWS=", L"-DSHADOWS=0");
    pushDefaultDef(L"-DFOG_OF_WAR=", L"-DFOG_OF_WAR=0");
    pushDefaultDef(L"-DNUM_POINT_LIGHTS=", L"-DNUM_POINT_LIGHTS=0");
    pushDefaultDef(L"-DTEXCOORDS=", L"-DTEXCOORDS=1");
    pushDefaultDef(L"-DGROUND_AMBIENT=", L"-DGROUND_AMBIENT=0");
    pushDefaultDef(L"-DNUM_BONE_WEIGHTS=", L"-DNUM_BONE_WEIGHTS=4");
    pushDefaultDef(L"-DTEXCOORD_BONEINDEX=", L"-DTEXCOORD_BONEINDEX=TEXCOORD2");
    pushDefaultDef(L"-DTEXCOORD_BONEWEIGHT=", L"-DTEXCOORD_BONEWEIGHT=TEXCOORD3");
    pushDefaultDef(L"-DTEXKILL=", L"-DTEXKILL=0");
    pushDefaultDef(L"-DNUM_BONES=", L"-DNUM_BONES=0");
    for (const auto& ed : extraDefines) {
        if (!ed.empty()) args.push_back(ed.c_str());
    }
    if (shiftPSGlobals) {
        args.push_back(L"-fvk-b-shift");
        args.push_back(L"1");
        args.push_back(L"0");
        args.push_back(L"-fvk-bind-globals");
        args.push_back(L"1");
        args.push_back(L"0");
    }

    DxcBuffer buf{};
    buf.Ptr = hlslSource.data();
    buf.Size = hlslSource.size();
    buf.Encoding = DXC_CP_UTF8;

    IDxcResult* result = nullptr;
    const HRESULT hr = compiler->Compile(&buf, args.data(), static_cast<UINT32>(args.size()),
                                         nullptr, IID_PPV_ARGS(&result));
    bool ok = false;
    if (SUCCEEDED(hr) && result) {
        HRESULT status = E_FAIL;
        if (SUCCEEDED(result->GetStatus(&status)) && SUCCEEDED(status)) {
            IDxcBlob* spvBlob = nullptr;
            if (SUCCEEDED(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&spvBlob), nullptr)) && spvBlob) {
                const size_t sz = spvBlob->GetBufferSize();
                if (sz >= 4 && (sz % 4) == 0) {
                    outSpirv.resize(sz / 4);
                    std::memcpy(outSpirv.data(), spvBlob->GetBufferPointer(), sz);
                    ok = true;
                }
                spvBlob->Release();
            }
        } else if (!quiet) {
            IDxcBlobUtf8* errBlob = nullptr;
            if (SUCCEEDED(result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errBlob), nullptr)) && errBlob) {
                const char* errTxt = errBlob->GetStringPointer();
                if (errTxt && *errTxt) {
                    std::string clip(errTxt, std::min<size_t>(errBlob->GetStringLength(), 280u));
                    wchar_t werr[384]{};
                    ::swprintf_s(werr, L"DXC compile failed (%ls/%ls): %S",
                                 targetProfile ? targetProfile : L"?",
                                 entryPoint ? entryPoint : L"?",
                                 clip.c_str());
                    g_k2.LogWarning(werr);
                }
                errBlob->Release();
            }
        }
        result->Release();
    }
    compiler->Release();
    return ok;
}

void VkShaderCompiler::ReflectSpirv(const std::vector<uint32_t>& spirv, VkCompiledShader& outMeta) {
    outMeta.uniforms.clear();
    outMeta.samplers.clear();
    outMeta.inputs.clear();
    outMeta.globalsSize = 0;
    outMeta.clearBytes = 0;
    outMeta.bonesOffset = 0;
    outMeta.hasBones = false;
    if (spirv.size() < 5 || spirv[0] != 0x07230203u) return;

    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint32_t, std::unordered_map<uint32_t, std::string>> memberNames;
    std::unordered_map<uint32_t, std::unordered_map<uint32_t, uint32_t>> memberOffsets;
    std::unordered_map<uint32_t, std::vector<uint32_t>> structMemberTypes;
    std::unordered_map<uint32_t, uint32_t> decSet, decBinding, decLocation, ptrElemType, varPtrType, inputVarPtrType;
    std::unordered_map<uint32_t, uint32_t> imgDim, sampledImgType, typeByteSize;

    auto readStr = [&](size_t wordOff, size_t maxWord) -> std::string {
        if (wordOff >= maxWord) return {};
        const char* p = reinterpret_cast<const char*>(&spirv[wordOff]);
        const size_t maxBytes = (maxWord - wordOff) * 4u;
        size_t n = 0;
        while (n < maxBytes && p[n] != '\0') ++n;
        return std::string(p, n);
    };

    uint32_t globalsStructId = 0;
    uint32_t globalsVarId = 0;
    std::unordered_map<uint32_t, uint32_t> uniformVarPtrType;
    size_t i = 5;
    while (i < spirv.size()) {
        const uint32_t w0 = spirv[i];
        const uint32_t wc = w0 >> 16;
        const uint16_t op = static_cast<uint16_t>(w0 & 0xffffu);
        if (wc == 0 || i + wc > spirv.size()) break;

        if (op == 5 && wc >= 3) { // OpName
            std::string nm = readStr(i + 2, i + wc);
            names[spirv[i + 1]] = nm;
            if (nm == "type.$Globals" || nm == "type_$Globals") {
                globalsStructId = spirv[i + 1];
            } else if (nm == "$Globals") {
                globalsVarId = spirv[i + 1];
            }
        } else if (op == 6 && wc >= 4) { // OpMemberName
            memberNames[spirv[i + 1]][spirv[i + 2]] = readStr(i + 3, i + wc);
        } else if (op == 71 && wc >= 4) { // OpDecorate
            if (spirv[i + 2] == 30) decLocation[spirv[i + 1]] = spirv[i + 3];
            else if (spirv[i + 2] == 33) decBinding[spirv[i + 1]] = spirv[i + 3];
            else if (spirv[i + 2] == 34) decSet[spirv[i + 1]] = spirv[i + 3];
        } else if (op == 72 && wc >= 5) { // OpMemberDecorate
            if (spirv[i + 3] == 35) memberOffsets[spirv[i + 1]][spirv[i + 2]] = spirv[i + 4];
        } else if ((op == 21 || op == 22) && wc >= 3) { // OpTypeInt / OpTypeFloat
            typeByteSize[spirv[i + 1]] = spirv[i + 2] / 8u;
        } else if (op == 23 && wc >= 4) { // OpTypeVector
            const uint32_t elemSz = typeByteSize.count(spirv[i + 2]) ? typeByteSize[spirv[i + 2]] : 4u;
            typeByteSize[spirv[i + 1]] = spirv[i + 3] * elemSz;
        } else if (op == 25 && wc >= 4) { // OpTypeImage
            imgDim[spirv[i + 1]] = spirv[i + 3];
        } else if (op == 27 && wc >= 3) { // OpTypeSampledImage
            sampledImgType[spirv[i + 1]] = spirv[i + 2];
        } else if (op == 30 && wc >= 2) { // OpTypeStruct
            std::vector<uint32_t> mtypes;
            for (uint32_t k = 2; k < wc; ++k) mtypes.push_back(spirv[i + k]);
            structMemberTypes[spirv[i + 1]] = std::move(mtypes);
        } else if (op == 32 && wc >= 4) { // OpTypePointer
            ptrElemType[spirv[i + 1]] = spirv[i + 3];
        } else if (op == 59 && wc >= 4) { // OpVariable
            if (spirv[i + 3] == 0) varPtrType[spirv[i + 2]] = spirv[i + 1];             // UniformConstant
            else if (spirv[i + 3] == 1) inputVarPtrType[spirv[i + 2]] = spirv[i + 1];   // Input
            else if (spirv[i + 3] == 2) uniformVarPtrType[spirv[i + 2]] = spirv[i + 1]; // Uniform ($Globals)
        }
        i += wc;
    }

    if (globalsStructId == 0 && globalsVarId != 0) {
        if (auto itP = uniformVarPtrType.find(globalsVarId); itP != uniformVarPtrType.end()) {
            if (auto itE = ptrElemType.find(itP->second); itE != ptrElemType.end()) {
                globalsStructId = itE->second;
            }
        }
    }

    auto classifyUniform = [](const std::string& nm, bool& outSkipMat) -> ShaderUniformKind {
        outSkipMat = true;
        if (nm == "mWorldViewProj")        return ShaderUniformKind::WorldViewProj;
        if (nm == "mWorldViewOffset")      return ShaderUniformKind::WorldViewOffset;
        if (nm == "mWorldView")            return ShaderUniformKind::WorldView;
        if (nm == "mViewProj")             return ShaderUniformKind::ViewProj;
        if (nm == "mWorld")                return ShaderUniformKind::World;
        if (nm == "mView")                 return ShaderUniformKind::View;
        if (nm == "mProj")                 return ShaderUniformKind::Proj;
        if (nm == "mFowProj")              return ShaderUniformKind::FowProj;
        if (nm == "mSceneProj")            return ShaderUniformKind::SceneProj;
        if (nm == "vScene")                return ShaderUniformKind::SceneVec;
        if (nm == "mWorldRotate")          return ShaderUniformKind::WorldRotate;
        if (nm == "mWorldInverseRotate")   return ShaderUniformKind::WorldInverseRotate;
        if (nm == "mWorldViewRotate")      return ShaderUniformKind::WorldViewRotate;
        if (nm == "fTime")                 return ShaderUniformKind::Time;
        if (nm == "vViewUp")               return ShaderUniformKind::ViewUp;
        if (nm == "vSunPositionWorld")     return ShaderUniformKind::SunPositionWorld;
        if (nm == "vSunPositionView")      return ShaderUniformKind::SunPositionView;
        if (nm == "vAmbient")              return ShaderUniformKind::Ambient;
        if (nm == "vSunColor")             return ShaderUniformKind::SunColor;
        if (nm == "vCameraPosition")       return ShaderUniformKind::CameraPosition;
        if (nm == "vCameraPositionWorld")  return ShaderUniformKind::CameraPositionWorld;
        if (nm == "vCameraForward")        return ShaderUniformKind::CameraForward;
        if (nm == "vCameraRight")          return ShaderUniformKind::CameraRight;
        if (nm == "vCameraUp")             return ShaderUniformKind::CameraUp;
        if (nm == "vBones")                return ShaderUniformKind::Bones;
        if (nm == "vObjectColor")          return ShaderUniformKind::ObjectColor;
        if (nm == "vColor")                return ShaderUniformKind::Color;
        if (nm == "vTeamColor")            return ShaderUniformKind::TeamColor;
        outSkipMat = false;
        if (nm == "vDiffuseColor")         return ShaderUniformKind::DiffuseColor;
        if (nm == "vSpec")                 return ShaderUniformKind::Spec;
        if (nm == "fSpecularLevel")        return ShaderUniformKind::SpecularLevel;
        if (nm == "fReflect")              return ShaderUniformKind::Reflect;
        if (nm == "fReflectScale")         return ShaderUniformKind::ReflectScale;
        if (nm == "vReflectColor")         return ShaderUniformKind::ReflectColor;
        if (nm == "vReflectFresnel")       return ShaderUniformKind::ReflectFresnel;
        if (nm == "fGlowBrightness")       return ShaderUniformKind::GlowBrightness;
        if (nm == "fSpeed")                return ShaderUniformKind::Speed;
        if (nm == "fDelay")                return ShaderUniformKind::Delay;
        if (nm == "fTexRotate")            return ShaderUniformKind::TexRotate;
        if (nm == "vRimAlpha")             return ShaderUniformKind::RimAlpha;
        return ShaderUniformKind::Unknown;
    };

    if (globalsStructId != 0) {
        const auto& mOffs = memberOffsets[globalsStructId];
        const auto& mNms = memberNames[globalsStructId];
        const auto itTypes = structMemberTypes.find(globalsStructId);
        uint32_t maxOff = 0;
        uint32_t maxNonBoneEnd = 0;
        for (const auto& [idx, off] : mOffs) {
            auto itN = mNms.find(idx);
            if (itN != mNms.end()) {
                uint32_t sz = 0;
                if (itTypes != structMemberTypes.end() && idx < itTypes->second.size()) {
                    const uint32_t tid = itTypes->second[idx];
                    if (auto itSz = typeByteSize.find(tid); itSz != typeByteSize.end()) {
                        sz = itSz->second;
                    }
                }
                bool skipMat = false;
                const ShaderUniformKind kind = classifyUniform(itN->second, skipMat);
                outMeta.uniforms.push_back({itN->second, off, sz, kind, skipMat});
                if (kind == ShaderUniformKind::Bones) {
                    outMeta.hasBones = true;
                    outMeta.bonesOffset = off;
                } else {
                    const uint32_t endOff = off + (sz > 0u ? sz : 64u);
                    if (endOff > maxNonBoneEnd) maxNonBoneEnd = endOff;
                }
            }
            if (off > maxOff) maxOff = off;
        }
        outMeta.globalsSize = AlignUp(maxOff + 64u, 16u);
        if (outMeta.hasBones) {
            outMeta.globalsSize = std::max(outMeta.globalsSize, outMeta.bonesOffset + 72u * 64u);
            outMeta.clearBytes = AlignUp(std::max(maxNonBoneEnd, 16u), 16u);
        } else {
            outMeta.clearBytes = outMeta.globalsSize;
        }
    }

    for (const auto& [varId, ptrId] : varPtrType) {
        auto itB = decBinding.find(varId);
        auto itN = names.find(varId);
        if (itB != decBinding.end() && itN != names.end()) {
            const uint32_t setIdx = decSet.count(varId) ? decSet[varId] : 0u;
            if (itN->second.find("__smp") == std::string::npos) {
                uint8_t dim = 1;
                if (auto itE = ptrElemType.find(ptrId); itE != ptrElemType.end()) {
                    uint32_t tid = itE->second;
                    if (auto itS = sampledImgType.find(tid); itS != sampledImgType.end()) tid = itS->second;
                    if (auto itD = imgDim.find(tid); itD != imgDim.end()) {
                        if (itD->second == 2u) dim = 2;      // 3D
                        else if (itD->second == 3u) dim = 3; // Cube
                    }
                }
                outMeta.samplers.push_back({itN->second, setIdx, itB->second, dim});
            }
        }
    }

    for (const auto& [varId, ptrId] : inputVarPtrType) {
        (void)ptrId;
        auto itL = decLocation.find(varId);
        auto itN = names.find(varId);
        if (itL != decLocation.end() && itN != names.end()) {
            std::string sem = itN->second;
            if (sem.rfind("in.var.", 0) == 0) sem.erase(0, 7);
            for (char& c : sem) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            outMeta.inputs.push_back({itL->second, std::move(sem)});
        }
    }
    std::sort(outMeta.inputs.begin(), outMeta.inputs.end(),
              [](const ShaderInputAttr& a, const ShaderInputAttr& b) { return a.location < b.location; });
}

int32_t VkShaderCompiler::CompileBuiltinOrFile(const std::wstring& relPath, bool isPixel) {
    return CompileBuiltinOrFileWithDefines(relPath, isPixel, {}, {});
}

int32_t VkShaderCompiler::CompileBuiltinOrFileWithDefines(const std::wstring& relPath, bool isPixel,
                                                          const std::wstring& cacheSuffix,
                                                          const std::vector<std::wstring>& extraDefines,
                                                          bool quiet) {
    auto& cache = isPixel ? m_psCache : m_vsCache;
    auto& vec = isPixel ? m_psShaders : m_vsShaders;
    thread_local std::wstring s_lookupKey;
    s_lookupKey.assign(relPath);
    s_lookupKey.append(cacheSuffix);
    for (wchar_t& ch : s_lookupKey) {
        if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
    }
    if (auto it = cache.find(s_lookupKey); it != cache.end()) {
        return it->second;
    }

    VkCompiledShader slot{};
    slot.id = static_cast<int32_t>(vec.size());
    slot.isPixel = isPixel;
    slot.path = relPath;
    slot.globalsBinding = isPixel ? 1u : 0u;

    if (CompileHoNShaderToSpirv(relPath, isPixel, slot.spirv, extraDefines, quiet) && m_device != VK_NULL_HANDLE) {
        ReflectSpirv(slot.spirv, slot);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = slot.spirv.size() * sizeof(uint32_t);
        smci.pCode = slot.spirv.data();
        ::vkCreateShaderModule(m_device, &smci, nullptr, &slot.module);
    }

    vec.push_back(std::move(slot));
    cache[s_lookupKey] = vec.back().id;
    return vec.back().id;
}

int32_t VkShaderCompiler::RegisterShader(const CShaderAbiView* shader, bool isPixel) {
    if (!shader) return -1;
    std::wstring path = g_k2.ReadWString(shader->sPath);
    // Pixel shaders often require LIGHTING/RXGB_NORMALMAP defines supplied per-material in RenderScene3D,
    // so suppress spurious warnings during pre-registration without preprocessor defines.
    const int32_t idx = CompileBuiltinOrFileWithDefines(path, isPixel, {}, {}, isPixel);
    auto& vec = isPixel ? m_psShaders : m_vsShaders;
    if (idx >= 0 && idx < static_cast<int32_t>(vec.size())) {
        vec[idx].flags = shader->iShaderFlags;
    }
    return idx;
}

void VkShaderCompiler::UnregisterShader(int32_t idx, bool isPixel) {
    auto& vec = isPixel ? m_psShaders : m_vsShaders;
    if (idx < 0 || idx >= static_cast<int32_t>(vec.size())) return;
    if (vec[idx].module != VK_NULL_HANDLE && m_device != VK_NULL_HANDLE) {
        ::vkDestroyShaderModule(m_device, vec[idx].module, nullptr);
    }
    vec[idx].module = VK_NULL_HANDLE;
}

void VkShaderCompiler::LinkPair(int32_t vsIdx, int32_t psIdx) {
    m_pairs.push_back({vsIdx, psIdx});
}

const VkCompiledShader* VkShaderCompiler::GetShaderSlot(int32_t idx, bool isPixel) const {
    const auto& vec = isPixel ? m_psShaders : m_vsShaders;
    if (idx < 0 || idx >= static_cast<int32_t>(vec.size())) return nullptr;
    return &vec[idx];
}

} // namespace hon_vk
