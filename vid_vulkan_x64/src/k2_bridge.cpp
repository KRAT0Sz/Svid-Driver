#include "k2_bridge.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <share.h>

namespace hon_vk {

void K2Bridge::InitConsole() {
    bool attachedNew = false;
    {
        std::lock_guard<std::mutex> lock(m_logMutex);
        if (m_consoleInitialized) {
            return;
        }
        wchar_t noConsoleEnv[8]{};
        const DWORD envLen = ::GetEnvironmentVariableW(L"HON_VK_NO_CONSOLE", noConsoleEnv, 8);
        const bool suppress = (envLen > 0 && noConsoleEnv[0] == L'1');

        if (!suppress && ::GetConsoleWindow() == nullptr) {
            if (::AllocConsole()) {
                m_ownsConsole = true;
                attachedNew = true;
                ::SetConsoleTitleW(L"HoN x64 - Vulkan Driver Console");
                ::SetConsoleOutputCP(CP_UTF8);
                ::SetConsoleCP(CP_UTF8);

                for (DWORD stdId : {STD_OUTPUT_HANDLE, STD_ERROR_HANDLE}) {
                    HANDLE h = ::GetStdHandle(stdId);
                    if (h != INVALID_HANDLE_VALUE && h != nullptr) {
                        DWORD mode = 0;
                        if (::GetConsoleMode(h, &mode)) {
                            ::SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
                        }
                    }
                }

                FILE* fOut = nullptr;
                FILE* fErr = nullptr;
                ::freopen_s(&fOut, "CONOUT$", "w", stdout);
                ::freopen_s(&fErr, "CONOUT$", "w", stderr);
                if (stdout) std::setvbuf(stdout, nullptr, _IONBF, 0);
                if (stderr) std::setvbuf(stderr, nullptr, _IONBF, 0);
            }
        } else if (::GetConsoleWindow() != nullptr) {
            ::SetConsoleOutputCP(CP_UTF8);
        }
        if (!m_logFile) {
            m_logFile = ::_wfsopen(L"vid_vulkan_x64.log", L"w", _SH_DENYNO);
            if (m_logFile) std::setvbuf(m_logFile, nullptr, _IONBF, 0);
        }
        m_consoleInitialized = true;
    }

    if (attachedNew) {
        LogInfo(L"Console allocated (stdout/stderr redirected)");
    }
}

void K2Bridge::ShutdownConsole() {
    std::lock_guard<std::mutex> lock(m_logMutex);
    if (stdout) std::fflush(stdout);
    if (stderr) std::fflush(stderr);
    if (m_logFile) {
        std::fclose(m_logFile);
        m_logFile = nullptr;
    }
    if (m_ownsConsole) {
        ::FreeConsole();
        m_ownsConsole = false;
    }
    m_consoleInitialized = false;
}

bool K2Bridge::Init() {
    InitConsole();
    m_hK2 = ::GetModuleHandleW(L"k2_x64.dll");
    if (!m_hK2) {
        return false;
    }
    m_pfnHeapMalloc = reinterpret_cast<FnHeapMalloc>(
        ::GetProcAddress(m_hK2, "?heap_malloc@MICRO_ALLOCATOR@@YAPEAXPEAVHeapManager@1@_K@Z"));
    m_pfnHeapFree = reinterpret_cast<FnHeapFree>(
        ::GetProcAddress(m_hK2, "?heap_free@MICRO_ALLOCATOR@@YAXPEAVHeapManager@1@PEAX@Z"));
    m_ppMicroHeapMgr = reinterpret_cast<void**>(
        ::GetProcAddress(m_hK2, "?m_cMicroHeapManager@CMemManager@@0PEAVHeapManager@MICRO_ALLOCATOR@@EA"));
    m_pfnBmpCtor = reinterpret_cast<FnBitmapCtor>(
        ::GetProcAddress(m_hK2, "??0CBitmap@@QEAA@XZ"));
    m_pfnBmpDtor = reinterpret_cast<FnBitmapDtor>(
        ::GetProcAddress(m_hK2, "??1CBitmap@@QEAA@XZ"));
    m_pfnBmpLoad = reinterpret_cast<FnBitmapLoad>(
        ::GetProcAddress(m_hK2, "?LoadAuto@CBitmap@@QEAA_NAEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@_N@Z"));
    if (!m_pfnBmpLoad) {
        m_pfnBmpLoad = reinterpret_cast<FnBitmapLoad>(
            ::GetProcAddress(m_hK2, "?Load@CBitmap@@QEAA_NAEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@_N@Z"));
    }
    m_ppFileManager = reinterpret_cast<void**>(
        ::GetProcAddress(m_hK2, "?pFileManager@@3PEAVCFileManager@@EA"));
    m_pfnFileExists = reinterpret_cast<FnFileExists>(
        ::GetProcAddress(m_hK2, "?Exists@CFileManager@@QEAA_NAEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@H0@Z"));
    m_pTsNull = reinterpret_cast<const K2WString*>(
        ::GetProcAddress(m_hK2, "?TSNULL@@3V?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@B"));
    m_ppSceneManager = reinterpret_cast<void**>(
        ::GetProcAddress(m_hK2, "?g_pSceneManager@@3PEAVCSceneManager@@EA"));
    m_ppResourceManager = reinterpret_cast<void**>(
        ::GetProcAddress(m_hK2, "?g_ResourceManager@@3AEAVCResourceManager@@EA"));
    m_pfnGetTexture = reinterpret_cast<FnGetTexture>(
        ::GetProcAddress(m_hK2, "?GetTexture@CResourceManager@@QEAAPEAVCTexture@@I@Z"));
    m_pfnGetMaterial = reinterpret_cast<FnGetMaterial>(
        ::GetProcAddress(m_hK2, "?GetMaterial@CResourceManager@@QEAAPEAVCMaterial@@I@Z"));
    m_pfnMatHasPhase = reinterpret_cast<FnMatHasPhase>(
        ::GetProcAddress(m_hK2, "?HasPhase@CMaterial@@QEBA_NW4EMaterialPhase@@@Z"));
    m_pfnMatGetPhase = reinterpret_cast<FnMatGetPhase>(
        ::GetProcAddress(m_hK2, "?GetPhase@CMaterial@@QEBAAEBVCMaterialPhase@@W4EMaterialPhase@@@Z"));
    m_pfnPhaseGetSamplerIdx = reinterpret_cast<FnPhaseGetSamplerIdx>(
        ::GetProcAddress(m_hK2, "?GetSamplerIndex@CMaterialPhase@@QEBAHAEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@@Z"));
    m_pfnPhaseGetSampler = reinterpret_cast<FnPhaseGetSampler>(
        ::GetProcAddress(m_hK2, "?GetSampler@CMaterialPhase@@QEBAAEBVCMaterialSampler@@H@Z"));
    m_pfnPhaseGetMultiPass = reinterpret_cast<FnPhaseGetMultiPass>(
        ::GetProcAddress(m_hK2, "?GetMultiPass@CMaterialPhase@@QEBAAEBV1@H@Z"));
    m_pfnLoadSkinMaterials = reinterpret_cast<FnLoadSkinMaterials>(
        ::GetProcAddress(m_hK2, "?LoadSkinMaterials@CK2Model@@QEAAXI@Z"));
    m_pfnGetModel = reinterpret_cast<FnGetModel>(
        ::GetProcAddress(m_hK2, "?GetModel@CResourceManager@@QEAAPEAVCModel@@I@Z"));
    m_pfnGetNumMeshes = reinterpret_cast<FnGetNumMesh>(
        ::GetProcAddress(m_hK2, "?GetNumMeshes@CK2Model@@QEBAIXZ"));
    m_pfnGetMesh = reinterpret_cast<FnGetMesh>(
        ::GetProcAddress(m_hK2, "?GetMesh@CK2Model@@QEAAPEAVCMesh@@I@Z"));
    m_pfnGetBone = reinterpret_cast<FnGetBone>(
        ::GetProcAddress(m_hK2, "?GetBone@CK2Model@@QEAAPEAVCBone@@I@Z"));
    m_pfnGetEntityAmbient = reinterpret_cast<FnSceneVec3Getter>(
        ::GetProcAddress(m_hK2, "?GetEntityAmbientColor@CSceneManager@@QEAA?AV?$CVec3@M@@XZ"));
    m_pfnGetEntitySun = reinterpret_cast<FnSceneVec3Getter>(
        ::GetProcAddress(m_hK2, "?GetEntitySunColor@CSceneManager@@QEAA?AV?$CVec3@M@@XZ"));
    m_pfnUpdateSunPos = reinterpret_cast<FnUpdateSunPos>(
        ::GetProcAddress(m_hK2, "?UpdateSunPosition@CSceneManager@@QEAAXXZ"));
    m_pfnMatGetParam = reinterpret_cast<FnMatGetParam>(
        ::GetProcAddress(m_hK2, "?GetParameter@CMaterial@@QEBAPEBVIMaterialParameter@@AEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@@Z"));
    m_pfnParamGetFloat = reinterpret_cast<FnParamGetFloat>(
        ::GetProcAddress(m_hK2, "?GetFloat@IMaterialParameter@@QEBAMM@Z"));
    m_pfnParamGetVec2 = reinterpret_cast<FnParamGetVec2>(
        ::GetProcAddress(m_hK2, "?GetVec2@IMaterialParameter@@QEBA?AV?$CVec2@M@@M@Z"));
    m_pfnParamGetVec3 = reinterpret_cast<FnParamGetVec3>(
        ::GetProcAddress(m_hK2, "?GetVec3@IMaterialParameter@@QEBA?AV?$CVec3@M@@M@Z"));
    m_pfnParamGetVec4 = reinterpret_cast<FnParamGetVec4>(
        ::GetProcAddress(m_hK2, "?GetVec4@IMaterialParameter@@QEBA?AV?$CVec4@M@@M@Z"));
    return true;
}

void K2Bridge::FreeWString(K2WString* dst) const {
    if (!dst) return;
    if (dst->capacity >= 8 && dst->storage.heap_ptr && m_pfnHeapFree && m_ppMicroHeapMgr && *m_ppMicroHeapMgr) {
        m_pfnHeapFree(*m_ppMicroHeapMgr, dst->storage.heap_ptr);
    }
    dst->storage.heap_ptr = nullptr;
    dst->storage.inline_buf[0] = L'\0';
    dst->size = 0;
    dst->capacity = 7;
}

void K2Bridge::AssignWString(K2WString* dst, const wchar_t* src) const {
    if (!dst) return;
    if (!src) src = L"";
    const size_t len = ::wcslen(src);

    if (dst->capacity >= 8 && dst->storage.heap_ptr && m_pfnHeapFree && m_ppMicroHeapMgr && *m_ppMicroHeapMgr) {
        m_pfnHeapFree(*m_ppMicroHeapMgr, dst->storage.heap_ptr);
        dst->storage.heap_ptr = nullptr;
        dst->capacity = 7;
        dst->size = 0;
    }

    if (len < 8 || !m_pfnHeapMalloc || !m_ppMicroHeapMgr || !*m_ppMicroHeapMgr) {
        const size_t copyLen = len < 7 ? len : 7;
        ::wmemcpy(dst->storage.inline_buf, src, copyLen);
        dst->storage.inline_buf[copyLen] = L'\0';
        dst->size = copyLen;
        dst->capacity = 7;
        return;
    }

    const size_t cap = ((len + 8) & ~size_t(7)) - 1;
    auto* buf = static_cast<wchar_t*>(m_pfnHeapMalloc(*m_ppMicroHeapMgr, (cap + 1) * sizeof(wchar_t)));
    if (!buf) {
        AssignWString(dst, L"Vulkan");
        return;
    }
    ::wmemcpy(buf, src, len + 1);
    dst->storage.heap_ptr = buf;
    dst->size = len;
    dst->capacity = cap;
}

std::wstring K2Bridge::ReadWString(const K2WString& s) const {
    if (s.size == 0) return {};
    const wchar_t* p = s.c_str();
    if (!p) return {};
    return std::wstring(p, s.size);
}

bool K2Bridge::AppendWStringToK2Vector(K2Vector<K2WString>& vec, const wchar_t* src) const {
    if (!m_pfnHeapMalloc || !m_pfnHeapFree || !m_ppMicroHeapMgr || !*m_ppMicroHeapMgr) {
        return false;
    }
    const size_t count = (vec.first && vec.last >= vec.first) ? static_cast<size_t>(vec.last - vec.first) : 0;
    const size_t cap = (vec.first && vec.end >= vec.first) ? static_cast<size_t>(vec.end - vec.first) : 0;
    if (count >= cap) {
        const size_t newCap = (cap == 0) ? 16u : (cap + std::max<size_t>(cap / 2u, 8u));
        auto* newBuf = static_cast<K2WString*>(m_pfnHeapMalloc(*m_ppMicroHeapMgr, newCap * sizeof(K2WString)));
        if (!newBuf) return false;
        if (count > 0) {
            std::memcpy(newBuf, vec.first, count * sizeof(K2WString));
        }
        if (vec.first) {
            m_pfnHeapFree(*m_ppMicroHeapMgr, vec.first);
        }
        vec.first = newBuf;
        vec.last = newBuf + count;
        vec.end = newBuf + newCap;
    }

    K2WString* slot = vec.last;
    slot->storage.heap_ptr = nullptr;
    slot->storage.inline_buf[0] = L'\0';
    slot->size = 0;
    slot->capacity = 7;
    AssignWString(slot, src);
    ++vec.last;
    return true;
}

void K2Bridge::WriteLogLine(const wchar_t* prefix, const wchar_t* msg, bool isWarning) const {
    if (!msg) return;
    std::lock_guard<std::mutex> lock(m_logMutex);

    std::wstring full = prefix;
    full += msg;
    full += L"\n";
    ::OutputDebugStringW(full.c_str());

    FILE* stream = isWarning ? stderr : stdout;

    const int utf8Len = ::WideCharToMultiByte(
        CP_UTF8, 0, full.c_str(), static_cast<int>(full.size()), nullptr, 0, nullptr, nullptr);
    if (utf8Len > 0) {
        std::string utf8(static_cast<size_t>(utf8Len), '\0');
        ::WideCharToMultiByte(
            CP_UTF8, 0, full.c_str(), static_cast<int>(full.size()), utf8.data(), utf8Len, nullptr, nullptr);
        if (stream) {
            std::fwrite(utf8.data(), 1, utf8.size(), stream);
            std::fflush(stream);
        }
        if (m_logFile) {
            std::fwrite(utf8.data(), 1, utf8.size(), m_logFile);
            std::fflush(m_logFile);
        }
    }
}

void K2Bridge::LogInfo(const wchar_t* msg) const {
    WriteLogLine(L"[vid_vulkan_x64] ", msg, false);
}

void K2Bridge::LogWarning(const wchar_t* msg) const {
    WriteLogLine(L"[vid_vulkan_x64][WARN] ", msg, true);
}

bool K2Bridge::TextureAssetExists(const K2WString& filename, int flags) const {
    if (!m_ppFileManager || !*m_ppFileManager || !m_pfnFileExists || !m_pTsNull) {
        return false;
    }
    return m_pfnFileExists(*m_ppFileManager, filename, flags, *m_pTsNull);
}

bool K2Bridge::LoadBitmapFromK2(const K2WString& filename, CBitmapAbiView* outBmp, bool monoAsAlpha) const {
    if (!outBmp || !m_pfnBmpCtor || !m_pfnBmpLoad) {
        return false;
    }
    std::memset(outBmp, 0, sizeof(*outBmp));
    m_pfnBmpCtor(outBmp);
    if (!m_pfnBmpLoad(outBmp, filename, monoAsAlpha)) {
        FreeBitmapFromK2(outBmp);
        return false;
    }
    if (!outBmp->pData || outBmp->iWidth <= 0 || outBmp->iHeight <= 0) {
        FreeBitmapFromK2(outBmp);
        return false;
    }
    return true;
}

void K2Bridge::FreeBitmapFromK2(CBitmapAbiView* bmp) const {
    if (bmp && m_pfnBmpDtor) {
        m_pfnBmpDtor(bmp);
        std::memset(bmp, 0, sizeof(*bmp));
    }
}

void* K2Bridge::GetSceneManager() const {
    return (m_ppSceneManager && *m_ppSceneManager) ? *m_ppSceneManager : nullptr;
}

bool K2Bridge::GetEntityLighting(CVec3f& outSunDir, CVec3f& outAmbient, CVec3f& outSunColor) const {
    void* sm = GetSceneManager();
    if (!sm) return false;

    if (m_pfnUpdateSunPos) {
        m_pfnUpdateSunPos(sm);
    }
    CVec3f sunPos{};
    std::memcpy(&sunPos, static_cast<const uint8_t*>(sm) + 0x3f8, sizeof(sunPos));
    const float lenSq = sunPos.x * sunPos.x + sunPos.y * sunPos.y + sunPos.z * sunPos.z;
    if (lenSq > 1e-8f) {
        const float inv = 1.0f / std::sqrt(lenSq);
        outSunDir = {sunPos.x * inv, sunPos.y * inv, sunPos.z * inv};
    } else {
        outSunDir = {0.57735f, 0.57735f, 0.57735f};
    }

    if (m_pfnGetEntityAmbient) {
        m_pfnGetEntityAmbient(sm, &outAmbient);
    }
    if (m_pfnGetEntitySun) {
        m_pfnGetEntitySun(sm, &outSunColor);
    }
    return true;
}

int32_t K2Bridge::ResolveTextureIndex(ResHandle hTexture) const {
    int32_t idx = -1, idx2 = -1;
    ResolveTexturePair(hTexture, idx, idx2);
    return idx;
}

void K2Bridge::ResolveTexturePair(ResHandle hTexture, int32_t& outIndex, int32_t& outIndex2) const {
    outIndex = -1;
    outIndex2 = -1;
    if (hTexture == 0 || hTexture == 0xffffffffu) return;
    if (!m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetTexture) return;
    const auto* tex = static_cast<const CTextureAbiView*>(m_pfnGetTexture(*m_ppResourceManager, hTexture));
    if (tex) {
        outIndex = tex->iIndex;
        outIndex2 = tex->iIndex2;
    }
}

bool K2Bridge::ParsePhasePtr(const uint8_t* phaseBytes, MaterialPhaseInfo& outInfo) const {
    outInfo = {};
    if (!phaseBytes) return false;

    std::memcpy(&outInfo.srcBlend, phaseBytes + 0x54, sizeof(int32_t));
    std::memcpy(&outInfo.dstBlend, phaseBytes + 0x58, sizeof(int32_t));
    std::memcpy(&outInfo.cullMode, phaseBytes + 0x60, sizeof(int32_t));
    std::memcpy(&outInfo.flags,    phaseBytes + 0x6c, sizeof(int32_t));

    auto toLowerAscii = [](const std::wstring& ws) -> std::string {
        std::string s;
        s.reserve(ws.size());
        for (wchar_t ch : ws) {
            if (ch >= L'A' && ch <= L'Z') s.push_back(static_cast<char>(ch + 32));
            else if (ch >= 0 && ch < 128) s.push_back(static_cast<char>(ch));
        }
        return s;
    };
    auto toLowerWide = [](std::wstring ws) -> std::wstring {
        for (wchar_t& ch : ws) {
            if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch + 32);
        }
        return ws;
    };

    outInfo.vsName = toLowerWide(ReadWString(*reinterpret_cast<const K2WString*>(phaseBytes + 0x08)));
    outInfo.psName = toLowerWide(ReadWString(*reinterpret_cast<const K2WString*>(phaseBytes + 0x30)));

    const uint8_t* sampFirst = nullptr;
    const uint8_t* sampLast = nullptr;
    std::memcpy(&sampFirst, phaseBytes + 0x70, sizeof(sampFirst));
    std::memcpy(&sampLast,  phaseBytes + 0x78, sizeof(sampLast));
    const int numSamplers = (sampFirst && sampLast >= sampFirst)
        ? static_cast<int>((sampLast - sampFirst) / 0x68)
        : 0;

    int revIdx = -1;
    outInfo.samplers.reserve(static_cast<size_t>(std::max(0, std::min(numSamplers, 16))));
    for (int idx = 0; idx < numSamplers && idx < 16; ++idx) {
        const auto* smp = m_pfnPhaseGetSampler
            ? static_cast<const uint8_t*>(m_pfnPhaseGetSampler(phaseBytes, idx))
            : (sampFirst + static_cast<size_t>(idx) * 0x68);
        if (!smp) continue;

        const std::string sName = toLowerAscii(ReadWString(*reinterpret_cast<const K2WString*>(smp)));
        ResHandle hTex = 0xffffffffu;
        std::memcpy(&hTex, smp + 0x5c, sizeof(hTex));
        int32_t idx1 = -1, idx2 = -1;
        ResolveTexturePair(hTex, idx1, idx2);

        outInfo.samplers.push_back({sName, idx1, idx2});

        if (sName == "diffuse" || (sName == "diffuse0" && outInfo.diffuseTexIndex < 0)) {
            outInfo.diffuseTexIndex = idx1;
        } else if (sName == "reveal") {
            outInfo.revealTexIndex = idx1;
            revIdx = idx;
        } else if (sName == "normalmap" || (sName == "normalmap0" && outInfo.normalTexIndex < 0) ||
                   (sName == "normalmap_0" && outInfo.normalTexIndex < 0)) {
            outInfo.normalTexIndex = idx1;
            outInfo.normalSpecTexIndex = idx2;
        }
    }
    if (outInfo.diffuseTexIndex < 0 && !outInfo.samplers.empty()) {
        outInfo.diffuseTexIndex = outInfo.samplers[0].texIndex;
    }

    const std::wstring& psName = outInfo.psName;
    if (psName == L"effect_fire_trail") {
        outInfo.effectShader = EffectShaderKind::FireTrail;
    } else if (psName.rfind(L"effect_fire", 0) == 0) {
        outInfo.effectShader = EffectShaderKind::Fire;
    } else if (psName == L"effect_overlay_reveal") {
        outInfo.effectShader = EffectShaderKind::OverlayReveal;
    } else if (psName == L"effect_overlay") {
        outInfo.effectShader = EffectShaderKind::Overlay;
    } else if (psName == L"effect_reveal_scroll") {
        outInfo.effectShader = EffectShaderKind::RevealDiffuse;
    } else if (psName.rfind(L"effect_reveal", 0) == 0) {
        outInfo.effectShader = (revIdx >= 0) ? EffectShaderKind::RevealSeparate : EffectShaderKind::RevealDiffuse;
    } else if (psName == L"effect3d") {
        outInfo.effectShader = EffectShaderKind::Effect3D;
    } else {
        outInfo.effectShader = EffectShaderKind::Standard;
    }

    outInfo.valid = true;
    return true;
}

uint32_t K2Bridge::GetMaterialNumPasses(ResHandle hMaterial, int phase) const {
    if (hMaterial == 0 || hMaterial == 0xffffffffu) return 0;
    if (!m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetMaterial ||
        !m_pfnMatHasPhase || !m_pfnMatGetPhase) {
        return 0;
    }

    const void* mat = m_pfnGetMaterial(*m_ppResourceManager, hMaterial);
    if (!mat) return 0;
    if (!m_pfnMatHasPhase(mat, phase)) {
        if (phase != 0 && m_pfnMatHasPhase(mat, 0)) {
            phase = 0;
        } else {
            return 0;
        }
    }

    const auto* phaseBytes = static_cast<const uint8_t*>(m_pfnMatGetPhase(mat, phase));
    if (!phaseBytes) return 0;

    const uint8_t* mpFirst = nullptr;
    const uint8_t* mpLast = nullptr;
    std::memcpy(&mpFirst, phaseBytes + 0x88, sizeof(mpFirst));
    std::memcpy(&mpLast,  phaseBytes + 0x90, sizeof(mpLast));
    uint32_t numMulti = 0;
    if (mpFirst && mpLast >= mpFirst) {
        const size_t rawCount = static_cast<size_t>(mpLast - mpFirst) / 0xa0u;
        if (rawCount <= 16u) {
            numMulti = static_cast<uint32_t>(rawCount);
        }
    }
    return 1u + numMulti;
}

bool K2Bridge::ResolveMaterialPhasePass(ResHandle hMaterial, int phase, uint32_t passIdx, MaterialPhaseInfo& outInfo, float paramTime) const {
    outInfo = {};
    if (hMaterial == 0 || hMaterial == 0xffffffffu) return false;
    if (!m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetMaterial ||
        !m_pfnMatHasPhase || !m_pfnMatGetPhase) {
        return false;
    }

    const void* mat = m_pfnGetMaterial(*m_ppResourceManager, hMaterial);
    if (!mat) return false;
    if (!m_pfnMatHasPhase(mat, phase)) {
        if (phase != 0 && m_pfnMatHasPhase(mat, 0)) {
            phase = 0;
        } else {
            return false;
        }
    }

    const auto* phaseBytes = static_cast<const uint8_t*>(m_pfnMatGetPhase(mat, phase));
    if (!phaseBytes) return false;

    const uint8_t* targetBytes = phaseBytes;
    if (passIdx > 0u) {
        const uint8_t* mpFirst = nullptr;
        const uint8_t* mpLast = nullptr;
        std::memcpy(&mpFirst, phaseBytes + 0x88, sizeof(mpFirst));
        std::memcpy(&mpLast,  phaseBytes + 0x90, sizeof(mpLast));
        if (!mpFirst || !mpLast || mpLast <= mpFirst) return false;
        const size_t numMulti = static_cast<size_t>(mpLast - mpFirst) / 0xa0u;
        const uint32_t mpIdx = passIdx - 1u;
        if (numMulti > 16u || mpIdx >= numMulti) return false;

        targetBytes = m_pfnPhaseGetMultiPass
            ? static_cast<const uint8_t*>(m_pfnPhaseGetMultiPass(phaseBytes, static_cast<int>(mpIdx)))
            : (mpFirst + static_cast<size_t>(mpIdx) * 0xa0u);
    }
    if (!ParsePhasePtr(targetBytes, outInfo)) return false;

    const auto* matBytes = static_cast<const uint8_t*>(mat);
    float diffCol[4]{1.0f, 1.0f, 1.0f, 1.0f};
    std::memcpy(diffCol, matBytes + 0xc8, sizeof(diffCol));
    for (int i = 0; i < 4; ++i) {
        if (std::isfinite(diffCol[i]) && diffCol[i] >= 0.0f && diffCol[i] <= 10.0f) {
            outInfo.diffuseColor[i] = diffCol[i];
        }
    }
    float specLvl = 1.0f, gloss = 16.0f, refl = 1.0f;
    std::memcpy(&specLvl, matBytes + 0xd8, sizeof(specLvl));
    std::memcpy(&gloss,   matBytes + 0xdc, sizeof(gloss));
    std::memcpy(&refl,    matBytes + 0xe4, sizeof(refl));
    if (std::isfinite(specLvl) && specLvl >= 0.0f && specLvl <= 20.0f) outInfo.specularLevel = specLvl;
    if (std::isfinite(gloss)   && gloss >= 1.0f   && gloss <= 4096.0f) outInfo.glossiness = gloss;
    if (std::isfinite(refl)    && refl >= 0.0f    && refl <= 20.0f)    outInfo.reflect = refl;

    if (m_pfnMatGetParam && (m_pfnParamGetFloat || m_pfnParamGetVec2)) {
        K2WString pName{};
        pName.capacity = 7;
        if (m_pfnParamGetFloat) {
            AssignWString(&pName, L"fBorderSharpness");
            if (const void* p = m_pfnMatGetParam(mat, pName)) {
                const float v = m_pfnParamGetFloat(p, paramTime);
                if (std::isfinite(v) && v > 0.0f && v <= 1024.0f) {
                    outInfo.borderSharpness = v;
                }
            }
        }
        if (m_pfnParamGetVec2) {
            AssignWString(&pName, L"vUVScroll");
            if (const void* p = m_pfnMatGetParam(mat, pName)) {
                CVec2f v{};
                m_pfnParamGetVec2(p, &v, paramTime);
                if (std::isfinite(v.x) && std::isfinite(v.y)) {
                    outInfo.uvScroll[0] = v.x;
                    outInfo.uvScroll[1] = v.y;
                }
            }
            AssignWString(&pName, L"vUVScale");
            if (const void* p = m_pfnMatGetParam(mat, pName)) {
                CVec2f v{1.0f, 1.0f};
                m_pfnParamGetVec2(p, &v, paramTime);
                if (std::isfinite(v.x) && std::isfinite(v.y)) {
                    outInfo.uvScale[0] = v.x;
                    outInfo.uvScale[1] = v.y;
                }
            }
        }
        FreeWString(&pName);
    }
    return true;
}

bool K2Bridge::ResolveMaterialPhaseInfo(ResHandle hMaterial, int phase, MaterialPhaseInfo& outInfo, float paramTime) const {
    return ResolveMaterialPhasePass(hMaterial, phase, 0u, outInfo, paramTime);
}

bool K2Bridge::QueryMaterialParameter(ResHandle hMaterial, const char* paramName, float paramTime,
                                      float outVec4[4], int& outDims) const {
    outDims = 0;
    if (!paramName || !*paramName || !outVec4 || hMaterial == 0 || hMaterial == 0xffffffffu) return false;
    if (!m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetMaterial || !m_pfnMatGetParam) return false;

    const void* mat = m_pfnGetMaterial(*m_ppResourceManager, hMaterial);
    if (!mat) return false;

    std::wstring wName;
    for (const char* p = paramName; *p; ++p) {
        wName.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*p)));
    }
    K2WString k2Name{};
    k2Name.capacity = 7;
    AssignWString(&k2Name, wName.c_str());
    const void* param = m_pfnMatGetParam(mat, k2Name);
    FreeWString(&k2Name);
    if (!param) return false;

    int32_t pType = 0;
    std::memcpy(&pType, static_cast<const uint8_t*>(param) + 0x28, sizeof(pType));
    if (pType == 4 && m_pfnParamGetVec2) {
        CVec2f v{};
        m_pfnParamGetVec2(param, &v, paramTime);
        outVec4[0] = v.x; outVec4[1] = v.y; outVec4[2] = 0.0f; outVec4[3] = 1.0f;
        outDims = 2;
        return std::isfinite(v.x) && std::isfinite(v.y);
    }
    if (pType == 5 && m_pfnParamGetVec3) {
        CVec3f v{};
        m_pfnParamGetVec3(param, &v, paramTime);
        outVec4[0] = v.x; outVec4[1] = v.y; outVec4[2] = v.z; outVec4[3] = 1.0f;
        outDims = 3;
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }
    if (pType == 6 && m_pfnParamGetVec4) {
        CVec4f v{};
        m_pfnParamGetVec4(param, &v, paramTime);
        outVec4[0] = v.x; outVec4[1] = v.y; outVec4[2] = v.z; outVec4[3] = v.w;
        outDims = 4;
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
    }
    if (m_pfnParamGetFloat && pType >= 1 && pType <= 6) {
        const float v = m_pfnParamGetFloat(param, paramTime);
        outVec4[0] = v; outVec4[1] = v; outVec4[2] = v; outVec4[3] = v;
        outDims = 1;
        return std::isfinite(v);
    }
    return false;
}

ResHandle K2Bridge::GetMeshMaterialHandle(CIModelAbiView* modelData, uint32_t hSkin, uint32_t meshIdx) const {
    if (!modelData || modelData->iType != 0) return 0xffffffffu;
    const auto* mdlBytes = reinterpret_cast<const uint8_t*>(modelData);
    void* const* skinsFirst = nullptr;
    void* const* skinsLast = nullptr;
    std::memcpy(&skinsFirst, mdlBytes + 0x60, sizeof(skinsFirst));
    std::memcpy(&skinsLast,  mdlBytes + 0x68, sizeof(skinsLast));
    if (!skinsFirst || !skinsLast || skinsLast <= skinsFirst) return 0xffffffffu;

    const uint32_t numSkins = static_cast<uint32_t>(skinsLast - skinsFirst);
    if (hSkin >= numSkins) hSkin = 0;

    if (m_pfnLoadSkinMaterials) {
        m_pfnLoadSkinMaterials(modelData, hSkin);
    }

    const auto* skinBytes = static_cast<const uint8_t*>(skinsFirst[hSkin]);
    if (!skinBytes) return 0xffffffffu;

    const uint8_t* refsFirst = nullptr;
    const uint8_t* refsLast = nullptr;
    std::memcpy(&refsFirst, skinBytes + 0x48, sizeof(refsFirst));
    std::memcpy(&refsLast,  skinBytes + 0x50, sizeof(refsLast));
    if (!refsFirst || !refsLast || refsLast <= refsFirst) return 0xffffffffu;

    const uint32_t numRefs = static_cast<uint32_t>((refsLast - refsFirst) / 0x28);
    if (meshIdx >= numRefs) return 0xffffffffu;

    ResHandle hMaterial = 0xffffffffu;
    std::memcpy(&hMaterial, refsFirst + static_cast<size_t>(meshIdx) * 0x28 + 0x20, sizeof(hMaterial));
    return hMaterial;
}

CModelAbiView* K2Bridge::ResolveModel(ResHandle hModel) const {
    if (hModel == 0 || hModel == 0xffffffffu) return nullptr;
    if (!m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetModel) return nullptr;
    return static_cast<CModelAbiView*>(m_pfnGetModel(*m_ppResourceManager, hModel));
}

uint32_t K2Bridge::GetK2ModelMeshCount(const CIModelAbiView* modelData) const {
    if (!modelData || modelData->iType != 0) return 0;
    if (m_pfnGetNumMeshes) return m_pfnGetNumMeshes(modelData);
    if (modelData->pMeshesFirst && modelData->pMeshesLast >= modelData->pMeshesFirst) {
        return static_cast<uint32_t>(modelData->pMeshesLast - modelData->pMeshesFirst);
    }
    return 0;
}

CMeshAbiView* K2Bridge::GetK2ModelMesh(CIModelAbiView* modelData, uint32_t idx) const {
    if (!modelData || modelData->iType != 0) return nullptr;
    if (m_pfnGetMesh) return static_cast<CMeshAbiView*>(m_pfnGetMesh(modelData, idx));
    const uint32_t count = GetK2ModelMeshCount(modelData);
    return (idx < count) ? (modelData->pMeshesFirst + idx) : nullptr;
}

uint32_t K2Bridge::GetK2ModelNumBones(const CIModelAbiView* modelData) const {
    if (!modelData || modelData->iType != 0) return 0;
    const auto* mdlBytes = reinterpret_cast<const uint8_t*>(modelData);
    const uint8_t* bonesFirst = nullptr;
    const uint8_t* bonesLast = nullptr;
    std::memcpy(&bonesFirst, mdlBytes + 0x170, sizeof(bonesFirst));
    std::memcpy(&bonesLast,  mdlBytes + 0x178, sizeof(bonesLast));
    if (!bonesFirst || !bonesLast || bonesLast < bonesFirst) return 0;
    return static_cast<uint32_t>((bonesLast - bonesFirst) / 0x78u);
}

const int32_t* K2Bridge::GetK2ModelBoneMapping(const CIModelAbiView* modelData) const {
    if (!modelData || modelData->iType != 0) return nullptr;
    const auto* mdlBytes = reinterpret_cast<const uint8_t*>(modelData);
    const int32_t* mapping = nullptr;
    std::memcpy(&mapping, mdlBytes + 0x200, sizeof(mapping));
    return mapping;
}

const CIModelAbiView* K2Bridge::GetSkeletonModelData(const void* skeleton) const {
    if (!skeleton) return nullptr;
    const auto* skelBytes = static_cast<const uint8_t*>(skeleton);
    const CIModelAbiView* pModel = nullptr;
    std::memcpy(&pModel, skelBytes + 0xc0, sizeof(pModel));
    if (pModel && pModel->iType == 0) {
        return pModel;
    }
    ResHandle hModel = 0xffffffffu;
    std::memcpy(&hModel, skelBytes + 0xb8, sizeof(hModel));
    if (CModelAbiView* mdl = ResolveModel(hModel)) {
        if (mdl->pModelData && mdl->pModelData->iType == 0) {
            return mdl->pModelData;
        }
    }
    return nullptr;
}

bool K2Bridge::BuildBoneNameMapping(const CIModelAbiView* modelData,
                                    const CIModelAbiView* skelModelData,
                                    std::vector<int32_t>& outMapping) const {
    outMapping.clear();
    if (!modelData || !skelModelData || modelData->iType != 0 || skelModelData->iType != 0) {
        return false;
    }
    const uint32_t numChildBones = GetK2ModelNumBones(modelData);
    const uint32_t numSkelBones = GetK2ModelNumBones(skelModelData);
    if (numChildBones == 0u || numSkelBones == 0u) {
        return false;
    }

    auto readBoneName = [&](const CIModelAbiView* mdl, uint32_t idx) -> std::wstring {
        const uint8_t* boneBytes = nullptr;
        if (m_pfnGetBone) {
            boneBytes = static_cast<const uint8_t*>(m_pfnGetBone(mdl, idx));
        } else {
            const uint8_t* first = nullptr;
            std::memcpy(&first, reinterpret_cast<const uint8_t*>(mdl) + 0x170, sizeof(first));
            if (first) boneBytes = first + static_cast<size_t>(idx) * 0x78u;
        }
        if (!boneBytes) return {};
        K2WString s{};
        std::memcpy(&s, boneBytes + 0x08, sizeof(s));
        return ReadWString(s);
    };

    std::vector<std::wstring> skelNames(numSkelBones);
    for (uint32_t j = 0u; j < numSkelBones; ++j) {
        skelNames[j] = readBoneName(skelModelData, j);
    }

    outMapping.assign(numChildBones, -1);
    for (uint32_t i = 0u; i < numChildBones; ++i) {
        const std::wstring childName = readBoneName(modelData, i);
        if (childName.empty()) continue;

        int32_t found = -1;
        for (uint32_t j = 0u; j < numSkelBones; ++j) {
            if (skelNames[j] == childName) {
                found = static_cast<int32_t>(j);
                break;
            }
        }
        if (found < 0) {
            for (uint32_t j = 0u; j < numSkelBones; ++j) {
                if (!skelNames[j].empty() && ::_wcsicmp(skelNames[j].c_str(), childName.c_str()) == 0) {
                    found = static_cast<int32_t>(j);
                    break;
                }
            }
        }
        outMapping[i] = found;
    }
    return true;
}

int K2Bridge::GetCvarInt(const char* mangledExport, int fallback) const {
    if (!m_hK2 || !mangledExport) return fallback;
    const auto* base = static_cast<const uint8_t*>(
        static_cast<const void*>(::GetProcAddress(m_hK2, mangledExport)));
    if (!base) return fallback;
    int32_t val = fallback;
    std::memcpy(&val, base + 0x1cc, sizeof(val));
    return val;
}

bool K2Bridge::GetCvarBool(const char* mangledExport, bool fallback) const {
    if (!m_hK2 || !mangledExport) return fallback;
    const auto* base = static_cast<const uint8_t*>(
        static_cast<const void*>(::GetProcAddress(m_hK2, mangledExport)));
    if (!base) return fallback;
    return base[0x1c9] != 0;
}

float K2Bridge::GetCvarFloat(const char* mangledExport, float fallback) const {
    if (!m_hK2 || !mangledExport) return fallback;
    const auto* base = static_cast<const uint8_t*>(
        static_cast<const void*>(::GetProcAddress(m_hK2, mangledExport)));
    if (!base) return fallback;
    float val = fallback;
    std::memcpy(&val, base + 0x1cc, sizeof(val));
    return val;
}

bool K2Bridge::GetCvarUIntArray2(const char* mangledExport, uint32_t& outA, uint32_t& outB) const {
    if (!m_hK2 || !mangledExport) return false;
    const auto* base = static_cast<const uint8_t*>(
        static_cast<const void*>(::GetProcAddress(m_hK2, mangledExport)));
    if (!base) return false;
    const uint32_t* first = nullptr;
    const uint32_t* last = nullptr;
    std::memcpy(&first, base + 0x220, sizeof(first));
    std::memcpy(&last, base + 0x228, sizeof(last));
    if (!first || !last || (last - first) < 2) return false;
    outA = first[0];
    outB = first[1];
    return outA > 0 && outB > 0;
}

bool K2Bridge::SetCvarUIntArray2(const char* mangledExport, uint32_t a, uint32_t b) const {
    if (!m_hK2 || !mangledExport) return false;
    void* cvar = reinterpret_cast<void*>(::GetProcAddress(m_hK2, mangledExport));
    if (!cvar) return false;
    void** vtable = *reinterpret_cast<void***>(cvar);
    if (!vtable || !vtable[5]) return false;

    wchar_t buf[64]{};
    ::swprintf_s(buf, L"%u,%u", a, b);
    K2WString val{};
    val.storage.inline_buf[0] = L'\0';
    val.size = 0;
    val.capacity = 7;
    AssignWString(&val, buf);

    using FnSet = void (*)(void*, const K2WString*);
    reinterpret_cast<FnSet>(vtable[5])(cvar, &val);
    FreeWString(&val);
    return true;
}

const std::vector<JuvioShaderCompatEntry>& GetJuvioMissingShaderBindings() {
    static const std::vector<JuvioShaderCompatEntry> kEntries = {
        {"deferred0", "shader_var", "deferred_gbuffer"},
        {"deferred1", "shader_var", "deferred_gbuffer"},
        {"deferred2", "shader_var", "deferred_gbuffer"},
        {"PSOutColor", "shader_var", "deferred_output"},
        {"depth", "shader_var", "deferred_gbuffer"},
        {"fDeferLightClass", "shader_var", "deferred_lighting"},
        {"vDeferAmbientColors", "shader_var", "deferred_lighting"},
        {"vDeferSunColors", "shader_var", "deferred_lighting"},
        {"bRimLighting", "shader_var", "material_lighting"},
        {"vScreenToViewX", "shader_var", "deferred_reconstruct"},
        {"vScreenToViewY", "shader_var", "deferred_reconstruct"},
        {"vScreenToViewZ", "shader_var", "deferred_reconstruct"},
        {"vVPosToScreen", "shader_var", "deferred_reconstruct"},
        {"mProjInv", "shader_var", "matrix_inverse"},
        {"mViewInv", "shader_var", "matrix_inverse"},
        {"mViewRotate", "shader_var", "matrix"},
        {"mPrevWorldViewProj", "shader_var", "taa_velocity"},
        {"mViewProjPrev", "shader_var", "taa_velocity"},
        {"mTaaReproject", "shader_var", "taa_velocity"},
        {"taahistory", "shader_var", "taa_target"},
        {"taascene", "shader_var", "taa_target"},
        {"vTaaParams", "shader_var", "taa_params"},
        {"vBonesPrev", "shader_var", "taa_skinning"},
        {"vBonePalette", "shader_var", "skinning"},
        {"fTimePrev", "shader_var", "time"},
        {"fBrightness", "shader_var", "color_grading"},
        {"fHue", "shader_var", "color_grading"},
        {"fSaturation", "shader_var", "color_grading"},
        {"fValue", "shader_var", "color_grading"},
        {"fVibrance", "shader_var", "color_grading"},
        {"fSoftParticleFadeDistance", "shader_var", "soft_particles"},
        {"fSoftParticleBias", "shader_var", "soft_particles"},
        {"fParticleSize", "shader_var", "particles"},
        {"fSpriteDepthBias", "shader_var", "sprites"},
        {"fGroundSpriteRenderMode", "shader_var", "ground_sprite"},
        {"groundspritedepth", "shader_var", "ground_sprite"},
        {"vGroundSpriteDepthToNDC", "shader_var", "ground_sprite"},
        {"vGroundSpriteVPosToNDC", "shader_var", "ground_sprite"},
        {"fCameraFarClip", "shader_var", "camera"},
        {"fCameraFarClipInv", "shader_var", "camera"},
        {"vProjRatio", "shader_var", "camera"},
        {"vAOStrength", "shader_var", "ambient_occlusion"},
        {"static_shadowmap", "shader_var", "shadow"},
        {"mStaticShadowmapTex", "shader_var", "shadow"},
        {"mCloudProjNoWorld", "shader_var", "no_world_proj"},
        {"mFowProjNoWorld", "shader_var", "no_world_proj"},
        {"mFowProjOffset", "shader_var", "fow"},
        {"mLightViewProjTexNoWorld", "shader_var", "no_world_proj"},
        {"mViewOffsetNoWorld", "shader_var", "no_world_proj"},
        {"fogofwarhighlight", "shader_var", "fow_highlight"},
        {"vWorldTex", "shader_var", "world"},
        {"vClipPlane", "shader_var", "clip"},
        {"vColorSizes", "shader_var", "color"},
        {"vCursorPosition", "shader_var", "cursor"},
        {"vK2DecalAxisForward", "shader_var", "decal"},
        {"vK2DecalAxisRight", "shader_var", "decal"},
        {"vK2DecalCenter", "shader_var", "decal"},
        {"vK2DecalColor", "shader_var", "decal"},
        {"vK2DecalFrameParam", "shader_var", "decal"},
        {"vK2DecalUVRemap", "shader_var", "decal"},
        {"vK2MeshFrameParam", "shader_var", "mesh"},
        {"$abilityrefresh_0", "procedural", "ui_fx"},
        {"$abilityrefresh_1", "procedural", "ui_fx"},
        {"$abilityrefresh_2", "procedural", "ui_fx"},
        {"$abilityrefresh_3", "procedural", "ui_fx"},
        {"$fogofwarhighlight0", "procedural", "fow_highlight"},
        {"$fogofwarhighlight1", "procedural", "fow_highlight"},
        {"$invis_n", "procedural", "normal_default"},
        {"$black_cube", "procedural", "cube_default"},
        {"$checker_cube", "procedural", "cube_default"},
        {"$white_cube", "procedural", "cube_default"},
    };
    return kEntries;
}

} // namespace hon_vk