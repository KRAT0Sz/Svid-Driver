#include "vk_texture_archive.h"
#include "k2_bridge.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <share.h>

namespace hon_vk {

extern K2Bridge g_k2;

namespace {

struct ZStreamWin64 {
    const uint8_t* next_in;
    uint32_t       avail_in;
    uint32_t       total_in;
    uint8_t*       next_out;
    uint32_t       avail_out;
    uint32_t       total_out;
    const char*    msg;
    void*          state;
    void*          zalloc;
    void*          zfree;
    void*          opaque;
    int32_t        data_type;
    uint32_t       adler;
    uint32_t       reserved;
};
static_assert(sizeof(ZStreamWin64) == 88);

uint16_t ReadU16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

uint64_t ReadU64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

uint32_t CalcMipSize(uint32_t w, uint32_t h, uint32_t blockBytes, uint32_t bppBytes) {
    if (blockBytes > 0) {
        const uint32_t bw = std::max(1u, (w + 3u) / 4u);
        const uint32_t bh = std::max(1u, (h + 3u) / 4u);
        return bw * bh * blockBytes;
    }
    return w * h * bppBytes;
}

} // namespace

VkTextureArchive::~VkTextureArchive() {
    CloseArchives();
}

void VkTextureArchive::CloseArchives() {
    std::lock_guard<std::mutex> lock(m_ioMutex);
    for (auto& a : m_archives) {
        if (a.fp) {
            std::fclose(a.fp);
            a.fp = nullptr;
        }
    }
    m_archives.clear();
    m_entries.clear();
    if (m_hZlib) {
        ::FreeLibrary(m_hZlib);
        m_hZlib = nullptr;
    }
    m_pfnZlibVersion = nullptr;
    m_pfnInflateInit2 = nullptr;
    m_pfnInflate = nullptr;
    m_pfnInflateEnd = nullptr;
    m_opened = false;
}

void VkTextureArchive::OpenArchives() {
    if (m_opened) return;
    m_opened = true;

    m_hZlib = ::LoadLibraryW(L"zlibwapi_x64.dll");
    if (m_hZlib) {
        m_pfnZlibVersion = reinterpret_cast<const char* (*)()>(::GetProcAddress(m_hZlib, "zlibVersion"));
        m_pfnInflateInit2 = reinterpret_cast<int (*)(void*, int, const char*, int)>(::GetProcAddress(m_hZlib, "inflateInit2_"));
        m_pfnInflate = reinterpret_cast<int (*)(void*, int)>(::GetProcAddress(m_hZlib, "inflate"));
        m_pfnInflateEnd = reinterpret_cast<int (*)(void*)>(::GetProcAddress(m_hZlib, "inflateEnd"));
    }

    static constexpr const wchar_t* kCandidateArchives[] = {
        L"KONGOR\\updates\\textures.s2z",
        L"KONGOR\\textures.s2z",
        L"game\\textures.s2z",
        L"base\\textures.s2z",
    };

    namespace fs = std::filesystem;
    std::error_code ec;
    for (const wchar_t* rel : kCandidateArchives) {
        if (fs::exists(rel, ec) && fs::is_regular_file(rel, ec)) {
            IndexZipArchive(rel);
        }
    }

    wchar_t msg[128]{};
    ::swprintf_s(msg, L"VkTextureArchive: indexed %zu textures from %zu archives",
                 m_entries.size(), m_archives.size());
    g_k2.LogInfo(msg);
}

bool VkTextureArchive::IndexZipArchive(const std::wstring& filePath) {
    std::FILE* fp = ::_wfsopen(filePath.c_str(), L"rb", _SH_DENYNO);
    if (!fp) return false;

    ::_fseeki64(fp, 0, SEEK_END);
    const int64_t fileSize = ::_ftelli64(fp);
    if (fileSize < 22) {
        std::fclose(fp);
        return false;
    }

    const size_t tailSize = static_cast<size_t>(std::min<int64_t>(fileSize, 65560));
    std::vector<uint8_t> tail(tailSize);
    ::_fseeki64(fp, fileSize - static_cast<int64_t>(tailSize), SEEK_SET);
    if (std::fread(tail.data(), 1, tailSize, fp) != tailSize) {
        std::fclose(fp);
        return false;
    }

    int64_t eocdPosInTail = -1;
    for (size_t i = tailSize - 22 + 1; i-- > 0;) {
        if (ReadU32(tail.data() + i) == 0x06054b50u) {
            const uint16_t commentLen = ReadU16(tail.data() + i + 20);
            if (i + 22 + commentLen == tailSize) {
                eocdPosInTail = static_cast<int64_t>(i);
                break;
            }
        }
    }
    if (eocdPosInTail < 0) {
        std::fclose(fp);
        return false;
    }

    const uint8_t* eocd = tail.data() + eocdPosInTail;
    uint64_t cdSize = ReadU32(eocd + 12);
    uint64_t cdOffset = ReadU32(eocd + 16);

    if ((cdOffset == 0xFFFFFFFFu || cdSize == 0xFFFFFFFFu) && eocdPosInTail >= 20) {
        const uint8_t* loc = eocd - 20;
        if (ReadU32(loc) == 0x07064b50u) {
            const uint64_t z64Off = ReadU64(loc + 8);
            uint8_t z64[56]{};
            ::_fseeki64(fp, static_cast<int64_t>(z64Off), SEEK_SET);
            if (std::fread(z64, 1, sizeof(z64), fp) == sizeof(z64) && ReadU32(z64) == 0x06064b50u) {
                cdSize = ReadU64(z64 + 40);
                cdOffset = ReadU64(z64 + 48);
            }
        }
    }

    if (cdSize == 0 || cdOffset + cdSize > static_cast<uint64_t>(fileSize)) {
        std::fclose(fp);
        return false;
    }

    std::vector<uint8_t> cd(static_cast<size_t>(cdSize));
    ::_fseeki64(fp, static_cast<int64_t>(cdOffset), SEEK_SET);
    if (std::fread(cd.data(), 1, cd.size(), fp) != cd.size()) {
        std::fclose(fp);
        return false;
    }

    const uint32_t archiveIdx = static_cast<uint32_t>(m_archives.size());
    m_archives.push_back({filePath, fp});

    size_t pos = 0;
    while (pos + 46 <= cd.size()) {
        if (ReadU32(cd.data() + pos) != 0x02014b50u) break;
        const uint16_t method = ReadU16(cd.data() + pos + 10);
        uint64_t compSz = ReadU32(cd.data() + pos + 20);
        uint64_t uncompSz = ReadU32(cd.data() + pos + 24);
        const uint16_t nameLen = ReadU16(cd.data() + pos + 28);
        const uint16_t extraLen = ReadU16(cd.data() + pos + 30);
        const uint16_t commentLen = ReadU16(cd.data() + pos + 32);
        uint64_t localOff = ReadU32(cd.data() + pos + 42);
        const size_t totalRec = 46u + nameLen + extraLen + commentLen;
        if (pos + totalRec > cd.size()) break;

        if ((compSz == 0xFFFFFFFFu || uncompSz == 0xFFFFFFFFu || localOff == 0xFFFFFFFFu) && extraLen >= 4) {
            size_t ep = pos + 46 + nameLen;
            const size_t eEnd = ep + extraLen;
            while (ep + 4 <= eEnd) {
                const uint16_t tag = ReadU16(cd.data() + ep);
                const uint16_t sz = ReadU16(cd.data() + ep + 2);
                ep += 4;
                if (tag == 0x0001u && ep + sz <= eEnd) {
                    size_t foff = ep;
                    if (uncompSz == 0xFFFFFFFFu && foff + 8 <= ep + sz) { uncompSz = ReadU64(cd.data() + foff); foff += 8; }
                    if (compSz == 0xFFFFFFFFu && foff + 8 <= ep + sz)   { compSz = ReadU64(cd.data() + foff); foff += 8; }
                    if (localOff == 0xFFFFFFFFu && foff + 8 <= ep + sz) { localOff = ReadU64(cd.data() + foff); }
                    break;
                }
                ep += sz;
            }
        }

        std::string name(reinterpret_cast<const char*>(cd.data() + pos + 46), nameLen);
        for (char& ch : name) {
            if (ch == '\\') ch = '/';
            else ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        const size_t slash = name.find('/');
        if (slash == 8) {
            bool allDigits = true;
            for (size_t k = 0; k < 8; ++k) {
                if (name[k] < '0' || name[k] > '9') { allDigits = false; break; }
            }
            if (allDigits) {
                const uint32_t prefixNum = static_cast<uint32_t>(std::strtoul(name.c_str(), nullptr, 10));
                std::string relKey = name.substr(9);
                auto& vec = m_entries[std::move(relKey)];
                const bool existsPrefix = std::any_of(vec.begin(), vec.end(),
                                                      [&](const ZipEntry& e) { return e.prefixNum == prefixNum; });
                if (!existsPrefix) {
                    vec.push_back({archiveIdx, prefixNum, method, compSz, uncompSz, localOff});
                }
            }
        }

        pos += totalRec;
    }
    return true;
}

std::string VkTextureArchive::NormalizeKey(const std::wstring& k2Path, const char* suffix) {
    std::string out;
    out.reserve(k2Path.size() + 12);
    for (wchar_t wc : k2Path) {
        char c = static_cast<char>(wc & 0xFF);
        if (c == '\\') c = '/';
        else c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (out.empty() && c == '/') continue;
        out.push_back(c);
    }
    const size_t slash = out.rfind('/');
    const size_t dot = out.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        out.resize(dot);
    }
    if (suffix && suffix[0] != '\0') {
        for (const char* p = suffix; *p != '\0'; ++p) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    out += ".dds";
    return out;
}

bool VkTextureArchive::ContainsTexture(const std::wstring& k2Path, const char* suffix) const {
    if (!m_opened || k2Path.empty()) return false;
    return m_entries.find(NormalizeKey(k2Path, suffix)) != m_entries.end();
}

std::vector<std::wstring> VkTextureArchive::GetTextureList(const std::wstring& sPath, const std::wstring& sSearch) const {
    std::vector<std::wstring> results;
    if (!m_opened) return results;

    auto toLowerSlash = [](const std::wstring& in) {
        std::string out;
        out.reserve(in.size());
        for (wchar_t wc : in) {
            char c = static_cast<char>(wc & 0xFF);
            if (c == '\\') c = '/';
            else c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            out.push_back(c);
        }
        return out;
    };

    const std::string normPath = toLowerSlash(sPath);
    const std::string normSearch = toLowerSlash(sSearch);

    for (const auto& kv : m_entries) {
        const std::string candidate = "/" + kv.first;
        if (!normSearch.empty() && candidate.find(normSearch) == std::string::npos) {
            continue;
        }
        if (!normPath.empty() && candidate.find(normPath) == std::string::npos) {
            continue;
        }

        std::string converted = candidate;
        if (converted.size() >= 4 && converted.compare(converted.size() - 4, 4, ".dds") == 0) {
            converted.replace(converted.size() - 4, 4, ".tga");
        }
        std::wstring wide;
        wide.reserve(converted.size());
        for (unsigned char ch : converted) {
            wide.push_back(static_cast<wchar_t>(ch));
        }
        results.push_back(std::move(wide));
    }

    std::sort(results.begin(), results.end());
    return results;
}

bool VkTextureArchive::ReadEntryBytes(const ZipEntry& entry, std::vector<uint8_t>& outBytes) {
    if (entry.archiveIdx >= m_archives.size() || !m_archives[entry.archiveIdx].fp) return false;
    if (entry.method != 0 && (entry.method != 8 || !m_pfnInflateInit2 || !m_pfnInflate || !m_pfnInflateEnd)) {
        return false;
    }

    std::vector<uint8_t> compData;
    {
        std::lock_guard<std::mutex> lock(m_ioMutex);
        std::FILE* fp = m_archives[entry.archiveIdx].fp;
        ::_fseeki64(fp, static_cast<int64_t>(entry.localHeaderOffset), SEEK_SET);
        uint8_t lfh[30]{};
        if (std::fread(lfh, 1, sizeof(lfh), fp) != sizeof(lfh) || ReadU32(lfh) != 0x04034b50u) {
            return false;
        }
        const uint16_t nLen = ReadU16(lfh + 26);
        const uint16_t eLen = ReadU16(lfh + 28);
        ::_fseeki64(fp, static_cast<int64_t>(nLen) + eLen, SEEK_CUR);
        compData.resize(static_cast<size_t>(entry.compSize));
        if (!compData.empty() && std::fread(compData.data(), 1, compData.size(), fp) != compData.size()) {
            return false;
        }
    }

    if (entry.method == 0) {
        outBytes = std::move(compData);
        return true;
    }

    outBytes.resize(static_cast<size_t>(entry.uncompSize));
    ZStreamWin64 strm{};
    strm.next_in = compData.data();
    strm.avail_in = static_cast<uint32_t>(compData.size());
    strm.next_out = outBytes.data();
    strm.avail_out = static_cast<uint32_t>(outBytes.size());

    const char* ver = m_pfnZlibVersion ? m_pfnZlibVersion() : "1.2.11";
    if (m_pfnInflateInit2(&strm, -15, ver, static_cast<int>(sizeof(ZStreamWin64))) != 0) {
        return false;
    }
    const int rc = m_pfnInflate(&strm, 4);
    m_pfnInflateEnd(&strm);
    return (rc == 1 || rc == 0) && strm.total_out == outBytes.size();
}

bool VkTextureArchive::ParseDdsPayload(const std::vector<uint8_t>& raw, bool monoAsAlpha, DdsUploadData& outData) {
    if (raw.size() < 128 || std::memcmp(raw.data(), "DDS ", 4) != 0) return false;
    const uint32_t h = ReadU32(raw.data() + 12);
    const uint32_t w = ReadU32(raw.data() + 16);
    const uint32_t rawDepth = ReadU32(raw.data() + 24);
    const uint32_t rawMips = std::max(1u, ReadU32(raw.data() + 28));
    const uint32_t pfFlags = ReadU32(raw.data() + 80);
    const char* fourcc = reinterpret_cast<const char*>(raw.data() + 84);
    const uint32_t bpp = ReadU32(raw.data() + 88);
    const uint32_t rMask = ReadU32(raw.data() + 92);
    const uint32_t gMask = ReadU32(raw.data() + 96);
    const uint32_t bMask = ReadU32(raw.data() + 100);
    const uint32_t aMask = ReadU32(raw.data() + 104);
    const uint32_t caps2 = ReadU32(raw.data() + 112);

    if (w == 0 || h == 0) return false;

    bool convertToRgba = false;
    bool fillOpaqueAlpha = false;
    bool isBgraDirect = false;
    uint32_t blockBytes = 0;
    uint32_t srcBppBytes = 0;
    VkFormat vkFmt = VK_FORMAT_R8G8B8A8_UNORM;

    if ((pfFlags & 0x4u) != 0) {
        if (std::memcmp(fourcc, "DXT1", 4) == 0) {
            vkFmt = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
            blockBytes = 8;
        } else if (std::memcmp(fourcc, "DXT3", 4) == 0) {
            vkFmt = VK_FORMAT_BC2_UNORM_BLOCK;
            blockBytes = 16;
        } else if (std::memcmp(fourcc, "DXT5", 4) == 0) {
            vkFmt = VK_FORMAT_BC3_UNORM_BLOCK;
            blockBytes = 16;
        } else {
            return false;
        }
    } else if (bpp == 32 && rMask == 0x00FF0000u && gMask == 0x0000FF00u && bMask == 0x000000FFu) {
        vkFmt = VK_FORMAT_B8G8R8A8_UNORM;
        srcBppBytes = 4;
        isBgraDirect = true;
        fillOpaqueAlpha = (aMask == 0);
    } else if (bpp == 32 && rMask == 0x000000FFu && gMask == 0x0000FF00u && bMask == 0x00FF0000u) {
        vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
        srcBppBytes = 4;
        fillOpaqueAlpha = (aMask == 0);
    } else if (bpp == 24) {
        vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
        srcBppBytes = 3;
        convertToRgba = true;
    } else if (bpp == 8) {
        vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
        srcBppBytes = 1;
        convertToRgba = true;
    } else {
        return false;
    }

    const bool isCube = ((caps2 & 0xFE00u) == 0xFE00u);
    const bool isVolume = ((caps2 & 0x200000u) != 0u) && (rawDepth > 1u);
    const uint32_t depth = isVolume ? rawDepth : 1u;
    const uint32_t layers = isCube ? 6u : 1u;
    const uint32_t effMips = rawMips;

    // Count how many full mip levels fit into the payload per layer.
    const size_t payloadBytes = raw.size() - 128u;
    uint32_t usableMips = 0;
    size_t oneFaceBytes = 0;
    for (uint32_t m = 0; m < effMips; ++m) {
        const uint32_t mw = std::max(1u, w >> m);
        const uint32_t mh = std::max(1u, h >> m);
        const uint32_t md = std::max(1u, depth >> m);
        const uint32_t msz = CalcMipSize(mw, mh, blockBytes, srcBppBytes) * md;
        if ((oneFaceBytes + msz) * layers > payloadBytes) break;
        oneFaceBytes += msz;
        ++usableMips;
    }
    if (usableMips == 0) return false;

    outData.width = w;
    outData.height = h;
    outData.depth = depth;
    outData.layers = layers;
    outData.mipLevels = usableMips;
    outData.isCube = isCube;
    outData.vkFormat = vkFmt;
    outData.avgColor = {1.0f, 1.0f, 1.0f, 1.0f};
    outData.pixels.clear();
    outData.regions.clear();
    outData.regions.reserve(static_cast<size_t>(layers) * usableMips);

    const uint8_t* srcBase = raw.data() + 128u;
    size_t srcOffset = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t m = 0; m < usableMips; ++m) {
            const uint32_t mw = std::max(1u, w >> m);
            const uint32_t mh = std::max(1u, h >> m);
            const uint32_t md = std::max(1u, depth >> m);
            const uint32_t srcSz = CalcMipSize(mw, mh, blockBytes, srcBppBytes) * md;
            const uint8_t* srcMip = srcBase + srcOffset;
            srcOffset += srcSz;

            const size_t dstOff = outData.pixels.size();
            if (!convertToRgba) {
                outData.pixels.insert(outData.pixels.end(), srcMip, srcMip + srcSz);
                if (fillOpaqueAlpha && srcBppBytes == 4) {
                    for (size_t i = 3; i < srcSz; i += 4) {
                        outData.pixels[dstOff + i] = 255u;
                    }
                }
            } else if (srcBppBytes == 3) {
                const size_t pCount = static_cast<size_t>(mw) * mh * md;
                outData.pixels.resize(dstOff + pCount * 4u);
                for (size_t p = 0; p < pCount; ++p) {
                    outData.pixels[dstOff + p * 4 + 0] = srcMip[p * 3 + 2];
                    outData.pixels[dstOff + p * 4 + 1] = srcMip[p * 3 + 1];
                    outData.pixels[dstOff + p * 4 + 2] = srcMip[p * 3 + 0];
                    outData.pixels[dstOff + p * 4 + 3] = 255u;
                }
            } else {
                const size_t pCount = static_cast<size_t>(mw) * mh * md;
                outData.pixels.resize(dstOff + pCount * 4u);
                const bool alphaOnly = monoAsAlpha || ((pfFlags & 0x02u) != 0);
                for (size_t p = 0; p < pCount; ++p) {
                    const uint8_t v = srcMip[p];
                    outData.pixels[dstOff + p * 4 + 0] = alphaOnly ? 255u : v;
                    outData.pixels[dstOff + p * 4 + 1] = alphaOnly ? 255u : v;
                    outData.pixels[dstOff + p * 4 + 2] = alphaOnly ? 255u : v;
                    outData.pixels[dstOff + p * 4 + 3] = alphaOnly ? v : 255u;
                }
            }

            if (l == 0 && m == 0 && srcBppBytes == 4) {
                const size_t pCount = static_cast<size_t>(mw) * mh * md;
                uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                const uint8_t* p0 = outData.pixels.data() + dstOff;
                for (size_t p = 0; p < pCount; ++p) {
                    s0 += p0[p * 4 + 0];
                    s1 += p0[p * 4 + 1];
                    s2 += p0[p * 4 + 2];
                    s3 += p0[p * 4 + 3];
                }
                const float inv = 1.0f / (static_cast<float>(pCount) * 255.0f);
                if (isBgraDirect) {
                    outData.avgColor = {static_cast<float>(s2) * inv, static_cast<float>(s1) * inv,
                                        static_cast<float>(s0) * inv, static_cast<float>(s3) * inv};
                } else {
                    outData.avgColor = {static_cast<float>(s0) * inv, static_cast<float>(s1) * inv,
                                        static_cast<float>(s2) * inv, static_cast<float>(s3) * inv};
                }
            }

            VkBufferImageCopy region{};
            region.bufferOffset = static_cast<VkDeviceSize>(dstOff);
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            region.imageExtent = {mw, mh, md};
            outData.regions.push_back(region);
        }
    }
    return true;
}

bool VkTextureArchive::LoadTextureDds(const std::wstring& k2Path, int32_t texFlags, bool monoAsAlpha,
                                      DdsUploadData& outData, const char* suffix) {
    if (!m_opened) OpenArchives();
    if (m_entries.empty()) return false;

    const std::string key = NormalizeKey(k2Path, suffix);
    const auto it = m_entries.find(key);
    if (it == m_entries.end() || it->second.empty()) return false;

    const auto& candidates = it->second;
    const uint32_t preferredMask = static_cast<uint32_t>(texFlags & 7);
    const ZipEntry* chosen = nullptr;

    for (const auto& e : candidates) {
        if (e.prefixNum == preferredMask) { chosen = &e; break; }
    }
    if (!chosen) {
        const uint32_t fallbackMask = (texFlags & 1) ? 1u : 0u;
        for (const auto& e : candidates) {
            if (e.prefixNum == fallbackMask) { chosen = &e; break; }
        }
    }
    if (!chosen) {
        chosen = &candidates.front();
    }

    std::vector<uint8_t> ddsRaw;
    if (!ReadEntryBytes(*chosen, ddsRaw)) return false;
    return ParseDdsPayload(ddsRaw, monoAsAlpha, outData);
}

} // namespace hon_vk
