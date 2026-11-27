#pragma once

#include <vulkan/vulkan.h>
#include "sviddriver_x64.h"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace hon_vk {

struct DdsUploadData {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t layers = 1;
    uint32_t mipLevels = 1;
    bool     isCube = false;
    VkFormat vkFormat = VK_FORMAT_R8G8B8A8_UNORM;
    CVec4f   avgColor{1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<uint8_t>           pixels;
    std::vector<VkBufferImageCopy> regions;
};

class VkTextureArchive {
public:
    ~VkTextureArchive();

    void OpenArchives();
    void CloseArchives();
    bool IsOpen() const noexcept { return m_opened; }

    bool LoadTextureDds(const std::wstring& k2Path, int32_t texFlags, bool monoAsAlpha,
                        DdsUploadData& outData, const char* suffix = nullptr);
    bool ContainsTexture(const std::wstring& k2Path, const char* suffix = nullptr) const;
    std::vector<std::wstring> GetTextureList(const std::wstring& sPath, const std::wstring& sSearch) const;

private:
    struct ZipArchiveFile {
        std::wstring path;
        std::FILE*   fp = nullptr;
    };

    struct ZipEntry {
        uint32_t archiveIdx = 0;
        uint32_t prefixNum = 0;
        uint16_t method = 0;
        uint64_t compSize = 0;
        uint64_t uncompSize = 0;
        uint64_t localHeaderOffset = 0;
    };

    bool IndexZipArchive(const std::wstring& filePath);
    bool ReadEntryBytes(const ZipEntry& entry, std::vector<uint8_t>& outBytes);
    static std::string NormalizeKey(const std::wstring& k2Path, const char* suffix = nullptr);
    static bool ParseDdsPayload(const std::vector<uint8_t>& raw, bool monoAsAlpha, DdsUploadData& outData);

    bool m_opened = false;
    HMODULE m_hZlib = nullptr;
    const char* (*m_pfnZlibVersion)() = nullptr;
    int (*m_pfnInflateInit2)(void* strm, int windowBits, const char* version, int streamSize) = nullptr;
    int (*m_pfnInflate)(void* strm, int flush) = nullptr;
    int (*m_pfnInflateEnd)(void* strm) = nullptr;

    std::vector<ZipArchiveFile> m_archives;
    std::unordered_map<std::string, std::vector<ZipEntry>> m_entries;
    std::mutex m_ioMutex;
};

} // namespace hon_vk
