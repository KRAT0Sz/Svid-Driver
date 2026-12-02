#include "vk_terrain.h"
#include "k2_bridge.h"
#include "vk_context.h"
#include "vk_shader_compiler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace hon_vk {

extern K2Bridge g_k2;

namespace {

constexpr float kDegToRad = 0.017453292519943295f;

float EncodeSignedByteFloat(float v) noexcept {
    const float scaled = std::floor((v + 1.0f) * 0.5f * 255.0f + 0.5f);
    return std::clamp(scaled, 0.0f, 255.0f);
}

float EncodeUnitByteFloat(float v) noexcept {
    const float scaled = std::floor(v * 255.0f + 0.5f);
    return std::clamp(scaled, 0.0f, 255.0f);
}

void BuildEulerAxis(float pitchDeg, float rollDeg, float yawDeg, float outAxis9[9]) noexcept {
    if (pitchDeg == 0.0f && rollDeg == 0.0f && yawDeg == 0.0f) {
        outAxis9[0] = 1.0f; outAxis9[1] = 0.0f; outAxis9[2] = 0.0f;
        outAxis9[3] = 0.0f; outAxis9[4] = 1.0f; outAxis9[5] = 0.0f;
        outAxis9[6] = 0.0f; outAxis9[7] = 0.0f; outAxis9[8] = 1.0f;
        return;
    }
    const float sp = std::sinf(pitchDeg * kDegToRad);
    const float cp = std::cosf(pitchDeg * kDegToRad);
    const float sr = std::sinf(rollDeg * kDegToRad);
    const float cr = std::cosf(rollDeg * kDegToRad);
    const float sy = std::sinf(yawDeg * kDegToRad);
    const float cy = std::cosf(yawDeg * kDegToRad);

    outAxis9[0] = cy * cp - sp * sr * sy;
    outAxis9[1] = sp * sr * cy + sy * cp;
    outAxis9[2] = -sr * cr;
    outAxis9[3] = -sy * cr;
    outAxis9[4] = cy * cr;
    outAxis9[5] = sp;
    outAxis9[6] = cy * sr - -cp * sp * sy;
    outAxis9[7] = -cp * sp * cy + sy * sr;
    outAxis9[8] = cr * cp;
}

void BuildTransformFromPRS(const float pos[3], const float angles[3], float scale, float outMat16[16]) noexcept {
    float axis[9]{};
    BuildEulerAxis(angles[0], angles[1], angles[2], axis);
    std::memset(outMat16, 0, sizeof(float) * 16);
    outMat16[0] = axis[0] * scale; outMat16[1] = axis[1] * scale; outMat16[2] = axis[2] * scale;
    outMat16[4] = axis[3] * scale; outMat16[5] = axis[4] * scale;
    outMat16[6] = axis[5] * scale;
    outMat16[8] = axis[6] * scale; outMat16[9] = axis[7] * scale; outMat16[10] = axis[8] * scale;
    outMat16[12] = pos[0];
    outMat16[13] = pos[1];
    outMat16[14] = pos[2];
    outMat16[15] = 1.0f;
}

int32_t PickValidChunkSize(int32_t desired, int32_t tileW, int32_t tileH) noexcept {
    int32_t cs = std::min({desired, tileW, tileH});
    if (cs < 4) cs = std::min(tileW, tileH);
    if (cs <= 0) return 0;
    while (cs > 1 && ((tileW % cs) != 0 || (tileH % cs) != 0)) {
        --cs;
    }
    return cs;
}

std::wstring BuildQualitySuffix(int lq, int fq, int fogq, int wq, bool refl, bool rim, bool sso, bool fspec, bool fow) {
    return L"_lq" + std::to_wstring(lq) +
           L"_fq" + std::to_wstring(fq) +
           L"_fg" + std::to_wstring(fogq) +
           L"_wq" + std::to_wstring(wq) +
           (refl ? L"_rf1" : L"_rf0") +
           (rim ? L"_rm1" : L"_rm0") +
           (sso ? L"_so1" : L"_so0") +
           (fspec ? L"_fs1" : L"_fs0") +
           (fow ? L"_fow1" : L"_fow0");
}

std::vector<std::wstring> BuildCommonDefines(int lq, int fq, int fogq, int wq, bool refl, bool rim, bool sso, bool fspec, bool fow) {
    std::vector<std::wstring> defs = {
        L"-DLIGHTING_QUALITY=" + std::to_wstring(lq),
        L"-DFALLOFF_QUALITY=" + std::to_wstring(fq),
        L"-DFOG_QUALITY=" + std::to_wstring(fogq),
        L"-DWATER_QUALITY=" + std::to_wstring(wq),
    };
    if (refl) defs.push_back(L"-DREFLECTIONS=1");
    if (rim) defs.push_back(L"-DRIM_LIGHTING=1");
    if (sso) defs.push_back(L"-DSMOOTH_SELF_OCCLUDE=1");
    if (fspec) defs.push_back(L"-DFAKE_SPEC=1");
    defs.push_back(fow ? L"-DFOG_OF_WAR=1" : L"-DFOG_OF_WAR=0");
    return defs;
}

float RandRange(float lo, float hi) noexcept {
    const float t = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
    return lo + (hi - lo) * t;
}

} // namespace

void VkTerrainSystem::WaitDeviceIdleIfReady() const {
    if (m_ctx && m_ctx->m_device != VK_NULL_HANDLE) {
        ::vkDeviceWaitIdle(m_ctx->m_device);
    }
}

void VkTerrainSystem::ReleaseChunkGpu(TerrainChunkGpu& ch) {
    if (m_ctx && m_ctx->m_device != VK_NULL_HANDLE) {
        if (ch.vb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.vb, nullptr);
        if (ch.vbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.vbMem, nullptr);
        if (ch.ib != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.ib, nullptr);
        if (ch.ibMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.ibMem, nullptr);
        if (ch.alphaTexSlot >= 0) {
            m_ctx->FreeTextureSlot(ch.alphaTexSlot);
        }
    }
    ch.vb = VK_NULL_HANDLE;
    ch.vbMem = VK_NULL_HANDLE;
    ch.ib = VK_NULL_HANDLE;
    ch.ibMem = VK_NULL_HANDLE;
    ch.alphaTexSlot = -1;
    ch.batches.clear();
    ReleaseChunkCliffs(ch);
}

void VkTerrainSystem::ReleaseChunkCliffs(TerrainChunkGpu& ch) {
    if (m_ctx && m_ctx->m_device != VK_NULL_HANDLE) {
        if (ch.cliffVb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.cliffVb, nullptr);
        if (ch.cliffVbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.cliffVbMem, nullptr);
        if (ch.cliffIb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.cliffIb, nullptr);
        if (ch.cliffIbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.cliffIbMem, nullptr);
    }
    ch.cliffVb = VK_NULL_HANDLE;
    ch.cliffVbMem = VK_NULL_HANDLE;
    ch.cliffIb = VK_NULL_HANDLE;
    ch.cliffIbMem = VK_NULL_HANDLE;
    ch.cliffVertCount = 0;
    ch.cliffIndexCount = 0;
    ch.cliffBatches.clear();
}

void VkTerrainSystem::ReleaseWaterChunk(WaterChunkGpu& ch) {
    if (m_ctx && m_ctx->m_device != VK_NULL_HANDLE) {
        if (ch.vb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.vb, nullptr);
        if (ch.vbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.vbMem, nullptr);
        if (ch.ib != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.ib, nullptr);
        if (ch.ibMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.ibMem, nullptr);
    }
    ch.vb = VK_NULL_HANDLE;
    ch.vbMem = VK_NULL_HANDLE;
    ch.ib = VK_NULL_HANDLE;
    ch.ibMem = VK_NULL_HANDLE;
    ch.hasVisibleWater = false;
    ch.batches.clear();
}

void VkTerrainSystem::ReleaseFoliageChunk(FoliageChunkGpu& ch) {
    if (m_ctx && m_ctx->m_device != VK_NULL_HANDLE) {
        if (ch.vb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.vb, nullptr);
        if (ch.vbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.vbMem, nullptr);
        if (ch.ib != VK_NULL_HANDLE) ::vkDestroyBuffer(m_ctx->m_device, ch.ib, nullptr);
        if (ch.ibMem != VK_NULL_HANDLE) ::vkFreeMemory(m_ctx->m_device, ch.ibMem, nullptr);
    }
    ch.vb = VK_NULL_HANDLE;
    ch.vbMem = VK_NULL_HANDLE;
    ch.ib = VK_NULL_HANDLE;
    ch.ibMem = VK_NULL_HANDLE;
    ch.quadCount = 0;
    ch.batches.clear();
}

void VkTerrainSystem::EnsureTerrainResources() {
    if (m_hTerrainMat == 0xffffffffu) {
        m_hTerrainMat = g_k2.RegisterResource(L"/world/terrain/materials/default_single.material", 2, 0);
    }
    if (m_hWaterDefaultMat == 0xffffffffu) {
        m_hWaterDefaultMat = g_k2.RegisterResource(L"/world/water/materials/default.material", 2, 0);
    }
    if (m_hFoliageMat == 0xffffffffu) {
        m_hFoliageMat = g_k2.RegisterResource(L"/world/foliage/materials/default.material", 2, 0);
    }
}

void VkTerrainSystem::DestroyTerrain() {
    if (!m_terrainChunks.empty()) {
        WaitDeviceIdleIfReady();
    }
    for (auto& ch : m_terrainChunks) {
        ReleaseChunkGpu(ch);
    }
    m_terrainChunks.clear();
    m_chunkCliffRefs.clear();
    m_terrainChunksX = 0;
    m_terrainChunksY = 0;
}

void VkTerrainSystem::DestroyWater() {
    if (!m_waterChunks.empty() || m_waterFlowmapSlot >= 0) {
        WaitDeviceIdleIfReady();
    }
    for (auto& ch : m_waterChunks) {
        ReleaseWaterChunk(ch);
    }
    m_waterChunks.clear();
    m_waterChunksX = 0;
    m_waterChunksY = 0;
    if (m_waterFlowmapSlot >= 0 && m_ctx) {
        m_ctx->FreeTextureSlot(m_waterFlowmapSlot);
        m_waterFlowmapSlot = -1;
    }
}

void VkTerrainSystem::DestroyFoliage() {
    if (!m_foliageChunks.empty()) {
        WaitDeviceIdleIfReady();
    }
    for (auto& ch : m_foliageChunks) {
        ReleaseFoliageChunk(ch);
    }
    m_foliageChunks.clear();
    m_foliageChunksX = 0;
    m_foliageChunksY = 0;
}

void VkTerrainSystem::DestroyCliffs() {
    if (!m_terrainChunks.empty()) {
        WaitDeviceIdleIfReady();
    }
    for (auto& ch : m_terrainChunks) {
        ReleaseChunkCliffs(ch);
    }
    for (auto& refs : m_chunkCliffRefs) {
        refs.clear();
    }
}

void VkTerrainSystem::DestroyWorld() {
    DestroyTerrain();
    DestroyWater();
    DestroyFoliage();
    m_world = nullptr;
    m_loggedSummary = false;
}

void VkTerrainSystem::RebuildWorld(CWorld* world) {
    g_k2.LogInfo(L"VkTerrainSystem::RebuildWorld: entry");
    DestroyWorld();
    if (!world || !m_ctx) return;

    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(world, wi)) {
        g_k2.LogWarning(L"VkTerrainSystem::RebuildWorld: failed querying world info");
        return;
    }
    m_world = world;
    m_tileSize = wi.tileSize;
    m_tileWidth = wi.tileWidth;
    m_tileHeight = wi.tileHeight;
    m_gridWidth = wi.gridWidth;
    m_gridHeight = wi.gridHeight;
    m_textureScale = (wi.textureScale > 1e-4f) ? wi.textureScale : 4.0f;
    m_texelDensity = std::max(1, wi.texelDensity);

    g_k2.LogInfo(L"VkTerrainSystem::RebuildWorld: begin");
    EnsureTerrainResources();
    g_k2.LogInfo(L"VkTerrainSystem::RebuildWorld: resources ok, building terrain");
    RebuildTerrain(world);
    g_k2.LogInfo(L"VkTerrainSystem::RebuildWorld: terrain queued, building cliffs");
    RebuildCliffs();
    g_k2.LogInfo(L"VkTerrainSystem::RebuildWorld: cliffs queued, building water");
    RebuildWater(world);
    g_k2.LogInfo(L"VkTerrainSystem::RebuildWorld: water queued, building foliage");
    RebuildFoliage(world);

    wchar_t msg[320]{};
    ::swprintf_s(msg, L"VkTerrainSystem::RebuildWorld: tiles=%dx%d tileSize=%.1f terrainChunks=%dx%d(%d) waterChunks=%dx%d(%d) foliageChunks=%dx%d(%d)",
                 m_tileWidth, m_tileHeight, m_tileSize,
                 m_terrainChunksX, m_terrainChunksY, m_terrainChunkSize,
                 m_waterChunksX, m_waterChunksY, m_waterChunkSize,
                 m_foliageChunksX, m_foliageChunksY, m_foliageChunkSize);
    g_k2.LogInfo(msg);
}

void VkTerrainSystem::RebuildTerrain(CWorld* world) {
    (void)world;
    const int32_t reqSize = std::max(4, g_k2.GetNamedCvarInt(L"terrain_chunkSize", 64));
    m_terrainChunkSize = PickValidChunkSize(reqSize, m_tileWidth, m_tileHeight);
    if (m_terrainChunkSize <= 0) return;

    m_terrainChunksX = m_tileWidth / m_terrainChunkSize;
    m_terrainChunksY = m_tileHeight / m_terrainChunkSize;
    const size_t total = static_cast<size_t>(m_terrainChunksX) * static_cast<size_t>(m_terrainChunksY);
    m_terrainChunks.resize(total);
    m_chunkCliffRefs.resize(total);
    for (auto& ch : m_terrainChunks) {
        ch.dirtyFlags = TERRAIN_DIRTY_HEIGHT | TERRAIN_DIRTY_COLOR | TERRAIN_DIRTY_NORMAL |
                        TERRAIN_DIRTY_TILES | TERRAIN_DIRTY_TEX | TERRAIN_DIRTY_ALPHA;
    }
}

void VkTerrainSystem::RebuildWater(CWorld* world) {
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(world, wi) || !wi.waterMap) return;

    const int32_t reqSize = std::max(4, g_k2.GetNamedCvarInt(L"water_chunkSize", 64));
    m_waterChunkSize = PickValidChunkSize(reqSize, m_tileWidth, m_tileHeight);
    if (m_waterChunkSize <= 0) return;

    m_waterChunksX = m_tileWidth / m_waterChunkSize;
    m_waterChunksY = m_tileHeight / m_waterChunkSize;
    m_waterChunks.resize(static_cast<size_t>(m_waterChunksX) * static_cast<size_t>(m_waterChunksY));
    for (auto& ch : m_waterChunks) {
        ch.dirty = true;
    }
    UpdateWaterFlowmap(0, 0, 0, 0);
}

void VkTerrainSystem::RebuildFoliage(CWorld* world) {
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(world, wi) || !wi.tileFoliageMap || !wi.vertexFoliageMap) return;

    const int32_t reqSize = std::max(4, g_k2.GetNamedCvarInt(L"foliage_chunkSize", 16));
    m_foliageChunkSize = PickValidChunkSize(reqSize, m_tileWidth, m_tileHeight);
    if (m_foliageChunkSize <= 0) return;

    m_foliageChunksX = m_tileWidth / m_foliageChunkSize;
    m_foliageChunksY = m_tileHeight / m_foliageChunkSize;
    m_foliageChunks.resize(static_cast<size_t>(m_foliageChunksX) * static_cast<size_t>(m_foliageChunksY));
    for (auto& ch : m_foliageChunks) {
        ch.dirty = true;
    }
}

void VkTerrainSystem::FlagTerrainDirty(int32_t tx, int32_t ty, uint32_t flags) {
    if (m_terrainChunkSize <= 0 || tx < 0 || ty < 0 || tx >= m_tileWidth || ty >= m_tileHeight) return;
    const int32_t cx = tx / m_terrainChunkSize;
    const int32_t cy = ty / m_terrainChunkSize;
    auto flagChunk = [&](int32_t x, int32_t y) {
        if (x >= 0 && y >= 0 && x < m_terrainChunksX && y < m_terrainChunksY) {
            m_terrainChunks[static_cast<size_t>(y) * m_terrainChunksX + x].dirtyFlags |= flags;
        }
    };
    flagChunk(cx, cy);
    if ((flags & (TERRAIN_DIRTY_HEIGHT | TERRAIN_DIRTY_COLOR | TERRAIN_DIRTY_NORMAL)) != 0) {
        const bool edgeX = (tx % m_terrainChunkSize) == 0 && cx > 0;
        const bool edgeY = (ty % m_terrainChunkSize) == 0 && cy > 0;
        if (edgeX) flagChunk(cx - 1, cy);
        if (edgeY) flagChunk(cx, cy - 1);
        if (edgeX && edgeY) flagChunk(cx - 1, cy - 1);
    }
}

void VkTerrainSystem::FlagTerrainTileSplitDirty(int32_t tx, int32_t ty) {
    FlagTerrainDirty(tx, ty, TERRAIN_DIRTY_TILES);
}

void VkTerrainSystem::FlagTerrainAlphaDirty(int32_t ax, int32_t ay) {
    if (m_terrainChunkSize <= 0 || m_texelDensity <= 0) return;
    const int32_t denom = m_terrainChunkSize * m_texelDensity;
    if (ax < 0 || ay < 0) return;
    const int32_t cx = ax / denom;
    const int32_t cy = ay / denom;
    if (cx >= 0 && cy >= 0 && cx < m_terrainChunksX && cy < m_terrainChunksY) {
        m_terrainChunks[static_cast<size_t>(cy) * m_terrainChunksX + cx].dirtyFlags |= TERRAIN_DIRTY_ALPHA;
    }
}

void VkTerrainSystem::FlagTerrainAllDirty(uint32_t flags) {
    for (auto& ch : m_terrainChunks) {
        ch.dirtyFlags |= flags;
    }
}

void VkTerrainSystem::FlagWaterDirty(int32_t tx, int32_t ty) {
    if (m_waterChunkSize <= 0 || tx < 0 || ty < 0 || tx >= m_tileWidth || ty >= m_tileHeight) return;
    const int32_t cx = tx / m_waterChunkSize;
    const int32_t cy = ty / m_waterChunkSize;
    if (cx >= 0 && cy >= 0 && cx < m_waterChunksX && cy < m_waterChunksY) {
        m_waterChunks[static_cast<size_t>(cy) * m_waterChunksX + cx].dirty = true;
    }
}

void VkTerrainSystem::FlagWaterAllDirty() {
    for (auto& ch : m_waterChunks) {
        ch.dirty = true;
    }
}

void VkTerrainSystem::FlagFoliageDirty(int32_t tx, int32_t ty) {
    if (m_foliageChunkSize <= 0 || tx < 0 || ty < 0 || tx >= m_tileWidth || ty >= m_tileHeight) return;
    const int32_t cx = tx / m_foliageChunkSize;
    const int32_t cy = ty / m_foliageChunkSize;
    if (cx >= 0 && cy >= 0 && cx < m_foliageChunksX && cy < m_foliageChunksY) {
        m_foliageChunks[static_cast<size_t>(cy) * m_foliageChunksX + cx].dirty = true;
    }
}

void VkTerrainSystem::FlagFoliageAllDirty() {
    for (auto& ch : m_foliageChunks) {
        ch.dirty = true;
    }
}

void VkTerrainSystem::UpdateWaterFlowmap(int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    (void)x0; (void)y0; (void)x1; (void)y1;
    if (!m_world || !m_ctx) return;
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi) || !wi.waterMap) return;
    const uint8_t* srcBuf = g_k2.WaterGetAlphaFlowmapBuffer(wi.waterMap);
    if (!srcBuf || wi.gridWidth <= 1 || wi.gridHeight <= 1) return;

    const uint32_t flowW = static_cast<uint32_t>(wi.gridWidth - 1);
    const uint32_t flowH = static_cast<uint32_t>(wi.gridHeight - 1);
    std::vector<uint8_t> pixels(static_cast<size_t>(flowW) * flowH * 4u, 0u);
    for (uint32_t y = 0; y < flowH; ++y) {
        const uint8_t* rowSrc = srcBuf + static_cast<size_t>(y) * static_cast<size_t>(wi.gridWidth) * 4u;
        uint8_t* rowDst = pixels.data() + static_cast<size_t>(y) * flowW * 4u;
        std::memcpy(rowDst, rowSrc, static_cast<size_t>(flowW) * 4u);
    }

    m_ctx->CreateOrUpdateRawTexture2D(
        m_waterFlowmapSlot, flowW, flowH, TEXFMT_A8R8G8B8, VK_FORMAT_R8G8B8A8_UNORM,
        pixels.data(), pixels.size(), {0.5f, 0.5f, 1.0f, 1.0f}, L"$waterflowmap");
}

void VkTerrainSystem::RebuildCliffs() {
    if (!m_world || m_terrainChunksX <= 0 || m_terrainChunksY <= 0) return;
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi) || !wi.entityList) return;

    for (auto& refs : m_chunkCliffRefs) refs.clear();

    std::vector<const void*> ents;
    g_k2.CollectWorldEntities(wi.entityList, ents);

    for (const void* ent : ents) {
        const auto* base = static_cast<const uint8_t*>(ent);
        K2WString typeW{};
        std::memcpy(&typeW, base + 0x88, sizeof(typeW));
        const std::wstring typeStr = g_k2.ReadWString(typeW);
        if (typeStr != L"Prop_Cliff" && typeStr != L"Prop_Cliff2") continue;

        float pos[3]{}, angles[3]{}, scale = 1.0f;
        std::memcpy(pos, base + 0xac, sizeof(pos));
        std::memcpy(angles, base + 0xb8, sizeof(angles));
        std::memcpy(&scale, base + 0xe8, sizeof(scale));

        const int32_t tx = static_cast<int32_t>(pos[0] / m_tileSize);
        const int32_t ty = static_cast<int32_t>(pos[1] / m_tileSize);
        if (tx < 0 || ty < 0 || tx >= m_tileWidth || ty >= m_tileHeight) continue;

        K2WString mdlPathW{};
        std::memcpy(&mdlPathW, base + 0x190, sizeof(mdlPathW));
        const std::wstring mdlPath = g_k2.ReadWString(mdlPathW);
        ResHandle hModel = 0xffffffffu;
        std::memcpy(&hModel, base + 0x1d0, sizeof(hModel));
        if ((hModel == 0xffffffffu || hModel == 0u) && !mdlPath.empty()) {
            hModel = g_k2.RegisterResource(mdlPath.c_str(), 8, 0);
        }
        if (hModel == 0xffffffffu) continue;
        g_k2.PrecacheModelSkin(hModel, 0xffffffffu);

        const CModelAbiView* cMdl = g_k2.ResolveModel(hModel);
        if (!cMdl || !cMdl->pModelData) continue;
        const CIModelAbiView* imdl = cMdl->pModelData;
        const uint32_t numMeshes = g_k2.GetK2ModelMeshCount(imdl);
        uint32_t hSkin = 0u;
        std::memcpy(&hSkin, base + 0x1d4, sizeof(hSkin));

        float worldMat[16]{}, normAxis[9]{};
        BuildTransformFromPRS(pos, angles, scale, worldMat);
        BuildEulerAxis(angles[0], angles[1], angles[2], normAxis);

        for (uint32_t mi = 0; mi < numMeshes; ++mi) {
            const CMeshAbiView* mesh = g_k2.GetK2ModelMesh(const_cast<CIModelAbiView*>(imdl), mi);
            if (!mesh || mesh->numFaces <= 0 || !mesh->faceList || !mesh->verts) continue;

            float bmin[3]{0.f, 0.f, 0.f}, bmax[3]{0.f, 0.f, 0.f};
            std::memcpy(bmin, reinterpret_cast<const uint8_t*>(mesh) + 0x74, 12);
            std::memcpy(bmax, reinterpret_cast<const uint8_t*>(mesh) + 0x80, 12);

            float wxMin = 1e30f, wyMin = 1e30f, wxMax = -1e30f, wyMax = -1e30f;
            for (int c = 0; c < 8; ++c) {
                const float lx = (c & 1) ? bmax[0] : bmin[0];
                const float ly = (c & 2) ? bmax[1] : bmin[1];
                const float lz = (c & 4) ? bmax[2] : bmin[2];
                const float wx = lx * worldMat[0] + ly * worldMat[4] + lz * worldMat[8] + worldMat[12];
                const float wy = lx * worldMat[1] + ly * worldMat[5] + lz * worldMat[9] + worldMat[13];
                wxMin = std::min(wxMin, wx);
                wyMin = std::min(wyMin, wy);
                wxMax = std::max(wxMax, wx);
                wyMax = std::max(wyMax, wy);
            }

            const int32_t cx0 = std::clamp(static_cast<int32_t>(wxMin / m_tileSize) / m_terrainChunkSize, 0, m_terrainChunksX - 1);
            const int32_t cx1 = std::clamp(static_cast<int32_t>(wxMax / m_tileSize) / m_terrainChunkSize, 0, m_terrainChunksX - 1);
            const int32_t cy0 = std::clamp(static_cast<int32_t>(wyMin / m_tileSize) / m_terrainChunkSize, 0, m_terrainChunksY - 1);
            const int32_t cy1 = std::clamp(static_cast<int32_t>(wyMax / m_tileSize) / m_terrainChunkSize, 0, m_terrainChunksY - 1);

            CliffMeshRef ref{};
            ref.ent = ent;
            ref.hModel = hModel;
            ref.hSkin = hSkin;
            ref.meshIdx = mi;
            std::memcpy(ref.worldMat, worldMat, sizeof(worldMat));
            std::memcpy(ref.normalMat, normAxis, sizeof(normAxis));

            for (int32_t cy = cy0; cy <= cy1; ++cy) {
                for (int32_t cx = cx0; cx <= cx1; ++cx) {
                    const size_t idx = static_cast<size_t>(cy) * m_terrainChunksX + cx;
                    m_chunkCliffRefs[idx].push_back(ref);
                    m_terrainChunks[idx].dirtyFlags |= TERRAIN_DIRTY_CLIFFS;
                }
            }
        }
    }
}

void VkTerrainSystem::RebuildTerrainChunk(int32_t cx, int32_t cy) {
    if (!m_world || !m_ctx) return;
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi)) return;

    const size_t cIdx = static_cast<size_t>(cy) * m_terrainChunksX + cx;
    auto& ch = m_terrainChunks[cIdx];
    const uint32_t dirty = ch.dirtyFlags;
    ch.dirtyFlags = 0;

    if ((dirty & TERRAIN_DIRTY_CLIFFS) != 0) {
        RebuildTerrainChunkCliffs(cx, cy);
    }

    const int32_t cs = m_terrainChunkSize;
    const int32_t startX = cx * cs;
    const int32_t startY = cy * cs;

    if ((dirty & (TERRAIN_DIRTY_HEIGHT | TERRAIN_DIRTY_COLOR | TERRAIN_DIRTY_NORMAL)) != 0 || ch.vb == VK_NULL_HANDLE) {
        const size_t vertCount = static_cast<size_t>(cs + 1) * static_cast<size_t>(cs + 1);
        std::vector<TerrainVertexGpu> verts(vertCount);
        float minZ = 1e10f;
        float maxZ = -1e10f;
        size_t vi = 0;
        for (int32_t ly = 0; ly <= cs; ++ly) {
            const int32_t gy = startY + ly;
            for (int32_t lx = 0; lx <= cs; ++lx) {
                const int32_t gx = startX + lx;
                const float h = g_k2.GetHeightGridPoint(wi.heightMap, gx, gy);
                minZ = std::min(minZ, h);
                maxZ = std::max(maxZ, h);

                const uint32_t rgba = g_k2.GetVertexColorRGBA(wi.colorMap, gx, gy);
                const CVec3f nrm = g_k2.GetVertexNormal(wi.normalMap, gx, gy);
                const CVec3f tan = g_k2.GetVertexTangent(wi.tangentMap, gx, gy);

                auto& v = verts[vi++];
                v.height = h;
                v.color[0] = static_cast<float>(rgba & 0xffu) / 255.0f;
                v.color[1] = static_cast<float>((rgba >> 8) & 0xffu) / 255.0f;
                v.color[2] = static_cast<float>((rgba >> 16) & 0xffu) / 255.0f;
                v.color[3] = static_cast<float>((rgba >> 24) & 0xffu) / 255.0f;

                v.data0[0] = EncodeSignedByteFloat(nrm.x);
                v.data0[1] = EncodeSignedByteFloat(nrm.y);
                v.data0[2] = EncodeUnitByteFloat(nrm.z);
                v.data0[3] = static_cast<float>(lx);

                v.data1[0] = EncodeSignedByteFloat(tan.x);
                v.data1[1] = EncodeSignedByteFloat(tan.y);
                v.data1[2] = EncodeSignedByteFloat(tan.z);
                v.data1[3] = static_cast<float>(ly);
            }
        }

        ch.boundsMin[0] = static_cast<float>(startX) * m_tileSize;
        ch.boundsMin[1] = static_cast<float>(startY) * m_tileSize;
        ch.boundsMin[2] = minZ;
        ch.boundsMax[0] = static_cast<float>(startX + cs) * m_tileSize;
        ch.boundsMax[1] = static_cast<float>(startY + cs) * m_tileSize;
        ch.boundsMax[2] = maxZ;

        if (ch.vb != VK_NULL_HANDLE || ch.vbMem != VK_NULL_HANDLE) {
            WaitDeviceIdleIfReady();
            if (ch.vb != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_ctx->m_device, ch.vb, nullptr); ch.vb = VK_NULL_HANDLE; }
            if (ch.vbMem != VK_NULL_HANDLE) { ::vkFreeMemory(m_ctx->m_device, ch.vbMem, nullptr); ch.vbMem = VK_NULL_HANDLE; }
        }
        m_ctx->CreateStaticBuffer(verts.data(), verts.size() * sizeof(TerrainVertexGpu),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, ch.vb, ch.vbMem);
    }

    if ((dirty & (TERRAIN_DIRTY_TILES | TERRAIN_DIRTY_TEX)) != 0 || ch.ib == VK_NULL_HANDLE) {
        struct PendingBatch {
            ResHandle hMat = 0xffffffffu;
            ResHandle hDiff[2]{0xffffffffu, 0xffffffffu};
            ResHandle hNorm[2]{0xffffffffu, 0xffffffffu};
            std::vector<uint16_t> indices;
        };
        std::vector<PendingBatch> pending;
        PendingBatch* lastBatch = nullptr;

        for (int32_t my = startY; my < startY + cs; my += 4) {
            for (int32_t mx = startX; mx < startX + cs; mx += 4) {
                for (int32_t tx = mx; tx < mx + 4; ++tx) {
                    for (int32_t ty = my; ty < my + 4; ++ty) {
                        if (g_k2.GetTileCliff(wi.tileCliffMap, tx, ty) != 0) continue;

                        ResHandle tileDiff[2]{0xffffffffu, 0xffffffffu};
                        for (int32_t layer = 0; layer < 2; ++layer) {
                            if (g_k2.IsWorldTileVisible(m_world, tx, ty, layer)) {
                                const uint32_t texId = g_k2.GetTileDiffuseTextureID(wi.tileMaterialMap, tx, ty, layer);
                                tileDiff[layer] = g_k2.GetTextureListHandle(wi.textureList, texId);
                            }
                        }

                        auto matches = [&](const PendingBatch& b) -> bool {
                            for (int l = 0; l < 2; ++l) {
                                if (tileDiff[l] != 0xffffffffu && b.hDiff[l] != 0xffffffffu && tileDiff[l] != b.hDiff[l]) {
                                    return false;
                                }
                            }
                            return true;
                        };

                        PendingBatch* target = nullptr;
                        if (lastBatch && matches(*lastBatch)) {
                            target = lastBatch;
                        } else {
                            for (auto& b : pending) {
                                if (matches(b)) { target = &b; break; }
                            }
                        }
                        if (!target && pending.size() < 256u) {
                            PendingBatch nb{};
                            const uint32_t matId = g_k2.GetTileMaterialID(wi.tileMaterialMap, tx, ty, 0);
                            nb.hMat = g_k2.GetMaterialListHandle(wi.materialList, matId);
                            for (int l = 0; l < 2; ++l) {
                                nb.hDiff[l] = tileDiff[l];
                                const uint32_t nid = g_k2.GetTileNormalmapTextureID(wi.tileMaterialMap, tx, ty, l);
                                nb.hNorm[l] = g_k2.GetTextureListHandle(wi.textureList, nid);
                            }
                            pending.push_back(std::move(nb));
                            target = &pending.back();
                        }
                        if (!target) continue;
                        lastBatch = target;

                        for (int l = 0; l < 2; ++l) {
                            if (target->hDiff[l] == 0xffffffffu && tileDiff[l] != 0xffffffffu) {
                                target->hDiff[l] = tileDiff[l];
                                const uint32_t nid = g_k2.GetTileNormalmapTextureID(wi.tileMaterialMap, tx, ty, l);
                                target->hNorm[l] = g_k2.GetTextureListHandle(wi.textureList, nid);
                            }
                        }

                        const uint16_t i0 = static_cast<uint16_t>((ty - startY) * (cs + 1) + (tx - startX));
                        const uint16_t i1 = static_cast<uint16_t>(i0 + 1);
                        const uint16_t i2 = static_cast<uint16_t>(i0 + cs + 1);
                        const uint16_t i3 = static_cast<uint16_t>(i0 + cs + 2);
                        if (g_k2.GetTileSplit(wi.tileSplitMap, tx, ty) == 0) {
                            target->indices.push_back(i0);
                            target->indices.push_back(i1);
                            target->indices.push_back(i2);
                            target->indices.push_back(i1);
                            target->indices.push_back(i3);
                            target->indices.push_back(i2);
                        } else {
                            target->indices.push_back(i0);
                            target->indices.push_back(i3);
                            target->indices.push_back(i2);
                            target->indices.push_back(i0);
                            target->indices.push_back(i1);
                            target->indices.push_back(i3);
                        }
                    }
                }
            }
        }

        std::vector<uint16_t> flatIndices;
        flatIndices.reserve(static_cast<size_t>(cs) * cs * 6u);
        ch.batches.clear();
        ch.batches.reserve(pending.size());

        const int32_t transBlack = m_ctx->EnsureSolidHelperTexture(
            m_ctx->m_transBlackTexId, TEXFMT_A8R8G8B8, 0x00000000u, {0.f, 0.f, 0.f, 0.f}, L"$transblack_terrain");
        const int32_t flatN0 = m_ctx->EnsureSolidHelperTexture(
            m_ctx->m_flatNormalRxgbTexId, TEXFMT_NORMALMAP_RXGB, 0x80FF80FFu, {0.5f, 0.5f, 1.f, 1.f}, L"$rxgb_flat_n");
        const int32_t flatN1 = m_ctx->EnsureSolidHelperTexture(
            m_ctx->m_flatBlackTexId, TEXFMT_NORMALMAP_S, 0xFF000000u, {0.f, 0.f, 0.f, 1.f}, L"$rxgb_s_black");

        for (const auto& pb : pending) {
            if (pb.indices.empty()) continue;
            TerrainBatch tb{};
            tb.hMaterial = pb.hMat;
            tb.indexOffset = static_cast<uint32_t>(flatIndices.size());
            tb.indexCount = static_cast<uint32_t>(pb.indices.size());

            int32_t s0 = -1, s1 = -1;
            if (pb.hDiff[0] != 0xffffffffu && g_k2.ResolveTextureSlotIndices(pb.hDiff[0], s0, s1)) {
                tb.diff0 = s0;
            }
            if (pb.hNorm[0] != 0xffffffffu && g_k2.ResolveTextureSlotIndices(pb.hNorm[0], s0, s1)) {
                tb.norm0 = s0;
                tb.norm0Spec = (s1 >= 0) ? s1 : flatN1;
            } else {
                tb.norm0 = flatN0;
                tb.norm0Spec = flatN1;
            }

            if (pb.hDiff[1] != 0xffffffffu && g_k2.ResolveTextureSlotIndices(pb.hDiff[1], s0, s1)) {
                tb.diff1 = s0;
                if (pb.hNorm[1] != 0xffffffffu && g_k2.ResolveTextureSlotIndices(pb.hNorm[1], s0, s1)) {
                    tb.norm1 = s0;
                    tb.norm1Spec = (s1 >= 0) ? s1 : flatN1;
                } else {
                    tb.norm1 = flatN0;
                    tb.norm1Spec = flatN1;
                }
            } else {
                tb.diff1 = transBlack;
                tb.norm1 = flatN0;
                tb.norm1Spec = flatN1;
            }

            flatIndices.insert(flatIndices.end(), pb.indices.begin(), pb.indices.end());
            ch.batches.push_back(tb);
        }

        if (ch.ib != VK_NULL_HANDLE || ch.ibMem != VK_NULL_HANDLE) {
            WaitDeviceIdleIfReady();
            if (ch.ib != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_ctx->m_device, ch.ib, nullptr); ch.ib = VK_NULL_HANDLE; }
            if (ch.ibMem != VK_NULL_HANDLE) { ::vkFreeMemory(m_ctx->m_device, ch.ibMem, nullptr); ch.ibMem = VK_NULL_HANDLE; }
        }
        if (!flatIndices.empty()) {
            m_ctx->CreateStaticBuffer(flatIndices.data(), flatIndices.size() * sizeof(uint16_t),
                                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ch.ib, ch.ibMem);
        }
    }

    if ((dirty & TERRAIN_DIRTY_ALPHA) != 0) {
        const uint32_t rawSize = static_cast<uint32_t>(std::max(1, cs * m_texelDensity));
        uint32_t texSize = 1;
        while (texSize < rawSize) texSize *= 2u;

        int32_t rect[4] = {
            cx * static_cast<int32_t>(rawSize),
            cy * static_cast<int32_t>(rawSize),
            (cx + 1) * static_cast<int32_t>(rawSize),
            (cy + 1) * static_cast<int32_t>(rawSize)
        };
        std::vector<uint8_t> rawAlpha(static_cast<size_t>(rawSize) * rawSize, 0xffu);
        if (!g_k2.GetWorldRegion(m_world, 0x13, rect, rawAlpha.data(), 0)) {
            std::fill(rawAlpha.begin(), rawAlpha.end(), 0xffu);
        }

        bool allOpaque = true;
        for (uint8_t a : rawAlpha) {
            if (a != 0xffu) { allOpaque = false; break; }
        }

        if (allOpaque) {
            if (ch.alphaTexSlot >= 0) {
                WaitDeviceIdleIfReady();
                m_ctx->FreeTextureSlot(ch.alphaTexSlot);
                ch.alphaTexSlot = -1;
            }
        } else {
            std::vector<uint8_t> rgba(static_cast<size_t>(texSize) * texSize * 4u, 0xffu);
            for (uint32_t y = 0; y < rawSize; ++y) {
                for (uint32_t x = 0; x < rawSize; ++x) {
                    const uint8_t a = rawAlpha[static_cast<size_t>(y) * rawSize + x];
                    const size_t dst = (static_cast<size_t>(y) * texSize + x) * 4u;
                    rgba[dst + 0] = 255;
                    rgba[dst + 1] = 255;
                    rgba[dst + 2] = 255;
                    rgba[dst + 3] = a;
                }
            }
            wchar_t dbg[64]{};
            ::swprintf_s(dbg, L"$terrain_alpha_%d_%d", cx, cy);
            m_ctx->CreateOrUpdateRawTexture2D(
                ch.alphaTexSlot, texSize, texSize, TEXFMT_A8R8G8B8, VK_FORMAT_R8G8B8A8_UNORM,
                rgba.data(), rgba.size(), {1.f, 1.f, 1.f, 1.f}, dbg);
        }
    }
}

void VkTerrainSystem::RebuildTerrainChunkCliffs(int32_t cx, int32_t cy) {
    if (!m_world || !m_ctx) return;
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi)) return;

    const size_t cIdx = static_cast<size_t>(cy) * m_terrainChunksX + cx;
    auto& ch = m_terrainChunks[cIdx];
    if (ch.cliffVb != VK_NULL_HANDLE || ch.cliffIb != VK_NULL_HANDLE) {
        WaitDeviceIdleIfReady();
        ReleaseChunkCliffs(ch);
    }

    const auto& refs = m_chunkCliffRefs[cIdx];
    if (refs.empty()) return;

    struct CliffSubKey {
        ResHandle hMat;
        int32_t td0, tn0, tn0s;
        int32_t td1, tn1, tn1s;
    };
    struct PendingCliffBatch {
        CliffSubKey key{};
        std::vector<uint32_t> indices;
    };

    const int32_t transBlack = m_ctx->EnsureSolidHelperTexture(
        m_ctx->m_transBlackTexId, TEXFMT_A8R8G8B8, 0x00000000u, {0.f, 0.f, 0.f, 0.f}, L"$transblack_cliff");
    const int32_t flatN0 = m_ctx->EnsureSolidHelperTexture(
        m_ctx->m_flatNormalRxgbTexId, TEXFMT_NORMALMAP_RXGB, 0x80FF80FFu, {0.5f, 0.5f, 1.f, 1.f}, L"$rxgb_flat_n");
    const int32_t flatN1 = m_ctx->EnsureSolidHelperTexture(
        m_ctx->m_flatBlackTexId, TEXFMT_NORMALMAP_S, 0xFF000000u, {0.f, 0.f, 0.f, 1.f}, L"$rxgb_s_black");

    std::vector<CliffVertexGpu> verts;
    std::vector<PendingCliffBatch> batches;

    for (const auto& ref : refs) {
        const CModelAbiView* cMdl = g_k2.ResolveModel(ref.hModel);
        if (!cMdl || !cMdl->pModelData) continue;
        const CIModelAbiView* imdl = cMdl->pModelData;
        const CMeshAbiView* mesh = g_k2.GetK2ModelMesh(const_cast<CIModelAbiView*>(imdl), ref.meshIdx);
        if (!mesh || mesh->numFaces <= 0 || mesh->numVerts <= 0 || !mesh->faceList || !mesh->verts) continue;

        const ResHandle hMat = g_k2.GetMeshMaterialHandle(const_cast<CIModelAbiView*>(imdl), ref.hSkin, ref.meshIdx);

        std::vector<uint32_t> remap(static_cast<size_t>(mesh->numVerts), UINT32_MAX);
        auto getOrAddVert = [&](uint32_t srcV) -> uint32_t {
            if (srcV >= static_cast<uint32_t>(mesh->numVerts)) return 0;
            if (remap[srcV] != UINT32_MAX) return remap[srcV];

            const CVec3f& lp = mesh->verts[srcV];
            const float wx = lp.x * ref.worldMat[0] + lp.y * ref.worldMat[4] + lp.z * ref.worldMat[8] + ref.worldMat[12];
            const float wy = lp.x * ref.worldMat[1] + lp.y * ref.worldMat[5] + lp.z * ref.worldMat[9] + ref.worldMat[13];
            const float wz = lp.x * ref.worldMat[2] + lp.y * ref.worldMat[6] + lp.z * ref.worldMat[10] + ref.worldMat[14];

            const CVec3f ln = mesh->normals ? mesh->normals[srcV] : CVec3f{0.f, 0.f, 1.f};
            float nx = ln.x * ref.normalMat[0] + ln.y * ref.normalMat[3] + ln.z * ref.normalMat[6];
            float ny = ln.x * ref.normalMat[1] + ln.y * ref.normalMat[4] + ln.z * ref.normalMat[7];
            float nz = ln.x * ref.normalMat[2] + ln.y * ref.normalMat[5] + ln.z * ref.normalMat[8];

            const CVec3f lt = mesh->tangents[0] ? mesh->tangents[0][srcV] : CVec3f{1.f, 0.f, 0.f};
            float tx = lt.x * ref.normalMat[0] + lt.y * ref.normalMat[3] + lt.z * ref.normalMat[6];
            float ty = lt.x * ref.normalMat[1] + lt.y * ref.normalMat[4] + lt.z * ref.normalMat[7];
            float tz = lt.x * ref.normalMat[2] + lt.y * ref.normalMat[5] + lt.z * ref.normalMat[8];
            const uint8_t tsign = mesh->signs[0] ? mesh->signs[0][srcV] : 255u;

            const int32_t gx = static_cast<int32_t>(std::lround(wx / m_tileSize));
            const int32_t gy = static_cast<int32_t>(std::lround(wy / m_tileSize));
            const float dx = wx - static_cast<float>(gx) * m_tileSize;
            const float dy = wy - static_cast<float>(gy) * m_tileSize;
            const float blendDist = std::clamp(std::sqrtf(dx * dx + dy * dy), 0.0f, m_tileSize) / m_tileSize;

            uint32_t rgba = 0xffffffffu;
            if (gx >= 0 && gx < m_gridWidth && gy >= 0 && gy < m_gridHeight) {
                rgba = g_k2.GetVertexColorRGBA(wi.colorMap, gx, gy);
                const CVec3f tn = g_k2.GetVertexNormal(wi.normalMap, gx, gy);
                const CVec3f tt = g_k2.GetVertexTangent(wi.tangentMap, gx, gy);
                nx = tn.x + (nx - tn.x) * blendDist;
                ny = tn.y + (ny - tn.y) * blendDist;
                nz = tn.z + (nz - tn.z) * blendDist;
                tx = tt.x + (tx - tt.x) * blendDist;
                ty = tt.y + (ty - tt.y) * blendDist;
                tz = tt.z + (tz - tt.z) * blendDist;
            }

            CliffVertexGpu gv{};
            gv.pos[0] = wx; gv.pos[1] = wy; gv.pos[2] = wz;
            gv.normal[0] = EncodeSignedByteFloat(nx);
            gv.normal[1] = EncodeSignedByteFloat(ny);
            gv.normal[2] = EncodeSignedByteFloat(nz);
            gv.color[0] = static_cast<float>(rgba & 0xffu) / 255.0f;
            gv.color[1] = static_cast<float>((rgba >> 8) & 0xffu) / 255.0f;
            gv.color[2] = static_cast<float>((rgba >> 16) & 0xffu) / 255.0f;
            gv.color[3] = static_cast<float>((rgba >> 24) & 0xffu) / 255.0f;
            if (mesh->tverts[0]) {
                gv.uv[0] = mesh->tverts[0][srcV].x;
                gv.uv[1] = mesh->tverts[0][srcV].y;
            }
            gv.tangent[0] = EncodeSignedByteFloat(tx);
            gv.tangent[1] = EncodeSignedByteFloat(ty);
            gv.tangent[2] = EncodeSignedByteFloat(tz);
            gv.tangent[3] = static_cast<float>(tsign);

            const uint32_t outIdx = static_cast<uint32_t>(verts.size());
            verts.push_back(gv);
            remap[srcV] = outIdx;
            return outIdx;
        };

        for (int32_t fi = 0; fi < mesh->numFaces; ++fi) {
            const uint32_t i0 = getOrAddVert(mesh->faceList[fi * 3 + 0]);
            const uint32_t i1 = getOrAddVert(mesh->faceList[fi * 3 + 1]);
            const uint32_t i2 = getOrAddVert(mesh->faceList[fi * 3 + 2]);

            const float triCx = (verts[i0].pos[0] + verts[i1].pos[0] + verts[i2].pos[0]) * (1.0f / 3.0f);
            const float triCy = (verts[i0].pos[1] + verts[i1].pos[1] + verts[i2].pos[1]) * (1.0f / 3.0f);
            const int32_t tcX = static_cast<int32_t>(triCx / m_tileSize) / m_terrainChunkSize;
            const int32_t tcY = static_cast<int32_t>(triCy / m_tileSize) / m_terrainChunkSize;
            if (tcX != cx || tcY != cy) continue;

            const int32_t tx = std::clamp(static_cast<int32_t>(triCx / m_tileSize), 0, m_tileWidth - 1);
            const int32_t ty = std::clamp(static_cast<int32_t>(triCy / m_tileSize), 0, m_tileHeight - 1);

            CliffSubKey sk{};
            sk.hMat = hMat;
            sk.td0 = -1; sk.tn0 = flatN0; sk.tn0s = flatN1;
            sk.td1 = transBlack; sk.tn1 = flatN0; sk.tn1s = flatN1;

            auto fillLayer = [&](int layer, int32_t& outD, int32_t& outN, int32_t& outNS) {
                const uint32_t tid = g_k2.GetTileDiffuseTextureID(wi.tileMaterialMap, tx, ty, layer);
                const ResHandle hd = g_k2.GetTextureListHandle(wi.textureList, tid);
                int32_t s0 = -1, s1 = -1;
                if (hd != 0xffffffffu && g_k2.ResolveTextureSlotIndices(hd, s0, s1)) {
                    outD = s0;
                    const uint32_t nid = g_k2.GetTileNormalmapTextureID(wi.tileMaterialMap, tx, ty, layer);
                    const ResHandle hn = g_k2.GetTextureListHandle(wi.textureList, nid);
                    if (hn != 0xffffffffu && g_k2.ResolveTextureSlotIndices(hn, s0, s1)) {
                        outN = s0;
                        outNS = (s1 >= 0) ? s1 : flatN1;
                    }
                }
            };
            fillLayer(0, sk.td0, sk.tn0, sk.tn0s);
            fillLayer(1, sk.td1, sk.tn1, sk.tn1s);

            PendingCliffBatch* dstB = nullptr;
            for (auto& b : batches) {
                if (b.key.hMat == sk.hMat && b.key.td0 == sk.td0 && b.key.tn0 == sk.tn0 &&
                    b.key.td1 == sk.td1 && b.key.tn1 == sk.tn1) {
                    dstB = &b;
                    break;
                }
            }
            if (!dstB) {
                batches.push_back({sk, {}});
                dstB = &batches.back();
            }
            dstB->indices.push_back(i0);
            dstB->indices.push_back(i1);
            dstB->indices.push_back(i2);
        }
    }

    if (verts.empty() || batches.empty()) return;

    std::vector<uint32_t> flatIndices;
    for (const auto& b : batches) {
        if (b.indices.empty()) continue;
        CliffBatch cb{};
        cb.hMaterial = b.key.hMat;
        cb.terrainDiff0 = b.key.td0;
        cb.terrainNorm0 = b.key.tn0;
        cb.terrainNorm0Spec = b.key.tn0s;
        cb.terrainDiff1 = b.key.td1;
        cb.terrainNorm1 = b.key.tn1;
        cb.terrainNorm1Spec = b.key.tn1s;
        cb.indexOffset = static_cast<uint32_t>(flatIndices.size());
        cb.indexCount = static_cast<uint32_t>(b.indices.size());
        flatIndices.insert(flatIndices.end(), b.indices.begin(), b.indices.end());
        ch.cliffBatches.push_back(cb);
    }

    if (flatIndices.empty()) return;
    float cMin[3] = {1e18f, 1e18f, 1e18f};
    float cMax[3] = {-1e18f, -1e18f, -1e18f};
    for (const auto& v : verts) {
        cMin[0] = std::min(cMin[0], v.pos[0]); cMin[1] = std::min(cMin[1], v.pos[1]); cMin[2] = std::min(cMin[2], v.pos[2]);
        cMax[0] = std::max(cMax[0], v.pos[0]); cMax[1] = std::max(cMax[1], v.pos[1]); cMax[2] = std::max(cMax[2], v.pos[2]);
    }
    ch.cliffBoundsMin[0] = cMin[0]; ch.cliffBoundsMin[1] = cMin[1]; ch.cliffBoundsMin[2] = cMin[2];
    ch.cliffBoundsMax[0] = cMax[0]; ch.cliffBoundsMax[1] = cMax[1]; ch.cliffBoundsMax[2] = cMax[2];
    ch.cliffVertCount = static_cast<uint32_t>(verts.size());
    ch.cliffIndexCount = static_cast<uint32_t>(flatIndices.size());
    m_ctx->CreateStaticBuffer(verts.data(), verts.size() * sizeof(CliffVertexGpu),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, ch.cliffVb, ch.cliffVbMem);
    m_ctx->CreateStaticBuffer(flatIndices.data(), flatIndices.size() * sizeof(uint32_t),
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ch.cliffIb, ch.cliffIbMem);
}

void VkTerrainSystem::RebuildWaterChunk(int32_t cx, int32_t cy) {
    if (!m_world || !m_ctx) return;
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi) || !wi.waterMap) return;

    const size_t cIdx = static_cast<size_t>(cy) * m_waterChunksX + cx;
    auto& ch = m_waterChunks[cIdx];
    ch.dirty = false;
    if (ch.vb != VK_NULL_HANDLE || ch.ib != VK_NULL_HANDLE) {
        WaitDeviceIdleIfReady();
        ReleaseWaterChunk(ch);
    }

    const int32_t cs = m_waterChunkSize;
    const int32_t startX = cx * cs;
    const int32_t startY = cy * cs;

    bool hasVisible = false;
    bool flat = true;
    float flatHeight = 1e10f;
    float minWaterH = 1e10f;
    uint32_t firstMat = 0xffffffffu;

    for (int32_t gy = startY; gy <= startY + cs; ++gy) {
        for (int32_t gx = startX; gx <= startX + cs; ++gx) {
            const uint32_t flow = g_k2.WaterGetAlphaFlowmapRGBA(wi.waterMap, gx, gy);
            const uint8_t flowAlpha = static_cast<uint8_t>((flow >> 16) & 0xffu);
            if (flowAlpha != 0) {
                hasVisible = true;
                const float h = g_k2.WaterGetHeight(wi.waterMap, gx, gy);
                minWaterH = std::min(minWaterH, h);
                if (flat) {
                    if (flowAlpha < 0xfau || flatHeight == 1e10f) {
                        if (flowAlpha >= 0xfau && flatHeight != h) flat = false;
                        else if (flowAlpha >= 0xfau) flatHeight = h;
                    } else if (flatHeight != h) {
                        flat = false;
                    }
                    const int32_t mTx = std::min(gx, std::max(0, m_tileWidth - 1));
                    const int32_t mTy = std::min(gy, std::max(0, m_tileHeight - 1));
                    const uint32_t matId = g_k2.WaterGetMaterialID(wi.waterMap, mTx, mTy);
                    if (firstMat == 0xffffffffu) firstMat = matId;
                    else if (firstMat != matId) flat = false;
                }
            }
        }
    }

    if (!hasVisible) return;

    std::vector<WaterVertexGpu> verts(static_cast<size_t>(cs + 1) * static_cast<size_t>(cs + 1));
    float minZ = 1e10f, maxZ = -1e10f;
    double sumZ = 0.0;
    size_t vi = 0;
    for (int32_t ly = 0; ly <= cs; ++ly) {
        const int32_t gy = startY + ly;
        for (int32_t lx = 0; lx <= cs; ++lx) {
            const int32_t gx = startX + lx;
            float h = g_k2.WaterGetHeight(wi.waterMap, gx, gy);
            const uint32_t flow = g_k2.WaterGetAlphaFlowmapRGBA(wi.waterMap, gx, gy);
            const uint8_t flowAlpha = static_cast<uint8_t>((flow >> 16) & 0xffu);
            if (flowAlpha == 0) h = minWaterH;
            if (flat && flatHeight != 1e10f) h = flatHeight;

            minZ = std::min(minZ, h);
            maxZ = std::max(maxZ, h);
            sumZ += static_cast<double>(h);

            const CVec3f nrm = g_k2.WaterGetNormal(wi.waterMap, gx, gy);
            const CVec3f tan = g_k2.WaterGetTangent(wi.waterMap, gx, gy);

            auto& v = verts[vi++];
            v.height = h;
            v.data0[0] = EncodeSignedByteFloat(nrm.x);
            v.data0[1] = EncodeSignedByteFloat(nrm.y);
            v.data0[2] = EncodeSignedByteFloat(nrm.z);
            v.data0[3] = static_cast<float>(lx);
            v.data1[0] = EncodeSignedByteFloat(tan.x);
            v.data1[1] = EncodeSignedByteFloat(tan.y);
            v.data1[2] = EncodeSignedByteFloat(tan.z);
            v.data1[3] = static_cast<float>(ly);
        }
    }

    ch.boundsMin[0] = static_cast<float>(startX) * m_tileSize;
    ch.boundsMin[1] = static_cast<float>(startY) * m_tileSize;
    ch.boundsMin[2] = minZ;
    ch.boundsMax[0] = static_cast<float>(startX + cs) * m_tileSize;
    ch.boundsMax[1] = static_cast<float>(startY + cs) * m_tileSize;
    ch.boundsMax[2] = maxZ;
    ch.avgHeight = (flat && flatHeight != 1e10f) ? flatHeight : static_cast<float>(sumZ / static_cast<double>(verts.size()));

    std::vector<uint16_t> flatIndices;
    if (flat && firstMat != 0xffffffffu) {
        const ResHandle hMat = g_k2.GetMaterialListHandle(wi.materialList, firstMat);
        flatIndices = {
            0,
            static_cast<uint16_t>(cs),
            static_cast<uint16_t>((cs + 1) * cs),
            static_cast<uint16_t>(cs),
            static_cast<uint16_t>((cs + 2) * cs),
            static_cast<uint16_t>((cs + 1) * cs),
        };
        ch.batches.push_back({hMat, 0u, 6u});
        ch.isFlat = true;
    } else {
        struct PendingWaterBatch {
            ResHandle hMat = 0xffffffffu;
            std::vector<uint16_t> indices;
        };
        std::vector<PendingWaterBatch> pending;
        for (int32_t my = startY; my < startY + cs; my += 4) {
            for (int32_t mx = startX; mx < startX + cs; mx += 4) {
                for (int32_t tx = mx; tx < mx + 4; ++tx) {
                    for (int32_t ty = my; ty < my + 4; ++ty) {
                        if (!g_k2.WaterIsTileVisible(wi.waterMap, tx, ty)) continue;
                        const uint32_t mid = g_k2.WaterGetMaterialID(wi.waterMap, tx, ty);
                        const ResHandle hMat = g_k2.GetMaterialListHandle(wi.materialList, mid);

                        PendingWaterBatch* dst = nullptr;
                        for (auto& p : pending) {
                            if (p.hMat == hMat) { dst = &p; break; }
                        }
                        if (!dst && pending.size() < 256u) {
                            pending.push_back({hMat, {}});
                            dst = &pending.back();
                        }
                        if (!dst) continue;

                        const uint16_t i0 = static_cast<uint16_t>((ty - startY) * (cs + 1) + (tx - startX));
                        const uint16_t i1 = static_cast<uint16_t>(i0 + 1);
                        const uint16_t i2 = static_cast<uint16_t>(i0 + cs + 1);
                        const uint16_t i3 = static_cast<uint16_t>(i0 + cs + 2);
                        if (g_k2.WaterGetTileSplit(wi.waterMap, tx, ty) == 0) {
                            dst->indices.push_back(i0);
                            dst->indices.push_back(i1);
                            dst->indices.push_back(i2);
                            dst->indices.push_back(i1);
                            dst->indices.push_back(i3);
                            dst->indices.push_back(i2);
                        } else {
                            dst->indices.push_back(i0);
                            dst->indices.push_back(i3);
                            dst->indices.push_back(i2);
                            dst->indices.push_back(i0);
                            dst->indices.push_back(i1);
                            dst->indices.push_back(i3);
                        }
                    }
                }
            }
        }
        for (const auto& p : pending) {
            if (p.indices.empty()) continue;
            ch.batches.push_back({p.hMat, static_cast<uint32_t>(flatIndices.size()), static_cast<uint32_t>(p.indices.size())});
            flatIndices.insert(flatIndices.end(), p.indices.begin(), p.indices.end());
        }
    }

    if (flatIndices.empty()) return;
    ch.hasVisibleWater = true;
    m_ctx->CreateStaticBuffer(verts.data(), verts.size() * sizeof(WaterVertexGpu),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, ch.vb, ch.vbMem);
    m_ctx->CreateStaticBuffer(flatIndices.data(), flatIndices.size() * sizeof(uint16_t),
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ch.ib, ch.ibMem);
}

void VkTerrainSystem::RebuildFoliageChunk(int32_t cx, int32_t cy) {
    if (!m_world || !m_ctx) return;
    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi) || !wi.tileFoliageMap || !wi.vertexFoliageMap) return;

    const size_t cIdx = static_cast<size_t>(cy) * m_foliageChunksX + cx;
    auto& ch = m_foliageChunks[cIdx];
    ch.dirty = false;
    if (ch.vb != VK_NULL_HANDLE || ch.ib != VK_NULL_HANDLE) {
        WaitDeviceIdleIfReady();
        ReleaseFoliageChunk(ch);
    }

    const float densityScale = std::max(0.0f, g_k2.GetNamedCvarFloat(L"vid_foliageDensity", 1.0f));
    const float minDensity = g_k2.GetNamedCvarFloat(L"vid_foliageMinDensity", 0.0f);
    const float minScale = g_k2.GetNamedCvarFloat(L"vid_foliageMinScale", 0.25f);
    const float minWidth = g_k2.GetNamedCvarFloat(L"vid_foliageMinWidth", 5.0f);
    const float minHeight = g_k2.GetNamedCvarFloat(L"vid_foliageMinHeight", 20.0f);
    const float maxSlope = g_k2.GetNamedCvarFloat(L"vid_foliageMaxSlope", 1.0f);
    const int32_t cs = m_foliageChunkSize;
    const int32_t startX = cx * cs;
    const int32_t startY = cy * cs;

    std::vector<FoliageVertexGpu> verts;
    std::vector<uint16_t> indices;
    struct PendingFolBatch {
        int32_t texSlot = -1;
        std::vector<uint16_t> indices;
    };
    std::vector<PendingFolBatch> pending;

    float minZ = 1e10f, maxZ = -1e10f;
    uint32_t totalQuads = 0;

    for (int32_t layer = 0; layer < 2; ++layer) {
        for (int32_t ty = startY; ty < startY + cs; ++ty) {
            for (int32_t tx = startX; tx < startX + cs; ++tx) {
                const uint8_t crossQuads = g_k2.FoliageGetNumCrossQuads(wi.tileFoliageMap, tx, ty, layer);
                if (crossQuads == 0) continue;

                const uint32_t texId = g_k2.FoliageGetTileTextureID(wi.tileFoliageMap, tx, ty, layer);
                const ResHandle hTex = g_k2.GetTextureListHandle(wi.textureList, texId);
                int32_t texSlot = -1, s1 = -1;
                if (hTex == 0xffffffffu || !g_k2.ResolveTextureSlotIndices(hTex, texSlot, s1)) continue;

                const float d00 = g_k2.FoliageGetDensity(wi.vertexFoliageMap, tx, ty, layer) * densityScale;
                const float d10 = g_k2.FoliageGetDensity(wi.vertexFoliageMap, tx + 1, ty, layer) * densityScale;
                const float d01 = g_k2.FoliageGetDensity(wi.vertexFoliageMap, tx, ty + 1, layer) * densityScale;
                const float d11 = g_k2.FoliageGetDensity(wi.vertexFoliageMap, tx + 1, ty + 1, layer) * densityScale;
                const float maxDens = std::max({d00, d10, d01, d11});
                if (maxDens <= std::max(0.01f, minDensity)) continue;

                const CVec3f sz00 = g_k2.FoliageGetSize(wi.vertexFoliageMap, tx, ty, layer);
                const CVec3f sz10 = g_k2.FoliageGetSize(wi.vertexFoliageMap, tx + 1, ty, layer);
                const CVec3f sz01 = g_k2.FoliageGetSize(wi.vertexFoliageMap, tx, ty + 1, layer);
                const CVec3f sz11 = g_k2.FoliageGetSize(wi.vertexFoliageMap, tx + 1, ty + 1, layer);
                if (std::max({sz00.z, sz10.z, sz01.z, sz11.z}) <= minScale) continue;

                const CVec3f var00 = g_k2.FoliageGetVariance(wi.vertexFoliageMap, tx, ty, layer);
                const CVec3f var10 = g_k2.FoliageGetVariance(wi.vertexFoliageMap, tx + 1, ty, layer);
                const CVec3f var01 = g_k2.FoliageGetVariance(wi.vertexFoliageMap, tx, ty + 1, layer);
                const CVec3f var11 = g_k2.FoliageGetVariance(wi.vertexFoliageMap, tx + 1, ty + 1, layer);

                const CVec3f n00 = g_k2.GetVertexNormal(wi.normalMap, tx, ty);
                const CVec3f n10 = g_k2.GetVertexNormal(wi.normalMap, tx + 1, ty);
                const CVec3f n01 = g_k2.GetVertexNormal(wi.normalMap, tx, ty + 1);
                const CVec3f n11 = g_k2.GetVertexNormal(wi.normalMap, tx + 1, ty + 1);

                const uint32_t seed = static_cast<uint32_t>((tx ^ 0xee29) + ty * m_gridWidth + layer);
                std::srand(seed);

                const int32_t numInstances = std::clamp(static_cast<int32_t>(std::ceilf(maxDens * 8.0f)), 1, 16);
                if (totalQuads + static_cast<uint32_t>(numInstances * crossQuads) >= 8192u) continue;

                PendingFolBatch* dstB = nullptr;
                for (auto& b : pending) {
                    if (b.texSlot == texSlot) { dstB = &b; break; }
                }
                if (!dstB) {
                    pending.push_back({texSlot, {}});
                    dstB = &pending.back();
                }

                auto bilerp = [](float a00, float a10, float a01, float a11, float u, float v) {
                    const float u0 = a00 + (a10 - a00) * u;
                    const float u1 = a01 + (a11 - a01) * u;
                    return u0 + (u1 - u0) * v;
                };

                for (int32_t inst = 0; inst < numInstances; ++inst) {
                    const float u = RandRange(0.05f, 0.95f);
                    const float v = RandRange(0.05f, 0.95f);
                    const float dens = bilerp(d00, d10, d01, d11, u, v);
                    if (RandRange(0.0f, 1.0f) > dens) continue;

                    const float sx = bilerp(sz00.x, sz10.x, sz01.x, sz11.x, u, v);
                    const float sy = bilerp(sz00.y, sz10.y, sz01.y, sz11.y, u, v);
                    const float sScale = bilerp(sz00.z, sz10.z, sz01.z, sz11.z, u, v);
                    if (sy * sScale <= minHeight || sx * sScale <= minWidth) continue;

                    CVec3f nrm{
                        bilerp(n00.x, n10.x, n01.x, n11.x, u, v),
                        bilerp(n00.y, n10.y, n01.y, n11.y, u, v),
                        bilerp(n00.z, n10.z, n01.z, n11.z, u, v)
                    };
                    const float nLenSq = nrm.x * nrm.x + nrm.y * nrm.y + nrm.z * nrm.z;
                    if (nLenSq > 1e-6f) {
                        const float invLen = 1.0f / std::sqrtf(nLenSq);
                        nrm.x *= invLen;
                        nrm.y *= invLen;
                        nrm.z *= invLen;
                    } else {
                        nrm = {0.0f, 0.0f, 1.0f};
                    }
                    if (1.0f - nrm.z > maxSlope) continue;

                    const float wx = (static_cast<float>(tx) + u) * m_tileSize;
                    const float wy = (static_cast<float>(ty) + v) * m_tileSize;
                    const float wz = g_k2.GetWorldTerrainHeight(m_world, wx, wy);

                    const float vx = bilerp(var00.x, var10.x, var01.x, var11.x, u, v);
                    const float vy = bilerp(var00.y, var10.y, var01.y, var11.y, u, v);
                    const float width = std::max(minWidth, (sx + RandRange(-vx, vx)) * sScale);
                    const float height = std::max(minHeight, (sy + RandRange(-vy, vy)) * sScale);

                    const float nxE = EncodeSignedByteFloat(nrm.x);
                    const float nyE = EncodeSignedByteFloat(nrm.y);
                    const float nzE = EncodeSignedByteFloat(nrm.z);
                    const float topWeight = std::clamp(sScale * 255.0f, 0.0f, 255.0f);
                    const float phase = RandRange(0.0f, 255.0f);
                    const float baseAngle = RandRange(0.0f, 3.14159265f);

                    for (uint8_t q = 0; q < crossQuads; ++q) {
                        if (verts.size() + 4u >= 65530u) break;
                        const float ang = baseAngle + (3.14159265f * static_cast<float>(q)) / static_cast<float>(crossQuads);
                        const float dx = std::cosf(ang) * width * 0.5f;
                        const float dy = std::sinf(ang) * width * 0.5f;
                        const float u0 = ((q & 1) == 0) ? 0.0f : 255.0f;
                        const float u1 = ((q & 1) == 0) ? 255.0f : 0.0f;

                        const uint16_t baseV = static_cast<uint16_t>(verts.size());
                        FoliageVertexGpu fv[4]{};
                        fv[0] = {{wx - dx, wy - dy, wz},          {nxE, nyE, nzE}, {u0, 0.f,   0.f,       phase}};
                        fv[1] = {{wx - dx, wy - dy, wz + height}, {nxE, nyE, nzE}, {u0, 255.f, topWeight, phase}};
                        fv[2] = {{wx + dx, wy + dy, wz + height}, {nxE, nyE, nzE}, {u1, 255.f, topWeight, phase}};
                        fv[3] = {{wx + dx, wy + dy, wz},          {nxE, nyE, nzE}, {u1, 0.f,   0.f,       phase}};
                        for (int k = 0; k < 4; ++k) verts.push_back(fv[k]);

                        dstB->indices.push_back(baseV + 0);
                        dstB->indices.push_back(baseV + 1);
                        dstB->indices.push_back(baseV + 2);
                        dstB->indices.push_back(baseV + 0);
                        dstB->indices.push_back(baseV + 2);
                        dstB->indices.push_back(baseV + 3);
                        minZ = std::min(minZ, wz);
                        maxZ = std::max(maxZ, wz + height);
                        ++totalQuads;
                    }
                }
            }
        }
    }

    if (verts.empty() || pending.empty()) return;

    for (const auto& p : pending) {
        if (p.indices.empty()) continue;
        ch.batches.push_back({p.texSlot, static_cast<uint32_t>(indices.size()), static_cast<uint32_t>(p.indices.size())});
        indices.insert(indices.end(), p.indices.begin(), p.indices.end());
    }
    if (indices.empty()) return;

    ch.quadCount = totalQuads;
    ch.boundsMin[0] = static_cast<float>(startX) * m_tileSize;
    ch.boundsMin[1] = static_cast<float>(startY) * m_tileSize;
    ch.boundsMin[2] = minZ;
    ch.boundsMax[0] = static_cast<float>(startX + cs) * m_tileSize;
    ch.boundsMax[1] = static_cast<float>(startY + cs) * m_tileSize;
    ch.boundsMax[2] = maxZ;

    m_ctx->CreateStaticBuffer(verts.data(), verts.size() * sizeof(FoliageVertexGpu),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, ch.vb, ch.vbMem);
    m_ctx->CreateStaticBuffer(indices.data(), indices.size() * sizeof(uint16_t),
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ch.ib, ch.ibMem);
}

void VkTerrainSystem::PreparePendingUpdates() {
    if (!m_world || !m_ctx) return;
    if (!m_loggedSummary && !m_terrainChunks.empty()) {
        g_k2.LogInfo(L"VkTerrainSystem::PreparePendingUpdates: rebuilding terrain+cliff chunks");
    }
    for (int32_t cy = 0; cy < m_terrainChunksY; ++cy) {
        for (int32_t cx = 0; cx < m_terrainChunksX; ++cx) {
            auto& ch = m_terrainChunks[static_cast<size_t>(cy) * m_terrainChunksX + cx];
            if (ch.dirtyFlags != 0) {
                RebuildTerrainChunk(cx, cy);
            }
        }
    }
    if (!m_loggedSummary && !m_terrainChunks.empty()) {
        g_k2.LogInfo(L"VkTerrainSystem::PreparePendingUpdates: rebuilding water chunks");
    }
    for (int32_t cy = 0; cy < m_waterChunksY; ++cy) {
        for (int32_t cx = 0; cx < m_waterChunksX; ++cx) {
            auto& ch = m_waterChunks[static_cast<size_t>(cy) * m_waterChunksX + cx];
            if (ch.dirty) {
                RebuildWaterChunk(cx, cy);
            }
        }
    }
    if (!m_loggedSummary && !m_terrainChunks.empty()) {
        g_k2.LogInfo(L"VkTerrainSystem::PreparePendingUpdates: rebuilding foliage chunks");
    }
    for (int32_t cy = 0; cy < m_foliageChunksY; ++cy) {
        for (int32_t cx = 0; cx < m_foliageChunksX; ++cx) {
            auto& ch = m_foliageChunks[static_cast<size_t>(cy) * m_foliageChunksX + cx];
            if (ch.dirty) {
                RebuildFoliageChunk(cx, cy);
            }
        }
    }
    if (!m_loggedSummary && !m_terrainChunks.empty()) {
        m_loggedSummary = true;
        uint32_t tBatches = 0, cBatches = 0, wChunks = 0, fQuads = 0;
        for (const auto& ch : m_terrainChunks) {
            tBatches += static_cast<uint32_t>(ch.batches.size());
            cBatches += static_cast<uint32_t>(ch.cliffBatches.size());
        }
        for (const auto& w : m_waterChunks) {
            if (w.hasVisibleWater) ++wChunks;
        }
        for (const auto& f : m_foliageChunks) {
            fQuads += f.quadCount;
        }
        wchar_t buf[256]{};
        ::swprintf_s(buf, L"VkTerrainSystem built: terrainBatches=%u cliffBatches=%u activeWaterChunks=%u foliageQuads=%u flowSlot=%d",
                     tBatches, cBatches, wChunks, fQuads, m_waterFlowmapSlot);
        g_k2.LogInfo(buf);
    }
}

bool VkTerrainSystem::HasVisibleWater(float& outWaterZ, const CCameraAbiView* cam) const noexcept {
    if (!m_world || m_waterChunks.empty()) return false;
    const bool checkVis = (cam && cam->pWorld && (cam->iFlags & K2_CAM_NO_CULL) == 0);
    double sumZ = 0.0;
    uint32_t cnt = 0;
    for (const auto& ch : m_waterChunks) {
        if (ch.hasVisibleWater && ch.vb != VK_NULL_HANDLE && ch.ib != VK_NULL_HANDLE) {
            if (checkVis) {
                const float bounds6[6] = {
                    ch.boundsMin[0], ch.boundsMin[1], ch.boundsMin[2],
                    ch.boundsMax[0], ch.boundsMax[1], ch.boundsMax[2]
                };
                if (!g_k2.IsSceneAABBVisible(bounds6)) continue;
            }
            sumZ += ch.avgHeight;
            ++cnt;
        }
    }
    if (cnt == 0) return false;
    outWaterZ = static_cast<float>(sumZ / static_cast<double>(cnt));
    return true;
}

void VkTerrainSystem::RenderOpaqueTerrainAndCliffs(VkCommandBuffer cmd, const CCameraAbiView* cam,
                                                   bool flipCull, uint32_t& uboCursor,
                                                   uint32_t frameUboBase, VkPipeline& lastPipe,
                                                   VkDescriptorSet& lastTexSet) {
    if (!m_world || !m_ctx || !m_ctx->m_shaders || !m_ctx->m_ubo3DMapped) return;
    if (cam && (cam->iFlags & (1 | K2_CAM_NO_WORLD)) != 0) return; // CAM_NO_TERRAIN / CAM_NO_WORLD

    const auto& dbg = m_ctx->DebugFlags();
    if (dbg.hideTerrain && !dbg.terrainCliffs) return;

    const bool showNormals = dbg.showNormals || dbg.terrainShowNormals;
    const int lq = showNormals ? 0 : std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderLightingQuality", 0), 0, 2);
    const int fq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFalloffQuality", 0), 0, 1);
    const int fogq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFogQuality", 0), 0, 1);
    const int wq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderWaterQuality", 1), 0, 2);
    const bool refl = g_k2.GetNamedCvarBool(L"vid_reflections", true);
    const bool rim = g_k2.GetNamedCvarBool(L"vid_shaderRimLighting", true);
    const bool sso = g_k2.GetNamedCvarBool(L"vid_shaderSmoothSelfOcclude", true);
    const bool fspec = g_k2.GetNamedCvarBool(L"vid_shaderFakeSpec", true);
    const bool useAlphamap = g_k2.GetNamedCvarBool(L"vid_terrainAlphamap", true);
    const bool fow = m_ctx->IsFogOfWarShaderActive(cam);
    const bool camNoCull = (cam && (cam->iFlags & K2_CAM_NO_CULL) != 0);
    const uint8_t polyMode = m_ctx->ActivePolyMode(false);
    const bool terrLightingActive = dbg.lighting || showNormals;

    int32_t flatBlackSlot = -1;
    if (!dbg.terrainLayer1 || !dbg.terrainLayer2) {
        flatBlackSlot = m_ctx->EnsureSolidHelperTexture(
            m_ctx->m_flatBlackTexId, TEXFMT_A8R8G8B8, 0xff000000u, {0.0f, 0.0f, 0.0f, 1.0f}, L"$flatblack_3d");
    }

    CVec3f sunDir{0.57735f, 0.57735f, 0.57735f}, amb{0.35f, 0.35f, 0.40f}, sunCol{0.95f, 0.90f, 0.85f};
    CVec3f entAmb{}, entSun{};
    g_k2.GetEntityLighting(sunDir, entAmb, entSun);
    if (!g_k2.GetTerrainLighting(amb, sunCol)) {
        amb = entAmb;
        sunCol = entSun;
    }
    const float maxC = std::max({amb.x, amb.y, amb.z, sunCol.x, sunCol.y, sunCol.z});
    if (maxC <= 0.01f) {
        amb = {0.45f, 0.45f, 0.50f};
        sunCol = {0.95f, 0.92f, 0.88f};
    }

    const float vWorldSizes[4] = {
        m_tileSize,
        1.0f / std::max(0.001f, m_textureScale),
        1.0f / static_cast<float>(std::max(1, m_terrainChunkSize)),
        0.0f
    };
    const float worldTexProj = 1.0f / std::max(0.001f, m_textureScale * m_tileSize);
    const float reflHeight = cam ? cam->vReflectPlane[3] : 0.0f;

    MaterialPhaseInfo terrMatInfo{};
    if (m_hTerrainMat != 0xffffffffu) {
        g_k2.ResolveMaterialPhaseInfo(m_hTerrainMat, 0, terrMatInfo, cam ? cam->fTime : 0.0f);
    }

    const std::vector<std::wstring> commonDefs = BuildCommonDefines(lq, fq, fogq, wq, refl, rim, sso, fspec, fow);
    const std::wstring commonSuf = BuildQualitySuffix(lq, fq, fogq, wq, refl, rim, sso, fspec, fow);

    // Pre-resolve shader IDs (never raw pointers across CompileBuiltinOrFileWithDefines calls).
    int32_t terrVsIds[2]{-1, -1};
    {
        terrVsIds[0] = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
            L"terrain_color.vsh", false, commonSuf, commonDefs);
        std::vector<std::wstring> vsDefs1 = commonDefs;
        vsDefs1.push_back(L"-DTERRAIN_ALPHAMAP=1");
        terrVsIds[1] = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
            L"terrain_color.vsh", false, commonSuf + L"_am1", vsDefs1);
    }

    int32_t terrPsIds[4]{-1, -1, -1, -1}; // bit0: hasAlpha, bit1: rxgb
    bool terrPsQueried[4]{};
    auto getTerrPsId = [&](bool hasAlpha, bool rxgb) -> int32_t {
        const uint32_t key = (hasAlpha ? 1u : 0u) | (rxgb ? 2u : 0u);
        if (!terrPsQueried[key]) {
            terrPsQueried[key] = true;
            std::vector<std::wstring> psDefs = commonDefs;
            psDefs.push_back(terrLightingActive ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
            std::wstring psSuf = commonSuf + (terrLightingActive ? L"#terr_lit1" : L"#terr_lit0");
            if (hasAlpha) { psDefs.push_back(L"-DTERRAIN_ALPHAMAP=1"); psSuf += L"_am1"; }
            if (rxgb) { psDefs.push_back(L"-DRXGB_NORMALMAP=1"); psSuf += L"_rxgb1"; }
            if (showNormals) { psDefs.push_back(L"-DVULKAN_DEBUG_NORMALS=1"); psSuf += L"_dbgN"; }
            int32_t psIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
                L"terrain_color.psh", true, psSuf, psDefs, showNormals);
            const VkCompiledShader* psSh = m_ctx->m_shaders->GetShaderSlot(psIdx, true);
            if ((!psSh || psSh->module == VK_NULL_HANDLE) && showNormals) {
                std::vector<std::wstring> fbDefs = commonDefs;
                fbDefs.push_back(terrLightingActive ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
                if (hasAlpha) fbDefs.push_back(L"-DTERRAIN_ALPHAMAP=1");
                if (rxgb) fbDefs.push_back(L"-DRXGB_NORMALMAP=1");
                psIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
                    L"terrain_color.psh", true, commonSuf + L"#terr_fb", fbDefs);
            }
            terrPsIds[key] = psIdx;
        }
        return terrPsIds[key];
    };

    int32_t cliffVsId = -1;
    bool cliffVsQueried = false;
    int32_t cliffPsIds[2]{-1, -1}; // index: rxgb ? 1 : 0
    bool cliffPsQueried[2]{};
    auto getCliffPsId = [&](bool rxgb) -> int32_t {
        const uint32_t key = rxgb ? 1u : 0u;
        if (!cliffPsQueried[key]) {
            cliffPsQueried[key] = true;
            std::vector<std::wstring> cpsDefs = commonDefs;
            cpsDefs.push_back(terrLightingActive ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
            if (rxgb) cpsDefs.push_back(L"-DRXGB_NORMALMAP=1");
            if (showNormals) cpsDefs.push_back(L"-DVULKAN_DEBUG_NORMALS=1");
            const std::wstring cpsSuf = commonSuf +
                (terrLightingActive ? L"#cliff_lit1" : L"#cliff_lit0") +
                (rxgb ? L"_rxgb1" : L"_rxgb0") +
                (showNormals ? L"_dbgN" : L"");
            int32_t cpsIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
                L"mesh_color_cliff.psh", true, cpsSuf, cpsDefs, showNormals);
            const VkCompiledShader* cpsSh = m_ctx->m_shaders->GetShaderSlot(cpsIdx, true);
            if ((!cpsSh || cpsSh->module == VK_NULL_HANDLE) && showNormals) {
                std::vector<std::wstring> fbDefs = commonDefs;
                fbDefs.push_back(terrLightingActive ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
                if (rxgb) fbDefs.push_back(L"-DRXGB_NORMALMAP=1");
                cpsIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
                    L"mesh_color_cliff.psh", true, commonSuf + (rxgb ? L"#cliff_fb1" : L"#cliff_fb0"), fbDefs);
            }
            cliffPsIds[key] = cpsIdx;
        }
        return cliffPsIds[key];
    };

    static constexpr float kIdentMat[16] = {
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    };
    std::vector<VkContext::CustomUniformParam> cliffCustom(1);
    cliffCustom[0].name = "fWorldTextureProjection";
    cliffCustom[0].values[0] = worldTexProj;
    cliffCustom[0].dims = 1;

    const uint8_t effCullTerr = camNoCull
        ? static_cast<uint8_t>(K2_CULL_NONE)
        : static_cast<uint8_t>(flipCull ? K2_CULL_FRONT : K2_CULL_BACK);

    std::vector<VkContext::CustomUniformParam> terrCustom(2);
    terrCustom[0].name = "vWorldSizes";
    std::memcpy(terrCustom[0].values, vWorldSizes, sizeof(vWorldSizes));
    terrCustom[0].dims = 3;
    terrCustom[1].name = "fReflectionHeight";
    terrCustom[1].values[0] = reflHeight;
    terrCustom[1].dims = 1;

    VkContext::SceneLightingParams terrLighting{};
    terrLighting.sunDir = sunDir;
    terrLighting.ambient = amb;
    terrLighting.sunColor = sunCol;
    terrLighting.specLevel = terrMatInfo.valid ? terrMatInfo.specularLevel : 0.65f;
    terrLighting.glossiness = terrMatInfo.valid ? terrMatInfo.glossiness : 380.0f;
    terrLighting.lightingEnabled = dbg.lighting;
    terrLighting.customParams = &terrCustom;
    if (terrMatInfo.valid) {
        std::memcpy(terrLighting.diffuseColor, terrMatInfo.diffuseColor, sizeof(terrLighting.diffuseColor));
    }

    for (int32_t cy = 0; cy < m_terrainChunksY; ++cy) {
        for (int32_t cx = 0; cx < m_terrainChunksX; ++cx) {
            const auto& ch = m_terrainChunks[static_cast<size_t>(cy) * m_terrainChunksX + cx];
            const bool hasAlpha = (ch.alphaTexSlot >= 0) && useAlphamap && dbg.terrainLayer2;

            if (!dbg.hideTerrain && (dbg.terrainLayer1 || dbg.terrainLayer2) &&
                ch.vb != VK_NULL_HANDLE && ch.ib != VK_NULL_HANDLE && !ch.batches.empty()) {
                float bounds6[6] = {
                    ch.boundsMin[0], ch.boundsMin[1], ch.boundsMin[2],
                    ch.boundsMax[0], ch.boundsMax[1], ch.boundsMax[2]
                };
                if (camNoCull || !cam || !cam->pWorld || g_k2.IsSceneAABBVisible(bounds6)) {
                    const int32_t vsId = terrVsIds[hasAlpha ? 1 : 0];

                    float worldMat[16] = {
                        1.f, 0.f, 0.f, 0.f,
                        0.f, 1.f, 0.f, 0.f,
                        0.f, 0.f, 1.f, 0.f,
                        static_cast<float>(cx * m_terrainChunkSize) * m_tileSize,
                        static_cast<float>(cy * m_terrainChunkSize) * m_tileSize,
                        0.f, 1.f
                    };

                    const VkDeviceSize vbOff = 0;
                    ::vkCmdBindVertexBuffers(cmd, 0, 1, &ch.vb, &vbOff);
                    ::vkCmdBindIndexBuffer(cmd, ch.ib, 0, VK_INDEX_TYPE_UINT16);

                    for (const auto& b : ch.batches) {
                        if (uboCursor >= VkContext::kMax3DDrawsPerFrame) break;
                        bool rxgb = false;
                        if (b.norm0 >= 0 && b.norm0 < static_cast<int32_t>(m_ctx->m_textures.size())) {
                            const auto fmt = m_ctx->m_textures[b.norm0].format;
                            rxgb = (fmt == TEXFMT_NORMALMAP_RXGB || fmt == TEXFMT_NORMALMAP);
                        }
                        const int32_t psId = getTerrPsId(hasAlpha, rxgb);
                        const VkCompiledShader* vsSh = m_ctx->m_shaders->GetShaderSlot(vsId, false);
                        const VkCompiledShader* psSh = m_ctx->m_shaders->GetShaderSlot(psId, true);
                        if (!vsSh || !psSh) continue;

                        VkPipeline pipe = m_ctx->GetOrCreateMeshPipeline(
                            vsSh, psSh, false, true, true, false, K2_BLEND_ONE, K2_BLEND_ZERO,
                            true, effCullTerr, VkContext::VertexLayoutKind::Terrain, polyMode);
                        if (pipe == VK_NULL_HANDLE) continue;
                        if (pipe != lastPipe) {
                            ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                            lastPipe = pipe;
                        }

                        const uint32_t vsSlice = frameUboBase + uboCursor * 2u;
                        const uint32_t psSlice = vsSlice + 1u;
                        const uint32_t vsOff = vsSlice * m_ctx->m_ubo3DSliceBytes;
                        const uint32_t psOff = psSlice * m_ctx->m_ubo3DSliceBytes;
                        ++uboCursor;

                        m_ctx->WriteMeshUniforms(vsSh, cam, worldMat, {1.f, 1.f, 1.f, 1.f},
                                                 m_ctx->m_ubo3DMapped + vsOff, nullptr, 0, &terrLighting);
                        m_ctx->WriteMeshUniforms(psSh, cam, worldMat, {1.f, 1.f, 1.f, 1.f},
                                                 m_ctx->m_ubo3DMapped + psOff, nullptr, 0, &terrLighting);

                        const uint32_t dynOffs[2] = {vsOff, psOff};
                        ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                                  0, 1, &m_ctx->m_ubo3DDescSet, 2, dynOffs);

                        VkContext::TerrainSamplerOverrides ov{};
                        ov.diff0 = dbg.terrainLayer1 ? b.diff0 : flatBlackSlot;
                        ov.norm0 = b.norm0;
                        ov.norm0Spec = b.norm0Spec;
                        ov.diff1 = dbg.terrainLayer2 ? b.diff1 : flatBlackSlot;
                        ov.norm1 = b.norm1;
                        ov.norm1Spec = b.norm1Spec;
                        ov.alpha = hasAlpha ? ch.alphaTexSlot : -1;

                        VkDescriptorSet texSet = m_ctx->GetMeshTexDescriptorSet(
                            psSh, terrMatInfo.valid ? &terrMatInfo : nullptr, ov.diff0, b.norm0, b.norm0Spec, &ov);

                        if (texSet != lastTexSet && texSet != VK_NULL_HANDLE) {
                            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                                      1, 1, &texSet, 0, nullptr);
                            lastTexSet = texSet;
                        }
                        ::vkCmdDrawIndexed(cmd, b.indexCount, 1, b.indexOffset, 0, 0);
                    }
                }
            }

            // Cliff batches for this chunk (culled via chunk cliff AABB)
            if (dbg.terrainCliffs && ch.cliffVb != VK_NULL_HANDLE && ch.cliffIb != VK_NULL_HANDLE && !ch.cliffBatches.empty()) {
                if (!camNoCull && cam && cam->pWorld) {
                    const float cBounds6[6] = {
                        ch.cliffBoundsMin[0], ch.cliffBoundsMin[1], ch.cliffBoundsMin[2],
                        ch.cliffBoundsMax[0], ch.cliffBoundsMax[1], ch.cliffBoundsMax[2]
                    };
                    if (!g_k2.IsSceneAABBVisible(cBounds6)) continue;
                }
                if (!cliffVsQueried) {
                    cliffVsQueried = true;
                    std::vector<std::wstring> cliffVsDefs = commonDefs;
                    cliffVsDefs.push_back(L"-DTEXCOORDS=1");
                    cliffVsId = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
                        L"mesh_color_cliff.vsh", false, commonSuf + L"#cliff_tc1", cliffVsDefs);
                }
                if (cliffVsId < 0) continue;

                const VkDeviceSize vbOff = 0;
                ::vkCmdBindVertexBuffers(cmd, 0, 1, &ch.cliffVb, &vbOff);
                ::vkCmdBindIndexBuffer(cmd, ch.cliffIb, 0, VK_INDEX_TYPE_UINT32);

                for (const auto& cb : ch.cliffBatches) {
                    if (uboCursor >= VkContext::kMax3DDrawsPerFrame) break;
                    MaterialPhaseInfo cMat{};
                    if (cb.hMaterial != 0xffffffffu) {
                        g_k2.ResolveMaterialPhaseInfo(cb.hMaterial, 0, cMat, cam ? cam->fTime : 0.0f);
                    }
                    bool rxgb = true;
                    if (cMat.normalTexIndex >= 0 && cMat.normalTexIndex < static_cast<int32_t>(m_ctx->m_textures.size())) {
                        const auto fmt = m_ctx->m_textures[cMat.normalTexIndex].format;
                        if (fmt != TEXFMT_NORMALMAP && fmt != TEXFMT_NORMALMAP_RXGB && fmt != TEXFMT_INVALID) {
                            rxgb = false;
                        }
                    }

                    const int32_t cpsId = getCliffPsId(rxgb);
                    const VkCompiledShader* cvsSh = m_ctx->m_shaders->GetShaderSlot(cliffVsId, false);
                    const VkCompiledShader* cpsSh = m_ctx->m_shaders->GetShaderSlot(cpsId, true);
                    if (!cvsSh || !cpsSh) continue;

                    uint8_t baseCull = cMat.valid ? static_cast<uint8_t>(cMat.cullMode) : static_cast<uint8_t>(K2_CULL_BACK);
                    if (flipCull) {
                        if (baseCull == K2_CULL_BACK) baseCull = K2_CULL_FRONT;
                        else if (baseCull == K2_CULL_FRONT) baseCull = K2_CULL_BACK;
                    }
                    const uint8_t effCullCliff = camNoCull ? static_cast<uint8_t>(K2_CULL_NONE) : baseCull;

                    VkPipeline pipe = m_ctx->GetOrCreateMeshPipeline(
                        cvsSh, cpsSh, false, true, true, false, K2_BLEND_ONE, K2_BLEND_ZERO,
                        true, effCullCliff, VkContext::VertexLayoutKind::Cliff, polyMode);
                    if (pipe == VK_NULL_HANDLE) continue;
                    if (pipe != lastPipe) {
                        ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        lastPipe = pipe;
                    }

                    VkContext::SceneLightingParams cLight = terrLighting;
                    cLight.specLevel = cMat.valid ? cMat.specularLevel : 1.0f;
                    cLight.glossiness = cMat.valid ? cMat.glossiness : 16.0f;
                    cLight.customParams = &cliffCustom;
                    if (cMat.valid) std::memcpy(cLight.diffuseColor, cMat.diffuseColor, sizeof(cLight.diffuseColor));

                    const uint32_t vsSlice = frameUboBase + uboCursor * 2u;
                    const uint32_t psSlice = vsSlice + 1u;
                    const uint32_t vsOff = vsSlice * m_ctx->m_ubo3DSliceBytes;
                    const uint32_t psOff = psSlice * m_ctx->m_ubo3DSliceBytes;
                    ++uboCursor;

                    m_ctx->WriteMeshUniforms(cvsSh, cam, kIdentMat, {1.f, 1.f, 1.f, 1.f},
                                             m_ctx->m_ubo3DMapped + vsOff, nullptr, 0, &cLight);
                    m_ctx->WriteMeshUniforms(cpsSh, cam, kIdentMat, {1.f, 1.f, 1.f, 1.f},
                                             m_ctx->m_ubo3DMapped + psOff, nullptr, 0, &cLight);

                    const uint32_t dynOffs[2] = {vsOff, psOff};
                    ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                              0, 1, &m_ctx->m_ubo3DDescSet, 2, dynOffs);

                    VkContext::TerrainSamplerOverrides ov{};
                    ov.terrainDiff0 = cb.terrainDiff0;
                    ov.terrainNorm0 = cb.terrainNorm0;
                    ov.terrainNorm0Spec = cb.terrainNorm0Spec;
                    ov.terrainDiff1 = cb.terrainDiff1;
                    ov.terrainNorm1 = cb.terrainNorm1;
                    ov.terrainNorm1Spec = cb.terrainNorm1Spec;

                    VkDescriptorSet texSet = m_ctx->GetMeshTexDescriptorSet(
                        cpsSh, cMat.valid ? &cMat : nullptr,
                        cMat.valid ? cMat.diffuseTexIndex : -1,
                        cMat.valid ? cMat.normalTexIndex : -1,
                        cMat.valid ? cMat.normalSpecTexIndex : -1,
                        &ov);

                    if (texSet != lastTexSet && texSet != VK_NULL_HANDLE) {
                        ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                                  1, 1, &texSet, 0, nullptr);
                        lastTexSet = texSet;
                    }
                    ::vkCmdDrawIndexed(cmd, cb.indexCount, 1, cb.indexOffset, 0, 0);
                }
            }
        }
    }
}

void VkTerrainSystem::RenderFoliage(VkCommandBuffer cmd, const CCameraAbiView* cam,
                                    uint32_t& uboCursor, uint32_t frameUboBase,
                                    VkPipeline& lastPipe, VkDescriptorSet& lastTexSet) {
    if (!m_world || !m_ctx || !m_ctx->m_shaders || !m_ctx->m_ubo3DMapped) return;
    if (!g_k2.GetNamedCvarBool(L"vid_foliage", true)) return;
    if (cam && (cam->iFlags & (1 | K2_CAM_NO_WORLD)) != 0) return;

    const auto& dbg = m_ctx->DebugFlags();
    const bool showNormals = dbg.showNormals;
    const int lq = showNormals ? 0 : std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderLightingQuality", 0), 0, 2);
    const int fq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFalloffQuality", 0), 0, 1);
    const int fogq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFogQuality", 0), 0, 1);
    const int wq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderWaterQuality", 1), 0, 2);
    const bool refl = g_k2.GetNamedCvarBool(L"vid_reflections", true);
    const bool rim = g_k2.GetNamedCvarBool(L"vid_shaderRimLighting", true);
    const bool sso = g_k2.GetNamedCvarBool(L"vid_shaderSmoothSelfOcclude", true);
    const bool fspec = g_k2.GetNamedCvarBool(L"vid_shaderFakeSpec", true);
    const bool fow = m_ctx->IsFogOfWarShaderActive(cam);
    const uint8_t polyMode = m_ctx->ActivePolyMode(true);
    const bool folLit = dbg.lighting || showNormals;

    const std::vector<std::wstring> commonDefs = BuildCommonDefines(lq, fq, fogq, wq, refl, rim, sso, fspec, fow);
    const std::wstring commonSuf = BuildQualitySuffix(lq, fq, fogq, wq, refl, rim, sso, fspec, fow);

    const int32_t vsIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
        L"foliage_color.vsh", false, commonSuf, commonDefs);
    std::vector<std::wstring> psDefs = commonDefs;
    psDefs.push_back(folLit ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
    psDefs.push_back(L"-DTEXKILL=1");
    if (showNormals) psDefs.push_back(L"-DVULKAN_DEBUG_NORMALS=1");
    const std::wstring psSuf = commonSuf + (folLit ? L"#fol_tk1_lit1" : L"#fol_tk1_lit0") +
        (showNormals ? L"_dbgN" : L"");
    int32_t psIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
        L"foliage_color.psh", true, psSuf, psDefs, showNormals);
    const VkCompiledShader* vsSh = m_ctx->m_shaders->GetShaderSlot(vsIdx, false);
    const VkCompiledShader* psSh = m_ctx->m_shaders->GetShaderSlot(psIdx, true);
    if ((!psSh || psSh->module == VK_NULL_HANDLE) && showNormals) {
        std::vector<std::wstring> fbDefs = commonDefs;
        fbDefs.push_back(folLit ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
        fbDefs.push_back(L"-DTEXKILL=1");
        psIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
            L"foliage_color.psh", true, commonSuf + L"#fol_tk1_fb", fbDefs);
        psSh = m_ctx->m_shaders->GetShaderSlot(psIdx, true);
    }
    if (!vsSh || !psSh) return;

    VkPipeline pipe = m_ctx->GetOrCreateMeshPipeline(
        vsSh, psSh, false, true, true, true, K2_BLEND_SRC_ALPHA, K2_BLEND_ONE_MINUS_SRC_ALPHA,
        true, K2_CULL_NONE, VkContext::VertexLayoutKind::Foliage, polyMode);
    if (pipe == VK_NULL_HANDLE) return;

    CVec3f sunDir{0.57735f, 0.57735f, 0.57735f}, amb{0.35f, 0.35f, 0.40f}, sunCol{0.95f, 0.90f, 0.85f};
    g_k2.GetEntityLighting(sunDir, amb, sunCol);
    g_k2.GetTerrainLighting(amb, sunCol);
    if (std::max({amb.x, amb.y, amb.z, sunCol.x, sunCol.y, sunCol.z}) <= 0.01f) {
        amb = {0.45f, 0.45f, 0.50f};
        sunCol = {0.95f, 0.92f, 0.88f};
    }

    const float drawDist = std::max(100.0f, g_k2.GetFoliageDrawDistance());
    const float fadeDist = std::max(0.0f, drawDist - std::max(1.0f, g_k2.GetNamedCvarFloat(L"vid_foliageFalloffDistance", 128.0f)));
    const float range = std::max(1.0f, drawDist - fadeDist);
    std::vector<VkContext::CustomUniformParam> folCustom(1);
    folCustom[0].name = "vFoliage";
    folCustom[0].values[0] = 1.0f / range;
    folCustom[0].values[1] = -fadeDist / range;
    folCustom[0].values[2] = g_k2.GetNamedCvarFloat(L"vid_foliageAnimateSpeed", 1.5f);
    folCustom[0].values[3] = g_k2.GetNamedCvarFloat(L"vid_foliageAnimateStrength", 10.0f);
    folCustom[0].dims = 4;

    VkContext::SceneLightingParams folLight{};
    folLight.sunDir = sunDir;
    folLight.ambient = amb;
    folLight.sunColor = sunCol;
    folLight.lightingEnabled = folLit;
    folLight.customParams = &folCustom;

    MaterialPhaseInfo fMatInfo{};
    if (m_hFoliageMat != 0xffffffffu) {
        g_k2.ResolveMaterialPhaseInfo(m_hFoliageMat, 0, fMatInfo, cam ? cam->fTime : 0.0f);
    }

    const float identMat[16] = {
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    };

    for (const auto& ch : m_foliageChunks) {
        if (ch.vb == VK_NULL_HANDLE || ch.ib == VK_NULL_HANDLE || ch.batches.empty()) continue;
        if (cam && cam->pWorld) {
            float bounds6[6] = {
                ch.boundsMin[0], ch.boundsMin[1], ch.boundsMin[2],
                ch.boundsMax[0], ch.boundsMax[1], ch.boundsMax[2]
            };
            if (!g_k2.IsSceneAABBVisible(bounds6)) continue;
        }
        const VkDeviceSize vbOff = 0;
        ::vkCmdBindVertexBuffers(cmd, 0, 1, &ch.vb, &vbOff);
        ::vkCmdBindIndexBuffer(cmd, ch.ib, 0, VK_INDEX_TYPE_UINT16);

        if (pipe != lastPipe) {
            ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            lastPipe = pipe;
        }

        for (const auto& fb : ch.batches) {
            if (uboCursor >= VkContext::kMax3DDrawsPerFrame) return;
            const uint32_t vsSlice = frameUboBase + uboCursor * 2u;
            const uint32_t psSlice = vsSlice + 1u;
            const uint32_t vsOff = vsSlice * m_ctx->m_ubo3DSliceBytes;
            const uint32_t psOff = psSlice * m_ctx->m_ubo3DSliceBytes;
            ++uboCursor;

            m_ctx->WriteMeshUniforms(vsSh, cam, identMat, {1.f, 1.f, 1.f, 1.f},
                                     m_ctx->m_ubo3DMapped + vsOff, nullptr, 0, &folLight);
            m_ctx->WriteMeshUniforms(psSh, cam, identMat, {1.f, 1.f, 1.f, 1.f},
                                     m_ctx->m_ubo3DMapped + psOff, nullptr, 0, &folLight);

            const uint32_t dynOffs[2] = {vsOff, psOff};
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                      0, 1, &m_ctx->m_ubo3DDescSet, 2, dynOffs);

            VkDescriptorSet texSet = m_ctx->GetMeshTexDescriptorSet(
                psSh, fMatInfo.valid ? &fMatInfo : nullptr, fb.texSlot, -1, -1, nullptr);
            if (texSet != lastTexSet && texSet != VK_NULL_HANDLE) {
                ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                          1, 1, &texSet, 0, nullptr);
                lastTexSet = texSet;
            }
            ::vkCmdDrawIndexed(cmd, fb.indexCount, 1, fb.indexOffset, 0, 0);
        }
    }
}

void VkTerrainSystem::RenderWater(VkCommandBuffer cmd, const CCameraAbiView* cam,
                                  uint32_t& uboCursor, uint32_t frameUboBase,
                                  VkPipeline& lastPipe, VkDescriptorSet& lastTexSet) {
    if (!m_world || !m_ctx || !m_ctx->m_shaders || !m_ctx->m_ubo3DMapped) return;
    if (cam && (cam->iFlags & 0x80) != 0) return;
    const auto& dbg = m_ctx->DebugFlags();
    if (dbg.hideWater) return;

    const bool showNormals = dbg.showNormals;
    const int lq = showNormals ? 0 : std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderLightingQuality", 0), 0, 2);
    const int fq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFalloffQuality", 0), 0, 1);
    const int fogq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFogQuality", 0), 0, 1);
    const int wq = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderWaterQuality", 1), 0, 2);
    const bool refl = g_k2.GetNamedCvarBool(L"vid_reflections", true) || (cam && cam->iFlags < 0);
    const bool rim = g_k2.GetNamedCvarBool(L"vid_shaderRimLighting", true);
    const bool sso = g_k2.GetNamedCvarBool(L"vid_shaderSmoothSelfOcclude", true);
    const bool fspec = g_k2.GetNamedCvarBool(L"vid_shaderFakeSpec", true);
    const bool fow = m_ctx->IsFogOfWarShaderActive(cam);
    const bool camNoCull = (cam && (cam->iFlags & K2_CAM_NO_CULL) != 0);
    const uint8_t polyMode = m_ctx->ActivePolyMode(false);
    const bool waterLit = dbg.lighting || showNormals;

    CVec3f sunDir{0.57735f, 0.57735f, 0.57735f}, amb{0.35f, 0.35f, 0.40f}, sunCol{0.95f, 0.90f, 0.85f};
    g_k2.GetEntityLighting(sunDir, amb, sunCol);
    if (std::max({amb.x, amb.y, amb.z, sunCol.x, sunCol.y, sunCol.z}) <= 0.01f) {
        amb = {0.45f, 0.45f, 0.50f};
        sunCol = {0.95f, 0.92f, 0.88f};
    }

    const float vWorldSizes[4] = {
        m_tileSize,
        1.0f / std::max(0.001f, m_textureScale),
        1.0f / static_cast<float>(std::max(1, m_waterChunkSize)),
        0.0f
    };
    const float watermapSize = 1.0f / std::max(1.0f, static_cast<float>(m_tileHeight) * m_tileSize);
    float defaultWaterZ = 0.0f;
    HasVisibleWater(defaultWaterZ, cam);
    const float reflHeight = (cam && (cam->vReflectPlane[0] * cam->vReflectPlane[0] +
                                      cam->vReflectPlane[1] * cam->vReflectPlane[1] +
                                      cam->vReflectPlane[2] * cam->vReflectPlane[2]) > 0.06f)
        ? cam->vReflectPlane[3] : defaultWaterZ;

    const std::vector<std::wstring> commonDefs = BuildCommonDefines(lq, fq, fogq, wq, refl, rim, sso, fspec, fow);
    const std::wstring commonSuf = BuildQualitySuffix(lq, fq, fogq, wq, refl, rim, sso, fspec, fow);
    const float paramTime = cam ? cam->fTime : 0.0f;

    for (int32_t cy = 0; cy < m_waterChunksY; ++cy) {
        for (int32_t cx = 0; cx < m_waterChunksX; ++cx) {
            const auto& ch = m_waterChunks[static_cast<size_t>(cy) * m_waterChunksX + cx];
            if (!ch.hasVisibleWater || ch.vb == VK_NULL_HANDLE || ch.ib == VK_NULL_HANDLE || ch.batches.empty()) continue;
            if (!camNoCull && cam && cam->pWorld) {
                const float wBounds6[6] = {
                    ch.boundsMin[0], ch.boundsMin[1], ch.boundsMin[2],
                    ch.boundsMax[0], ch.boundsMax[1], ch.boundsMax[2]
                };
                if (!g_k2.IsSceneAABBVisible(wBounds6)) continue;
            }

            float worldMat[16] = {
                1.f, 0.f, 0.f, 0.f,
                0.f, 1.f, 0.f, 0.f,
                0.f, 0.f, 1.f, 0.f,
                static_cast<float>(cx * m_waterChunkSize) * m_tileSize,
                static_cast<float>(cy * m_waterChunkSize) * m_tileSize,
                0.f, 1.f
            };

            const VkDeviceSize vbOff = 0;
            ::vkCmdBindVertexBuffers(cmd, 0, 1, &ch.vb, &vbOff);
            ::vkCmdBindIndexBuffer(cmd, ch.ib, 0, VK_INDEX_TYPE_UINT16);

            for (const auto& wb : ch.batches) {
                if (uboCursor >= VkContext::kMax3DDrawsPerFrame) return;

                ResHandle hMat = (wb.hMaterial != 0xffffffffu) ? wb.hMaterial : m_hWaterDefaultMat;
                MaterialPhaseInfo wMat{};
                if (hMat == 0xffffffffu || !g_k2.ResolveMaterialPhaseInfo(hMat, 0, wMat, paramTime) || !wMat.valid) {
                    if (m_hWaterDefaultMat != 0xffffffffu) {
                        hMat = m_hWaterDefaultMat;
                        g_k2.ResolveMaterialPhaseInfo(hMat, 0, wMat, paramTime);
                    }
                }
                const std::wstring vsName = (wMat.valid && !wMat.vsName.empty()) ? wMat.vsName : L"terrain_water_directional";
                const std::wstring psName = (wMat.valid && !wMat.psName.empty()) ? wMat.psName : L"terrain_water_directional";

                const int32_t vsIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(vsName, false, commonSuf, commonDefs);
                std::vector<std::wstring> psDefs = commonDefs;
                psDefs.push_back(waterLit ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
                if (showNormals) psDefs.push_back(L"-DVULKAN_DEBUG_NORMALS=1");
                int32_t psIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(
                    psName, true, commonSuf + (waterLit ? L"#wlit1" : L"#wlit0") + (showNormals ? L"_dbgN" : L""),
                    psDefs, showNormals);
                const VkCompiledShader* vsSh = m_ctx->m_shaders->GetShaderSlot(vsIdx, false);
                const VkCompiledShader* psSh = m_ctx->m_shaders->GetShaderSlot(psIdx, true);
                if ((!psSh || psSh->module == VK_NULL_HANDLE) && showNormals) {
                    std::vector<std::wstring> fbDefs = commonDefs;
                    fbDefs.push_back(waterLit ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
                    psIdx = m_ctx->m_shaders->CompileBuiltinOrFileWithDefines(psName, true, commonSuf + L"#wlit1", fbDefs);
                    psSh = m_ctx->m_shaders->GetShaderSlot(psIdx, true);
                }
                if (!vsSh || !psSh) continue;

                const uint8_t effCull = camNoCull
                    ? static_cast<uint8_t>(K2_CULL_NONE)
                    : (wMat.valid ? static_cast<uint8_t>(wMat.cullMode) : static_cast<uint8_t>(K2_CULL_BACK));
                const uint8_t srcBlend = wMat.valid ? static_cast<uint8_t>(wMat.srcBlend) : static_cast<uint8_t>(K2_BLEND_ONE);
                const uint8_t dstBlend = wMat.valid ? static_cast<uint8_t>(wMat.dstBlend) : static_cast<uint8_t>(K2_BLEND_ONE_MINUS_SRC_ALPHA);
                const bool blendEn = wMat.valid ? ((wMat.flags & 0x02) != 0) : true;
                const bool depthTest = wMat.valid ? ((wMat.flags & 0x10) != 0) : true;
                const bool depthWrite = wMat.valid ? ((wMat.flags & 0x08) != 0) : false;

                VkPipeline pipe = m_ctx->GetOrCreateMeshPipeline(
                    vsSh, psSh, false, depthTest, depthWrite, blendEn, srcBlend, dstBlend,
                    true, effCull, VkContext::VertexLayoutKind::Water, polyMode);
                if (pipe == VK_NULL_HANDLE) continue;
                if (pipe != lastPipe) {
                    ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    lastPipe = pipe;
                }

                std::vector<VkContext::CustomUniformParam> wCustom;
                {
                    VkContext::CustomUniformParam p{};
                    p.name = "vWorldSizes";
                    std::memcpy(p.values, vWorldSizes, sizeof(vWorldSizes));
                    p.dims = 3;
                    wCustom.push_back(p);
                }
                {
                    VkContext::CustomUniformParam p{};
                    p.name = "fWatermapSize";
                    p.values[0] = watermapSize;
                    p.dims = 1;
                    wCustom.push_back(p);
                }
                {
                    VkContext::CustomUniformParam p{};
                    p.name = "fReflectionHeight";
                    p.values[0] = reflHeight;
                    p.dims = 1;
                    wCustom.push_back(p);
                }
                {
                    VkContext::CustomUniformParam p{};
                    p.name = "vAlphaParams";
                    int dims = 0;
                    if (hMat == 0xffffffffu || !g_k2.QueryMaterialParameter(hMat, "vAlphaParams", paramTime, p.values, dims)) {
                        p.values[0] = 0.5f; p.values[1] = 0.9f; p.values[2] = 0.03f; p.values[3] = 1.0f;
                    }
                    p.dims = 3;
                    wCustom.push_back(p);
                }
                {
                    VkContext::CustomUniformParam p{};
                    p.name = "vTextureParams";
                    int dims = 0;
                    if (hMat == 0xffffffffu || !g_k2.QueryMaterialParameter(hMat, "vTextureParams", paramTime, p.values, dims)) {
                        p.values[0] = 0.016f; p.values[1] = 0.016f; p.values[2] = 0.06f; p.values[3] = 1.0f;
                    }
                    p.dims = 3;
                    wCustom.push_back(p);
                }

                VkContext::SceneLightingParams wLight{};
                wLight.sunDir = sunDir;
                wLight.ambient = amb;
                wLight.sunColor = sunCol;
                wLight.specLevel = wMat.valid ? wMat.specularLevel : 0.8f;
                wLight.glossiness = wMat.valid ? wMat.glossiness : 4500.0f;
                wLight.reflect = wMat.valid ? wMat.reflect : 1.0f;
                wLight.lightingEnabled = dbg.lighting;
                wLight.customParams = &wCustom;
                if (wMat.valid) {
                    std::memcpy(wLight.diffuseColor, wMat.diffuseColor, sizeof(wLight.diffuseColor));
                } else {
                    wLight.diffuseColor[0] = 0.10f;
                    wLight.diffuseColor[1] = 0.145f;
                    wLight.diffuseColor[2] = 0.15f;
                    wLight.diffuseColor[3] = 1.0f;
                }

                const uint32_t vsSlice = frameUboBase + uboCursor * 2u;
                const uint32_t psSlice = vsSlice + 1u;
                const uint32_t vsOff = vsSlice * m_ctx->m_ubo3DSliceBytes;
                const uint32_t psOff = psSlice * m_ctx->m_ubo3DSliceBytes;
                ++uboCursor;

                m_ctx->WriteMeshUniforms(vsSh, cam, worldMat, {1.f, 1.f, 1.f, 1.f},
                                         m_ctx->m_ubo3DMapped + vsOff, nullptr, 0, &wLight);
                m_ctx->WriteMeshUniforms(psSh, cam, worldMat, {1.f, 1.f, 1.f, 1.f},
                                         m_ctx->m_ubo3DMapped + psOff, nullptr, 0, &wLight);

                const uint32_t dynOffs[2] = {vsOff, psOff};
                ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                          0, 1, &m_ctx->m_ubo3DDescSet, 2, dynOffs);

                VkContext::TerrainSamplerOverrides ov{};
                ov.waterFlowmap = m_waterFlowmapSlot;
                VkDescriptorSet texSet = m_ctx->GetMeshTexDescriptorSet(
                    psSh, wMat.valid ? &wMat : nullptr, -1, -1, -1, &ov);
                if (texSet != lastTexSet && texSet != VK_NULL_HANDLE) {
                    ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ctx->m_pipeline3DLayout,
                                              1, 1, &texSet, 0, nullptr);
                    lastTexSet = texSet;
                }
                ::vkCmdDrawIndexed(cmd, wb.indexCount, 1, wb.indexOffset, 0, 0);
            }
        }
    }
}

void VkTerrainSystem::RenderDebugOverlays(const CCameraAbiView* cam) {
    if (!m_world || !m_ctx || !cam || (cam->iFlags & (1 | K2_CAM_NO_WORLD)) != 0) return;
    const auto& dbg = m_ctx->DebugFlags();
    if (!dbg.terrainShowGrid && !dbg.terrainShowNormals) return;

    K2Bridge::WorldInfo wi{};
    if (!g_k2.QueryWorldInfo(m_world, wi) || !wi.heightMap || m_tileWidth <= 0 || m_tileHeight <= 0) return;

    float focusX = cam->v3Origin[0] + cam->vAxisForward[0] * 1200.0f;
    float focusY = cam->v3Origin[1] + cam->vAxisForward[1] * 1200.0f;
    if (std::fabs(cam->vAxisForward[2]) > 0.05f) {
        const float midX = static_cast<float>(m_tileWidth) * m_tileSize * 0.5f;
        const float midY = static_cast<float>(m_tileHeight) * m_tileSize * 0.5f;
        const float refZ = g_k2.GetHeightGridPoint(
            wi.heightMap,
            std::clamp(static_cast<int32_t>(midX / m_tileSize), 0, m_tileWidth),
            std::clamp(static_cast<int32_t>(midY / m_tileSize), 0, m_tileHeight));
        const float t = (refZ - cam->v3Origin[2]) / cam->vAxisForward[2];
        if (t > 10.0f && t < 8000.0f) {
            focusX = cam->v3Origin[0] + cam->vAxisForward[0] * t;
            focusY = cam->v3Origin[1] + cam->vAxisForward[1] * t;
        }
    }

    const int32_t centerTx = std::clamp(static_cast<int32_t>(focusX / m_tileSize), 0, m_tileWidth);
    const int32_t centerTy = std::clamp(static_cast<int32_t>(focusY / m_tileSize), 0, m_tileHeight);

    if (dbg.terrainShowGrid) {
        constexpr int32_t kGridRad = 26;
        const int32_t x0 = std::max(0, centerTx - kGridRad);
        const int32_t x1 = std::min(m_tileWidth, centerTx + kGridRad);
        const int32_t y0 = std::max(0, centerTy - kGridRad);
        const int32_t y1 = std::min(m_tileHeight, centerTy + kGridRad);
        const CVec4f tileCol{0.18f, 0.85f, 0.35f, 0.50f};
        const CVec4f majorCol{0.95f, 0.85f, 0.20f, 0.85f};
        const CVec4f chunkCol{0.20f, 0.90f, 1.00f, 0.95f};
        const int32_t cs = std::max(1, m_terrainChunkSize);

        auto drawSeg = [&](int32_t ax, int32_t ay, int32_t bx, int32_t by, const CVec4f& col) {
            const float ha = g_k2.GetHeightGridPoint(wi.heightMap, ax, ay) + 1.5f;
            const float hb = g_k2.GetHeightGridPoint(wi.heightMap, bx, by) + 1.5f;
            const CVec2f sa = VkContext::ProjectWorldToScreen(cam, {static_cast<float>(ax) * m_tileSize, static_cast<float>(ay) * m_tileSize, ha});
            const CVec2f sb = VkContext::ProjectWorldToScreen(cam, {static_cast<float>(bx) * m_tileSize, static_cast<float>(by) * m_tileSize, hb});
            if ((sa.x != 0.0f || sa.y != 0.0f) && (sb.x != 0.0f || sb.y != 0.0f)) {
                m_ctx->Queue2dLine(sa, sb, col, col);
            }
        };

        for (int32_t ty = y0; ty <= y1; ++ty) {
            const CVec4f& col = ((ty % cs) == 0) ? chunkCol : (((ty & 3) == 0) ? majorCol : tileCol);
            for (int32_t tx = x0; tx < x1; ++tx) {
                drawSeg(tx, ty, tx + 1, ty, col);
            }
        }
        for (int32_t tx = x0; tx <= x1; ++tx) {
            const CVec4f& col = ((tx % cs) == 0) ? chunkCol : (((tx & 3) == 0) ? majorCol : tileCol);
            for (int32_t ty = y0; ty < y1; ++ty) {
                drawSeg(tx, ty, tx, ty + 1, col);
            }
        }
    }

    if (dbg.terrainShowNormals && wi.normalMap) {
        constexpr int32_t kNormRad = 22;
        const int32_t x0 = std::max(0, centerTx - kNormRad);
        const int32_t x1 = std::min(m_tileWidth, centerTx + kNormRad);
        const int32_t y0 = std::max(0, centerTy - kNormRad);
        const int32_t y1 = std::min(m_tileHeight, centerTy + kNormRad);
        const CVec4f baseCol{0.15f, 0.90f, 1.00f, 0.90f};
        const CVec4f tipCol{1.00f, 0.25f, 0.85f, 0.95f};
        for (int32_t ty = y0; ty <= y1; ty += 2) {
            for (int32_t tx = x0; tx <= x1; tx += 2) {
                const float h = g_k2.GetHeightGridPoint(wi.heightMap, tx, ty);
                const CVec3f n = g_k2.GetVertexNormal(wi.normalMap, tx, ty);
                const float wx = static_cast<float>(tx) * m_tileSize;
                const float wy = static_cast<float>(ty) * m_tileSize;
                const CVec2f s0 = VkContext::ProjectWorldToScreen(cam, {wx, wy, h});
                const CVec2f s1 = VkContext::ProjectWorldToScreen(cam, {wx + n.x * 32.0f, wy + n.y * 32.0f, h + n.z * 32.0f});
                if ((s0.x != 0.0f || s0.y != 0.0f) && (s1.x != 0.0f || s1.y != 0.0f)) {
                    m_ctx->Queue2dLine(s0, s1, baseCol, tipCol);
                }
            }
        }
    }
}

} // namespace hon_vk
