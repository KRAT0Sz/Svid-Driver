#pragma once

#include <vulkan/vulkan.h>
#include "sviddriver_x64.h"

#include <cstdint>
#include <vector>

namespace hon_vk {

class VkContext;
struct TerrainSamplerOverrides;

struct alignas(4) TerrainVertexGpu {
    float height;
    float color[4];
    float data0[4];
    float data1[4];
};
static_assert(sizeof(TerrainVertexGpu) == 52);

struct alignas(4) WaterVertexGpu {
    float height;
    float data0[4];
    float data1[4];
};
static_assert(sizeof(WaterVertexGpu) == 36);

struct alignas(4) CliffVertexGpu {
    float pos[3];
    float normal[3];
    float color[4];
    float uv[2];
    float tangent[4];
};
static_assert(sizeof(CliffVertexGpu) == 64);

struct alignas(4) FoliageVertexGpu {
    float pos[3];
    float normal[3];
    float data[4];
};
static_assert(sizeof(FoliageVertexGpu) == 40);

enum : uint32_t {
    TERRAIN_DIRTY_HEIGHT   = 1u << 0,
    TERRAIN_DIRTY_COLOR    = 1u << 1,
    TERRAIN_DIRTY_NORMAL   = 1u << 2,
    TERRAIN_DIRTY_TILES    = 1u << 3,
    TERRAIN_DIRTY_TEX      = 1u << 4,
    TERRAIN_DIRTY_ALPHA    = 1u << 5,
    TERRAIN_DIRTY_CLIFFS   = 1u << 6,
    TERRAIN_DIRTY_ALL      = 0x7fu,
};

struct TerrainBatch {
    ResHandle hMaterial = 0xffffffffu;
    int32_t   diff0 = -1;
    int32_t   norm0 = -1;
    int32_t   norm0Spec = -1;
    int32_t   diff1 = -1;
    int32_t   norm1 = -1;
    int32_t   norm1Spec = -1;
    uint32_t  indexOffset = 0;
    uint32_t  indexCount = 0;
};

struct CliffBatch {
    ResHandle hMaterial = 0xffffffffu;
    int32_t   terrainDiff0 = -1;
    int32_t   terrainNorm0 = -1;
    int32_t   terrainNorm0Spec = -1;
    int32_t   terrainDiff1 = -1;
    int32_t   terrainNorm1 = -1;
    int32_t   terrainNorm1Spec = -1;
    uint32_t  indexOffset = 0;
    uint32_t  indexCount = 0;
};

struct TerrainChunkGpu {
    VkBuffer       vb = VK_NULL_HANDLE;
    VkDeviceMemory vbMem = VK_NULL_HANDLE;
    VkBuffer       ib = VK_NULL_HANDLE;
    VkDeviceMemory ibMem = VK_NULL_HANDLE;
    int32_t        alphaTexSlot = -1;
    uint32_t       dirtyFlags = 0;
    float          boundsMin[3]{};
    float          boundsMax[3]{};
    std::vector<TerrainBatch> batches;

    VkBuffer       cliffVb = VK_NULL_HANDLE;
    VkDeviceMemory cliffVbMem = VK_NULL_HANDLE;
    VkBuffer       cliffIb = VK_NULL_HANDLE;
    VkDeviceMemory cliffIbMem = VK_NULL_HANDLE;
    uint32_t       cliffVertCount = 0;
    uint32_t       cliffIndexCount = 0;
    float          cliffBoundsMin[3]{};
    float          cliffBoundsMax[3]{};
    std::vector<CliffBatch> cliffBatches;
};

struct WaterBatch {
    ResHandle hMaterial = 0xffffffffu;
    uint32_t  indexOffset = 0;
    uint32_t  indexCount = 0;
};

struct WaterChunkGpu {
    VkBuffer       vb = VK_NULL_HANDLE;
    VkDeviceMemory vbMem = VK_NULL_HANDLE;
    VkBuffer       ib = VK_NULL_HANDLE;
    VkDeviceMemory ibMem = VK_NULL_HANDLE;
    bool           hasVisibleWater = false;
    bool           isFlat = false;
    bool           dirty = true;
    float          boundsMin[3]{};
    float          boundsMax[3]{};
    float          avgHeight = 0.0f;
    std::vector<WaterBatch> batches;
};

struct FoliageBatch {
    int32_t  texSlot = -1;
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;
};

struct FoliageChunkGpu {
    VkBuffer       vb = VK_NULL_HANDLE;
    VkDeviceMemory vbMem = VK_NULL_HANDLE;
    VkBuffer       ib = VK_NULL_HANDLE;
    VkDeviceMemory ibMem = VK_NULL_HANDLE;
    uint32_t       quadCount = 0;
    bool           dirty = true;
    float          boundsMin[3]{};
    float          boundsMax[3]{};
    std::vector<FoliageBatch> batches;
};

class VkTerrainSystem {
public:
    void SetContext(VkContext* ctx) noexcept { m_ctx = ctx; }

    void RebuildWorld(CWorld* world);
    void DestroyWorld();

    void FlagTerrainDirty(int32_t tx, int32_t ty, uint32_t flags);
    void FlagTerrainTileSplitDirty(int32_t tx, int32_t ty);
    void FlagTerrainAlphaDirty(int32_t ax, int32_t ay);
    void FlagTerrainAllDirty(uint32_t flags);

    void FlagWaterDirty(int32_t tx, int32_t ty);
    void FlagWaterAllDirty();
    void UpdateWaterFlowmap(int32_t x0, int32_t y0, int32_t x1, int32_t y1);

    void FlagFoliageDirty(int32_t tx, int32_t ty);
    void FlagFoliageAllDirty();
    void RebuildCliffs();
    void DestroyCliffs();

    void PreparePendingUpdates();

    bool HasVisibleWater(float& outWaterZ, const CCameraAbiView* cam = nullptr) const noexcept;
    void GetWorldDimensions(float& outW, float& outH) const noexcept {
        outW = static_cast<float>(m_tileWidth) * m_tileSize;
        outH = static_cast<float>(m_tileHeight) * m_tileSize;
    }
    void RenderOpaqueTerrainAndCliffs(VkCommandBuffer cmd, const CCameraAbiView* cam,
                                      bool flipCull, uint32_t& uboCursor,
                                      uint32_t frameUboBase, VkPipeline& lastPipe,
                                      VkDescriptorSet& lastTexSet);
    void RenderFoliage(VkCommandBuffer cmd, const CCameraAbiView* cam,
                       uint32_t& uboCursor, uint32_t frameUboBase,
                       VkPipeline& lastPipe, VkDescriptorSet& lastTexSet);
    void RenderWater(VkCommandBuffer cmd, const CCameraAbiView* cam,
                     uint32_t& uboCursor, uint32_t frameUboBase,
                     VkPipeline& lastPipe, VkDescriptorSet& lastTexSet);
    void RenderDebugOverlays(const CCameraAbiView* cam);

private:
    struct CliffMeshRef {
        const void* ent = nullptr;
        ResHandle   hModel = 0xffffffffu;
        uint32_t    hSkin = 0;
        uint32_t    meshIdx = 0;
        float       worldMat[16]{};
        float       normalMat[9]{};
    };

    void EnsureTerrainResources();
    void RebuildTerrain(CWorld* world);
    void RebuildTerrainChunk(int32_t cx, int32_t cy);
    void RebuildTerrainChunkCliffs(int32_t cx, int32_t cy);
    void DestroyTerrain();

    void RebuildWater(CWorld* world);
    void RebuildWaterChunk(int32_t cx, int32_t cy);
    void DestroyWater();

    void RebuildFoliage(CWorld* world);
    void RebuildFoliageChunk(int32_t cx, int32_t cy);
    void DestroyFoliage();

    void WaitDeviceIdleIfReady() const;
    void ReleaseChunkGpu(TerrainChunkGpu& ch);
    void ReleaseChunkCliffs(TerrainChunkGpu& ch);
    void ReleaseWaterChunk(WaterChunkGpu& ch);
    void ReleaseFoliageChunk(FoliageChunkGpu& ch);

    VkContext* m_ctx = nullptr;
    CWorld*    m_world = nullptr;

    float   m_tileSize = 64.0f;
    int32_t m_tileWidth = 0;
    int32_t m_tileHeight = 0;
    int32_t m_gridWidth = 0;
    int32_t m_gridHeight = 0;
    float   m_textureScale = 4.0f;
    int32_t m_texelDensity = 4;

    int32_t m_terrainChunkSize = 64;
    int32_t m_terrainChunksX = 0;
    int32_t m_terrainChunksY = 0;
    std::vector<TerrainChunkGpu> m_terrainChunks;
    std::vector<std::vector<CliffMeshRef>> m_chunkCliffRefs;

    int32_t m_waterChunkSize = 64;
    int32_t m_waterChunksX = 0;
    int32_t m_waterChunksY = 0;
    std::vector<WaterChunkGpu> m_waterChunks;
    int32_t m_waterFlowmapSlot = -1;

    int32_t m_foliageChunkSize = 16;
    int32_t m_foliageChunksX = 0;
    int32_t m_foliageChunksY = 0;
    std::vector<FoliageChunkGpu> m_foliageChunks;

    ResHandle m_hTerrainMat = 0xffffffffu;
    ResHandle m_hWaterDefaultMat = 0xffffffffu;
    ResHandle m_hFoliageMat = 0xffffffffu;
    bool      m_loggedSummary = false;
};

} // namespace hon_vk
