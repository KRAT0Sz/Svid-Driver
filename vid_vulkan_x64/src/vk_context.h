#pragma once

#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include "sviddriver_x64.h"
#include "vk_texture_archive.h"
#include "k2_bridge.h"
#include "vk_terrain.h"
#include "vk_shader_compiler.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace hon_vk {

class VkShaderCompiler;
struct VkCompiledShader;

struct alignas(4) Vertex2D {
    float x, y;
    float u, v;
    float r, g, b, a;
};
static_assert(sizeof(Vertex2D) == 32);

struct alignas(4) Vertex3D {
    float px, py, pz;
    float nx, ny, nz;
    float cr, cg, cb, ca;
    float u, v;
    float tx, ty, tz, tw;
    int32_t bidx[4];
    float   bwgt[4];
};
static_assert(sizeof(Vertex3D) == 96);

struct alignas(4) VertexEffect3D {
    float px, py, pz;
    float r, g, b, a;
    float u, v, frame, param;
};
static_assert(sizeof(VertexEffect3D) == 44);

struct DrawEffectBatch {
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    int32_t  diffuseTexIndex = -1;
    int32_t  revealTexIndex = -1;
    int32_t  depthBias = 0;
    int32_t  effectLayer = 0;
    float    fDepth = 0.0f;
    uint8_t  srcBlend = K2_BLEND_SRC_ALPHA;
    uint8_t  dstBlend = K2_BLEND_ONE_MINUS_SRC_ALPHA;
    uint8_t  cullMode = K2_CULL_NONE;
    bool     blendEnable = true;
    bool     depthTest = true;
    bool     depthWrite = false;
    bool     depthSlopeBias = false;
    bool     alphaTest = false;
    bool     isLitEffect = false;
    bool     isGroundSprite = false;
    uint8_t  effectShader = 0;
    float    borderSharpness = 4.0f;
    float    uvScroll[2] = {0.0f, 0.0f};
    float    uvScale[2] = {1.0f, 1.0f};
};

struct DrawBatch2D {
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    int32_t  texIndex = -1;
    int32_t  maskTexIndex = -1;
    int32_t  flags = 0;
    CVec4f   colorChannels = {1.0f, 1.0f, 1.0f, 1.0f};
    bool     isLine = false;
};

struct DebugPointCmd {
    CVec3f pt;
    CVec4f col;
};

struct DebugLineCmd {
    CVec3f p1, p2;
    CVec4f col;
};

struct VkTextureSlot {
    int32_t         id = -1;
    ETextureType    type = TEXTURE_2D;
    ETextureFormat  format = TEXFMT_A8R8G8B8;
    uint32_t        width = 0;
    uint32_t        height = 0;
    uint32_t        depth = 1;
    uint32_t        layers = 1;
    uint32_t        mipLevels = 1;
    VkFormat        vkFormat = VK_FORMAT_UNDEFINED;
    uint32_t        sizeBytes = 0;
    CVec4f          avgColor = {1.0f, 1.0f, 1.0f, 1.0f};
    VkImage         image = VK_NULL_HANDLE;
    VkDeviceMemory  memory = VK_NULL_HANDLE;
    VkImageView     view = VK_NULL_HANDLE;
    uint64_t        viewGen = 0;
    VkDescriptorSet descSet = VK_NULL_HANDLE;
    VkDescriptorSet meshDescSet = VK_NULL_HANDLE;
    VkImageView     meshDescView = VK_NULL_HANDLE;
    VkFramebuffer   framebuffer = VK_NULL_HANDLE;
    int32_t         pairedSlotId = -1;
    bool            ownsPairedSlot = false;
    bool            isRenderTarget = false;
    bool            isFallback = false;
    bool            inUse = false;
    uint32_t        refCount = 0;
    std::wstring    debugPath;
};

struct VkMeshGpu {
    VkBuffer             vb = VK_NULL_HANDLE;
    VkDeviceMemory       vbMem = VK_NULL_HANDLE;
    VkBuffer             ib = VK_NULL_HANDLE;
    VkDeviceMemory       ibMem = VK_NULL_HANDLE;
    uint32_t             vertexCount = 0;
    uint32_t             indexCount = 0;
    int32_t              bonelink = -1;
    std::vector<int32_t> boneRemap;
    uint32_t             over72Verts = 0;
    uint32_t             zeroWeightVerts = 0;
    int32_t              meshMode = 0;
    uint32_t             meshFlags = 0;
    bool                 valid = false;
};

struct VkModelSlot {
    int32_t                id = -1;
    std::vector<VkMeshGpu> meshes;
    std::wstring           modelPath;
    bool                   inUse = false;
};

struct Draw3DMeshCmd {
    int32_t         modelIndex = -1;
    float           world[16]{};
    CVec4f          color{1.0f, 1.0f, 1.0f, 1.0f};
    CVec4f          teamcolor{1.0f, 1.0f, 1.0f, 1.0f};
    int32_t         texIndex = -1;
    uint32_t        hRes = 0;
    uint32_t        hSkin = 0;
    uint32_t        entFlags = 0;
    float           scale = 1.0f;
    CVec3f          angle{};
    bool            singleMaterial = false;
    bool            alwaysBlend = false;
    CIModelAbiView* modelData = nullptr;
    const void*     skeleton = nullptr;
    const int32_t*  customMapping = nullptr;
};

struct VkRenderState {
    CVec4f color = {1.0f, 1.0f, 1.0f, 1.0f};
    CVec4f colorChannels = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<Vertex2D>      verts2d;
    std::vector<DrawBatch2D>   batches2d;
    std::vector<DebugPointCmd> points3d;
    std::vector<DebugLineCmd>  lines3d;
    std::vector<Draw3DMeshCmd>   queuedMeshes3d;
    std::vector<Draw3DMeshCmd>   queuedOutlineMeshes3d;
    std::vector<VertexEffect3D>  effectVerts3d;
    std::vector<DrawEffectBatch> effectBatches3d;
};

class VkContext {
public:
    bool InitAdapters();
    bool StartWindowAndDevice(WNDPROC wndProc, HINSTANCE hInstance);
    bool Init3DPipeline(VkShaderCompiler* shaders);
    int  SetMode(int width, int height, int bpp, int refreshRate, bool fullscreen);
    void Shutdown();

    bool BeginFrame();
    void EndFrame();
    void Clear();
    void RenderScene(CCamera& camera);

    void Queue2dRect(float x, float y, float w, float h,
                     float s1, float t1, float s2, float t2,
                     ResHandle hTexture, int32_t iFlags, uint32_t uiExtra = 0u);
    void Queue2dQuad(const CVec2f& v1, const CVec2f& v2, const CVec2f& v3, const CVec2f& v4,
                     const CVec2f& t1, const CVec2f& t2, const CVec2f& t3, const CVec2f& t4,
                     ResHandle hTexture, int32_t iFlags, uint32_t uiExtra = 0u);
    void Queue2dTri(const CVec2f& v1, const CVec2f& v2, const CVec2f& v3,
                    const CVec2f& t1, const CVec2f& t2, const CVec2f& t3,
                    ResHandle hTexture, int32_t iFlags, uint32_t uiExtra = 0u);
    void Queue2dLine(const CVec2f& v1, const CVec2f& v2,
                     const CVec4f& c1, const CVec4f& c2);

    static CVec2f ProjectWorldToScreen(const CCameraAbiView* cam, const CVec3f& pt);

    const char* GetAdapterDescription() const noexcept { return m_adapterDesc.c_str(); }
    bool IsFullscreen() const noexcept { return m_fullscreen; }
    HWND GetHWnd() const noexcept { return m_hWnd; }

    int  GetModeCount() const noexcept { return static_cast<int>(m_modes.size()); }
    int32_t CurrentWidth() const noexcept { return m_curMode.w; }
    int32_t CurrentHeight() const noexcept { return m_curMode.h; }
    bool GetMode(int idx, SVidMode* out) const;
    bool GetCurrentMode(SVidMode* out) const;

    bool GetAAMode(int idx, SAAMode* out) const;
    bool GetCurrentAAMode(SAAMode* out) const;

    bool TextureFilteringAvailable(ETextureFilteringModes mode) const;
    bool IsTextureFormatSupported(ETextureFormat fmt) const;
    void GetTextureMaxDimensions(uint32_t& outW, uint32_t& outH) const;

    void OpenTextureArchive(bool noReload);
    void CloseTextureArchive();
    void GetTextureList(const K2WString& sPath, const K2WString& sSearch, K2Vector<K2WString>& vResult) const;
    bool TextureExists(const K2WString& filename, uint32_t flags) const;
    int  RegisterTexture(CTextureAbiView* tex);
    void Update2DTexture(CTextureAbiView* tex);
    void FreeTextureSlot(int32_t idx);
    CVec4f GetTextureColor(const CTextureAbiView* tex) const;
    void UpdateFogofWar(const CBitmapAbiView* bmp);
    void RenderFogofWar(float fClear, bool bTexture, float fLerp);
    void UploadFogofWarMap(bool blurFow, float clampedLerp);
    bool IsFogOfWarShaderActive(const CCameraAbiView* cam) const noexcept;

    int  RegisterModel(CModelAbiView* model);
    void UnregisterModel(CModelAbiView* model);
    int32_t ResolveModelSlot(const CModelAbiView* model) const;
    void QueueDrawModel(int32_t modelIdx, const float worldMat4[16], const CVec4f& color, int32_t texIdx = -1);

    bool CreateRenderTarget(CDynamicTexture* rt, uint32_t w, uint32_t h);
    bool ResizeRenderTarget(CDynamicTexture* rt, uint32_t w, uint32_t h);
    bool SetRenderTarget(const CDynamicTexture* rt);
    bool RestoreRenderTarget();
    void GetTextureInfo(const CTextureAbiView* tex, STextureInfo* info) const;
    void OnWorldNotify(int msg, int p1, int p2, int p3, void* pData);
    void SetCursorResource(ResHandle hCursor);
    void SetCursorVisible(bool bShow);
    void DestroyCursorCache();

    VkDevice         Device() const noexcept { return m_device; }
    VkPhysicalDevice PhysicalDevice() const noexcept { return m_physDevice; }
    VkRenderPass     SwapchainRenderPass() const noexcept { return m_renderPass; }

    VkRenderState  state;
    CWorld*        pWorld = nullptr;
    const CCamera* pCamera = nullptr;
    bool           cursorVisible = true;
    ResHandle      cursorHandle = 0xffffffffu;

private:
    friend class VkTerrainSystem;
    bool CreateInstanceAndSelectDevice();
    bool CreateSwapchain(uint32_t w, uint32_t h);
    void DestroySwapchain();
    bool RecreateSwapchain();
    bool CreateDepthResources();
    void DestroyDepthResources();
    bool CreateRenderPassAndFramebuffers();
    bool CreateFramebuffers();
    bool CreateCommandObjects();
    bool CreateTextureInfrastructure();
    bool Create2DPipeline();
    bool TryUploadProceduralTexture(int32_t slotId, const std::wstring& path, bool isCube, bool isNormalMap);
    int32_t EnsureSolidHelperTexture(int32_t& cachedId, ETextureFormat fmt, uint32_t rgba,
                                     const CVec4f& avg, const wchar_t* debugPath);
    bool RegisterNormalMapRxgb(int32_t slotId, CTextureAbiView* tex, const std::wstring& path);
    void DestroyTextureSlotResources(VkTextureSlot& slot);
    void DestroyMeshResources(VkMeshGpu& mesh);

    struct OffscreenRT {
        VkImage        colorImage = VK_NULL_HANDLE;
        VkDeviceMemory colorMem = VK_NULL_HANDLE;
        VkImageView    colorView = VK_NULL_HANDLE;
        VkImage        depthImage = VK_NULL_HANDLE;
        VkDeviceMemory depthMem = VK_NULL_HANDLE;
        VkImageView    depthView = VK_NULL_HANDLE;
        VkFramebuffer  framebuffer = VK_NULL_HANDLE;
        uint32_t       width = 0;
        uint32_t       height = 0;
        bool           hasDepth = false;
    };
    void ComputeCameraViewport(const CCameraAbiView* cam, int32_t& outX, int32_t& outY,
                               uint32_t& outW, uint32_t& outH) const noexcept;
    void CaptureSceneCopyRect(VkCommandBuffer cmd, int32_t vx, int32_t vy, uint32_t vw, uint32_t vh);
    bool CreateOffscreenRT(OffscreenRT& rt, uint32_t w, uint32_t h,
                           VkImageUsageFlags colorUsage, bool withDepthAndFb);
    void DestroyOffscreenRT(OffscreenRT& rt);
    bool CreateSceneOffscreenTargets();
    void DestroySceneOffscreenTargets();
    void UpdateSceneCopyDescSet();
    void UpdateOutlineDescSets();
    void BeginMainPassIfNeeded();
    void EndMainPassIfNeeded();
    void Flush2D(VkCommandBuffer cmd);
    void RenderScene3D(VkCommandBuffer cmd, const CCameraAbiView* cam);
    void RenderOutlines3D(VkCommandBuffer cmd, const CCameraAbiView* cam);
    void RenderEffects3D(VkCommandBuffer cmd, const CCameraAbiView* cam);
    bool BuildModelDrawCmd(const CSceneEntityAbiView& ent, Draw3DMeshCmd& outCmd) const;
    const int32_t* ResolveDrawBoneMapping(const Draw3DMeshCmd& draw, uint32_t& outNumModelBones);
    void AppendEffectBatch(uint32_t firstVertex, uint32_t vertexCount, const MaterialPhaseInfo& matInfo,
                           int32_t overrideTexIndex = -1, int32_t effectLayer = 0, float fDepth = 0.0f,
                           bool isGroundSprite = false);
    void QueueEffectQuad3D(const VertexEffect3D v[4], ResHandle hMaterial, float paramTime = 0.0f,
                           int32_t overrideTexIndex = -1, int32_t effectLayer = 0, float fDepth = 0.0f,
                           bool isGroundSprite = false);
    void QueueEffectTri3D(const VertexEffect3D v[3], ResHandle hMaterial, float paramTime = 0.0f,
                          int32_t overrideTexIndex = -1, int32_t effectLayer = 0, float fDepth = 0.0f,
                          bool isGroundSprite = false);
    void AddBillboard3D(const SBillboardAbiView& bb, const CCameraAbiView* cam);
    void AddBeam3D(const SBeamAbiView& beam, const CCameraAbiView* cam);
    void AddGroundSprite3D(const CSceneEntityAbiView& ent, const CCameraAbiView* cam);
    static VkBlendFactor ToVkBlendFactor(uint8_t k2Blend) noexcept;
    static VkCullModeFlags ToVkCullMode(uint8_t k2Cull, bool noCull) noexcept;
    enum class VertexLayoutKind : uint8_t {
        Mesh3D = 0,
        Terrain = 1,
        Water = 2,
        Cliff = 3,
        Foliage = 4,
    };
    struct TerrainSamplerOverrides {
        int32_t diff0 = -1;
        int32_t norm0 = -1;
        int32_t norm0Spec = -1;
        int32_t diff1 = -1;
        int32_t norm1 = -1;
        int32_t norm1Spec = -1;
        int32_t alpha = -1;
        int32_t waterFlowmap = -1;
        int32_t terrainDiff0 = -1;
        int32_t terrainNorm0 = -1;
        int32_t terrainNorm0Spec = -1;
        int32_t terrainDiff1 = -1;
        int32_t terrainNorm1 = -1;
        int32_t terrainNorm1Spec = -1;
    };
    VkDescriptorSet GetMeshTexDescriptorSet(const VkCompiledShader* psSh,
                                            const MaterialPhaseInfo* matInfo,
                                            int32_t overrideDiffIdx,
                                            int32_t norm0Index = -1,
                                            int32_t norm1Index = -1,
                                            const TerrainSamplerOverrides* terrainOv = nullptr);
    VkPipeline      GetOrCreateMeshPipeline(const VkCompiledShader* vsSh, const VkCompiledShader* psSh,
                                            bool skinned, bool depthTest, bool depthWrite,
                                            bool blendEnable, uint8_t srcBlend, uint8_t dstBlend,
                                            bool colorWrite = true, uint8_t cullMode = K2_CULL_NONE,
                                            VertexLayoutKind vtxLayout = VertexLayoutKind::Mesh3D,
                                            uint8_t polyMode = 0);
    bool            CreateStaticBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                                       VkBuffer& outBuf, VkDeviceMemory& outMem) const;
    bool            CreateOrUpdateRawTexture2D(int32_t& slotId, uint32_t w, uint32_t h,
                                               ETextureFormat fmt, VkFormat vkFmt,
                                               const void* data, size_t byteSize,
                                               const CVec4f& avg, const wchar_t* debugPath);
    VkPipeline      GetOrCreateEffectPipeline(bool blendEnable, uint8_t srcBlend, uint8_t dstBlend,
                                              bool depthTest, bool depthWrite, uint8_t cullMode,
                                              uint8_t polyMode = 0);
    struct DebugRenderFlags {
        bool wireframe = false;
        bool foliageWireframe = false;
        bool points = false;
        bool drawBones = false;
        bool drawBoneNames = false;
        bool hideTerrain = false;
        bool hideWater = false;
        bool terrainShowNormals = false;
        bool terrainCliffs = true;
        bool terrainLayer1 = true;
        bool terrainLayer2 = true;
        bool terrainShowGrid = false;
        bool drawParticleSystems = true;
        bool lighting = true;
        bool showNormals = false;
        bool drawMeshNames = false;
        bool drawModelBounds = false;
        int  texturesMode = 0; // 1=no diffuse, 2=no normals, 3=neither, 4=size hint
        bool sky = true;
    };
    void RefreshDebugRenderFlags();
    const DebugRenderFlags& DebugFlags() const noexcept { return m_debug; }
    uint8_t ActivePolyMode(bool isFoliage = false) const noexcept {
        if (m_debug.points) return 2;
        if (m_debug.wireframe || (isFoliage && m_debug.foliageWireframe)) return 1;
        return 0;
    }
    int32_t EnsureSizeHintTextureForSlot(int32_t texIndex);
    void DrawDebugText2D(float x, float y, const char* text, const CVec4f& color, float scale = 1.0f);
    void DrawDebugWorldBox(const CCameraAbiView* cam, const float bounds6[6], const float* worldMat16, const CVec4f& col);
    struct CustomUniformParam {
        std::string name;
        float       values[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        uint8_t     dims = 1;
    };
    struct SceneLightingParams {
        CVec3f sunDir{0.57735f, 0.57735f, 0.57735f};
        CVec3f ambient{0.35f, 0.35f, 0.40f};
        CVec3f sunColor{0.95f, 0.90f, 0.85f};
        float  specLevel = 1.0f;
        float  glossiness = 16.0f;
        float  reflect = 1.0f;
        float  diffuseColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float  teamColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        bool   lightingEnabled = true;
        const std::vector<CustomUniformParam>* customParams = nullptr;
    };
    void WriteMeshUniforms(const VkCompiledShader* sh, const CCameraAbiView* cam,
                           const float modelMat[16], const CVec4f& color, uint8_t* dst,
                           const float* vBones64 = nullptr, uint32_t numBones = 0,
                           const SceneLightingParams* lighting = nullptr) const;

    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                      VkBuffer& outBuf, VkDeviceMemory& outMem) const;
    bool SubmitImmediate(const std::function<void(VkCommandBuffer)>& record) const;
    static void TransitionImageLayout(VkCommandBuffer cmd, VkImage image,
                                      VkImageLayout oldLayout, VkImageLayout newLayout,
                                      uint32_t layers = 1, uint32_t mips = 1);

    int32_t AcquireFreeTextureSlot(ETextureType type, ETextureFormat fmt);
    void    UpdateSlotDescriptor(VkTextureSlot& slot);
    VkDescriptorSet Resolve2dTexDesc(int32_t idx, uint32_t samplerMode, uint32_t& outMaxDim);
    bool    UploadBitmapFaces(int32_t slotId, const CBitmapAbiView* faces, uint32_t faceCount, bool isCube);
    bool    UploadRawPixels(int32_t slotId, uint32_t w, uint32_t h, uint32_t layers, bool isCube,
                            VkFormat vkFmt, const void* data, size_t byteSize, const CVec4f& avg);
    bool    UploadFowPixelsAsync(uint32_t w, uint32_t h, const void* data, size_t byteSize, const CVec4f& avg);
    bool    UploadRawPixelsWithMips(int32_t slotId, uint32_t w, uint32_t h, uint32_t layers, uint32_t mipLevels,
                                    bool isCube, VkFormat vkFmt, const void* data, size_t byteSize,
                                    const VkBufferImageCopy* regions, uint32_t regionCount, const CVec4f& avg,
                                    uint32_t depth = 1);
    void    Append2dBatch(uint32_t vertCount, int32_t texIndex, int32_t maskTexIndex, int32_t flags, bool isLine);
    VkFormat FindDepthFormat() const;

    void EnumerateDisplayAndAAModes();
    uint32_t FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const;
    static VkFormat ToVkFormat(ETextureFormat fmt);

    HINSTANCE m_hInstance = nullptr;
    WNDPROC   m_wndProc = nullptr;
    HWND      m_hWnd = nullptr;
    std::unordered_map<ResHandle, HCURSOR> m_cursorCache;
    HCURSOR   m_activeHCursor = nullptr;
    bool      m_fullscreen = false;
    bool      m_displayModeChanged = false;

    VkInstance                 m_instance = VK_NULL_HANDLE;
    VkPhysicalDevice           m_physDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties m_physProps{};
    bool                       m_supportsBC = false;
    bool                       m_supportsAnisotropy = false;
    bool                       m_supportsFillModeNonSolid = false;
    VkDevice                   m_device = VK_NULL_HANDLE;
    VkQueue                    m_graphicsQueue = VK_NULL_HANDLE;
    VkQueue                    m_presentQueue = VK_NULL_HANDLE;
    uint32_t                   m_graphicsFamily = UINT32_MAX;
    uint32_t                   m_presentFamily = UINT32_MAX;

    VkSurfaceKHR               m_surface = VK_NULL_HANDLE;
    VkSwapchainKHR             m_swapchain = VK_NULL_HANDLE;
    VkFormat                   m_swapFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkFormat                   m_depthFormat = VK_FORMAT_D32_SFLOAT;
    VkExtent2D                 m_swapExtent{1280, 720};
    int32_t                    m_swapInterval = 0;
    VkPhysicalDeviceMemoryProperties m_memProps{};
    std::vector<VkImage>       m_swapImages;
    std::vector<VkImageView>   m_swapViews;
    std::vector<VkFramebuffer> m_swapFramebuffers;

    VkImage                    m_depthImage = VK_NULL_HANDLE;
    VkDeviceMemory             m_depthMemory = VK_NULL_HANDLE;
    VkImageView                m_depthView = VK_NULL_HANDLE;

    VkRenderPass               m_renderPass = VK_NULL_HANDLE;
    VkRenderPass               m_renderPassLoad = VK_NULL_HANDLE;
    VkRenderPass               m_offscreenRenderPass = VK_NULL_HANDLE;
    VkCommandPool              m_cmdPool = VK_NULL_HANDLE;

    OffscreenRT m_sceneCopyRT{};
    OffscreenRT m_waterDistortionRT{};
    OffscreenRT m_reflectionRT{};
    OffscreenRT m_outlineRtA{};
    OffscreenRT m_outlineRtB{};
    uint32_t    m_rtViewsGeneration = 1;
    bool        m_frameCleared = false;
    bool        m_sceneCopyCapturedInScene = false;
    VkDescriptorSet m_sceneCopyDescSet = VK_NULL_HANDLE;
    VkDescriptorSet m_outlineDescSetA = VK_NULL_HANDLE;
    VkDescriptorSet m_outlineDescSetB = VK_NULL_HANDLE;

    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr uint32_t kMaxTexDescriptors = 8192;
    static constexpr uint32_t kMaxMeshSamplers = 16;
    static constexpr uint32_t kMax2DVertsPerFrame = 0x20000;
    static constexpr uint32_t kMaxEffect3DVertsPerFrame = 0x40000;
    static constexpr uint32_t kMax3DDrawsPerFrame = 16384;
    static constexpr uint32_t kMaxGpuBones = 72;

    std::array<VkCommandBuffer, kMaxFramesInFlight> m_cmdBuffers{};
    std::array<VkSemaphore, kMaxFramesInFlight>     m_imageAvailable{};
    std::array<VkSemaphore, kMaxFramesInFlight>     m_renderFinished{};
    std::array<VkFence, kMaxFramesInFlight>         m_inFlight{};
    uint32_t                 m_frameIndex = 0;
    uint32_t                 m_currentImageIndex = 0;
    bool                     m_frameActive = false;
    bool                     m_mainPassActive = false;

    size_t   m_flushedVertIdx = 0;
    size_t   m_flushedBatchIdx = 0;
    uint32_t m_frameVbVertexCursor = 0;
    uint32_t m_frameEffectVbCursor = 0;
    uint32_t m_frameUbo3DCursor = 0;

    VkSampler             m_linearSampler = VK_NULL_HANDLE;
    VkSampler             m_repeatSampler = VK_NULL_HANDLE;
    VkSampler             m_volumeSampler = VK_NULL_HANDLE;
    std::array<VkSampler, 8> m_gui2dSamplers{}; // bit0: wrapU(0x20), bit1: wrapV(0x40), bit2: noMip(0x100)
    VkDescriptorSetLayout m_texSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool      m_texDescPool = VK_NULL_HANDLE;
    VkDescriptorPool      m_gui2dDescPool = VK_NULL_HANDLE;
    struct Gui2dDescEntry {
        VkDescriptorSet descSet = VK_NULL_HANDLE;
        VkImageView     view = VK_NULL_HANDLE;
        uint64_t        viewGen = 0;
    };
    std::unordered_map<uint64_t, Gui2dDescEntry> m_gui2dDescCache;
    VkImage               m_defaultWhiteImage = VK_NULL_HANDLE;
    VkDeviceMemory        m_defaultWhiteMemory = VK_NULL_HANDLE;
    VkImageView           m_defaultWhiteView = VK_NULL_HANDLE;
    VkDescriptorSet       m_defaultWhiteDescSet = VK_NULL_HANDLE;
    VkImage               m_defaultBlackImage = VK_NULL_HANDLE;
    VkDeviceMemory        m_defaultBlackMemory = VK_NULL_HANDLE;
    VkImageView           m_defaultBlackView = VK_NULL_HANDLE;
    VkImage               m_defaultBlackCubeImage = VK_NULL_HANDLE;
    VkDeviceMemory        m_defaultBlackCubeMemory = VK_NULL_HANDLE;
    VkImageView           m_defaultBlackCubeView = VK_NULL_HANDLE;
    VkImage               m_defaultVolumeImage = VK_NULL_HANDLE;
    VkDeviceMemory        m_defaultVolumeMemory = VK_NULL_HANDLE;
    VkImageView           m_defaultVolumeView = VK_NULL_HANDLE;
    VkDescriptorSet       m_defaultVolumeDescSet = VK_NULL_HANDLE;

    VkPipelineLayout             m_pipeline2DLayout = VK_NULL_HANDLE;
    VkPipeline                   m_pipeline2DTri = VK_NULL_HANDLE;
    std::array<VkPipeline, 4>    m_pipeline2DTriVariants{}; // 0=alpha, 1=add, 2=mult, 3=fog
    VkPipeline                   m_pipeline2DLine = VK_NULL_HANDLE;
    VkBuffer              m_vb2D = VK_NULL_HANDLE;
    VkDeviceMemory        m_vb2DMemory = VK_NULL_HANDLE;
    Vertex2D*             m_vb2DMapped = nullptr;

    VkDescriptorSetLayout m_ubo3DLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_meshTexLayout = VK_NULL_HANDLE;
    VkDescriptorPool      m_meshDescPool = VK_NULL_HANDLE;
    VkDescriptorSet       m_ubo3DDescSet = VK_NULL_HANDLE;
    VkDescriptorSet       m_defaultMeshTexSet = VK_NULL_HANDLE;
    VkPipelineLayout      m_pipeline3DLayout = VK_NULL_HANDLE;
    VkPipeline            m_pipeline3DMesh = VK_NULL_HANDLE;
    VkPipeline            m_pipeline3DMeshSkinned = VK_NULL_HANDLE;
    struct MeshPipelineKey {
        int32_t  vsId = -1;
        int32_t  psId = -1;
        uint64_t stateBits = 0;
        bool operator==(const MeshPipelineKey& o) const noexcept {
            return vsId == o.vsId && psId == o.psId && stateBits == o.stateBits;
        }
    };
    struct MeshPipelineKeyHash {
        size_t operator()(const MeshPipelineKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.vsId)) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(k.psId)) << 32);
            h ^= k.stateBits * 0x9e3779b97f4a7c15ull;
            return static_cast<size_t>(h ^ (h >> 30));
        }
    };
    std::unordered_map<MeshPipelineKey, VkPipeline, MeshPipelineKeyHash> m_meshPipelines;
    VkPipelineLayout      m_pipeline3DEffectLayout = VK_NULL_HANDLE;
    VkShaderModule        m_effectVsMod = VK_NULL_HANDLE;
    VkShaderModule        m_effectPsMod = VK_NULL_HANDLE;
    std::unordered_map<uint64_t, VkPipeline> m_effectPipelines;
    VkCompiledShader      m_outlineMeshVs{};
    VkCompiledShader      m_outlineMeshSkinnedVs{};
    VkCompiledShader      m_outlineMeshPs{};
    VkCompiledShader      m_outlineMeshTexkillPs{};
    VkPipelineLayout      m_outlinePostLayout = VK_NULL_HANDLE;
    VkPipeline            m_outlinePostDilationPipe = VK_NULL_HANDLE;
    VkPipeline            m_outlinePostCompositePipe = VK_NULL_HANDLE;
    VkBuffer              m_vbEffect3D = VK_NULL_HANDLE;
    VkDeviceMemory        m_vbEffect3DMemory = VK_NULL_HANDLE;
    VertexEffect3D*       m_vbEffect3DMapped = nullptr;
    VkBuffer              m_ubo3DBuffer = VK_NULL_HANDLE;
    VkDeviceMemory        m_ubo3DMemory = VK_NULL_HANDLE;
    uint8_t*              m_ubo3DMapped = nullptr;
    uint32_t              m_ubo3DSliceBytes = 5120;

    VkShaderCompiler*     m_shaders = nullptr;
    int32_t               m_meshVsIdx = -1;
    int32_t               m_meshSkinnedVsIdx = -1;
    int32_t               m_meshPsIdx = -1;
    int32_t               m_meshTexkillPsIdx = -1;
    int32_t               m_meshLitPsIdx = -1;
    int32_t               m_meshLitTexkillPsIdx = -1;
    int32_t               m_meshFowVsIdx = -1;
    int32_t               m_meshFowSkinnedVsIdx = -1;
    int32_t               m_meshFowPsIdx = -1;
    int32_t               m_meshFowTexkillPsIdx = -1;
    int32_t               m_meshFowLitPsIdx = -1;
    int32_t               m_meshFowLitTexkillPsIdx = -1;
    VkShaderModule        m_meshVsMod = VK_NULL_HANDLE;
    VkShaderModule        m_meshSkinnedVsMod = VK_NULL_HANDLE;
    VkShaderModule        m_meshPsMod = VK_NULL_HANDLE;
    VkShaderModule        m_meshTexkillPsMod = VK_NULL_HANDLE;
    VkShaderModule        m_meshLitPsMod = VK_NULL_HANDLE;
    VkShaderModule        m_meshLitTexkillPsMod = VK_NULL_HANDLE;
    bool                  m_ownsFallbackMeshVs = false;
    bool                  m_ownsFallbackMeshPs = false;
    std::vector<uint32_t> m_fallbackMeshVsSpirv;
    std::vector<uint32_t> m_fallbackMeshPsSpirv;

    std::string m_adapterDesc = "Vulkan Physical Device";
    struct ModeDesc {
        std::wstring name;
        int32_t w, h, bpp, hz;
    };
    struct AADesc {
        std::wstring name;
        int32_t samples, quality;
    };
    std::vector<ModeDesc> m_modes;
    std::vector<AADesc>   m_aaModes;
    ModeDesc              m_curMode{L"1280x720x32", 1280, 720, 32, 60};
    AADesc                m_curAA{L"None", 1, 0};

    std::vector<VkTextureSlot>                m_textures;
    std::vector<int32_t>                      m_freeTexSlots;
    std::unordered_map<std::wstring, int32_t> m_texPathCache;
    std::vector<VkModelSlot>                  m_models;
    std::vector<int32_t>                      m_freeModelSlots;
    std::unordered_map<const CIModelAbiView*, int32_t> m_modelMap;
    struct BoneMapCacheEntry {
        const void*          model = nullptr;
        const void*          skelModel = nullptr;
        std::vector<int32_t> mapping;
    };
    std::unordered_map<uint64_t, BoneMapCacheEntry> m_customBoneMapCache;
    struct MeshTexComboKey {
        int32_t                                psId = -1;
        std::array<int32_t, kMaxMeshSamplers>  texIds{{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};
        bool operator==(const MeshTexComboKey& o) const noexcept {
            return psId == o.psId && texIds == o.texIds;
        }
    };
    struct MeshTexComboKeyHash {
        size_t operator()(const MeshTexComboKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.psId)) + 0x9e3779b97f4a7c15ull;
            for (int32_t id : k.texIds) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(id)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            }
            return static_cast<size_t>(h);
        }
    };
    struct MeshTexComboEntry {
        std::array<VkImageView, kMaxMeshSamplers> views{};
        std::array<uint64_t, kMaxMeshSamplers>    viewGens{};
        VkDescriptorSet                           descSet = VK_NULL_HANDLE;
    };
    std::unordered_map<MeshTexComboKey, MeshTexComboEntry, MeshTexComboKeyHash> m_meshTexComboCache;
    VkTextureArchive                          m_texArchive;
    bool                                      m_textureArchiveOpen = false;
    int32_t                                   m_fowTexIndex = -1;
    std::vector<uint8_t>                      m_fowPrevAlpha;
    std::vector<uint8_t>                      m_fowCurrAlpha;
    uint32_t                                  m_fowMapW = 0;
    uint32_t                                  m_fowMapH = 0;
    bool                                      m_fowHasMap = false;
    bool                                      m_fowActive = false;
    float                                     m_fowClear = 1.0f;
    uint64_t                                  m_fowGeneration = 0;
    uint64_t                                  m_fowUploadedGen = 0;
    bool                                      m_fowUploadedTex = false;
    bool                                      m_fowUploadedBlur = false;
    float                                     m_fowUploadedLerp = -1.0f;
    float                                     m_fowUploadedClear = -1.0f;
    bool                                      m_fowImageInitialized = false;
    bool                                      m_fowDeferredUpload = false;
    bool                                      m_fowDeferredClear = false;
    bool                                      m_fowDeferredBlur = false;
    float                                     m_fowDeferredLerp = 1.0f;
    struct FowStagingSlot {
        VkBuffer       buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void*          mapped = nullptr;
        VkDeviceSize   capacity = 0;
    };
    std::array<FowStagingSlot, kMaxFramesInFlight> m_fowStaging{};
    std::vector<uint8_t>                      m_fowWorkBase;
    std::vector<uint8_t>                      m_fowWorkSmoothA;
    std::vector<uint8_t>                      m_fowWorkSmoothB;
    std::vector<uint8_t>                      m_fowWorkRgba;
    int32_t                                   m_transBlackTexId = -1;
    int32_t                                   m_flatNormalRxgbTexId = -1;
    int32_t                                   m_flatBlackTexId = -1;
    std::array<int32_t, 5>                    m_sizeHintTexIds{{-1, -1, -1, -1, -1}};
    DebugRenderFlags                          m_debug{};
    const CDynamicTexture*                    m_boundRT = nullptr;
    VkTerrainSystem                           m_terrain;
};

} // namespace hon_vk
