#pragma once

#include "sviddriver_x64.h"
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace hon_vk {

enum class EffectShaderKind : uint8_t {
    Standard = 0,
    RevealSeparate,
    RevealDiffuse,
    Fire,
    FireTrail,
    Overlay,
    OverlayReveal,
    Volume,
    Refract,
    RefractScroll,
    Water,
    Effect3D,
};

struct MaterialSamplerSlot {
    std::string nameLower;
    int32_t     texIndex = -1;
    int32_t     texIndex2 = -1;
};

struct MaterialPhaseInfo {
    bool             valid = false;
    int32_t          srcBlend = K2_BLEND_SRC_ALPHA;
    int32_t          dstBlend = K2_BLEND_ONE_MINUS_SRC_ALPHA;
    int32_t          cullMode = K2_CULL_BACK;
    int32_t          depthBias = 0;
    int32_t          layer = 0;
    int32_t          flags = 0;
    bool             depthSlopeBias = false;
    bool             alphaTest = false;
    bool             isLitEffect = false;
    int32_t          diffuseTexIndex = -1;
    int32_t          revealTexIndex = -1;
    int32_t          normalTexIndex = -1;
    int32_t          normalSpecTexIndex = -1;
    float            specularLevel = 1.0f;
    float            glossiness = 16.0f;
    float            reflect = 1.0f;
    float            diffuseColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    std::wstring     vsName;
    std::wstring     psName;
    std::vector<MaterialSamplerSlot> samplers;
    EffectShaderKind effectShader = EffectShaderKind::Standard;
    float            borderSharpness = 4.0f;
    float            uvScroll[2] = {0.0f, 0.0f};
    float            uvScale[2] = {1.0f, 1.0f};

    const MaterialSamplerSlot* FindSampler(const char* name) const noexcept {
        if (!name) return nullptr;
        for (const auto& s : samplers) {
            if (s.nameLower == name) return &s;
        }
        return nullptr;
    }
};

class K2Bridge {
public:
    bool Init();
    void InitConsole();
    void ShutdownConsole();
    void AssignWString(K2WString* dst, const wchar_t* src) const;
    std::wstring ReadWString(const K2WString& s) const;
    void LogInfo(const wchar_t* msg) const;
    void LogWarning(const wchar_t* msg) const;
    void SetSystemWindowHandle(void* hwnd) const;
    bool GetCursorBitmapInfo(ResHandle hCursor, const uint8_t*& outPixels,
                             int32_t& outW, int32_t& outH, int32_t& outBmpType,
                             int32_t& outHotX, int32_t& outHotY) const;

    std::wstring SanitizePath(const K2WString& filename, bool resolveCwd = true) const;
    bool  TextureAssetExists(const K2WString& filename, int flags = 0) const;
    bool  LoadBitmapFromK2(const K2WString& filename, CBitmapAbiView* outBmp, bool monoAsAlpha = false) const;
    void  FreeBitmapFromK2(CBitmapAbiView* bmp) const;
    void*   GetSceneManager() const;
    bool    GetEntityLighting(CVec3f& outSunDir, CVec3f& outAmbient, CVec3f& outSunColor) const;
    int32_t ResolveTextureIndex(ResHandle hTexture) const;
    void    ResolveTexturePair(ResHandle hTexture, int32_t& outIndex, int32_t& outIndex2) const;
    bool    ResolveMaterialPhaseInfo(ResHandle hMaterial, int phase, MaterialPhaseInfo& outInfo, float paramTime = 0.0f) const;
    uint32_t GetMaterialNumPasses(ResHandle hMaterial, int phase) const;
    bool    ResolveMaterialPhasePass(ResHandle hMaterial, int phase, uint32_t passIdx, MaterialPhaseInfo& outInfo, float paramTime = 0.0f) const;
    bool    QueryMaterialParameter(ResHandle hMaterial, const char* paramName, float paramTime, float outVec4[4], int& outDims) const;
    ResHandle GetMeshMaterialHandle(CIModelAbiView* modelData, uint32_t hSkin, uint32_t meshIdx) const;
    CModelAbiView* ResolveModel(ResHandle hModel) const;
    uint32_t       GetK2ModelMeshCount(const CIModelAbiView* modelData) const;
    CMeshAbiView*  GetK2ModelMesh(CIModelAbiView* modelData, uint32_t idx) const;
    uint32_t       GetK2ModelNumBones(const CIModelAbiView* modelData) const;
    const int32_t* GetK2ModelBoneMapping(const CIModelAbiView* modelData) const;
    const CIModelAbiView* GetSkeletonModelData(const void* skeleton) const;
    bool           BuildBoneNameMapping(const CIModelAbiView* modelData,
                                        const CIModelAbiView* skelModelData,
                                        std::vector<int32_t>& outMapping) const;
    bool           GetK2ModelBoneInfo(const CIModelAbiView* modelData, uint32_t boneIdx,
                                      std::wstring& outName, int32_t& outParent) const;
    bool           GetModelBounds(const CIModelAbiView* modelData, float outBounds6[6]) const;
    void    FreeWString(K2WString* dst) const;
    bool    AppendWStringToK2Vector(K2Vector<K2WString>& vec, const wchar_t* src) const;

    int   GetCvarInt(const char* mangledExport, int fallback) const;
    bool  GetCvarBool(const char* mangledExport, bool fallback) const;
    float GetCvarFloat(const char* mangledExport, float fallback) const;
    bool  GetCvarUIntArray2(const char* mangledExport, uint32_t& outA, uint32_t& outB) const;

    void  RegisterEngineCvars() const;
    int   GetNamedCvarInt(const wchar_t* name, int fallback) const;
    bool  GetNamedCvarBool(const wchar_t* name, bool fallback) const;
    float GetNamedCvarFloat(const wchar_t* name, float fallback) const;
    bool  SetCvarUIntArray2(const char* mangledExport, uint32_t a, uint32_t b) const;

    struct WorldInfo {
        float    tileSize = 64.0f;
        int32_t  tileWidth = 0;
        int32_t  gridWidth = 0;
        int32_t  tileHeight = 0;
        int32_t  gridHeight = 0;
        float    textureScale = 4.0f;
        int32_t  texelDensity = 4;
        void*    heightMap = nullptr;
        void*    normalMap = nullptr;
        void*    tangentMap = nullptr;
        void*    colorMap = nullptr;
        void*    materialList = nullptr;
        void*    textureList = nullptr;
        void*    tileMaterialMap = nullptr;
        void*    tileFoliageMap = nullptr;
        void*    tileSplitMap = nullptr;
        void*    vertexFoliageMap = nullptr;
        void*    entityList = nullptr;
        void*    tileCliffMap = nullptr;
        void*    waterMap = nullptr;
    };

    bool      GetTerrainLighting(CVec3f& outAmbient, CVec3f& outSunColor) const;
    float     GetFoliageDrawDistance() const;
    bool      IsSceneAABBVisible(const float bounds6[6]) const;
    ResHandle RegisterResource(const wchar_t* path, uint32_t type, uint32_t flags = 0) const;
    void      PrecacheModelSkin(ResHandle hModel, uint32_t hSkin = 0xffffffffu) const;
    bool      ResolveTextureSlotIndices(ResHandle hTexture, int32_t& outIdx0, int32_t& outIdx1) const;

    bool      QueryWorldInfo(const CWorld* world, WorldInfo& out) const;
    bool      IsWorldTileVisible(const CWorld* world, int32_t tx, int32_t ty, int32_t layer) const;
    bool      GetWorldRegion(const CWorld* world, int32_t comp, int32_t rect4[4], void* dst, int32_t pitch = 0) const;
    float     GetWorldTerrainHeight(const CWorld* world, float x, float y) const;
    float     GetHeightGridPoint(void* hmap, int32_t gx, int32_t gy) const;
    CVec3f    GetVertexNormal(void* nmap, int32_t gx, int32_t gy) const;
    CVec3f    GetVertexTangent(void* tmap, int32_t gx, int32_t gy) const;
    uint32_t  GetVertexColorRGBA(void* cmap, int32_t gx, int32_t gy) const;
    ResHandle GetMaterialListHandle(void* mlist, uint32_t id) const;
    ResHandle GetTextureListHandle(void* tlist, uint32_t id) const;
    uint32_t  GetTileMaterialID(void* tmmap, int32_t tx, int32_t ty, int32_t layer) const;
    uint32_t  GetTileDiffuseTextureID(void* tmmap, int32_t tx, int32_t ty, int32_t layer) const;
    uint32_t  GetTileNormalmapTextureID(void* tmmap, int32_t tx, int32_t ty, int32_t layer) const;
    int32_t   GetTileSplit(void* tsmap, int32_t tx, int32_t ty) const;
    uint8_t   GetTileCliff(void* tcmap, int32_t tx, int32_t ty) const;
    void      CollectWorldEntities(void* entList, std::vector<const void*>& outEnts) const;

    bool           WaterIsTileVisible(void* wmap, int32_t tx, int32_t ty) const;
    uint32_t       WaterGetMaterialID(void* wmap, int32_t tx, int32_t ty) const;
    uint8_t        WaterGetTileSplit(void* wmap, int32_t tx, int32_t ty) const;
    uint32_t       WaterGetAlphaFlowmapRGBA(void* wmap, int32_t gx, int32_t gy) const;
    const uint8_t* WaterGetAlphaFlowmapBuffer(void* wmap) const;
    float          WaterGetHeight(void* wmap, int32_t gx, int32_t gy) const;
    CVec3f         WaterGetNormal(void* wmap, int32_t gx, int32_t gy) const;
    CVec3f         WaterGetTangent(void* wmap, int32_t gx, int32_t gy) const;

    uint32_t FoliageGetTileTextureID(void* tfmap, int32_t tx, int32_t ty, int32_t layer) const;
    uint8_t  FoliageGetNumCrossQuads(void* tfmap, int32_t tx, int32_t ty, int32_t layer) const;
    uint8_t  FoliageGetFlags(void* tfmap, int32_t tx, int32_t ty, int32_t layer) const;
    float    FoliageGetDensity(void* vfmap, int32_t gx, int32_t gy, int32_t layer) const;
    CVec3f   FoliageGetSize(void* vfmap, int32_t gx, int32_t gy, int32_t layer) const;
    CVec3f   FoliageGetVariance(void* vfmap, int32_t gx, int32_t gy, int32_t layer) const;

private:
    void WriteLogLine(const wchar_t* prefix, const wchar_t* msg, bool isWarning) const;
    bool ParsePhasePtr(const uint8_t* phaseBytes, MaterialPhaseInfo& outInfo) const;
    void* FindCvarCached(const wchar_t* name) const;
    const uint8_t* FindExportCached(const char* mangledExport) const;

    bool               m_consoleInitialized = false;
    bool               m_ownsConsole = false;
    mutable std::FILE* m_logFile = nullptr;
    mutable std::mutex m_logMutex;
    HMODULE            m_hK2 = nullptr;

    using FnHeapMalloc = void* (*)(void* heapMgr, size_t size);
    using FnHeapFree   = void  (*)(void* heapMgr, void* ptr);
    using FnBitmapCtor = void  (*)(CBitmapAbiView*);
    using FnBitmapDtor = void  (*)(CBitmapAbiView*);
    using FnBitmapLoad   = bool  (*)(CBitmapAbiView*, const K2WString&, bool);
    using FnFileExists   = bool  (*)(void* fileMgr, const K2WString&, int, const K2WString&);
    using FnSanitizePath = K2WString* (*)(void* fileMgr, K2WString* outResult, const K2WString& path, bool resolveCwd);
    using FnGetTexture  = void* (*)(void* resMgr, ResHandle hTexture);
    using FnGetMaterial = void* (*)(void* resMgr, ResHandle hMaterial);
    using FnMatHasPhase = bool  (*)(const void* mat, int phase);
    using FnMatGetPhase = const void* (*)(const void* mat, int phase);
    using FnPhaseGetSamplerIdx = int (*)(const void* phasePtr, const K2WString& name);
    using FnPhaseGetSampler = const void* (*)(const void* phasePtr, int idx);
    using FnPhaseGetMultiPass = const void* (*)(const void* phasePtr, int idx);
    using FnLoadSkinMaterials = void (*)(void* ck2Model, uint32_t hSkin);
    using FnGetModel    = void* (*)(void* resMgr, ResHandle hModel);
    using FnGetNumMesh  = uint32_t (*)(const void* ck2Model);
    using FnGetMesh     = void* (*)(void* ck2Model, uint32_t idx);
    using FnGetBone     = const void* (*)(const void* ck2Model, uint32_t idx);
    using FnSceneVec3Getter = CVec3f* (*)(void* sceneMgr, CVec3f* outRet);
    using FnUpdateSunPos    = void (*)(void* sceneMgr);
    using FnSetWindowHandle = void (*)(void* k2System, void* hwnd);
    using FnGetCursor       = void* (*)(void* resMgr, ResHandle hCursor);
    using FnGetCursorBitmap = void* (*)(void* cursorObj);
    using FnMatGetParam     = const void* (*)(const void* mat, const K2WString& name);
    using FnParamGetFloat   = float (*)(const void* param, float fTime);
    using FnParamGetVec2    = CVec2f* (*)(const void* param, CVec2f* outRet, float fTime);
    using FnParamGetVec3    = CVec3f* (*)(const void* param, CVec3f* outRet, float fTime);
    using FnParamGetVec4    = CVec4f* (*)(const void* param, CVec4f* outRet, float fTime);

    FnHeapMalloc     m_pfnHeapMalloc     = nullptr;
    FnHeapFree       m_pfnHeapFree       = nullptr;
    void**           m_ppMicroHeapMgr    = nullptr;
    FnBitmapCtor     m_pfnBmpCtor        = nullptr;
    FnBitmapDtor     m_pfnBmpDtor        = nullptr;
    FnBitmapLoad     m_pfnBmpLoad        = nullptr;
    void**           m_ppFileManager     = nullptr;
    FnFileExists     m_pfnFileExists     = nullptr;
    FnSanitizePath   m_pfnSanitizePath   = nullptr;
    const K2WString* m_pTsNull           = nullptr;
    void**           m_ppSceneManager    = nullptr;
    void**           m_ppK2System        = nullptr;
    FnSetWindowHandle m_pfnSetWindowHandle = nullptr;
    FnGetCursor       m_pfnGetCursor       = nullptr;
    FnGetCursorBitmap m_pfnGetCursorBitmap = nullptr;
    void**           m_ppResourceManager = nullptr;
    FnGetTexture     m_pfnGetTexture     = nullptr;
    FnGetMaterial    m_pfnGetMaterial    = nullptr;
    FnMatHasPhase    m_pfnMatHasPhase    = nullptr;
    FnMatGetPhase    m_pfnMatGetPhase    = nullptr;
    FnPhaseGetSamplerIdx m_pfnPhaseGetSamplerIdx = nullptr;
    FnPhaseGetSampler m_pfnPhaseGetSampler = nullptr;
    FnPhaseGetMultiPass m_pfnPhaseGetMultiPass = nullptr;
    FnLoadSkinMaterials m_pfnLoadSkinMaterials = nullptr;
    FnGetModel       m_pfnGetModel       = nullptr;
    FnGetNumMesh     m_pfnGetNumMeshes   = nullptr;
    FnGetMesh        m_pfnGetMesh        = nullptr;
    FnGetBone        m_pfnGetBone        = nullptr;
    FnSceneVec3Getter m_pfnGetEntityAmbient = nullptr;
    FnSceneVec3Getter m_pfnGetEntitySun     = nullptr;
    FnUpdateSunPos    m_pfnUpdateSunPos     = nullptr;
    FnMatGetParam     m_pfnMatGetParam      = nullptr;
    FnParamGetFloat   m_pfnParamGetFloat    = nullptr;
    FnParamGetVec2    m_pfnParamGetVec2     = nullptr;
    FnParamGetVec3    m_pfnParamGetVec3     = nullptr;
    FnParamGetVec4    m_pfnParamGetVec4     = nullptr;

    using FnSceneFloatGetter = float (*)(void* sceneMgr);
    using FnSceneAABBVis     = bool (*)(void* sceneMgr, const float* bbox6);
    using FnRegisterRes      = ResHandle (*)(void* resMgr, const K2WString& path, uint32_t type, uint32_t flags);
    using FnPrecacheSkin     = void (*)(void* resMgr, uint32_t hModel, uint32_t hSkin);
    using FnWorldTileVis     = bool (*)(const void* world, int32_t tx, int32_t ty, int32_t layer);
    using FnWorldGetRegion   = bool (*)(const void* world, int32_t comp, int32_t* rect4, void* dst, int32_t pitch);
    using FnWorldTerrH       = float (*)(const void* world, float x, float y);
    using FnHeightGridPt     = float (*)(void* hmap, int32_t gx, int32_t gy);
    using FnGridVec3Ref      = const CVec3f* (*)(void* obj, int32_t gx, int32_t gy);
    using FnGridU32Ref       = const uint32_t* (*)(void* obj, int32_t x, int32_t y);
    using FnListHandle       = uint32_t (*)(void* list, uint32_t id);
    using FnTileLayerU32     = uint32_t (*)(void* obj, int32_t tx, int32_t ty, int32_t layer);
    using FnTileSplit        = int32_t (*)(const void* obj, int32_t tx, int32_t ty);
    using FnTileCliff        = uint8_t (*)(void* obj, int32_t tx, int32_t ty);
    using FnWorldEntGet      = const void* (*)(void* entList, uint32_t hEnt);
    using FnWaterTileVis     = bool (*)(void* wmap, int32_t tx, int32_t ty);
    using FnWaterU8Ref       = const uint8_t* (*)(void* wmap, int32_t tx, int32_t ty);
    using FnWaterFloatRef    = const float* (*)(void* wmap, int32_t gx, int32_t gy);
    using FnWaterBuf         = const uint8_t* (*)(void* wmap);
    using FnFoliageTileU8    = uint8_t (*)(void* obj, int32_t tx, int32_t ty, int32_t layer);
    using FnFoliageDensity   = float (*)(void* obj, int32_t gx, int32_t gy, int32_t layer);
    using FnFoliageVec3Ref   = const CVec3f* (*)(void* obj, int32_t gx, int32_t gy, int32_t layer);

    FnSceneVec3Getter  m_pfnGetTerrainAmbient  = nullptr;
    FnSceneVec3Getter  m_pfnGetTerrainSun      = nullptr;
    FnSceneFloatGetter m_pfnGetFoliageDist     = nullptr;
    FnSceneAABBVis     m_pfnAABBIsVisible      = nullptr;
    FnRegisterRes      m_pfnRegisterResource   = nullptr;
    FnPrecacheSkin     m_pfnPrecacheSkin       = nullptr;
    FnWorldTileVis     m_pfnWorldTileVisible   = nullptr;
    FnWorldGetRegion   m_pfnWorldGetRegion     = nullptr;
    FnWorldTerrH       m_pfnWorldTerrainHeight = nullptr;
    FnHeightGridPt     m_pfnHeightGridPoint    = nullptr;
    FnGridVec3Ref      m_pfnGetVertexNormal    = nullptr;
    FnGridVec3Ref      m_pfnGetVertexTangent   = nullptr;
    FnGridU32Ref       m_pfnGetVertexColor     = nullptr;
    FnListHandle       m_pfnGetMaterialHandle  = nullptr;
    FnListHandle       m_pfnGetTextureHandle   = nullptr;
    FnTileLayerU32     m_pfnGetTileMatID       = nullptr;
    FnTileLayerU32     m_pfnGetTileDiffTexID   = nullptr;
    FnTileLayerU32     m_pfnGetTileNormTexID   = nullptr;
    FnTileSplit        m_pfnGetTileSplit       = nullptr;
    FnTileCliff        m_pfnGetTileCliff       = nullptr;
    FnWorldEntGet      m_pfnGetWorldEntity     = nullptr;
    FnWaterTileVis     m_pfnWaterTileVisible   = nullptr;
    FnGridU32Ref       m_pfnWaterGetMaterial   = nullptr;
    FnWaterU8Ref       m_pfnWaterGetTileSplit  = nullptr;
    FnGridU32Ref       m_pfnWaterGetFlowmap    = nullptr;
    FnWaterBuf         m_pfnWaterGetFlowBuf    = nullptr;
    FnWaterFloatRef    m_pfnWaterGetHeight     = nullptr;
    FnGridVec3Ref      m_pfnWaterGetNormal     = nullptr;
    FnGridVec3Ref      m_pfnWaterGetTangent    = nullptr;
    FnTileLayerU32     m_pfnFoliageTileTexID   = nullptr;
    FnFoliageTileU8    m_pfnFoliageCrossQuads  = nullptr;
    FnFoliageTileU8    m_pfnFoliageFlags       = nullptr;
    FnFoliageDensity   m_pfnFoliageDensity     = nullptr;
    FnFoliageVec3Ref   m_pfnFoliageSize        = nullptr;
    FnFoliageVec3Ref   m_pfnFoliageVariance    = nullptr;

    using FnCvarFind    = void* (*)(const K2WString&);
    using FnCvarGetInt  = int (*)(const void* cvar);
    using FnCvarGetBool = bool (*)(const void* cvar);
    using FnCvarGetFlt  = float (*)(const void* cvar);
    FnCvarFind    m_pfnCvarFind    = nullptr;
    FnCvarGetInt  m_pfnCvarGetInt  = nullptr;
    FnCvarGetBool m_pfnCvarGetBool = nullptr;
    FnCvarGetFlt  m_pfnCvarGetFlt  = nullptr;

    mutable std::unordered_map<std::wstring, void*>          m_cvarPtrCache;
    mutable std::unordered_map<std::string, const uint8_t*>  m_exportAddrCache;
    mutable std::unordered_map<std::string, K2WString>       m_paramNameCache;
};

struct JuvioShaderCompatEntry {
    const char* name;
    const char* kind;
    const char* category;
};

const std::vector<JuvioShaderCompatEntry>& GetJuvioMissingShaderBindings();

} // namespace hon_vk
