#pragma once

#include "sviddriver_x64.h"
#include <cstdio>
#include <mutex>
#include <string>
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
    int32_t          flags = 0;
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
    void    FreeWString(K2WString* dst) const;
    bool    AppendWStringToK2Vector(K2Vector<K2WString>& vec, const wchar_t* src) const;

    int   GetCvarInt(const char* mangledExport, int fallback) const;
    bool  GetCvarBool(const char* mangledExport, bool fallback) const;
    float GetCvarFloat(const char* mangledExport, float fallback) const;
    bool  GetCvarUIntArray2(const char* mangledExport, uint32_t& outA, uint32_t& outB) const;
    bool  SetCvarUIntArray2(const char* mangledExport, uint32_t a, uint32_t b) const;

private:
    void WriteLogLine(const wchar_t* prefix, const wchar_t* msg, bool isWarning) const;
    bool ParsePhasePtr(const uint8_t* phaseBytes, MaterialPhaseInfo& outInfo) const;

    bool               m_consoleInitialized = false;
    bool               m_ownsConsole = false;
    mutable std::FILE* m_logFile = nullptr;
    mutable std::mutex m_logMutex;
    HMODULE            m_hK2 = nullptr;

    using FnHeapMalloc = void* (*)(void* heapMgr, size_t size);
    using FnHeapFree   = void  (*)(void* heapMgr, void* ptr);
    using FnBitmapCtor = void  (*)(CBitmapAbiView*);
    using FnBitmapDtor = void  (*)(CBitmapAbiView*);
    using FnBitmapLoad = bool  (*)(CBitmapAbiView*, const K2WString&, bool);
    using FnFileExists = bool  (*)(void* fileMgr, const K2WString&, int, const K2WString&);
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
    const K2WString* m_pTsNull           = nullptr;
    void**           m_ppSceneManager    = nullptr;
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
};

struct JuvioShaderCompatEntry {
    const char* name;
    const char* kind;
    const char* category;
};

const std::vector<JuvioShaderCompatEntry>& GetJuvioMissingShaderBindings();

} // namespace hon_vk
