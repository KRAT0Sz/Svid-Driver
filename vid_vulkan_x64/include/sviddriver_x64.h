#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstddef>
#include <cstdint>

namespace hon_vk {

using ResHandle = uint32_t;
using uint = uint32_t;

class CBitmap;
class CCamera;
class CModel;
class CWorld;
class CTexture;
class CDynamicTexture;
class CVertexShader;
class CPixelShader;

struct alignas(8) K2WString {
    union {
        wchar_t  inline_buf[8];
        wchar_t* heap_ptr;
    } storage;
    size_t size;
    size_t capacity;

    const wchar_t* c_str() const noexcept {
        return (capacity >= 8 && storage.heap_ptr) ? storage.heap_ptr : storage.inline_buf;
    }
};
static_assert(sizeof(K2WString) == 32);

template <typename T>
struct alignas(8) K2Vector {
    T* first;
    T* last;
    T* end;
};
static_assert(sizeof(K2Vector<void*>) == 24);

// Non-trivial ctors enforce Win64 hidden-sret/pointer ABI matching k2_x64.dll CVid thunks.
struct CVec2f {
    float x;
    float y;
    CVec2f() noexcept : x(0.0f), y(0.0f) {}
    CVec2f(float ix, float iy) noexcept : x(ix), y(iy) {}
};
static_assert(sizeof(CVec2f) == 8);

struct CVec3f {
    float x;
    float y;
    float z;
    CVec3f() noexcept : x(0.0f), y(0.0f), z(0.0f) {}
    CVec3f(float ix, float iy, float iz) noexcept : x(ix), y(iy), z(iz) {}
};
static_assert(sizeof(CVec3f) == 12);

struct CVec4f {
    float x;
    float y;
    float z;
    float w;
    CVec4f() noexcept : x(0.0f), y(0.0f), z(0.0f), w(1.0f) {}
    CVec4f(float ix, float iy, float iz, float iw) noexcept : x(ix), y(iy), z(iz), w(iw) {}
};
static_assert(sizeof(CVec4f) == 16);

enum EBmpType : int32_t {
    BITMAP_NULL = 0,
    BITMAP_ALPHA = 1,
    BITMAP_LUMINANCE_ALPHA = 2,
    BITMAP_RGB = 3,
    BITMAP_RGBA = 4,
    BITMAP_RGBA16F = 8,
    BITMAP_RGBA32F = 16,
    BITMAP_DXT1 = 17,
    BITMAP_DXT2 = 18,
    BITMAP_DXT3 = 19,
    BITMAP_DXT4 = 20,
    BITMAP_DXT5 = 21,
    BITMAP_GRAYSCALE = 22,
};

enum EVidNotifyMessage : int32_t {
    VID_NOTIFY_NEW_WORLD = 1,
    VID_NOTIFY_TERRAIN_COLOR_MODIFIED = 2,
    VID_NOTIFY_TERRAIN_VERTEX_MODIFIED = 3,
    VID_NOTIFY_TERRAIN_SHADER_MODIFIED = 4,
    VID_NOTIFY_TERRAIN_TEXCOORD_MODIFIED = 5,
    VID_NOTIFY_TERRAIN_NORMAL_MODIFIED = 6,
    VID_NOTIFY_TERRAIN_TEXEL_ALPHA_MODIFIED = 7,
    VID_NOTIFY_WORLD_DESTROYED = 8,
    VID_NOTIFY_FOLIAGE_DENSITY_MODIFIED = 9,
    VID_NOTIFY_FOLIAGE_SIZE_MODIFIED = 10,
    VID_NOTIFY_FOLIAGE_TEXTURE_MODIFIED = 11,
    VID_NOTIFY_TEXTURE_FILTERING_SETTINGS_MODIFIED = 12,
    VID_NOTIFY_X11_EVENT = 13,
    VID_NOTIFY_UPDATE_SHADERS = 14,
    VID_NOTIFY_RELOAD_SHADER_CACHE = 15,
    VID_NOTIFY_ADD_CLIFF = 16,
    VID_NOTIFY_REMOVE_CLIFF = 17,
    VID_NOTIFY_REBUILD_CLIFFS = 18,
    VID_NOTIFY_FOG_OF_WAR = 19,
};

enum ETextureFilteringModes : int32_t {
    TEXTUREFILTERING_NONE = 0,
    TEXTUREFILTERING_BILINEAR = 1,
    TEXTUREFILTERING_TRILINEAR = 2,
    TEXTUREFILTERING_ANISOTROPIC2 = 3,
    TEXTUREFILTERING_ANISOTROPIC4 = 4,
    TEXTUREFILTERING_ANISOTROPIC6 = 5,
    TEXTUREFILTERING_ANISOTROPIC8 = 6,
    TEXTUREFILTERING_ANISOTROPIC12 = 7,
    TEXTUREFILTERING_ANISOTROPIC16 = 8,
    TEXTUREFILTERING_ANISOTROPIC32 = 9,
    NUM_TEXTUREFILTERING_MODES = 10,
};

enum ETextureType : int32_t {
    TEXTURE_2D = 0,
    TEXTURE_VOLUME = 1,
    TEXTURE_CUBE = 2,
    TEXTURE_DYNAMIC_RT = 3,
};

enum ETextureFormat : int32_t {
    TEXFMT_INVALID = -1,
    TEXFMT_A8R8G8B8 = 0,
    TEXFMT_A1R5G5B5 = 1,
    TEXFMT_A4R4G4B4 = 2,
    TEXFMT_A8 = 3,
    TEXFMT_A8L8 = 4,
    TEXFMT_R16G16 = 5,
    TEXFMT_U8V8 = 6,
    TEXFMT_U16V16 = 7,
    TEXFMT_R16F = 8,
    TEXFMT_R16G16F = 9,
    TEXFMT_A16R16G16B16F = 10,
    TEXFMT_R32F = 11,
    TEXFMT_R32G32F = 12,
    TEXFMT_A32R32G32B32F = 13,
    TEXFMT_NORMALMAP = 14,
    TEXFMT_NORMALMAP_RXGB = 15,
    TEXFMT_NORMALMAP_S = 16,
};

struct alignas(8) CBitmapAbiView {
    uint8_t* pData;         // +0x00
    int32_t  iSize;         // +0x08
    int32_t  iWidth;        // +0x0c
    int32_t  iHeight;       // +0x10
    int32_t  iBMPType;      // +0x14 (EBmpType)
    int32_t  iRedChannel;   // +0x18
    int32_t  iGreenChannel; // +0x1c
    int32_t  iBlueChannel;  // +0x20
    int32_t  iAlphaChannel; // +0x24
    uint32_t uiFileFlags;   // +0x28
    uint32_t pad_2c;
};
static_assert(sizeof(CBitmapAbiView) == 0x30);
static_assert(offsetof(CBitmapAbiView, pData) == 0x00);
static_assert(offsetof(CBitmapAbiView, iSize) == 0x08);
static_assert(offsetof(CBitmapAbiView, iWidth) == 0x0c);
static_assert(offsetof(CBitmapAbiView, iHeight) == 0x10);
static_assert(offsetof(CBitmapAbiView, iBMPType) == 0x14);
static_assert(offsetof(CBitmapAbiView, iRedChannel) == 0x18);
static_assert(offsetof(CBitmapAbiView, iAlphaChannel) == 0x24);
static_assert(offsetof(CBitmapAbiView, uiFileFlags) == 0x28);

struct alignas(8) CCameraAbiView {
    float    vAxisRight[3];   // +0x00
    float    vAxisForward[3]; // +0x0c
    float    vAxisUp[3];      // +0x18
    float    v3Origin[3];     // +0x24
    float    v3Angles[3];     // +0x30
    float    fX;              // +0x3c
    float    fY;              // +0x40
    float    fWidth;          // +0x44
    float    fHeight;         // +0x48
    float    fFovX;           // +0x4c
    float    fFovY;           // +0x50
    float    fAspect;         // +0x54
    float    fTime;           // +0x58
    int32_t  iFlags;          // +0x5c
    uint8_t  pad_60[0x20];
    float    fZNear;          // +0x80
    float    fZFar;           // +0x84
    float    fOrthoWidth;     // +0x88
    float    fOrthoHeight;    // +0x8c
    uint8_t  pad_90[0x10];
    float    vReflectPlane[4]; // +0xa0 (world reflection plane normal.xyz, dist: dot(n, P) = dist)
    uint8_t  pad_b0[0x0c];
    float    fCropLeft;       // +0xbc (PrepCamera: (newX - oldX) / oldWidth)
    float    fCropTop;        // +0xc0 (PrepCamera: (newY - oldY) / oldHeight)
    float    fCropRightAdd;   // +0xc4 (PrepCamera: (newW - oldW) / oldWidth <= 0)
    float    fCropBottomAdd;  // +0xc8 (PrepCamera: (newH - oldH) / oldHeight <= 0)
    uint8_t  bClipped;        // +0xcc (verified in k2_x64 PrepCamera & vid_d3d9_x64 0x180076513)
    uint8_t  pad_cd[0x6b];
    uint8_t  bReflectSkyBox;  // +0x138
    uint8_t  pad_139[0x07];
    CWorld*  pWorld;          // +0x140
};
static_assert(offsetof(CCameraAbiView, vReflectPlane) == 0xa0);
static_assert(offsetof(CCameraAbiView, fCropLeft) == 0xbc);
static_assert(offsetof(CCameraAbiView, bClipped) == 0xcc);
static_assert(offsetof(CCameraAbiView, vAxisForward) == 0x0c);
static_assert(offsetof(CCameraAbiView, v3Origin) == 0x24);
static_assert(offsetof(CCameraAbiView, fX) == 0x3c);
static_assert(offsetof(CCameraAbiView, fWidth) == 0x44);
static_assert(offsetof(CCameraAbiView, fFovX) == 0x4c);
static_assert(offsetof(CCameraAbiView, fFovY) == 0x50);
static_assert(offsetof(CCameraAbiView, fTime) == 0x58);
static_assert(offsetof(CCameraAbiView, iFlags) == 0x5c);
static_assert(offsetof(CCameraAbiView, fZNear) == 0x80);
static_assert(offsetof(CCameraAbiView, fZFar) == 0x84);
static_assert(offsetof(CCameraAbiView, bReflectSkyBox) == 0x138);
static_assert(offsetof(CCameraAbiView, pWorld) == 0x140);

struct SVidMode {
    K2WString sName;
    int32_t   iWidth;
    int32_t   iHeight;
    int32_t   iBpp;
    int32_t   iRefreshRate;
};
static_assert(sizeof(SVidMode) == 48);
static_assert(offsetof(SVidMode, iWidth) == 0x20);
static_assert(offsetof(SVidMode, iRefreshRate) == 0x2c);

struct SAAMode {
    K2WString sName;
    int32_t   iSamples;
    int32_t   iQuality;
};
static_assert(sizeof(SAAMode) == 40);
static_assert(offsetof(SAAMode, iSamples) == 0x20);

struct STextureInfo {
    uint32_t uiWidth;
    uint32_t uiHeight;
    uint32_t uiDepth;
    uint32_t uiSizeBytes;
};
static_assert(sizeof(STextureInfo) == 16);

struct CTextureAbiView {
    void*          vftable;        // +0x00
    K2WString      sPath;          // +0x08 (IResource::m_sPath)
    uint8_t        pad_28[0x70];
    int32_t        iIndex;         // +0x98
    int32_t        iIndex2;        // +0x9c
    ETextureType   eType;          // +0xa0
    int32_t        iTextureFlags;  // +0xa4
    ETextureFormat eFormat;        // +0xa8
    uint32_t       pad_ac;
    const CBitmap* pBitmap;        // +0xb0
    uint8_t        bTranslucent;   // +0xb8
    uint8_t        pad_b9[0x0f];
    void*          pRenderTarget;  // +0xc8
};
static_assert(offsetof(CTextureAbiView, sPath) == 0x08);
static_assert(offsetof(CTextureAbiView, iIndex) == 0x98);
static_assert(offsetof(CTextureAbiView, eType) == 0xa0);
static_assert(offsetof(CTextureAbiView, iTextureFlags) == 0xa4);
static_assert(offsetof(CTextureAbiView, eFormat) == 0xa8);
static_assert(offsetof(CTextureAbiView, pBitmap) == 0xb0);
static_assert(offsetof(CTextureAbiView, pRenderTarget) == 0xc8);

struct CShaderAbiView {
    uint8_t   pad_00[0x48];
    K2WString sPath;        // +0x48
    uint8_t   pad_68[0x30];
    int32_t   iIndex;       // +0x98
    int32_t   iShaderFlags; // +0x9c
};
static_assert(offsetof(CShaderAbiView, sPath) == 0x48);
static_assert(offsetof(CShaderAbiView, iIndex) == 0x98);
static_assert(offsetof(CShaderAbiView, iShaderFlags) == 0x9c);

struct alignas(8) CMeshAbiView {
    K2WString sName;              // +0x00
    K2WString sDefaultShaderName; // +0x20
    void*     pModel;             // +0x40
    uint8_t   pad_48[0x18];
    int32_t   mode;               // +0x60
    uint8_t   pad_64[0x0c];
    uint32_t  flags;              // +0x70
    uint8_t   pad_74[0x18];
    int32_t   numFaces;           // +0x8c
    uint32_t* faceList;           // +0x90
    int32_t   numVerts;           // +0x98
    int32_t   numUvChannels;      // +0x9c
    int32_t   numColorChannels;   // +0xa0
    uint32_t  pad_a4;
    CVec3f*   verts;              // +0xa8
    CVec3f*   normals;            // +0xb0
    uint32_t* colors[2];          // +0xb8
    CVec2f*   tverts[8];          // +0xc8
    CVec3f*   tangents[8];        // +0x108
    uint8_t*  signs[8];           // +0x148
    void*     linkPool;           // +0x188
    void*     blendedLinks;       // +0x190
    void*     singleLinks;        // +0x198
    int32_t   bonelink;           // +0x1a0
    int32_t   sbuffer;            // +0x1a4
    int32_t   dbuffer;            // +0x1a8
    int32_t   ibuffer;            // +0x1ac
    int32_t   vertexStride;       // +0x1b0
    uint32_t  vertexFVF;          // +0x1b4
    uint8_t   pad_1b8[0x08];
};
static_assert(sizeof(CMeshAbiView) == 0x1c0);
static_assert(offsetof(CMeshAbiView, flags) == 0x70);
static_assert(offsetof(CMeshAbiView, numFaces) == 0x8c);
static_assert(offsetof(CMeshAbiView, numVerts) == 0x98);
static_assert(offsetof(CMeshAbiView, verts) == 0xa8);
static_assert(offsetof(CMeshAbiView, normals) == 0xb0);
static_assert(offsetof(CMeshAbiView, tverts) == 0xc8);
static_assert(offsetof(CMeshAbiView, tangents) == 0x108);
static_assert(offsetof(CMeshAbiView, bonelink) == 0x1a0);
static_assert(offsetof(CMeshAbiView, sbuffer) == 0x1a4);
static_assert(offsetof(CMeshAbiView, ibuffer) == 0x1ac);
static_assert(offsetof(CMeshAbiView, vertexStride) == 0x1b0);
static_assert(offsetof(CMeshAbiView, vertexFVF) == 0x1b4);

struct alignas(8) CIModelAbiView {
    uint8_t       pad_00[0x28];
    int32_t       iType;        // +0x28 (0=CK2Model, 1=CTreeModel)
    uint8_t       pad_2c[0x19c];
    CMeshAbiView* pMeshesFirst; // +0x1c8
    CMeshAbiView* pMeshesLast;  // +0x1d0
};
static_assert(offsetof(CIModelAbiView, iType) == 0x28);
static_assert(offsetof(CIModelAbiView, pMeshesFirst) == 0x1c8);
static_assert(offsetof(CIModelAbiView, pMeshesLast) == 0x1d0);

struct alignas(8) CModelAbiView {
    uint8_t         pad_00[0x08];
    K2WString       sPath;      // +0x08 (IResource::m_sPath)
    uint8_t         pad_28[0x90];
    CIModelAbiView* pModelData; // +0xb8
};
static_assert(offsetof(CModelAbiView, sPath) == 0x08);
static_assert(offsetof(CModelAbiView, pModelData) == 0xb8);

struct alignas(8) CSceneEntityAbiView {
    CVec3f    position;       // +0x00
    CVec3f    angle;          // +0x0c
    float     axis[9];        // +0x18
    float     scale;          // +0x3c
    ResHandle hRes;           // +0x40
    uint32_t  hSkin;          // +0x44
    ResHandle hEffectRes;     // +0x48 (initialized to INVALID_RESOURCE in CSceneEntity::Clear)
    float     uv[4];          // +0x4c (s1, t1, s2, t2)
    CVec4f    color;          // +0x5c
    uint32_t  pad_6c;         // +0x6c
    void*     skeleton;       // +0x70 (verified in k2_x64 CSceneEntity::Clear & vid_d3d9_x64 0x180036fb2)
    float     dims[2];        // +0x78
    int32_t   objtype;        // +0x80
    uint32_t  flags;          // +0x84
    const int32_t* custom_mapping; // +0x88 (verified in vid_d3d9_x64 0x180036f83)
    int32_t   effectlayer;    // +0x90
    float     effectdepth;    // +0x94
    float     frame;          // +0x98
    float     param;          // +0x9c
    float     bounds[6];      // +0xa0
    CVec4f    teamcolor;      // +0xb8
};
static_assert(sizeof(CSceneEntityAbiView) == 0xc8);
static_assert(offsetof(CSceneEntityAbiView, axis) == 0x18);
static_assert(offsetof(CSceneEntityAbiView, hRes) == 0x40);
static_assert(offsetof(CSceneEntityAbiView, uv) == 0x4c);
static_assert(offsetof(CSceneEntityAbiView, color) == 0x5c);
static_assert(offsetof(CSceneEntityAbiView, skeleton) == 0x70);
static_assert(offsetof(CSceneEntityAbiView, dims) == 0x78);
static_assert(offsetof(CSceneEntityAbiView, objtype) == 0x80);
static_assert(offsetof(CSceneEntityAbiView, flags) == 0x84);
static_assert(offsetof(CSceneEntityAbiView, custom_mapping) == 0x88);

struct SBlendedLinkAbiView {
    const uint32_t* indexes;
    const float*    weights;
    int32_t         numWeights;
    uint32_t        pad_14;
};
static_assert(sizeof(SBlendedLinkAbiView) == 0x18);

struct SBoneStateAbiView {
    float   tm[12];       // +0x00 (matrix43_t: axis[3][3] + pos[3])
    float   tmLocal[12];  // +0x30
    float   tmWorld[12];  // +0x60
    int32_t poseState;    // +0x90
    uint8_t visibility;   // +0x94
    uint8_t pad_95[3];
};
static_assert(sizeof(SBoneStateAbiView) == 0x98);
static_assert(offsetof(SBoneStateAbiView, tmWorld) == 0x60);
static_assert(offsetof(SBoneStateAbiView, visibility) == 0x94);

struct CSkeletonAbiView {
    void*                    vftable;    // +0x00
    uint64_t                 pad_08;     // +0x08
    const SBoneStateAbiView* boneStates; // +0x10
    const SBoneStateAbiView* tempStates; // +0x18
    uint32_t                 numBones;   // +0x20
    uint8_t                  isValid;    // +0x24
};
static_assert(offsetof(CSkeletonAbiView, boneStates) == 0x10);
static_assert(offsetof(CSkeletonAbiView, numBones) == 0x20);
static_assert(offsetof(CSkeletonAbiView, isValid) == 0x24);

struct alignas(8) SSceneEntityEntryAbiView {
    uint8_t             bCull;       // +0x00
    uint8_t             bCullShadow; // +0x01
    uint8_t             pad_02[6];
    CSceneEntityAbiView cEntity;     // +0x08
};
static_assert(offsetof(SSceneEntityEntryAbiView, cEntity) == 0x08);

// Verified against vid_d3d9_x64.dll (0x180072195, 0x18006e4ab, 0x180073651): stride 0x8c (140 bytes).
struct alignas(4) SBillboardAbiView {
    CVec3f    v3Pos;         // +0x00
    float     width;         // +0x0c
    float     height;        // +0x10
    float     angle;         // +0x14
    float     s1;            // +0x18
    float     t1;            // +0x1c
    float     s2;            // +0x20
    float     t2;            // +0x24
    float     frame;         // +0x28
    float     param;         // +0x2c
    CVec4f    color;         // +0x30
    ResHandle hMaterial;     // +0x40
    ResHandle hTexture;      // +0x44 (0xffffffff when unused; overrides placeholder sampler)
    uint32_t  uiFlags;       // +0x48
    float     fPitch;        // +0x4c
    float     fYaw;          // +0x50
    float     fDepthBias;    // +0x54
    int32_t   iEffectLayer;  // +0x58
    float     fDepth;        // +0x5c
    CVec2f    v2Center;      // +0x60
    float     aAxis[9];      // +0x68
};
static_assert(sizeof(SBillboardAbiView) == 0x8c);
static_assert(offsetof(SBillboardAbiView, hMaterial) == 0x40);
static_assert(offsetof(SBillboardAbiView, hTexture) == 0x44);
static_assert(offsetof(SBillboardAbiView, uiFlags) == 0x48);
static_assert(offsetof(SBillboardAbiView, fPitch) == 0x4c);
static_assert(offsetof(SBillboardAbiView, fYaw) == 0x50);
static_assert(offsetof(SBillboardAbiView, fDepthBias) == 0x54);
static_assert(offsetof(SBillboardAbiView, iEffectLayer) == 0x58);
static_assert(offsetof(SBillboardAbiView, aAxis) == 0x68);

struct alignas(4) SBeamAbiView {
    CVec3f    v3Start;       // +0x00
    CVec3f    v3End;         // +0x0c
    float     fStartSize;    // +0x18
    float     fEndSize;      // +0x1c
    float     fTile;         // +0x20
    float     fTaper;        // +0x24
    CVec4f    v4StartColor;  // +0x28
    CVec4f    v4EndColor;    // +0x38
    float     fStartFrame;   // +0x48
    float     fEndFrame;     // +0x4c
    float     fStartParam;   // +0x50
    float     fEndParam;     // +0x54
    ResHandle hMaterial;     // +0x58
    int32_t   iEffectLayer;  // +0x5c
};
static_assert(sizeof(SBeamAbiView) == 0x60);

struct alignas(4) STriangleVertexAbiView {
    CVec3f   v;     // +0x00
    uint32_t color; // +0x0c (CVec4f::GetAsDWord: BGRA)
    float    t[4];  // +0x10 (u, v, frame, param)
};
static_assert(sizeof(STriangleVertexAbiView) == 0x20);

struct alignas(4) STriangleAbiView {
    STriangleVertexAbiView vert[3];   // +0x00
    ResHandle              hMaterial; // +0x60
};
static_assert(sizeof(STriangleAbiView) == 0x64);

struct alignas(8) SSceneParticleSystemEntryAbiView {
    uint8_t     bCull;           // +0x00
    uint8_t     pad_01[7];
    const void* pParticleSystem; // +0x08
};
static_assert(offsetof(SSceneParticleSystemEntryAbiView, pParticleSystem) == 0x08);

// Verified against k2_x64.dll CSceneManager::AddPoly (0x18099ff00) and vid_d3d9_x64.dll CPolyRenderer::Render (0x18003bcd0).
struct alignas(4) SSceneFaceVertAbiView {
    float   x, y, z;   // +0x00
    float   u, v;      // +0x0c
    uint8_t col[4];    // +0x14 (r, g, b, a bytes)
};
static_assert(sizeof(SSceneFaceVertAbiView) == 0x18);

struct alignas(8) SSceneFaceEntryAbiView {
    const SSceneFaceVertAbiView* pVerts;     // +0x00
    uint32_t                     uiNumVerts; // +0x08
    ResHandle                    hMaterial;  // +0x0c
    uint8_t                      bCull;      // +0x10
    uint8_t                      pad_11[3];
    int32_t                      iFlags;     // +0x14
};
static_assert(sizeof(SSceneFaceEntryAbiView) == 0x18);

enum : uint32_t {
    K2_OBJTYPE_MODEL        = 0,
    K2_OBJTYPE_BILLBOARD    = 1,
    K2_OBJTYPE_BEAM         = 2,
    K2_OBJTYPE_GROUNDSPRITE = 3,

    K2_POLY_DOUBLESIDED   = 1u << 1, // 0x002
    K2_POLY_NO_DEPTH_TEST = 1u << 2, // 0x004
    K2_POLY_WIREFRAME     = 1u << 3, // 0x008
    K2_POLY_LINESTRIP     = 1u << 6, // 0x040
    K2_POLY_LINELIST      = 1u << 7, // 0x080
    K2_POLY_TRILIST       = 1u << 8, // 0x100
    K2_POLY_POINTLIST     = 1u << 9, // 0x200

    K2_SCENEENT_SOLID_COLOR     = 1u << 1,
    K2_SCENEENT_NO_ZWRITE       = 1u << 5,
    K2_SCENEENT_NO_ZTEST        = 1u << 6,
    K2_SCENEENT_USE_AXIS        = 1u << 7,
    K2_SCENEENT_SINGLE_MATERIAL = 1u << 14,
    K2_SCENEENT_ALWAYS_BLEND    = 1u << 15,
    K2_SCENEENT_NO_LIGHTING     = 1u << 16,
    K2_SCENEENT_NO_ALPHATEST    = 1u << 18,

    K2_CAM_NO_WORLD           = 1u << 7,
    K2_CAM_ORTHO              = 1u << 11,
    K2_CAM_INVERSEPROJECTION  = 1u << 12,
    K2_CAM_INFINITE           = 1u << 13,
    K2_CAM_CUBEPROJECTION     = 1u << 21,
    K2_CAM_NO_DEPTH_CLEAR     = 1u << 25,
    K2_CAM_DEPTH_COMPRESS     = 1u << 26,
    K2_CAM_NO_CULL            = 1u << 28,

    K2_BBOARD_LOCK_UP    = 1u << 0,
    K2_BBOARD_LOCK_RIGHT = 1u << 1,
    K2_BBOARD_TURN       = 1u << 2,
    K2_BBOARD_FLARE      = 1u << 3,
    K2_BBOARD_ALPHACOLOR = 1u << 5,
    K2_BBOARD_OFFCENTER  = 1u << 6,

    K2_PHASE_REFRACTIVE  = 1u << 9,
    K2_PHASE_COLOR_WRITE = 1u << 10,

    K2_BLEND_ZERO                 = 0,
    K2_BLEND_ONE                  = 1,
    K2_BLEND_SRC_COLOR            = 2,
    K2_BLEND_DEST_COLOR           = 3,
    K2_BLEND_ONE_MINUS_SRC_COLOR  = 4,
    K2_BLEND_ONE_MINUS_DEST_COLOR = 5,
    K2_BLEND_SRC_ALPHA            = 6,
    K2_BLEND_DEST_ALPHA           = 7,
    K2_BLEND_ONE_MINUS_SRC_ALPHA  = 8,
    K2_BLEND_ONE_MINUS_DEST_ALPHA = 9,

    K2_CULL_BACK  = 0,
    K2_CULL_FRONT = 1,
    K2_CULL_NONE  = 2,
};

struct SVidDriver {
    K2WString sDriverName; // 0x00 .. 0x1f

    // Core lifecycle & modes (0x20 .. 0x60)
    int         (*Init)();                                                               // 0x020 [00]
    void        (*Start)();                                                              // 0x028 [01]
    int         (*SetMode)();                                                            // 0x030 [02]
    bool        (*GetMode)(int iMode, SVidMode* pVidMode);                               // 0x038 [03]
    bool        (*GetCurrentMode)(SVidMode* pVidMode);                                   // 0x040 [04]
    bool        (*IsFullScreen)();                                                       // 0x048 [05]
    void        (*Shutdown)();                                                           // 0x050 [06]
    const char* (*GetAdapterDescription)();                                              // 0x058 [07]
    bool        (*TextureFilteringModeAvailable)(ETextureFilteringModes eMode);          // 0x060 [08]

    // Frame & 2D/3D immediate rendering (0x68 .. 0xf0)
    bool        (*BeginFrame)();                                                         // 0x068 [09]
    void        (*EndFrame)();                                                           // 0x070 [10]
    void        (*RenderScene)(CCamera& camera);                                         // 0x078 [11]
    void        (*Add2dRect)(float x, float y, float w, float h,
                             float s1, float t1, float s2, float t2,
                             ResHandle hTexture, int iFlags, uint uiExtra);              // 0x080 [12]
    void        (*Add2dQuad)(const CVec2f& v1, const CVec2f& v2,
                             const CVec2f& v3, const CVec2f& v4,
                             const CVec2f& t1, const CVec2f& t2,
                             const CVec2f& t3, const CVec2f& t4,
                             ResHandle hTexture, int iFlags, uint uiExtra);              // 0x088 [13]
    void        (*Add2dTri)(const CVec2f& v1, const CVec2f& v2, const CVec2f& v3,
                            const CVec2f& t1, const CVec2f& t2, const CVec2f& t3,
                            ResHandle hTexture, int iFlags, uint uiExtra);               // 0x090 [14]
    void        (*Add2dLine)(const CVec2f& v1, const CVec2f& v2,
                             const CVec4f& v4Color1, const CVec4f& v4Color2,
                             int iFlags);                                                // 0x098 [15]
    void        (*Add2dSmoothLine)(const CVec2f& v1, const CVec2f& v2,
                                   const CVec4f& v4Color1, const CVec4f& v4Color2,
                                   int iFlags);                                          // 0x0a0 [16]
    void        (*AddPoint)(const CVec3f& v3Point, const CVec4f& v4Color);               // 0x0a8 [17]
    void        (*AddLine)(const CVec3f& v3Start, const CVec3f& v3End,
                           const CVec4f& v4Color);                                       // 0x0b0 [18]
    void        (*SetColor)(CVec4f v4Color);                                             // 0x0b8 [19]
    void        (*Notify)(EVidNotifyMessage eMsg, int iParam1, int iParam2, int iParam3,
                          void* pData, const K2WString& sResContext);                    // 0x0c0 [20]
    void        (*GetFrameBuffer)(CBitmap& bmp, const RECT* pRegion);                    // 0x0c8 [21]
    CVec2f      (*ProjectVertex)(const CCamera& cam, const CVec3f& vecVertex);           // 0x0d0 [22]
    CWorld*     (*GetWorld)();                                                           // 0x0d8 [23]
    void        (*SetColorChannel)(uint uiChannel, float fValue);                        // 0x0e0 [24]
    void        (*ResetColorChannels)();                                                 // 0x0e8 [25]
    void        (*SetColorChannels)(const CVec4f& v4Color);                              // 0x0f0 [26]

    // Window / Backbuffer / Textures / RenderTargets (0xf8 .. 0x170)
    void*       (*GetHWnd)();                                                            // 0x0f8 [27]
    void        (*Clear)();                                                              // 0x100 [28]
    void        (*OpenTextureArchive)(bool bNoReload);                                   // 0x108 [29]
    void        (*CloseTextureArchive)();                                                // 0x110 [30]
    void        (*GetTextureList)(const K2WString& sPath, const K2WString& sSearch,
                                  K2Vector<K2WString>& vResult);                         // 0x118 [31]
    bool        (*TextureExists)(const K2WString& sFilename, uint uiTextureFlags);       // 0x120 [32]
    int         (*RegisterTexture)(CTexture* pTexture);                                  // 0x128 [33]
    void        (*Update2DTexture)(CTexture* pTexture);                                  // 0x130 [34]
    void        (*GetTextureInfo)(const CTexture* pTexture, STextureInfo* pInfo);        // 0x138 [35]
    void        (*UnregisterTexture)(CTexture* pTexture);                                // 0x140 [36]
    bool        (*CreateRenderTargetTexture)(CDynamicTexture* pTex, uint w, uint h);     // 0x148 [37]
    bool        (*SetRenderTarget)(const CDynamicTexture* pTex);                         // 0x150 [38]
    void        (*BeginRenderToTexture)();                                               // 0x158 [39]
    void        (*EndRenderToTexture)();                                                 // 0x160 [40]
    bool        (*RestoreRenderTarget)();                                                // 0x168 [41]
    bool        (*ResizeRenderTargetTexture)(CDynamicTexture* pTex, uint w, uint h);     // 0x170 [42]

    // Shaders / Models / Camera / FoW / Cursor / Capabilities (0x178 .. 0x1f8)
    int         (*RegisterVertexShader)(CVertexShader* pVertexShader);                   // 0x178 [43]
    void        (*UnregisterVertexShader)(CVertexShader* pVertexShader);                 // 0x180 [44]
    int         (*RegisterPixelShader)(CPixelShader* pPixelShader);                      // 0x188 [45]
    void        (*UnregisterPixelShader)(CPixelShader* pPixelShader);                    // 0x190 [46]
    void        (*RegisterShaderPair)(CVertexShader* pVS, CPixelShader* pPS);            // 0x198 [47]
    int         (*RegisterModel)(CModel* pModel);                                        // 0x1a0 [48]
    void        (*UnregisterModel)(CModel* pModel);                                      // 0x1a8 [49]
    const CCamera* (*GetCamera)();                                                       // 0x1b0 [50]
    void        (*RenderFogofWar)(float fClear, bool bTexture, float fLerp);             // 0x1b8 [51]
    void        (*UpdateFogofWar)(const CBitmap& cBmp);                                  // 0x1c0 [52]
    void        (*ShowCursor)(bool bShow);                                               // 0x1c8 [53]
    void        (*SetCursor)(ResHandle hCursor);                                         // 0x1d0 [54]
    CVec4f      (*GetTextureColor)(CTexture* pTexture);                                  // 0x1d8 [55]
    bool        (*GetTextureFormatSupport)(ETextureFormat eFormat);                      // 0x1e0 [56]
    void        (*GetTextureMaxWidthHeight)(uint& uiMaxWidth, uint& uiMaxHeight);        // 0x1e8 [57]
    bool        (*GetAAMode)(int iMode, SAAMode* pAAMode);                               // 0x1f0 [58]
    bool        (*GetCurrentAAMode)(SAAMode* pAAMode);                                   // 0x1f8 [59]
};

static_assert(sizeof(SVidDriver) == 0x200);
static_assert(offsetof(SVidDriver, sDriverName)                   == 0x000);
static_assert(offsetof(SVidDriver, Init)                          == 0x020);
static_assert(offsetof(SVidDriver, Start)                         == 0x028);
static_assert(offsetof(SVidDriver, SetMode)                       == 0x030);
static_assert(offsetof(SVidDriver, GetMode)                       == 0x038);
static_assert(offsetof(SVidDriver, GetCurrentMode)                == 0x040);
static_assert(offsetof(SVidDriver, IsFullScreen)                  == 0x048);
static_assert(offsetof(SVidDriver, Shutdown)                      == 0x050);
static_assert(offsetof(SVidDriver, GetAdapterDescription)         == 0x058);
static_assert(offsetof(SVidDriver, TextureFilteringModeAvailable) == 0x060);
static_assert(offsetof(SVidDriver, BeginFrame)                    == 0x068);
static_assert(offsetof(SVidDriver, EndFrame)                      == 0x070);
static_assert(offsetof(SVidDriver, RenderScene)                   == 0x078);
static_assert(offsetof(SVidDriver, Add2dRect)                     == 0x080);
static_assert(offsetof(SVidDriver, Add2dQuad)                     == 0x088);
static_assert(offsetof(SVidDriver, Add2dTri)                      == 0x090);
static_assert(offsetof(SVidDriver, Add2dLine)                     == 0x098);
static_assert(offsetof(SVidDriver, Add2dSmoothLine)               == 0x0a0);
static_assert(offsetof(SVidDriver, AddPoint)                      == 0x0a8);
static_assert(offsetof(SVidDriver, AddLine)                       == 0x0b0);
static_assert(offsetof(SVidDriver, SetColor)                      == 0x0b8);
static_assert(offsetof(SVidDriver, Notify)                        == 0x0c0);
static_assert(offsetof(SVidDriver, GetFrameBuffer)                == 0x0c8);
static_assert(offsetof(SVidDriver, ProjectVertex)                 == 0x0d0);
static_assert(offsetof(SVidDriver, GetWorld)                      == 0x0d8);
static_assert(offsetof(SVidDriver, SetColorChannel)               == 0x0e0);
static_assert(offsetof(SVidDriver, ResetColorChannels)            == 0x0e8);
static_assert(offsetof(SVidDriver, SetColorChannels)              == 0x0f0);
static_assert(offsetof(SVidDriver, GetHWnd)                       == 0x0f8);
static_assert(offsetof(SVidDriver, Clear)                         == 0x100);
static_assert(offsetof(SVidDriver, OpenTextureArchive)            == 0x108);
static_assert(offsetof(SVidDriver, CloseTextureArchive)           == 0x110);
static_assert(offsetof(SVidDriver, GetTextureList)                == 0x118);
static_assert(offsetof(SVidDriver, TextureExists)                 == 0x120);
static_assert(offsetof(SVidDriver, RegisterTexture)               == 0x128);
static_assert(offsetof(SVidDriver, Update2DTexture)               == 0x130);
static_assert(offsetof(SVidDriver, GetTextureInfo)                == 0x138);
static_assert(offsetof(SVidDriver, UnregisterTexture)             == 0x140);
static_assert(offsetof(SVidDriver, CreateRenderTargetTexture)     == 0x148);
static_assert(offsetof(SVidDriver, SetRenderTarget)               == 0x150);
static_assert(offsetof(SVidDriver, BeginRenderToTexture)          == 0x158);
static_assert(offsetof(SVidDriver, EndRenderToTexture)            == 0x160);
static_assert(offsetof(SVidDriver, RestoreRenderTarget)           == 0x168);
static_assert(offsetof(SVidDriver, ResizeRenderTargetTexture)     == 0x170);
static_assert(offsetof(SVidDriver, RegisterVertexShader)          == 0x178);
static_assert(offsetof(SVidDriver, UnregisterVertexShader)        == 0x180);
static_assert(offsetof(SVidDriver, RegisterPixelShader)           == 0x188);
static_assert(offsetof(SVidDriver, UnregisterPixelShader)         == 0x190);
static_assert(offsetof(SVidDriver, RegisterShaderPair)            == 0x198);
static_assert(offsetof(SVidDriver, RegisterModel)                 == 0x1a0);
static_assert(offsetof(SVidDriver, UnregisterModel)               == 0x1a8);
static_assert(offsetof(SVidDriver, GetCamera)                     == 0x1b0);
static_assert(offsetof(SVidDriver, RenderFogofWar)                == 0x1b8);
static_assert(offsetof(SVidDriver, UpdateFogofWar)                == 0x1c0);
static_assert(offsetof(SVidDriver, ShowCursor)                    == 0x1c8);
static_assert(offsetof(SVidDriver, SetCursor)                     == 0x1d0);
static_assert(offsetof(SVidDriver, GetTextureColor)               == 0x1d8);
static_assert(offsetof(SVidDriver, GetTextureFormatSupport)       == 0x1e0);
static_assert(offsetof(SVidDriver, GetTextureMaxWidthHeight)      == 0x1e8);
static_assert(offsetof(SVidDriver, GetAAMode)                     == 0x1f0);
static_assert(offsetof(SVidDriver, GetCurrentAAMode)              == 0x1f8);

} // namespace hon_vk

extern "C" void InitAPIs(hon_vk::SVidDriver* pVidDriver, WNDPROC MainWndProc, HINSTANCE hInstance);
