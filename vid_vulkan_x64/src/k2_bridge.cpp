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
    for (auto& kv : m_paramNameCache) {
        FreeWString(&kv.second);
    }
    m_paramNameCache.clear();
    m_cvarPtrCache.clear();
    m_exportAddrCache.clear();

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
    m_pfnSanitizePath = reinterpret_cast<FnSanitizePath>(
        ::GetProcAddress(m_hK2, "?SanitizePath@CFileManager@@QEBA?AV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@AEBV23@_N@Z"));
    m_pTsNull = reinterpret_cast<const K2WString*>(
        ::GetProcAddress(m_hK2, "?TSNULL@@3V?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@B"));
    m_ppSceneManager = reinterpret_cast<void**>(
        ::GetProcAddress(m_hK2, "?g_pSceneManager@@3PEAVCSceneManager@@EA"));
    m_ppK2System = reinterpret_cast<void**>(
        ::GetProcAddress(m_hK2, "?K2System@@3AEAVCSystem@@EA"));
    m_pfnSetWindowHandle = reinterpret_cast<FnSetWindowHandle>(
        ::GetProcAddress(m_hK2, "?SetWindowHandle@CSystem@@QEAAXPEAX@Z"));
    m_pfnGetCursor = reinterpret_cast<FnGetCursor>(
        ::GetProcAddress(m_hK2, "?GetCursor@CResourceManager@@QEAAPEAVCCursor@@I@Z"));
    m_pfnGetCursorBitmap = reinterpret_cast<FnGetCursorBitmap>(
        ::GetProcAddress(m_hK2, "?GetBitmapPointer@CCursor@@QEAAPEAVCBitmap@@XZ"));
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

    m_pfnGetTerrainAmbient = reinterpret_cast<FnSceneVec3Getter>(
        ::GetProcAddress(m_hK2, "?GetTerrainAmbientColor@CSceneManager@@QEAA?AV?$CVec3@M@@XZ"));
    m_pfnGetTerrainSun = reinterpret_cast<FnSceneVec3Getter>(
        ::GetProcAddress(m_hK2, "?GetTerrainSunColor@CSceneManager@@QEAA?AV?$CVec3@M@@XZ"));
    m_pfnGetFoliageDist = reinterpret_cast<FnSceneFloatGetter>(
        ::GetProcAddress(m_hK2, "?GetFoliageDrawDistance@CSceneManager@@QEAAMXZ"));
    m_pfnAABBIsVisible = reinterpret_cast<FnSceneAABBVis>(
        ::GetProcAddress(m_hK2, "?AABBIsVisible@CSceneManager@@QEAA_NAEBV?$CBoundingBox@M@@@Z"));
    m_pfnRegisterResource = reinterpret_cast<FnRegisterRes>(
        ::GetProcAddress(m_hK2, "?Register@CResourceManager@@QEAAIAEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@II@Z"));
    m_pfnPrecacheSkin = reinterpret_cast<FnPrecacheSkin>(
        ::GetProcAddress(m_hK2, "?PrecacheSkin@CResourceManager@@QEAAXII@Z"));
    m_pfnWorldTileVisible = reinterpret_cast<FnWorldTileVis>(
        ::GetProcAddress(m_hK2, "?IsTileVisible@CWorld@@QEBA_NHHH@Z"));
    m_pfnWorldGetRegion = reinterpret_cast<FnWorldGetRegion>(
        ::GetProcAddress(m_hK2, "?GetRegion@CWorld@@QEBA_NW4EWorldComponent@@AEAV?$CRect@H@@PEAXH@Z"));
    m_pfnWorldTerrainHeight = reinterpret_cast<FnWorldTerrH>(
        ::GetProcAddress(m_hK2, "?GetTerrainHeight@CWorld@@QEBAMMM@Z"));
    m_pfnHeightGridPoint = reinterpret_cast<FnHeightGridPt>(
        ::GetProcAddress(m_hK2, "?GetGridPoint@CHeightMap@@QEAAMHH@Z"));
    m_pfnGetVertexNormal = reinterpret_cast<FnGridVec3Ref>(
        ::GetProcAddress(m_hK2, "?GetVertexNormal@CVertexNormalMap@@QEAAAEBV?$CVec3@M@@HH@Z"));
    m_pfnGetVertexTangent = reinterpret_cast<FnGridVec3Ref>(
        ::GetProcAddress(m_hK2, "?GetVertexTangent@CVertexTangentMap@@QEAAAEBV?$CVec3@M@@HH@Z"));
    m_pfnGetVertexColor = reinterpret_cast<FnGridU32Ref>(
        ::GetProcAddress(m_hK2, "?GetVertexColor@CVertexColorMap@@QEAAAEBV?$CVec4@E@@HH@Z"));
    m_pfnGetMaterialHandle = reinterpret_cast<FnListHandle>(
        ::GetProcAddress(m_hK2, "?GetMaterialHandle@CMaterialList@@QEAAII@Z"));
    m_pfnGetTextureHandle = reinterpret_cast<FnListHandle>(
        ::GetProcAddress(m_hK2, "?GetTextureHandle@CTextureList@@QEAAII@Z"));
    m_pfnGetTileMatID = reinterpret_cast<FnTileLayerU32>(
        ::GetProcAddress(m_hK2, "?GetTileMaterialID@CTileMaterialMap@@QEAAIHHH@Z"));
    m_pfnGetTileDiffTexID = reinterpret_cast<FnTileLayerU32>(
        ::GetProcAddress(m_hK2, "?GetTileDiffuseTextureID@CTileMaterialMap@@QEAAIHHH@Z"));
    m_pfnGetTileNormTexID = reinterpret_cast<FnTileLayerU32>(
        ::GetProcAddress(m_hK2, "?GetTileNormalmapTextureID@CTileMaterialMap@@QEAAIHHH@Z"));
    m_pfnGetTileSplit = reinterpret_cast<FnTileSplit>(
        ::GetProcAddress(m_hK2, "?GetTileSplit@CTileSplitMap@@QEBA?AW4ETileSplitType@@HH@Z"));
    m_pfnGetTileCliff = reinterpret_cast<FnTileCliff>(
        ::GetProcAddress(m_hK2, "?GetCliff@CTileCliffMap@@QEAAEHH@Z"));
    m_pfnGetWorldEntity = reinterpret_cast<FnWorldEntGet>(
        ::GetProcAddress(m_hK2, "?GetEntityByHandle@CWorldEntityList@@QEAAPEAVCWorldEntity@@I@Z"));
    m_pfnWaterTileVisible = reinterpret_cast<FnWaterTileVis>(
        ::GetProcAddress(m_hK2, "?IsTileVisible@CWaterMap@@QEAA?B_NHH@Z"));
    m_pfnWaterGetMaterial = reinterpret_cast<FnGridU32Ref>(
        ::GetProcAddress(m_hK2, "?GetMaterial@CWaterMap@@QEAAAEBIHH@Z"));
    m_pfnWaterGetTileSplit = reinterpret_cast<FnWaterU8Ref>(
        ::GetProcAddress(m_hK2, "?GetTileSplit@CWaterMap@@QEAAAEBEHH@Z"));
    m_pfnWaterGetFlowmap = reinterpret_cast<FnGridU32Ref>(
        ::GetProcAddress(m_hK2, "?GetAlphaFlowmap@CWaterMap@@QEAAAEBV?$CVec4@E@@HH@Z"));
    m_pfnWaterGetFlowBuf = reinterpret_cast<FnWaterBuf>(
        ::GetProcAddress(m_hK2, "?GetAlphaFlowmapBuffer@CWaterMap@@QEAAPEAEXZ"));
    m_pfnWaterGetHeight = reinterpret_cast<FnWaterFloatRef>(
        ::GetProcAddress(m_hK2, "?GetHeight@CWaterMap@@QEAAAEBMHH@Z"));
    m_pfnWaterGetNormal = reinterpret_cast<FnGridVec3Ref>(
        ::GetProcAddress(m_hK2, "?GetNormal@CWaterMap@@QEAAAEBV?$CVec3@M@@HH@Z"));
    m_pfnWaterGetTangent = reinterpret_cast<FnGridVec3Ref>(
        ::GetProcAddress(m_hK2, "?GetTangent@CWaterMap@@QEAAAEBV?$CVec3@M@@HH@Z"));
    m_pfnFoliageTileTexID = reinterpret_cast<FnTileLayerU32>(
        ::GetProcAddress(m_hK2, "?GetTileTextureID@CTileFoliageMap@@QEAAIHHH@Z"));
    m_pfnFoliageCrossQuads = reinterpret_cast<FnFoliageTileU8>(
        ::GetProcAddress(m_hK2, "?GetNumCrossQuads@CTileFoliageMap@@QEAAEHHH@Z"));
    m_pfnFoliageFlags = reinterpret_cast<FnFoliageTileU8>(
        ::GetProcAddress(m_hK2, "?GetFlags@CTileFoliageMap@@QEAAEHHH@Z"));
    m_pfnFoliageDensity = reinterpret_cast<FnFoliageDensity>(
        ::GetProcAddress(m_hK2, "?GetFoliageDensity@CVertexFoliageMap@@QEAAMHHH@Z"));
    m_pfnFoliageSize = reinterpret_cast<FnFoliageVec3Ref>(
        ::GetProcAddress(m_hK2, "?GetFoliageSize@CVertexFoliageMap@@QEAAAEBV?$CVec3@M@@HHH@Z"));
    m_pfnFoliageVariance = reinterpret_cast<FnFoliageVec3Ref>(
        ::GetProcAddress(m_hK2, "?GetFoliageVariance@CVertexFoliageMap@@QEAAAEBV?$CVec3@M@@HHH@Z"));

    m_pfnCvarFind = reinterpret_cast<FnCvarFind>(
        ::GetProcAddress(m_hK2, "?Find@ICvar@@SAPEAV1@AEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@@Z"));
    m_pfnCvarGetInt = reinterpret_cast<FnCvarGetInt>(
        ::GetProcAddress(m_hK2, "?GetInteger@ICvar@@QEBAHXZ"));
    m_pfnCvarGetBool = reinterpret_cast<FnCvarGetBool>(
        ::GetProcAddress(m_hK2, "?GetBool@ICvar@@QEBA_NXZ"));
    m_pfnCvarGetFlt = reinterpret_cast<FnCvarGetFlt>(
        ::GetProcAddress(m_hK2, "?GetFloat@ICvar@@QEBAMXZ"));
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

void K2Bridge::SetSystemWindowHandle(void* hwnd) const {
    if (m_ppK2System && *m_ppK2System && m_pfnSetWindowHandle) {
        m_pfnSetWindowHandle(*m_ppK2System, hwnd);
    }
}

bool K2Bridge::GetCursorBitmapInfo(ResHandle hCursor, const uint8_t*& outPixels,
                                     int32_t& outW, int32_t& outH, int32_t& outBmpType,
                                     int32_t& outHotX, int32_t& outHotY) const {
    outPixels = nullptr;
    outW = 0;
    outH = 0;
    outBmpType = 0;
    outHotX = 0;
    outHotY = 0;
    if (!m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetCursor || !m_pfnGetCursorBitmap) {
        return false;
    }
    void* cursorObj = m_pfnGetCursor(*m_ppResourceManager, hCursor);
    if (!cursorObj) {
        return false;
    }
    void* bmpObj = m_pfnGetCursorBitmap(cursorObj);
    if (!bmpObj) {
        return false;
    }
    const auto* bmpBytes = static_cast<const uint8_t*>(bmpObj);
    const auto* curBytes = static_cast<const uint8_t*>(cursorObj);
    const uint8_t* pixels = *reinterpret_cast<const uint8_t* const*>(bmpBytes + 0x00);
    int32_t w = 0, h = 0, bmpType = 0, hotX = 0, hotY = 0;
    std::memcpy(&w, bmpBytes + 0x0c, sizeof(int32_t));
    std::memcpy(&h, bmpBytes + 0x10, sizeof(int32_t));
    std::memcpy(&bmpType, bmpBytes + 0x14, sizeof(int32_t));
    std::memcpy(&hotX, curBytes + 0x9c, sizeof(int32_t));
    std::memcpy(&hotY, curBytes + 0xa0, sizeof(int32_t));
    if (!pixels || w <= 0 || h <= 0 || w > 512 || h > 512) {
        return false;
    }
    outPixels = pixels;
    outW = w;
    outH = h;
    outBmpType = bmpType;
    outHotX = hotX;
    outHotY = hotY;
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

std::wstring K2Bridge::SanitizePath(const K2WString& filename, bool resolveCwd) const {
    if (!m_ppFileManager || !*m_ppFileManager || !m_pfnSanitizePath) {
        return ReadWString(filename);
    }
    K2WString out{};
    out.storage.heap_ptr = nullptr;
    out.storage.inline_buf[0] = L'\0';
    out.size = 0;
    out.capacity = 7;
    m_pfnSanitizePath(*m_ppFileManager, &out, filename, resolveCwd);
    std::wstring res = ReadWString(out);
    FreeWString(&out);
    return res;
}

bool K2Bridge::TextureAssetExists(const K2WString& filename, int /*flags*/) const {
    if (!m_ppFileManager || !*m_ppFileManager || !m_pfnFileExists || !m_pTsNull) {
        return false;
    }
    // D3D9 passes iMode=0 to CFileManager::Exists (not uiTextureFlags).
    return m_pfnFileExists(*m_ppFileManager, filename, 0, *m_pTsNull);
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

    std::memcpy(&outInfo.srcBlend,  phaseBytes + 0x54, sizeof(int32_t));
    std::memcpy(&outInfo.dstBlend,  phaseBytes + 0x58, sizeof(int32_t));
    std::memcpy(&outInfo.depthBias, phaseBytes + 0x5c, sizeof(int32_t));
    std::memcpy(&outInfo.cullMode,  phaseBytes + 0x60, sizeof(int32_t));
    std::memcpy(&outInfo.layer,     phaseBytes + 0x64, sizeof(int32_t));
    std::memcpy(&outInfo.flags,     phaseBytes + 0x6c, sizeof(int32_t));
    outInfo.depthSlopeBias = (outInfo.flags & 0x20) != 0;
    outInfo.alphaTest      = (outInfo.flags & 0x04) != 0;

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
    outInfo.isLitEffect = (outInfo.vsName.find(L"effect_lit") != std::wstring::npos ||
                           outInfo.psName.find(L"effect_lit") != std::wstring::npos);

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
        } else if (sName == "refraction" && outInfo.diffuseTexIndex < 0) {
            outInfo.diffuseTexIndex = idx1;
        } else if (sName == "reveal") {
            outInfo.revealTexIndex = idx1;
            revIdx = idx;
        } else if (sName == "normalmap" ||
                   ((sName == "normalmap0" || sName == "normalmap_0" || sName == "normalmap1") &&
                    outInfo.normalTexIndex < 0)) {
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
    } else if (psName.find(L"effect_refract_scroll") != std::wstring::npos ||
               outInfo.vsName.find(L"effect_refract_scroll") != std::wstring::npos) {
        outInfo.effectShader = EffectShaderKind::RefractScroll;
    } else if (psName.find(L"effect_refract") != std::wstring::npos ||
               outInfo.vsName.find(L"effect_refract") != std::wstring::npos) {
        outInfo.effectShader = EffectShaderKind::Refract;
    } else if (psName.find(L"effect_water") != std::wstring::npos ||
               outInfo.vsName.find(L"effect_water") != std::wstring::npos) {
        outInfo.effectShader = EffectShaderKind::Water;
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
        if (std::isfinite(diffCol[i]) && diffCol[i] >= -10.0f && diffCol[i] <= 10.0f) {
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

    thread_local std::string s_paramKey;
    s_paramKey.assign(paramName);
    auto itKey = m_paramNameCache.find(s_paramKey);
    if (itKey == m_paramNameCache.end()) {
        std::wstring wName;
        wName.reserve(s_paramKey.size());
        for (const char c : s_paramKey) {
            wName.push_back(static_cast<wchar_t>(static_cast<unsigned char>(c)));
        }
        K2WString k2Name{};
        k2Name.capacity = 7;
        AssignWString(&k2Name, wName.c_str());
        itKey = m_paramNameCache.emplace(s_paramKey, k2Name).first;
    }
    const void* param = m_pfnMatGetParam(mat, itKey->second);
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

    auto readHandleFromSkin = [&](ResHandle& outMat) -> bool {
        const auto* skinBytes = static_cast<const uint8_t*>(skinsFirst[hSkin]);
        if (!skinBytes) return false;
        const uint8_t* refsFirst = nullptr;
        const uint8_t* refsLast = nullptr;
        std::memcpy(&refsFirst, skinBytes + 0x48, sizeof(refsFirst));
        std::memcpy(&refsLast,  skinBytes + 0x50, sizeof(refsLast));
        if (!refsFirst || !refsLast || refsLast <= refsFirst) return false;
        const uint32_t numRefs = static_cast<uint32_t>((refsLast - refsFirst) / 0x28);
        if (meshIdx >= numRefs) return false;
        std::memcpy(&outMat, refsFirst + static_cast<size_t>(meshIdx) * 0x28 + 0x20, sizeof(outMat));
        return true;
    };

    ResHandle hMaterial = 0xffffffffu;
    if (readHandleFromSkin(hMaterial) && hMaterial != 0xffffffffu && hMaterial != 0u) {
        return hMaterial;
    }
    if (m_pfnLoadSkinMaterials) {
        m_pfnLoadSkinMaterials(modelData, hSkin);
        readHandleFromSkin(hMaterial);
    }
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

bool K2Bridge::GetK2ModelBoneInfo(const CIModelAbiView* modelData, uint32_t boneIdx,
                                  std::wstring& outName, int32_t& outParent) const {
    outName.clear();
    outParent = -1;
    if (!modelData || modelData->iType != 0) return false;
    if (boneIdx >= GetK2ModelNumBones(modelData)) return false;
    const uint8_t* boneBytes = nullptr;
    if (m_pfnGetBone) {
        boneBytes = static_cast<const uint8_t*>(m_pfnGetBone(modelData, boneIdx));
    } else {
        const uint8_t* first = nullptr;
        std::memcpy(&first, reinterpret_cast<const uint8_t*>(modelData) + 0x170, sizeof(first));
        if (first) boneBytes = first + static_cast<size_t>(boneIdx) * 0x78u;
    }
    if (!boneBytes) return false;
    K2WString s{};
    std::memcpy(&s, boneBytes + 0x08, sizeof(s));
    outName = ReadWString(s);
    std::memcpy(&outParent, boneBytes + 0x40, sizeof(outParent));
    return true;
}

bool K2Bridge::GetModelBounds(const CIModelAbiView* modelData, float outBounds6[6]) const {
    if (!modelData || !outBounds6) return false;
    std::memcpy(outBounds6, reinterpret_cast<const uint8_t*>(modelData) + 0x48, sizeof(float) * 6u);
    return true;
}

const uint8_t* K2Bridge::FindExportCached(const char* mangledExport) const {
    if (!m_hK2 || !mangledExport) return nullptr;
    thread_local std::string s_expKey;
    s_expKey.assign(mangledExport);
    if (auto it = m_exportAddrCache.find(s_expKey); it != m_exportAddrCache.end()) {
        return it->second;
    }
    const auto* base = static_cast<const uint8_t*>(
        static_cast<const void*>(::GetProcAddress(m_hK2, mangledExport)));
    if (base) {
        m_exportAddrCache.emplace(s_expKey, base);
    }
    return base;
}

void* K2Bridge::FindCvarCached(const wchar_t* name) const {
    if (!m_hK2 || !name || !m_pfnCvarFind || !m_pfnHeapMalloc || !m_pfnHeapFree ||
        !m_ppMicroHeapMgr || !*m_ppMicroHeapMgr) {
        return nullptr;
    }
    thread_local std::wstring s_cvarKey;
    s_cvarKey.assign(name);
    if (auto it = m_cvarPtrCache.find(s_cvarKey); it != m_cvarPtrCache.end()) {
        return it->second;
    }
    K2WString k2s{};
    k2s.storage.inline_buf[0] = L'\0';
    k2s.capacity = 7;
    AssignWString(&k2s, name);
    void* ptr = m_pfnCvarFind(k2s);
    FreeWString(&k2s);
    if (ptr) {
        m_cvarPtrCache.emplace(s_cvarKey, ptr);
    }
    return ptr;
}

int K2Bridge::GetCvarInt(const char* mangledExport, int fallback) const {
    const auto* base = FindExportCached(mangledExport);
    if (!base) return fallback;
    int32_t val = fallback;
    std::memcpy(&val, base + 0x1cc, sizeof(val));
    return val;
}

bool K2Bridge::GetCvarBool(const char* mangledExport, bool fallback) const {
    const auto* base = FindExportCached(mangledExport);
    if (!base) return fallback;
    return base[0x1c9] != 0;
}

float K2Bridge::GetCvarFloat(const char* mangledExport, float fallback) const {
    const auto* base = FindExportCached(mangledExport);
    if (!base) return fallback;
    float val = fallback;
    std::memcpy(&val, base + 0x1cc, sizeof(val));
    return val;
}

bool K2Bridge::GetCvarUIntArray2(const char* mangledExport, uint32_t& outA, uint32_t& outB) const {
    const auto* base = FindExportCached(mangledExport);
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

void K2Bridge::RegisterEngineCvars() const {
    if (!m_hK2 || !m_pfnHeapMalloc || !m_pfnHeapFree || !m_ppMicroHeapMgr || !*m_ppMicroHeapMgr) return;
    using FnFind = void* (*)(const K2WString&);
    using FnCreateInt = void* (*)(const K2WString&, int, int);
    using FnCreateBool = void* (*)(const K2WString&, bool, int);
    using FnCreateFloat = void* (*)(const K2WString&, float, int);
    auto pfnFind = reinterpret_cast<FnFind>(::GetProcAddress(
        m_hK2, "?Find@ICvar@@SAPEAV1@AEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@@Z"));
    auto pfnCreateInt = reinterpret_cast<FnCreateInt>(::GetProcAddress(
        m_hK2, "?CreateInt@ICvar@@SAPEAV?$CCvar@HH@@AEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@HH@Z"));
    auto pfnCreateBool = reinterpret_cast<FnCreateBool>(::GetProcAddress(
        m_hK2, "?CreateBool@ICvar@@SAPEAV?$CCvar@_N_N@@AEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@_NH@Z"));
    auto pfnCreateFloat = reinterpret_cast<FnCreateFloat>(::GetProcAddress(
        m_hK2, "?CreateFloat@ICvar@@SAPEAV?$CCvar@MM@@AEBV?$basic_string@_WU?$char_traits@_W@std@@V?$K2StringAllocator@_W@@@std@@MH@Z"));
    if (!pfnFind || !pfnCreateInt || !pfnCreateBool) return;

    static constexpr int kCvarSaveConfig = 0x100;
    auto ensureInt = [&](const wchar_t* name, int defVal, int flags = kCvarSaveConfig) {
        K2WString k2s{};
        k2s.storage.inline_buf[0] = L'\0';
        k2s.capacity = 7;
        AssignWString(&k2s, name);
        if (!pfnFind(k2s)) pfnCreateInt(k2s, defVal, flags);
        FreeWString(&k2s);
    };
    auto ensureBool = [&](const wchar_t* name, bool defVal, int flags = kCvarSaveConfig) {
        K2WString k2s{};
        k2s.storage.inline_buf[0] = L'\0';
        k2s.capacity = 7;
        AssignWString(&k2s, name);
        if (!pfnFind(k2s)) pfnCreateBool(k2s, defVal, flags);
        FreeWString(&k2s);
    };
    auto ensureFloat = [&](const wchar_t* name, float defVal, int flags = kCvarSaveConfig) {
        if (!pfnCreateFloat) return;
        K2WString k2s{};
        k2s.storage.inline_buf[0] = L'\0';
        k2s.capacity = 7;
        AssignWString(&k2s, name);
        if (!pfnFind(k2s)) pfnCreateFloat(k2s, defVal, flags);
        FreeWString(&k2s);
    };

    ensureInt(L"vid_shaderLightingQuality", 0);
    ensureInt(L"vid_shaderFalloffQuality", 0);
    ensureInt(L"vid_shaderFogQuality", 0);
    ensureInt(L"vid_shaderWaterQuality", 1);
    ensureBool(L"vid_reflections", true);
    ensureBool(L"vid_sceneBuffer", true);
    ensureInt(L"vid_waterDisMapSize", 1);
    ensureInt(L"vid_reflectionMapSize", 1);
    ensureBool(L"vid_shaderRimLighting", true);
    ensureBool(L"vid_shaderSmoothSelfOcclude", true);
    ensureBool(L"vid_shaderFakeSpec", true);

    ensureInt(L"terrain_chunkSize", 64);
    ensureInt(L"water_chunkSize", 64);
    ensureInt(L"foliage_chunkSize", 16);
    ensureBool(L"vid_terrainSinglePass", true);
    ensureBool(L"vid_terrainAlphamap", true);
    ensureBool(L"vid_terrainDerepeat", true);
    ensureBool(L"vid_foliage", true);
    ensureFloat(L"vid_foliageDensity", 1.0f);
    ensureFloat(L"vid_foliageAnimateSpeed", 1.5f);
    ensureFloat(L"vid_foliageAnimateStrength", 10.0f);
    ensureFloat(L"vid_foliageFalloffDistance", 128.0f);
    ensureFloat(L"vid_foliageMaxSlope", 0.7f);

    // Graphics & debugging CVars matching vid_d3d9 / test_suite_server_more
    ensureBool(L"gfx_wireframe", false, 0);
    ensureBool(L"vid_foliageWireframe", false, 0);
    ensureBool(L"gfx_points", false, 0);
    ensureBool(L"vid_drawBones", false, 0);
    ensureBool(L"vid_drawBoneNames", false, 0);
    ensureBool(L"vid_hideTerrain", false, 0);
    ensureBool(L"vid_hideWater", false, 0);
    ensureBool(L"vid_terrainShowNormals", false, 0);
    ensureBool(L"vid_terrainCliffs", true);
    ensureBool(L"vid_terrainLayer1", true);
    ensureBool(L"vid_terrainLayer2", true);
    ensureBool(L"vid_drawParticleSystems", true);
    ensureBool(L"gfx_lighting", true);
    ensureBool(L"gfx_normals", false, 0);
    ensureBool(L"vid_drawMeshNames", false, 0);
    ensureBool(L"vid_drawModelBounds", false, 0);
    ensureInt(L"gfx_textures", 0, 0);
    ensureBool(L"vid_terrainShowGrid", false, 0);
    ensureBool(L"gfx_sky", true);
    ensureInt(L"gl_swapInterval", 0);
}

float K2Bridge::GetNamedCvarFloat(const wchar_t* name, float fallback) const {
    if (!m_pfnCvarGetFlt) return fallback;
    const void* cvar = FindCvarCached(name);
    return cvar ? m_pfnCvarGetFlt(cvar) : fallback;
}

bool K2Bridge::GetTerrainLighting(CVec3f& outAmbient, CVec3f& outSunColor) const {
    if (!m_ppSceneManager || !*m_ppSceneManager || !m_pfnGetTerrainAmbient || !m_pfnGetTerrainSun) {
        return false;
    }
    m_pfnGetTerrainAmbient(*m_ppSceneManager, &outAmbient);
    m_pfnGetTerrainSun(*m_ppSceneManager, &outSunColor);
    return true;
}

float K2Bridge::GetFoliageDrawDistance() const {
    if (!m_ppSceneManager || !*m_ppSceneManager || !m_pfnGetFoliageDist) return 1500.0f;
    return m_pfnGetFoliageDist(*m_ppSceneManager);
}

bool K2Bridge::IsSceneAABBVisible(const float bounds6[6]) const {
    if (!bounds6 || !m_ppSceneManager || !*m_ppSceneManager || !m_pfnAABBIsVisible) return true;
    return m_pfnAABBIsVisible(*m_ppSceneManager, bounds6);
}

ResHandle K2Bridge::RegisterResource(const wchar_t* path, uint32_t type, uint32_t flags) const {
    if (!path || !*path || !m_ppResourceManager || !*m_ppResourceManager || !m_pfnRegisterResource ||
        !m_pfnHeapMalloc || !m_pfnHeapFree || !m_ppMicroHeapMgr || !*m_ppMicroHeapMgr) {
        return 0xffffffffu;
    }
    K2WString k2s{};
    k2s.storage.inline_buf[0] = L'\0';
    k2s.capacity = 7;
    AssignWString(&k2s, path);
    const ResHandle h = m_pfnRegisterResource(*m_ppResourceManager, k2s, type, flags);
    FreeWString(&k2s);
    return h;
}

void K2Bridge::PrecacheModelSkin(ResHandle hModel, uint32_t hSkin) const {
    if (hModel == 0xffffffffu || !m_ppResourceManager || !*m_ppResourceManager || !m_pfnPrecacheSkin) return;
    m_pfnPrecacheSkin(*m_ppResourceManager, hModel, hSkin);
}

bool K2Bridge::ResolveTextureSlotIndices(ResHandle hTexture, int32_t& outIdx0, int32_t& outIdx1) const {
    outIdx0 = -1;
    outIdx1 = -1;
    if (hTexture == 0xffffffffu || !m_ppResourceManager || !*m_ppResourceManager || !m_pfnGetTexture) return false;
    const auto* texObj = static_cast<const CTextureAbiView*>(m_pfnGetTexture(*m_ppResourceManager, hTexture));
    if (!texObj) return false;
    outIdx0 = texObj->iIndex;
    outIdx1 = texObj->iIndex2;
    return outIdx0 >= 0;
}

bool K2Bridge::QueryWorldInfo(const CWorld* world, WorldInfo& out) const {
    if (!world) return false;
    const auto* base = reinterpret_cast<const uint8_t*>(world);
    std::memcpy(&out.tileSize, base + 0xa4, sizeof(out.tileSize));
    std::memcpy(&out.tileWidth, base + 0xb4, sizeof(out.tileWidth));
    std::memcpy(&out.gridWidth, base + 0xb8, sizeof(out.gridWidth));
    std::memcpy(&out.tileHeight, base + 0xc8, sizeof(out.tileHeight));
    std::memcpy(&out.gridHeight, base + 0xcc, sizeof(out.gridHeight));
    std::memcpy(&out.textureScale, base + 0xdc, sizeof(out.textureScale));
    std::memcpy(&out.texelDensity, base + 0xe0, sizeof(out.texelDensity));
    std::memcpy(&out.heightMap, base + 0x2c0, sizeof(out.heightMap));
    std::memcpy(&out.normalMap, base + 0x2d0, sizeof(out.normalMap));
    std::memcpy(&out.tangentMap, base + 0x2d8, sizeof(out.tangentMap));
    std::memcpy(&out.colorMap, base + 0x2e8, sizeof(out.colorMap));
    std::memcpy(&out.materialList, base + 0x2f0, sizeof(out.materialList));
    std::memcpy(&out.textureList, base + 0x2f8, sizeof(out.textureList));
    std::memcpy(&out.tileMaterialMap, base + 0x300, sizeof(out.tileMaterialMap));
    std::memcpy(&out.tileFoliageMap, base + 0x308, sizeof(out.tileFoliageMap));
    std::memcpy(&out.tileSplitMap, base + 0x310, sizeof(out.tileSplitMap));
    std::memcpy(&out.vertexFoliageMap, base + 0x318, sizeof(out.vertexFoliageMap));
    std::memcpy(&out.entityList, base + 0x328, sizeof(out.entityList));
    std::memcpy(&out.tileCliffMap, base + 0x378, sizeof(out.tileCliffMap));
    std::memcpy(&out.waterMap, base + 0x3b0, sizeof(out.waterMap));
    return out.tileWidth > 0 && out.tileHeight > 0 && out.tileSize > 0.0f;
}

bool K2Bridge::IsWorldTileVisible(const CWorld* world, int32_t tx, int32_t ty, int32_t layer) const {
    if (!world || !m_pfnWorldTileVisible) return true;
    return m_pfnWorldTileVisible(world, tx, ty, layer);
}

bool K2Bridge::GetWorldRegion(const CWorld* world, int32_t comp, int32_t rect4[4], void* dst, int32_t pitch) const {
    if (!world || !rect4 || !dst || !m_pfnWorldGetRegion) return false;
    return m_pfnWorldGetRegion(world, comp, rect4, dst, pitch);
}

float K2Bridge::GetWorldTerrainHeight(const CWorld* world, float x, float y) const {
    if (!world || !m_pfnWorldTerrainHeight) return 0.0f;
    return m_pfnWorldTerrainHeight(world, x, y);
}

float K2Bridge::GetHeightGridPoint(void* hmap, int32_t gx, int32_t gy) const {
    if (!hmap || !m_pfnHeightGridPoint) return 0.0f;
    return m_pfnHeightGridPoint(hmap, gx, gy);
}

CVec3f K2Bridge::GetVertexNormal(void* nmap, int32_t gx, int32_t gy) const {
    if (!nmap || !m_pfnGetVertexNormal) return {0.0f, 0.0f, 1.0f};
    const CVec3f* p = m_pfnGetVertexNormal(nmap, gx, gy);
    return p ? *p : CVec3f{0.0f, 0.0f, 1.0f};
}

CVec3f K2Bridge::GetVertexTangent(void* tmap, int32_t gx, int32_t gy) const {
    if (!tmap || !m_pfnGetVertexTangent) return {1.0f, 0.0f, 0.0f};
    const CVec3f* p = m_pfnGetVertexTangent(tmap, gx, gy);
    return p ? *p : CVec3f{1.0f, 0.0f, 0.0f};
}

uint32_t K2Bridge::GetVertexColorRGBA(void* cmap, int32_t gx, int32_t gy) const {
    if (!cmap || !m_pfnGetVertexColor) return 0xffffffffu;
    const uint32_t* p = m_pfnGetVertexColor(cmap, gx, gy);
    return p ? *p : 0xffffffffu;
}

ResHandle K2Bridge::GetMaterialListHandle(void* mlist, uint32_t id) const {
    if (!mlist || !m_pfnGetMaterialHandle) return 0xffffffffu;
    return m_pfnGetMaterialHandle(mlist, id);
}

ResHandle K2Bridge::GetTextureListHandle(void* tlist, uint32_t id) const {
    if (!tlist || !m_pfnGetTextureHandle) return 0xffffffffu;
    return m_pfnGetTextureHandle(tlist, id);
}

uint32_t K2Bridge::GetTileMaterialID(void* tmmap, int32_t tx, int32_t ty, int32_t layer) const {
    if (!tmmap || !m_pfnGetTileMatID) return 0u;
    return m_pfnGetTileMatID(tmmap, tx, ty, layer);
}

uint32_t K2Bridge::GetTileDiffuseTextureID(void* tmmap, int32_t tx, int32_t ty, int32_t layer) const {
    if (!tmmap || !m_pfnGetTileDiffTexID) return 0xffffffffu;
    return m_pfnGetTileDiffTexID(tmmap, tx, ty, layer);
}

uint32_t K2Bridge::GetTileNormalmapTextureID(void* tmmap, int32_t tx, int32_t ty, int32_t layer) const {
    if (!tmmap || !m_pfnGetTileNormTexID) return 0xffffffffu;
    return m_pfnGetTileNormTexID(tmmap, tx, ty, layer);
}

int32_t K2Bridge::GetTileSplit(void* tsmap, int32_t tx, int32_t ty) const {
    if (!tsmap || !m_pfnGetTileSplit) return 0;
    return m_pfnGetTileSplit(tsmap, tx, ty);
}

uint8_t K2Bridge::GetTileCliff(void* tcmap, int32_t tx, int32_t ty) const {
    if (!tcmap || !m_pfnGetTileCliff) return 0;
    return m_pfnGetTileCliff(tcmap, tx, ty);
}

void K2Bridge::CollectWorldEntities(void* entList, std::vector<const void*>& outEnts) const {
    outEnts.clear();
    if (!entList || !m_pfnGetWorldEntity) return;
    const auto* base = static_cast<const uint8_t*>(entList);
    const uint32_t* first = nullptr;
    const uint32_t* last = nullptr;
    std::memcpy(&first, base + 0x98, sizeof(first));
    std::memcpy(&last, base + 0xa0, sizeof(last));
    if (!first || !last || last <= first) return;
    const size_t count = static_cast<size_t>(last - first);
    if (count > 100000u) return;
    outEnts.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t h = first[i];
        if (h == 0xffffffffu) continue;
        if (const void* ent = m_pfnGetWorldEntity(entList, h)) {
            outEnts.push_back(ent);
        }
    }
}

bool K2Bridge::WaterIsTileVisible(void* wmap, int32_t tx, int32_t ty) const {
    if (!wmap || !m_pfnWaterTileVisible) return false;
    return m_pfnWaterTileVisible(wmap, tx, ty);
}

uint32_t K2Bridge::WaterGetMaterialID(void* wmap, int32_t tx, int32_t ty) const {
    if (!wmap || !m_pfnWaterGetMaterial) return 0u;
    const uint32_t* p = m_pfnWaterGetMaterial(wmap, tx, ty);
    return p ? *p : 0u;
}

uint8_t K2Bridge::WaterGetTileSplit(void* wmap, int32_t tx, int32_t ty) const {
    if (!wmap || !m_pfnWaterGetTileSplit) return 0;
    const uint8_t* p = m_pfnWaterGetTileSplit(wmap, tx, ty);
    return p ? *p : 0;
}

uint32_t K2Bridge::WaterGetAlphaFlowmapRGBA(void* wmap, int32_t gx, int32_t gy) const {
    if (!wmap || !m_pfnWaterGetFlowmap) return 0u;
    const uint32_t* p = m_pfnWaterGetFlowmap(wmap, gx, gy);
    return p ? *p : 0u;
}

const uint8_t* K2Bridge::WaterGetAlphaFlowmapBuffer(void* wmap) const {
    if (!wmap || !m_pfnWaterGetFlowBuf) return nullptr;
    return m_pfnWaterGetFlowBuf(wmap);
}

float K2Bridge::WaterGetHeight(void* wmap, int32_t gx, int32_t gy) const {
    if (!wmap || !m_pfnWaterGetHeight) return 0.0f;
    const float* p = m_pfnWaterGetHeight(wmap, gx, gy);
    return p ? *p : 0.0f;
}

CVec3f K2Bridge::WaterGetNormal(void* wmap, int32_t gx, int32_t gy) const {
    if (!wmap || !m_pfnWaterGetNormal) return {0.0f, 0.0f, 1.0f};
    const CVec3f* p = m_pfnWaterGetNormal(wmap, gx, gy);
    return p ? *p : CVec3f{0.0f, 0.0f, 1.0f};
}

CVec3f K2Bridge::WaterGetTangent(void* wmap, int32_t gx, int32_t gy) const {
    if (!wmap || !m_pfnWaterGetTangent) return {1.0f, 0.0f, 0.0f};
    const CVec3f* p = m_pfnWaterGetTangent(wmap, gx, gy);
    return p ? *p : CVec3f{1.0f, 0.0f, 0.0f};
}

uint32_t K2Bridge::FoliageGetTileTextureID(void* tfmap, int32_t tx, int32_t ty, int32_t layer) const {
    if (!tfmap || !m_pfnFoliageTileTexID) return 0xffffffffu;
    return m_pfnFoliageTileTexID(tfmap, tx, ty, layer);
}

uint8_t K2Bridge::FoliageGetNumCrossQuads(void* tfmap, int32_t tx, int32_t ty, int32_t layer) const {
    if (!tfmap || !m_pfnFoliageCrossQuads) return 0;
    return m_pfnFoliageCrossQuads(tfmap, tx, ty, layer);
}

uint8_t K2Bridge::FoliageGetFlags(void* tfmap, int32_t tx, int32_t ty, int32_t layer) const {
    if (!tfmap || !m_pfnFoliageFlags) return 0;
    return m_pfnFoliageFlags(tfmap, tx, ty, layer);
}

float K2Bridge::FoliageGetDensity(void* vfmap, int32_t gx, int32_t gy, int32_t layer) const {
    if (!vfmap || !m_pfnFoliageDensity) return 0.0f;
    return m_pfnFoliageDensity(vfmap, gx, gy, layer);
}

CVec3f K2Bridge::FoliageGetSize(void* vfmap, int32_t gx, int32_t gy, int32_t layer) const {
    if (!vfmap || !m_pfnFoliageSize) return {1.0f, 1.0f, 1.0f};
    const CVec3f* p = m_pfnFoliageSize(vfmap, gx, gy, layer);
    return p ? *p : CVec3f{1.0f, 1.0f, 1.0f};
}

CVec3f K2Bridge::FoliageGetVariance(void* vfmap, int32_t gx, int32_t gy, int32_t layer) const {
    if (!vfmap || !m_pfnFoliageVariance) return {0.0f, 0.0f, 0.0f};
    const CVec3f* p = m_pfnFoliageVariance(vfmap, gx, gy, layer);
    return p ? *p : CVec3f{0.0f, 0.0f, 0.0f};
}

int K2Bridge::GetNamedCvarInt(const wchar_t* name, int fallback) const {
    if (!m_pfnCvarGetInt) return fallback;
    const void* cvar = FindCvarCached(name);
    return cvar ? m_pfnCvarGetInt(cvar) : fallback;
}

bool K2Bridge::GetNamedCvarBool(const wchar_t* name, bool fallback) const {
    if (!m_pfnCvarGetBool) return fallback;
    const void* cvar = FindCvarCached(name);
    return cvar ? m_pfnCvarGetBool(cvar) : fallback;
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