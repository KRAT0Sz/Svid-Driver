#include "sviddriver_x64.h"
#include "k2_bridge.h"
#include "vk_context.h"
#include "vk_shader_compiler.h"

namespace hon_vk {

K2Bridge         g_k2;
VkContext        g_vk;
VkShaderCompiler g_shaders;
WNDPROC          g_mainWndProc = nullptr;
HINSTANCE        g_hInstance = nullptr;

static int VK_Init() {
    g_k2.Init();
    g_k2.RegisterEngineCvars();
    g_k2.LogInfo(L"VK_Init: initializing Vulkan adapters");
    return g_vk.InitAdapters() ? 1 : 0;
}

static void VK_Start() {
    if (!g_vk.StartWindowAndDevice(g_mainWndProc, g_hInstance)) {
        g_k2.LogWarning(L"VK_Start: StartWindowAndDevice failed");
        return;
    }
    g_shaders.Init(g_vk.Device(), L"game\\core\\shaders");
    g_vk.Init3DPipeline(&g_shaders);
    g_k2.LogInfo(L"VK_Start: device, shader compiler, and 3D pipeline ready");
}

static int VK_SetMode() {
    uint32_t w = 0;
    uint32_t h = 0;
    if (!g_k2.GetCvarUIntArray2("?vid_resolution_work@@3V?$CArrayCvar@I@@A", w, h)) {
        g_k2.GetCvarUIntArray2("?vid_resolution@@3V?$CArrayCvar@I@@A", w, h);
    }
    if (w == 0 || h == 0) {
        w = static_cast<uint32_t>(::GetSystemMetrics(SM_CXSCREEN));
        h = static_cast<uint32_t>(::GetSystemMetrics(SM_CYSCREEN));
        if (w == 0 || h == 0) {
            w = 1920u;
            h = 1080u;
        }
    }
    const bool fullscreen = g_k2.GetCvarBool("?vid_fullscreen@@3V?$CCvar@_N_N@@A", false);
    const int bpp = g_k2.GetCvarInt("?vid_bpp@@3V?$CCvar@HH@@A", 32);
    const int hz = g_k2.GetCvarInt("?vid_refreshRate@@3V?$CCvar@HH@@A", 60);
    const int mode = g_vk.SetMode(static_cast<int>(w), static_cast<int>(h), bpp, hz, fullscreen);
    const uint32_t activeW = static_cast<uint32_t>(g_vk.CurrentWidth());
    const uint32_t activeH = static_cast<uint32_t>(g_vk.CurrentHeight());
    if (fullscreen && (activeW != w || activeH != h)) {
        g_k2.SetCvarUIntArray2("?vid_resolution_work@@3V?$CArrayCvar@I@@A", activeW, activeH);
        uint32_t savedW = 0;
        uint32_t savedH = 0;
        if (!g_k2.GetCvarUIntArray2("?vid_resolution@@3V?$CArrayCvar@I@@A", savedW, savedH) ||
            savedW != activeW || savedH != activeH) {
            g_k2.SetCvarUIntArray2("?vid_resolution@@3V?$CArrayCvar@I@@A", activeW, activeH);
        }
    }
    wchar_t msg[128]{};
    ::swprintf_s(msg, L"VK_SetMode: %ux%ux%d @ %dHz active=%ux%u fullscreen=%d mode=%d %s",
                 w, h, bpp, hz, activeW, activeH, fullscreen ? 1 : 0, mode,
                 (mode >= 0 || !fullscreen) ? L"ready" : L"failed");
    g_k2.LogInfo(msg);
    return mode;
}

static bool VK_GetMode(int iMode, SVidMode* pVidMode) {
    return g_vk.GetMode(iMode, pVidMode);
}

static bool VK_GetCurrentMode(SVidMode* pVidMode) {
    return g_vk.GetCurrentMode(pVidMode);
}

static bool VK_IsFullScreen() {
    return g_vk.IsFullscreen();
}

static void VK_Shutdown() {
    g_k2.LogInfo(L"VK_Shutdown: releasing Vulkan resources");
    g_shaders.Shutdown();
    g_vk.Shutdown();
    g_k2.ShutdownConsole();
}

static const char* VK_GetAdapterDescription() {
    return g_vk.GetAdapterDescription();
}

static bool VK_TextureFilteringModeAvailable(ETextureFilteringModes eMode) {
    return g_vk.TextureFilteringAvailable(eMode);
}

static int g_vkFrameCount = 0;

static bool VK_BeginFrame() {
    static bool s_logged = false;
    const bool ok = g_vk.BeginFrame();
    if (!s_logged) {
        s_logged = true;
        g_k2.LogInfo(ok ? L"VK_BeginFrame: first frame started" : L"VK_BeginFrame: failed");
    }
    return ok;
}

static void VK_EndFrame() {
    g_vk.EndFrame();
    ++g_vkFrameCount;
    if (g_vkFrameCount == 1) {
        g_k2.LogInfo(L"VK_EndFrame: first frame presented");
    } else if ((g_vkFrameCount % 60) == 0) {
        g_k2.LogInfo(L"VK_EndFrame: 60 frames elapsed");
    }
}

static void VK_RenderScene(CCamera& camera) {
    static bool s_logged = false;
    if (!s_logged) {
        s_logged = true;
        g_k2.LogInfo(L"VK_RenderScene: first 3D scene pass");
    }
    g_vk.RenderScene(camera);
}

static void VK_Add2dRect(float x, float y, float w, float h,
                         float s1, float t1, float s2, float t2,
                         ResHandle hTexture, int iFlags, uint uiExtra) {
    g_vk.Queue2dRect(x, y, w, h, s1, t1, s2, t2, hTexture, iFlags, uiExtra);
}

static void VK_Add2dQuad(const CVec2f& v1, const CVec2f& v2,
                         const CVec2f& v3, const CVec2f& v4,
                         const CVec2f& t1, const CVec2f& t2,
                         const CVec2f& t3, const CVec2f& t4,
                         ResHandle hTexture, int iFlags, uint uiExtra) {
    g_vk.Queue2dQuad(v1, v2, v3, v4, t1, t2, t3, t4, hTexture, iFlags, uiExtra);
}

static void VK_Add2dTri(const CVec2f& v1, const CVec2f& v2, const CVec2f& v3,
                        const CVec2f& t1, const CVec2f& t2, const CVec2f& t3,
                        ResHandle hTexture, int iFlags, uint uiExtra) {
    g_vk.Queue2dTri(v1, v2, v3, t1, t2, t3, hTexture, iFlags, uiExtra);
}

static void VK_Add2dLine(const CVec2f& v1, const CVec2f& v2,
                         const CVec4f& v4Color1, const CVec4f& v4Color2, int iFlags) {
    (void)iFlags;
    g_vk.Queue2dLine(v1, v2, v4Color1, v4Color2);
}

static void VK_Add2dSmoothLine(const CVec2f& v1, const CVec2f& v2,
                               const CVec4f& v4Color1, const CVec4f& v4Color2, int iFlags) {
    (void)iFlags;
    g_vk.Queue2dLine(v1, v2, v4Color1, v4Color2);
}

static void VK_AddPoint(const CVec3f& v3Point, const CVec4f& v4Color) {
    if (g_vk.state.points3d.size() < 0x2000) {
        g_vk.state.points3d.push_back({v3Point, v4Color});
    }
}

static void VK_AddLine(const CVec3f& v3Start, const CVec3f& v3End, const CVec4f& v4Color) {
    if (g_vk.state.lines3d.size() < 0x2000) {
        g_vk.state.lines3d.push_back({v3Start, v3End, v4Color});
    }
}

static void VK_SetColor(CVec4f v4Color) {
    g_vk.state.color = v4Color;
}

static void VK_Notify(EVidNotifyMessage eMsg, int iParam1, int iParam2, int iParam3,
                      void* pData, const K2WString& sResContext) {
    (void)sResContext;
    const int msg = static_cast<int>(eMsg);
    if (msg == 1 || msg == 8 || msg == 14) {
        wchar_t nmsg[128]{};
        ::swprintf_s(nmsg, L"VK_Notify: msg=%d p1=%d p2=%d p3=%d pData=%p", msg, iParam1, iParam2, iParam3, pData);
        g_k2.LogInfo(nmsg);
    }
    if (msg == 1) { // VID_NOTIFY_NEW_WORLD
        g_vk.pWorld = static_cast<CWorld*>(pData);
        g_vk.OnWorldNotify(msg, iParam1, iParam2, iParam3, pData);
    } else if (msg == 8) { // VID_NOTIFY_WORLD_DESTROYED
        g_vk.OnWorldNotify(msg, iParam1, iParam2, iParam3, pData);
        g_vk.pWorld = nullptr;
    } else {
        g_vk.OnWorldNotify(msg, iParam1, iParam2, iParam3, pData);
    }
}

static void VK_GetFrameBuffer(CBitmap& bmp, const RECT* pRegion) {
    (void)bmp; (void)pRegion;
}

static CVec2f VK_ProjectVertex(const CCamera& cam, const CVec3f& vecVertex) {
    return VkContext::ProjectWorldToScreen(reinterpret_cast<const CCameraAbiView*>(&cam), vecVertex);
}

static CWorld* VK_GetWorld() {
    return g_vk.pWorld;
}

static void VK_SetColorChannel(uint uiChannel, float fValue) {
    if (uiChannel == 0) g_vk.state.colorChannels.x = fValue;
    else if (uiChannel == 1) g_vk.state.colorChannels.y = fValue;
    else if (uiChannel == 2) g_vk.state.colorChannels.z = fValue;
    else if (uiChannel == 3) g_vk.state.colorChannels.w = fValue;
}

static void VK_ResetColorChannels() {
    g_vk.state.colorChannels = {1.0f, 1.0f, 1.0f, 1.0f};
}

static void VK_SetColorChannels(const CVec4f& v4Color) {
    g_vk.state.colorChannels = v4Color;
}

static void* VK_GetHWnd() {
    return g_vk.GetHWnd();
}

static void VK_Clear() {
    g_vk.Clear();
}

static void VK_OpenTextureArchive(bool bNoReload) {
    g_vk.OpenTextureArchive(bNoReload);
}

static void VK_CloseTextureArchive() {
    g_vk.CloseTextureArchive();
}

static void VK_GetTextureList(const K2WString& sPath, const K2WString& sSearch,
                              K2Vector<K2WString>& vResult) {
    g_vk.GetTextureList(sPath, sSearch, vResult);
    static int s_gtlLogCount = 0;
    if (s_gtlLogCount < 8) {
        ++s_gtlLogCount;
        const std::wstring wp = g_k2.ReadWString(sPath);
        const std::wstring ws = g_k2.ReadWString(sSearch);
        const size_t cnt = (vResult.first && vResult.last >= vResult.first)
            ? static_cast<size_t>(vResult.last - vResult.first) : 0u;
        wchar_t msg[320]{};
        ::swprintf_s(msg, L"VK_GetTextureList #%d: path='%ls' search='%ls' -> %zu results",
                     s_gtlLogCount, wp.c_str(), ws.c_str(), cnt);
        g_k2.LogInfo(msg);
    }
}

static bool VK_TextureExists(const K2WString& sFilename, uint uiTextureFlags) {
    return g_vk.TextureExists(sFilename, uiTextureFlags);
}

static int VK_RegisterTexture(CTexture* pTexture) {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_RegisterTexture: first call"); }
    return g_vk.RegisterTexture(reinterpret_cast<CTextureAbiView*>(pTexture));
}

static void VK_Update2DTexture(CTexture* pTexture) {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_Update2DTexture: first call"); }
    g_vk.Update2DTexture(reinterpret_cast<CTextureAbiView*>(pTexture));
}

static void VK_GetTextureInfo(const CTexture* pTexture, STextureInfo* pInfo) {
    g_vk.GetTextureInfo(reinterpret_cast<const CTextureAbiView*>(pTexture), pInfo);
}

static void VK_UnregisterTexture(CTexture* pTexture) {
    auto* view = reinterpret_cast<CTextureAbiView*>(pTexture);
    if (!view) return;
    static int s_unregCount = 0;
    ++s_unregCount;
    const std::wstring wp = g_k2.ReadWString(view->sPath);
    if (s_unregCount <= 5 || wp.find(L"anims/") != std::wstring::npos) {
        wchar_t msg[256]{};
        ::swprintf_s(msg, L"VK_UnregisterTexture #%d: idx=%d path='%ls'",
                     s_unregCount, view->iIndex, wp.c_str());
        g_k2.LogInfo(msg);
    }
    g_vk.FreeTextureSlot(view->iIndex);
    view->iIndex = -1;
    view->iIndex2 = -1;
}

static bool VK_CreateRenderTargetTexture(CDynamicTexture* pTex, uint w, uint h) {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_CreateRenderTargetTexture: first call"); }
    return g_vk.CreateRenderTarget(pTex, w, h);
}

static bool VK_SetRenderTarget(const CDynamicTexture* pTex) {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_SetRenderTarget: first call"); }
    return g_vk.SetRenderTarget(pTex);
}

static void VK_BeginRenderToTexture() {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_BeginRenderToTexture: first call"); }
}

static void VK_EndRenderToTexture() {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_EndRenderToTexture: first call"); }
}

static bool VK_RestoreRenderTarget() {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_RestoreRenderTarget: first call"); }
    return g_vk.RestoreRenderTarget();
}

static bool VK_ResizeRenderTargetTexture(CDynamicTexture* pTex, uint w, uint h) {
    return g_vk.ResizeRenderTarget(pTex, w, h);
}

static int VK_RegisterVertexShader(CVertexShader* pVS) {
    auto* view = reinterpret_cast<CShaderAbiView*>(pVS);
    const int idx = g_shaders.RegisterShader(view, false);
    if (view) {
        view->iIndex = idx;
        if (idx < 0) {
            std::wstring w = L"RegisterVertexShader failed: ";
            w += g_k2.ReadWString(view->sPath);
            g_k2.LogWarning(w.c_str());
        }
    }
    return 0;
}

static void VK_UnregisterVertexShader(CVertexShader* pVS) {
    auto* view = reinterpret_cast<CShaderAbiView*>(pVS);
    if (!view) return;
    g_shaders.UnregisterShader(view->iIndex, false);
    view->iIndex = -1;
}

static int VK_RegisterPixelShader(CPixelShader* pPS) {
    auto* view = reinterpret_cast<CShaderAbiView*>(pPS);
    const int idx = g_shaders.RegisterShader(view, true);
    if (view) {
        view->iIndex = idx;
        if (idx < 0) {
            std::wstring w = L"RegisterPixelShader failed: ";
            w += g_k2.ReadWString(view->sPath);
            g_k2.LogWarning(w.c_str());
        }
    }
    return 0;
}

static void VK_UnregisterPixelShader(CPixelShader* pPS) {
    auto* view = reinterpret_cast<CShaderAbiView*>(pPS);
    if (!view) return;
    g_shaders.UnregisterShader(view->iIndex, true);
    view->iIndex = -1;
}

static void VK_RegisterShaderPair(CVertexShader* pVS, CPixelShader* pPS) {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_RegisterShaderPair: first call"); }
    auto* vs = reinterpret_cast<CShaderAbiView*>(pVS);
    auto* ps = reinterpret_cast<CShaderAbiView*>(pPS);
    g_shaders.LinkPair(vs ? vs->iIndex : -1, ps ? ps->iIndex : -1);
}

static int VK_RegisterModel(CModel* pModel) {
    static bool s_logged = false;
    if (!s_logged) { s_logged = true; g_k2.LogInfo(L"VK_RegisterModel: first call"); }
    return (g_vk.RegisterModel(reinterpret_cast<CModelAbiView*>(pModel)) >= 0) ? 1 : 0;
}

static void VK_UnregisterModel(CModel* pModel) {
    g_vk.UnregisterModel(reinterpret_cast<CModelAbiView*>(pModel));
}

static const CCamera* VK_GetCamera() {
    return g_vk.pCamera;
}

static void VK_RenderFogofWar(float fClear, bool bTexture, float fLerp) {
    g_vk.RenderFogofWar(fClear, bTexture, fLerp);
}

static void VK_UpdateFogofWar(const CBitmap& cBmp) {
    g_vk.UpdateFogofWar(reinterpret_cast<const CBitmapAbiView*>(&cBmp));
}

static void VK_ShowCursor(bool bShow) {
    g_vk.SetCursorVisible(bShow);
}

static void VK_SetCursor(ResHandle hCursor) {
    g_vk.SetCursorResource(hCursor);
}

static CVec4f VK_GetTextureColor(CTexture* pTexture) {
    return g_vk.GetTextureColor(reinterpret_cast<const CTextureAbiView*>(pTexture));
}

static bool VK_GetTextureFormatSupport(ETextureFormat eFormat) {
    return g_vk.IsTextureFormatSupported(eFormat);
}

static void VK_GetTextureMaxWidthHeight(uint& uiMaxWidth, uint& uiMaxHeight) {
    g_vk.GetTextureMaxDimensions(uiMaxWidth, uiMaxHeight);
}

static bool VK_GetAAMode(int iMode, SAAMode* pAAMode) {
    return g_vk.GetAAMode(iMode, pAAMode);
}

static bool VK_GetCurrentAAMode(SAAMode* pAAMode) {
    return g_vk.GetCurrentAAMode(pAAMode);
}

} // namespace hon_vk

extern "C" void InitAPIs(hon_vk::SVidDriver* pVidDriver, WNDPROC MainWndProc, HINSTANCE hInstance) {
    hon_vk::g_mainWndProc = MainWndProc;
    hon_vk::g_hInstance = hInstance;
    hon_vk::g_k2.Init();
    hon_vk::g_k2.LogInfo(L"InitAPIs: SVidDriver entrypoints bound");

    if (!pVidDriver) return;

    hon_vk::g_k2.AssignWString(&pVidDriver->sDriverName, L"Vulkan [HLSL/SPIR-V]");

    pVidDriver->Init                          = hon_vk::VK_Init;
    pVidDriver->Start                         = hon_vk::VK_Start;
    pVidDriver->SetMode                       = hon_vk::VK_SetMode;
    pVidDriver->GetMode                       = hon_vk::VK_GetMode;
    pVidDriver->GetCurrentMode                = hon_vk::VK_GetCurrentMode;
    pVidDriver->IsFullScreen                  = hon_vk::VK_IsFullScreen;
    pVidDriver->Shutdown                      = hon_vk::VK_Shutdown;
    pVidDriver->GetAdapterDescription         = hon_vk::VK_GetAdapterDescription;
    pVidDriver->TextureFilteringModeAvailable = hon_vk::VK_TextureFilteringModeAvailable;
    pVidDriver->BeginFrame                    = hon_vk::VK_BeginFrame;
    pVidDriver->EndFrame                      = hon_vk::VK_EndFrame;
    pVidDriver->RenderScene                   = hon_vk::VK_RenderScene;
    pVidDriver->Add2dRect                     = hon_vk::VK_Add2dRect;
    pVidDriver->Add2dQuad                     = hon_vk::VK_Add2dQuad;
    pVidDriver->Add2dTri                      = hon_vk::VK_Add2dTri;
    pVidDriver->Add2dLine                     = hon_vk::VK_Add2dLine;
    pVidDriver->Add2dSmoothLine               = hon_vk::VK_Add2dSmoothLine;
    pVidDriver->AddPoint                      = hon_vk::VK_AddPoint;
    pVidDriver->AddLine                       = hon_vk::VK_AddLine;
    pVidDriver->SetColor                      = hon_vk::VK_SetColor;
    pVidDriver->Notify                        = hon_vk::VK_Notify;
    pVidDriver->GetFrameBuffer                = hon_vk::VK_GetFrameBuffer;
    pVidDriver->ProjectVertex                 = hon_vk::VK_ProjectVertex;
    pVidDriver->GetWorld                      = hon_vk::VK_GetWorld;
    pVidDriver->SetColorChannel               = hon_vk::VK_SetColorChannel;
    pVidDriver->ResetColorChannels            = hon_vk::VK_ResetColorChannels;
    pVidDriver->SetColorChannels              = hon_vk::VK_SetColorChannels;
    pVidDriver->GetHWnd                       = hon_vk::VK_GetHWnd;
    pVidDriver->Clear                         = hon_vk::VK_Clear;
    pVidDriver->OpenTextureArchive            = hon_vk::VK_OpenTextureArchive;
    pVidDriver->CloseTextureArchive           = hon_vk::VK_CloseTextureArchive;
    pVidDriver->GetTextureList                = hon_vk::VK_GetTextureList;
    pVidDriver->TextureExists                 = hon_vk::VK_TextureExists;
    pVidDriver->RegisterTexture               = hon_vk::VK_RegisterTexture;
    pVidDriver->Update2DTexture               = hon_vk::VK_Update2DTexture;
    pVidDriver->GetTextureInfo                = hon_vk::VK_GetTextureInfo;
    pVidDriver->UnregisterTexture             = hon_vk::VK_UnregisterTexture;
    pVidDriver->CreateRenderTargetTexture     = hon_vk::VK_CreateRenderTargetTexture;
    pVidDriver->SetRenderTarget               = hon_vk::VK_SetRenderTarget;
    pVidDriver->BeginRenderToTexture          = hon_vk::VK_BeginRenderToTexture;
    pVidDriver->EndRenderToTexture            = hon_vk::VK_EndRenderToTexture;
    pVidDriver->RestoreRenderTarget           = hon_vk::VK_RestoreRenderTarget;
    pVidDriver->ResizeRenderTargetTexture     = hon_vk::VK_ResizeRenderTargetTexture;
    pVidDriver->RegisterVertexShader          = hon_vk::VK_RegisterVertexShader;
    pVidDriver->UnregisterVertexShader        = hon_vk::VK_UnregisterVertexShader;
    pVidDriver->RegisterPixelShader           = hon_vk::VK_RegisterPixelShader;
    pVidDriver->UnregisterPixelShader         = hon_vk::VK_UnregisterPixelShader;
    pVidDriver->RegisterShaderPair            = hon_vk::VK_RegisterShaderPair;
    pVidDriver->RegisterModel                 = hon_vk::VK_RegisterModel;
    pVidDriver->UnregisterModel               = hon_vk::VK_UnregisterModel;
    pVidDriver->GetCamera                     = hon_vk::VK_GetCamera;
    pVidDriver->RenderFogofWar                = hon_vk::VK_RenderFogofWar;
    pVidDriver->UpdateFogofWar                = hon_vk::VK_UpdateFogofWar;
    pVidDriver->ShowCursor                    = hon_vk::VK_ShowCursor;
    pVidDriver->SetCursor                     = hon_vk::VK_SetCursor;
    pVidDriver->GetTextureColor               = hon_vk::VK_GetTextureColor;
    pVidDriver->GetTextureFormatSupport       = hon_vk::VK_GetTextureFormatSupport;
    pVidDriver->GetTextureMaxWidthHeight      = hon_vk::VK_GetTextureMaxWidthHeight;
    pVidDriver->GetAAMode                     = hon_vk::VK_GetAAMode;
    pVidDriver->GetCurrentAAMode              = hon_vk::VK_GetCurrentAAMode;
}
