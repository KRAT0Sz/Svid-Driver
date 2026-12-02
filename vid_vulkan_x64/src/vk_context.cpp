#include "vk_context.h"
#include "k2_bridge.h"
#include "vk_builtin_shaders.h"
#include "vk_shader_compiler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_set>

namespace hon_vk {

extern K2Bridge g_k2;

namespace {

constexpr float kPiOver360 = 0.008726646259971648f;

uint32_t CalcBlockCompressedSize(uint32_t w, uint32_t h, uint32_t bytesPerBlock) {
    const uint32_t bw = std::max(1u, (w + 3u) / 4u);
    const uint32_t bh = std::max(1u, (h + 3u) / 4u);
    return bw * bh * bytesPerBlock;
}

std::wstring BuildCubeFacePath(const std::wstring& basePath, const wchar_t* suffix) {
    const size_t dot = basePath.rfind(L'.');
    const size_t slash = basePath.find_last_of(L"/\\");
    if (dot != std::wstring::npos && (slash == std::wstring::npos || dot > slash)) {
        return basePath.substr(0, dot) + suffix + basePath.substr(dot);
    }
    return basePath + suffix;
}

bool DecodeBitmapToRGBA8(const CBitmapAbiView& bmp, std::vector<uint8_t>& outRgba, CVec4f& outAvg) {
    if (!bmp.pData || bmp.iWidth <= 0 || bmp.iHeight <= 0) return false;
    const uint32_t w = static_cast<uint32_t>(bmp.iWidth);
    const uint32_t h = static_cast<uint32_t>(bmp.iHeight);
    const size_t pixelCount = static_cast<size_t>(w) * h;
    if (bmp.iSize < static_cast<int32_t>(pixelCount)) return false;

    const uint32_t bpp = std::clamp(static_cast<uint32_t>(bmp.iSize) / static_cast<uint32_t>(pixelCount), 1u, 4u);

    int32_t rc = bmp.iRedChannel;
    int32_t gc = bmp.iGreenChannel;
    int32_t bc = bmp.iBlueChannel;
    int32_t ac = bmp.iAlphaChannel;
    if (rc == 0 && gc == 0 && bc == 0 && ac == 0) {
        switch (bmp.iBMPType) {
            case BITMAP_ALPHA:           rc = -2; gc = -2; bc = -2; ac = 0; break;
            case BITMAP_GRAYSCALE:       rc = 0;  gc = 0;  bc = 0;  ac = -2; break;
            case BITMAP_LUMINANCE_ALPHA: rc = 0;  gc = 0;  bc = 0;  ac = (bpp >= 2 ? 1 : -2); break;
            case BITMAP_RGB:             rc = 0;  gc = (bpp > 1 ? 1 : 0); bc = (bpp > 2 ? 2 : 0); ac = -2; break;
            default:                     rc = 0;  gc = (bpp > 1 ? 1 : 0); bc = (bpp > 2 ? 2 : 0); ac = (bpp > 3 ? 3 : -2); break;
        }
    }

    auto readChan = [&](const uint8_t* px, int32_t ch) -> uint8_t {
        if (ch == -3) return 0;
        if (ch == -2) return 255;
        if (ch >= 0 && static_cast<uint32_t>(ch) < bpp) return px[ch];
        return 255;
    };

    outRgba.resize(pixelCount * 4u);
    uint64_t rSum = 0, gSum = 0, bSum = 0, aSum = 0;
    for (size_t i = 0; i < pixelCount; ++i) {
        const uint8_t* src = bmp.pData + i * bpp;
        const uint8_t r = readChan(src, rc);
        const uint8_t g = readChan(src, gc);
        const uint8_t b = readChan(src, bc);
        const uint8_t a = readChan(src, ac);
        outRgba[i * 4 + 0] = r;
        outRgba[i * 4 + 1] = g;
        outRgba[i * 4 + 2] = b;
        outRgba[i * 4 + 3] = a;
        rSum += r;
        gSum += g;
        bSum += b;
        aSum += a;
    }
    const float inv = 1.0f / (static_cast<float>(pixelCount) * 255.0f);
    outAvg = {
        static_cast<float>(rSum) * inv,
        static_cast<float>(gSum) * inv,
        static_cast<float>(bSum) * inv,
        static_cast<float>(aSum) * inv
    };
    return true;
}

void MulMat4(const float a[16], const float b[16], float out[16]) {
    float r[16]{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            r[i * 4 + j] = a[i * 4 + 0] * b[0 * 4 + j] +
                           a[i * 4 + 1] * b[1 * 4 + j] +
                           a[i * 4 + 2] * b[2 * 4 + j] +
                           a[i * 4 + 3] * b[3 * 4 + j];
        }
    }
    std::memcpy(out, r, sizeof(r));
}

void BuildCameraViewMatrices(const CCameraAbiView* cam, const VkExtent2D& swapExtent,
                             float outView[16], float outViewOffset[16], float outProj[16]) {
    (void)swapExtent;
    const float r[3] = { cam ? cam->vAxisRight[0]   : 1.0f, cam ? cam->vAxisRight[1]   : 0.0f, cam ? cam->vAxisRight[2]   : 0.0f };
    const float f[3] = { cam ? cam->vAxisForward[0] : 0.0f, cam ? cam->vAxisForward[1] : 1.0f, cam ? cam->vAxisForward[2] : 0.0f };
    const float u[3] = { cam ? cam->vAxisUp[0]      : 0.0f, cam ? cam->vAxisUp[1]      : 0.0f, cam ? cam->vAxisUp[2]      : 1.0f };
    const float o[3] = { cam ? cam->v3Origin[0]     : 0.0f, cam ? cam->v3Origin[1]     : 0.0f, cam ? cam->v3Origin[2]     : 0.0f };

    // mViewOffset is pure world-space translation T(-cameraOrigin) so PositionOffset stays world space.
    std::memset(outViewOffset, 0, sizeof(float) * 16);
    outViewOffset[0] = 1.0f;
    outViewOffset[5] = 1.0f;
    outViewOffset[10] = 1.0f;
    outViewOffset[12] = -o[0];
    outViewOffset[13] = -o[1];
    outViewOffset[14] = -o[2];
    outViewOffset[15] = 1.0f;

    // Row-vector mul(v, M): columns store Right, Up, Forward camera basis.
    std::memset(outView, 0, sizeof(float) * 16);
    outView[0] = r[0];  outView[1] = u[0];  outView[2] = f[0];
    outView[4] = r[1];  outView[5] = u[1];  outView[6] = f[1];
    outView[8] = r[2];  outView[9] = u[2];  outView[10] = f[2];
    outView[12] = -(o[0] * r[0] + o[1] * r[1] + o[2] * r[2]);
    outView[13] = -(o[0] * u[0] + o[1] * u[1] + o[2] * u[2]);
    outView[14] = -(o[0] * f[0] + o[1] * f[1] + o[2] * f[2]);
    outView[15] = 1.0f;

    const float zn = (cam && cam->fZNear > 0.001f) ? cam->fZNear : 1.0f;
    const float zf = (cam && cam->fZFar > zn + 1.0f) ? cam->fZFar : 10000.0f;
    const float q = zf / (zf - zn);

    std::memset(outProj, 0, sizeof(float) * 16);
    if (cam && (cam->iFlags & K2_CAM_ORTHO) && cam->fOrthoWidth > 0.0f && cam->fOrthoHeight > 0.0f) {
        const float rq = 1.0f / (zf - zn);
        outProj[0]  = 2.0f / cam->fOrthoWidth;
        outProj[5]  = -2.0f / cam->fOrthoHeight;
        outProj[10] = rq;
        outProj[14] = -zn * rq;
        outProj[15] = 1.0f;
    } else {
        const float fovX = (cam && cam->fFovX > 1.0f) ? cam->fFovX : 90.0f;
        const float fovY = (cam && cam->fFovY > 1.0f) ? cam->fFovY : 59.0f;
        const float fy0 = 1.0f / std::tanf(fovY * kPiOver360);
        const float fx0 = (cam && cam->fAspect > 0.01f) ? (fy0 / cam->fAspect) : (1.0f / std::tanf(fovX * kPiOver360));
        if (cam && (cam->iFlags & K2_CAM_INVERSEPROJECTION)) {
            outProj[0]  = fx0;
            outProj[5]  = -fy0;
            outProj[10] = 0.5f;
            outProj[11] = 1.0f;
            outProj[14] = -0.5f * zn;
        } else if (cam && (cam->iFlags & K2_CAM_INFINITE)) {
            outProj[0]  = fx0;
            outProj[5]  = -fy0;
            outProj[10] = 1.0f;
            outProj[11] = 1.0f;
            outProj[14] = -zn;
        } else if (cam && (cam->iFlags & K2_CAM_CUBEPROJECTION)) {
            outProj[0]  = fx0;
            outProj[5]  = -fy0;
            outProj[10] = (zf + zn) / (zf - zn);
            outProj[11] = 1.0f;
            outProj[14] = -(2.0f * zf * zn) / (zf - zn);
        } else {
            float fx = fx0;
            float fy = fy0;
            float shiftX = 0.0f;
            float shiftY = 0.0f;

            if (cam && cam->bClipped != 0) {
                // Reconstruct exact off-center frustum matching k2_x64 PrepCamera + vid_d3d9_x64
                // when UI <modelpanel> viewports clip against left/right/top/bottom screen edges.
                const float r0 = zn / fx0;
                const float t0 = zn / fy0;
                const float fl = -r0 + 2.0f * r0 * cam->fCropLeft;
                const float fr =  r0 + 2.0f * r0 * (cam->fCropLeft + cam->fCropRightAdd);
                const float ft =  t0 - 2.0f * t0 * cam->fCropTop;
                const float fb = -t0 - 2.0f * t0 * (cam->fCropTop + cam->fCropBottomAdd);
                const float wFrust = fr - fl;
                const float hFrust = ft - fb;
                if (wFrust > 1e-5f * zn && hFrust > 1e-5f * zn) {
                    fx = (2.0f * zn) / wFrust;
                    fy = (2.0f * zn) / hFrust;
                    shiftX = -(fr + fl) / wFrust;
                    shiftY =  (fb + ft) / hFrust;
                }
            }

            outProj[0] = fx;
            outProj[5] = -fy;
            outProj[8] = shiftX;
            outProj[9] = shiftY;
            outProj[10] = q;
            outProj[11] = 1.0f;
            outProj[14] = -q * zn;
        }
    }
}

} // namespace

bool VkContext::InitAdapters() {
    EnumerateDisplayAndAAModes();
    return CreateInstanceAndSelectDevice();
}

void VkContext::EnumerateDisplayAndAAModes() {
    m_modes.clear();

    // Mode 0 is always the desktop resolution (matching vid_d3d9_x64), preventing
    // invalid/low saved modes or uninitialized defaults from sticking at 640x480.
    DEVMODEW desktopDm{};
    desktopDm.dmSize = sizeof(desktopDm);
    int32_t deskW = 0;
    int32_t deskH = 0;
    int32_t deskBpp = 32;
    int32_t deskHz = 60;
    if (::EnumDisplaySettingsW(nullptr, ENUM_REGISTRY_SETTINGS, &desktopDm) &&
        desktopDm.dmPelsWidth > 0 && desktopDm.dmPelsHeight > 0) {
        deskW = static_cast<int32_t>(desktopDm.dmPelsWidth);
        deskH = static_cast<int32_t>(desktopDm.dmPelsHeight);
        deskBpp = desktopDm.dmBitsPerPel > 0 ? static_cast<int32_t>(desktopDm.dmBitsPerPel) : 32;
        deskHz = desktopDm.dmDisplayFrequency > 0 ? static_cast<int32_t>(desktopDm.dmDisplayFrequency) : 60;
    } else {
        deskW = ::GetSystemMetrics(SM_CXSCREEN);
        deskH = ::GetSystemMetrics(SM_CYSCREEN);
        if (deskW <= 0 || deskH <= 0) {
            deskW = 1920;
            deskH = 1080;
        }
    }
    wchar_t deskBuf[64]{};
    ::swprintf_s(deskBuf, L"Desktop (%dx%dx%d@%d)", deskW, deskH, deskBpp, deskHz);
    m_modes.push_back({deskBuf, deskW, deskH, deskBpp, deskHz});

    // Query active physical panel dimensions so virtual GPU/DSR modes larger than
    // the monitor (e.g. 7680x4320 on a 1080p panel) do not clutter the menu.
    int32_t maxMonitorW = deskW;
    int32_t maxMonitorH = deskH;
    UINT32 numPaths = 0;
    UINT32 numDcModes = 0;
    if (::GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &numPaths, &numDcModes) == ERROR_SUCCESS &&
        numPaths > 0 && numDcModes > 0) {
        std::vector<DISPLAYCONFIG_PATH_INFO> paths(numPaths);
        std::vector<DISPLAYCONFIG_MODE_INFO> dcModes(numDcModes);
        if (::QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &numPaths, paths.data(),
                                 &numDcModes, dcModes.data(), nullptr) == ERROR_SUCCESS) {
            for (UINT32 p = 0; p < numPaths; ++p) {
                const UINT32 sIdx = paths[p].sourceInfo.modeInfoIdx;
                const UINT32 tIdx = paths[p].targetInfo.modeInfoIdx;
                if (sIdx >= numDcModes || tIdx >= numDcModes) continue;
                const auto& sm = dcModes[sIdx];
                const auto& tm = dcModes[tIdx];
                if (sm.infoType != DISPLAYCONFIG_MODE_INFO_TYPE_SOURCE ||
                    tm.infoType != DISPLAYCONFIG_MODE_INFO_TYPE_TARGET) {
                    continue;
                }
                if (numPaths == 1 || (sm.sourceMode.position.x == 0 && sm.sourceMode.position.y == 0)) {
                    const auto& active = tm.targetMode.targetVideoSignalInfo.activeSize;
                    if (active.cx > 0 && active.cy > 0) {
                        maxMonitorW = std::max(maxMonitorW, static_cast<int32_t>(active.cx));
                        maxMonitorH = std::max(maxMonitorH, static_cast<int32_t>(active.cy));
                    }
                }
            }
        }
    }

    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    for (DWORD i = 0; ::EnumDisplaySettingsW(nullptr, i, &dm); ++i) {
        if (dm.dmBitsPerPel < 32 || dm.dmPelsWidth < 800 || dm.dmPelsHeight < 600) {
            continue;
        }
        const int32_t modeW = static_cast<int32_t>(dm.dmPelsWidth);
        const int32_t modeH = static_cast<int32_t>(dm.dmPelsHeight);
        if (modeW > maxMonitorW || modeH > maxMonitorH) {
            continue;
        }
        const int32_t modeBpp = static_cast<int32_t>(dm.dmBitsPerPel);
        const int32_t modeHz = static_cast<int32_t>(dm.dmDisplayFrequency ? dm.dmDisplayFrequency : 60);
        bool dup = false;
        for (size_t n = 1; n < m_modes.size(); ++n) {
            const auto& m = m_modes[n];
            if (m.w == modeW && m.h == modeH && m.bpp == modeBpp && m.hz == modeHz) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            wchar_t buf[64]{};
            ::swprintf_s(buf, L"%dx%dx%d", modeW, modeH, modeBpp);
            m_modes.push_back({buf, modeW, modeH, modeBpp, modeHz});
        }
    }
    if (m_modes.size() <= 1) {
        wchar_t buf[64]{};
        ::swprintf_s(buf, L"%dx%dx%d", deskW, deskH, deskBpp);
        m_modes.push_back({buf, deskW, deskH, deskBpp, deskHz});
    }
    // Present monitor resolutions descending from native size so the top of the UI dropdown
    // immediately lists the display's native resolution down to 800x600.
    std::sort(m_modes.begin() + 1, m_modes.end(), [](const auto& a, const auto& b) {
        if (a.w != b.w) return a.w > b.w;
        if (a.h != b.h) return a.h > b.h;
        if (a.hz != b.hz) return a.hz > b.hz;
        return a.bpp > b.bpp;
    });
    m_curMode = m_modes[0];

    m_aaModes.clear();
    m_aaModes.push_back({L"None", 1, 0});
    m_aaModes.push_back({L"2x MSAA", 2, 0});
    m_aaModes.push_back({L"4x MSAA", 4, 0});
    m_curAA = m_aaModes[0];
}

bool VkContext::CreateInstanceAndSelectDevice() {
    if (m_instance != VK_NULL_HANDLE) return true;

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Heroes of Newerth x64 Vulkan";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "K2";
    appInfo.engineVersion = VK_MAKE_VERSION(2, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    const char* exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
    };

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &appInfo;
    ici.enabledExtensionCount = static_cast<uint32_t>(std::size(exts));
    ici.ppEnabledExtensionNames = exts;

    if (::vkCreateInstance(&ici, nullptr, &m_instance) != VK_SUCCESS) {
        g_k2.LogWarning(L"vkCreateInstance failed");
        return false;
    }

    uint32_t devCount = 0;
    ::vkEnumeratePhysicalDevices(m_instance, &devCount, nullptr);
    if (devCount == 0) {
        g_k2.LogWarning(L"No Vulkan physical devices found");
        return false;
    }

    std::vector<VkPhysicalDevice> devs(devCount);
    ::vkEnumeratePhysicalDevices(m_instance, &devCount, devs.data());

    m_physDevice = devs[0];
    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties p{};
        ::vkGetPhysicalDeviceProperties(pd, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            m_physDevice = pd;
            break;
        }
    }
    ::vkGetPhysicalDeviceProperties(m_physDevice, &m_physProps);
    m_adapterDesc = m_physProps.deviceName;
    wchar_t gpuNameW[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]{};
    ::MultiByteToWideChar(CP_UTF8, 0, m_physProps.deviceName, -1, gpuNameW, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
    std::wstring gpuMsg = L"Selected Vulkan GPU: ";
    gpuMsg += gpuNameW;
    g_k2.LogInfo(gpuMsg.c_str());
    return true;
}

bool VkContext::StartWindowAndDevice(WNDPROC wndProc, HINSTANCE hInstance) {
    m_wndProc = wndProc;
    m_hInstance = hInstance ? hInstance : ::GetModuleHandleW(nullptr);
    if (m_instance == VK_NULL_HANDLE && !InitAdapters()) {
        return false;
    }

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
    wc.lpfnWndProc = m_wndProc ? m_wndProc : ::DefWindowProcW;
    wc.hInstance = m_hInstance;
    wc.lpszClassName = L"K2_Vulkan";
    ::RegisterClassExW(&wc);

    const bool allowResize = g_k2.GetCvarBool("?vid_windowResize@@3V?$CCvar@_N_N@@A", false);
    const DWORD style = m_fullscreen
        ? (WS_POPUP | WS_VISIBLE)
        : (WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE |
           (allowResize ? WS_THICKFRAME : 0u));
    RECT winRect{0, 0, m_curMode.w, m_curMode.h};
    if (!m_fullscreen) {
        ::AdjustWindowRectEx(&winRect, style, FALSE, 0);
    }
    m_hWnd = ::CreateWindowExW(
        0, L"K2_Vulkan", L"Heroes of Newerth",
        style, 0, 0,
        winRect.right - winRect.left, winRect.bottom - winRect.top,
        nullptr, nullptr, m_hInstance, nullptr);
    if (!m_hWnd) {
        g_k2.LogWarning(L"CreateWindowExW failed");
        return false;
    }
    g_k2.SetSystemWindowHandle(m_hWnd);
    if (cursorHandle != 0xffffffffu) {
        const ResHandle pending = cursorHandle;
        cursorHandle = 0xffffffffu;
        SetCursorResource(pending);
    }

    VkWin32SurfaceCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    sci.hinstance = m_hInstance;
    sci.hwnd = m_hWnd;
    if (::vkCreateWin32SurfaceKHR(m_instance, &sci, nullptr, &m_surface) != VK_SUCCESS) {
        return false;
    }

    uint32_t qCount = 0;
    ::vkGetPhysicalDeviceQueueFamilyProperties(m_physDevice, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    ::vkGetPhysicalDeviceQueueFamilyProperties(m_physDevice, &qCount, qProps.data());

    for (uint32_t i = 0; i < qCount; ++i) {
        if ((qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            m_graphicsFamily = i;
        }
        VkBool32 presentSupport = VK_FALSE;
        ::vkGetPhysicalDeviceSurfaceSupportKHR(m_physDevice, i, m_surface, &presentSupport);
        if (presentSupport) {
            m_presentFamily = i;
        }
        if (m_graphicsFamily != UINT32_MAX && m_presentFamily != UINT32_MAX) break;
    }
    if (m_graphicsFamily == UINT32_MAX || m_presentFamily == UINT32_MAX) {
        return false;
    }

    float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qInfos;
    for (uint32_t fam : {m_graphicsFamily, m_presentFamily}) {
        bool exists = false;
        for (const auto& qi : qInfos) {
            if (qi.queueFamilyIndex == fam) { exists = true; break; }
        }
        if (!exists) {
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = fam;
            qci.queueCount = 1;
            qci.pQueuePriorities = &prio;
            qInfos.push_back(qci);
        }
    }

    VkPhysicalDeviceFeatures supported{};
    ::vkGetPhysicalDeviceFeatures(m_physDevice, &supported);
    VkPhysicalDeviceFeatures enabled{};
    if (supported.samplerAnisotropy) {
        enabled.samplerAnisotropy = VK_TRUE;
        m_supportsAnisotropy = true;
    }
    if (supported.textureCompressionBC) {
        enabled.textureCompressionBC = VK_TRUE;
        m_supportsBC = true;
    }

    const char* devExts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = static_cast<uint32_t>(qInfos.size());
    dci.pQueueCreateInfos = qInfos.data();
    dci.enabledExtensionCount = static_cast<uint32_t>(std::size(devExts));
    dci.ppEnabledExtensionNames = devExts;
    dci.pEnabledFeatures = &enabled;

    if (::vkCreateDevice(m_physDevice, &dci, nullptr, &m_device) != VK_SUCCESS) {
        return false;
    }
    ::vkGetDeviceQueue(m_device, m_graphicsFamily, 0, &m_graphicsQueue);
    ::vkGetDeviceQueue(m_device, m_presentFamily, 0, &m_presentQueue);

    m_depthFormat = FindDepthFormat();
    {
        const uint32_t uboAlign = std::max<uint32_t>(
            256u, static_cast<uint32_t>(m_physProps.limits.minUniformBufferOffsetAlignment));
        m_ubo3DSliceBytes = ((5120u + uboAlign - 1u) / uboAlign) * uboAlign;
    }

    if (!CreateSwapchain(static_cast<uint32_t>(m_curMode.w), static_cast<uint32_t>(m_curMode.h))) return false;
    if (!CreateDepthResources()) return false;
    if (!CreateRenderPassAndFramebuffers()) return false;
    if (!CreateCommandObjects()) return false;
    if (!CreateTextureInfrastructure()) return false;
    if (!Create2DPipeline()) return false;

    ::ShowWindow(m_hWnd, SW_SHOW);
    ::SetWindowPos(
        m_hWnd, HWND_TOP, 0, 0,
        winRect.right - winRect.left, winRect.bottom - winRect.top,
        SWP_NOMOVE | SWP_SHOWWINDOW);
    ::SetForegroundWindow(m_hWnd);
    ::SetFocus(m_hWnd);
    return true;
}

VkFormat VkContext::FindDepthFormat() const {
    if (m_physDevice == VK_NULL_HANDLE) return VK_FORMAT_D32_SFLOAT;
    for (VkFormat fmt : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT}) {
        VkFormatProperties fp{};
        ::vkGetPhysicalDeviceFormatProperties(m_physDevice, fmt, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            return fmt;
        }
    }
    return VK_FORMAT_D32_SFLOAT;
}

bool VkContext::CreateSwapchain(uint32_t w, uint32_t h) {
    VkSurfaceCapabilitiesKHR caps{};
    ::vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physDevice, m_surface, &caps);
    m_swapExtent.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width);
    m_swapExtent.height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height);

    uint32_t imgCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) {
        imgCount = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = m_surface;
    sci.minImageCount = imgCount;
    sci.imageFormat = m_swapFormat;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent = m_swapExtent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    uint32_t famIdx[] = {m_graphicsFamily, m_presentFamily};
    if (m_graphicsFamily != m_presentFamily) {
        sci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        sci.queueFamilyIndexCount = 2;
        sci.pQueueFamilyIndices = famIdx;
    } else {
        sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;

    if (::vkCreateSwapchainKHR(m_device, &sci, nullptr, &m_swapchain) != VK_SUCCESS) {
        return false;
    }
    ::vkGetSwapchainImagesKHR(m_device, m_swapchain, &imgCount, nullptr);
    m_swapImages.resize(imgCount);
    ::vkGetSwapchainImagesKHR(m_device, m_swapchain, &imgCount, m_swapImages.data());

    m_swapViews.resize(imgCount, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < imgCount; ++i) {
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = m_swapImages[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = m_swapFormat;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (::vkCreateImageView(m_device, &vci, nullptr, &m_swapViews[i]) != VK_SUCCESS) {
            return false;
        }
    }
    return true;
}

bool VkContext::CreateDepthResources() {
    DestroyDepthResources();
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = m_depthFormat;
    ici.extent = {std::max(1u, m_swapExtent.width), std::max(1u, m_swapExtent.height), 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (::vkCreateImage(m_device, &ici, nullptr, &m_depthImage) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    ::vkGetImageMemoryRequirements(m_device, m_depthImage, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (::vkAllocateMemory(m_device, &mai, nullptr, &m_depthMemory) != VK_SUCCESS) return false;
    ::vkBindImageMemory(m_device, m_depthImage, m_depthMemory, 0);

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = m_depthImage;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = m_depthFormat;
    vci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    return ::vkCreateImageView(m_device, &vci, nullptr, &m_depthView) == VK_SUCCESS;
}

void VkContext::DestroyDepthResources() {
    if (m_device == VK_NULL_HANDLE) return;
    if (m_depthView != VK_NULL_HANDLE) { ::vkDestroyImageView(m_device, m_depthView, nullptr); m_depthView = VK_NULL_HANDLE; }
    if (m_depthImage != VK_NULL_HANDLE) { ::vkDestroyImage(m_device, m_depthImage, nullptr); m_depthImage = VK_NULL_HANDLE; }
    if (m_depthMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_depthMemory, nullptr); m_depthMemory = VK_NULL_HANDLE; }
}

bool VkContext::CreateFramebuffers() {
    m_swapFramebuffers.resize(m_swapViews.size(), VK_NULL_HANDLE);
    for (size_t i = 0; i < m_swapViews.size(); ++i) {
        VkImageView atts[2] = { m_swapViews[i], m_depthView };
        VkFramebufferCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fci.renderPass = m_renderPass;
        fci.attachmentCount = 2;
        fci.pAttachments = atts;
        fci.width = m_swapExtent.width;
        fci.height = m_swapExtent.height;
        fci.layers = 1;
        if (::vkCreateFramebuffer(m_device, &fci, nullptr, &m_swapFramebuffers[i]) != VK_SUCCESS) {
            return false;
        }
    }
    return CreateSceneOffscreenTargets();
}

bool VkContext::CreateRenderPassAndFramebuffers() {
    auto createRP = [&](VkAttachmentLoadOp colorLoad, VkImageLayout colorInit, VkImageLayout colorFinal,
                        VkAttachmentLoadOp depthLoad, VkAttachmentStoreOp depthStore,
                        VkImageLayout depthInit, VkImageLayout depthFinal,
                        VkRenderPass& outPass) -> bool {
        VkAttachmentDescription atts[2]{};
        atts[0].format = m_swapFormat;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = colorLoad;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = colorInit;
        atts[0].finalLayout = colorFinal;

        atts[1].format = m_depthFormat;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = depthLoad;
        atts[1].storeOp = depthStore;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = depthInit;
        atts[1].finalLayout = depthFinal;

        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;
        subpass.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &subpass;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        return ::vkCreateRenderPass(m_device, &rpi, nullptr, &outPass) == VK_SUCCESS;
    };

    if (!createRP(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                  VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  m_renderPass)) {
        return false;
    }
    if (!createRP(VK_ATTACHMENT_LOAD_OP_LOAD, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  m_renderPassLoad)) {
        return false;
    }
    if (!createRP(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  m_offscreenRenderPass)) {
        return false;
    }
    return CreateFramebuffers();
}

bool VkContext::CreateCommandObjects() {
    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = m_graphicsFamily;
    if (::vkCreateCommandPool(m_device, &cpi, nullptr, &m_cmdPool) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = m_cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kMaxFramesInFlight;
    if (::vkAllocateCommandBuffers(m_device, &cbai, m_cmdBuffers.data()) != VK_SUCCESS) {
        return false;
    }

    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        ::vkCreateSemaphore(m_device, &sci, nullptr, &m_imageAvailable[i]);
        ::vkCreateSemaphore(m_device, &sci, nullptr, &m_renderFinished[i]);
        ::vkCreateFence(m_device, &fci, nullptr, &m_inFlight[i]);
    }
    return true;
}

bool VkContext::CreateTextureInfrastructure() {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    if (m_supportsAnisotropy) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = std::min(16.0f, m_physProps.limits.maxSamplerAnisotropy);
    }
    if (::vkCreateSampler(m_device, &sci, nullptr, &m_linearSampler) != VK_SUCCESS) return false;

    VkSamplerCreateInfo rsci = sci;
    rsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    rsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    rsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (::vkCreateSampler(m_device, &rsci, nullptr, &m_repeatSampler) != VK_SUCCESS) return false;

    VkSamplerCreateInfo vsci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    vsci.magFilter = VK_FILTER_LINEAR;
    vsci.minFilter = VK_FILTER_LINEAR;
    vsci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    vsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    vsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    vsci.maxLod = VK_LOD_CLAMP_NONE;
    if (::vkCreateSampler(m_device, &vsci, nullptr, &m_volumeSampler) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1;
    dslci.pBindings = &binding;
    if (::vkCreateDescriptorSetLayout(m_device, &dslci, nullptr, &m_texSetLayout) != VK_SUCCESS) return false;

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxTexDescriptors + 64};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = kMaxTexDescriptors + 64;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (::vkCreateDescriptorPool(m_device, &dpci, nullptr, &m_texDescPool) != VK_SUCCESS) return false;

    auto createSolidFallback = [&](VkImageType imgType, VkImageViewType viewType, uint32_t layers,
                                   VkImageCreateFlags flags, uint32_t rgba,
                                   VkImage& outImg, VkDeviceMemory& outMem, VkImageView& outView) -> bool {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = flags;
        ici.imageType = imgType;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {1, 1, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (::vkCreateImage(m_device, &ici, nullptr, &outImg) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        ::vkGetImageMemoryRequirements(m_device, outImg, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (::vkAllocateMemory(m_device, &mai, nullptr, &outMem) != VK_SUCCESS) return false;
        ::vkBindImageMemory(m_device, outImg, outMem, 0);

        const uint32_t byteSz = layers * 4u;
        VkBuffer stgBuf = VK_NULL_HANDLE;
        VkDeviceMemory stgMem = VK_NULL_HANDLE;
        if (CreateBuffer(byteSz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         stgBuf, stgMem)) {
            void* mapped = nullptr;
            ::vkMapMemory(m_device, stgMem, 0, byteSz, 0, &mapped);
            auto* dstPx = static_cast<uint32_t*>(mapped);
            for (uint32_t i = 0; i < layers; ++i) dstPx[i] = rgba;
            ::vkUnmapMemory(m_device, stgMem);

            SubmitImmediate([&](VkCommandBuffer cmd) {
                TransitionImageLayout(cmd, outImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, layers, 1);
                VkBufferImageCopy region{};
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                region.imageExtent = {1, 1, 1};
                ::vkCmdCopyBufferToImage(cmd, stgBuf, outImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                TransitionImageLayout(cmd, outImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, layers, 1);
            });
            ::vkDestroyBuffer(m_device, stgBuf, nullptr);
            ::vkFreeMemory(m_device, stgMem, nullptr);
        }

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = outImg;
        ivci.viewType = viewType;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        return ::vkCreateImageView(m_device, &ivci, nullptr, &outView) == VK_SUCCESS;
    };

    if (!createSolidFallback(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, 0, 0xffffffffu,
                             m_defaultWhiteImage, m_defaultWhiteMemory, m_defaultWhiteView)) return false;
    if (!createSolidFallback(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, 0, 0x00000000u,
                             m_defaultBlackImage, m_defaultBlackMemory, m_defaultBlackView)) return false;
    if (!createSolidFallback(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, 6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 0xff000000u,
                             m_defaultBlackCubeImage, m_defaultBlackCubeMemory, m_defaultBlackCubeView)) return false;
    if (!createSolidFallback(VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, 1, 0, 0xffffffffu,
                             m_defaultVolumeImage, m_defaultVolumeMemory, m_defaultVolumeView)) return false;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = m_texDescPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &m_texSetLayout;
    if (::vkAllocateDescriptorSets(m_device, &dsai, &m_defaultWhiteDescSet) != VK_SUCCESS) return false;
    VkDescriptorImageInfo dii{m_linearSampler, m_defaultWhiteView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wds.dstSet = m_defaultWhiteDescSet;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &dii;
    ::vkUpdateDescriptorSets(m_device, 1, &wds, 0, nullptr);

    if (::vkAllocateDescriptorSets(m_device, &dsai, &m_defaultVolumeDescSet) != VK_SUCCESS) return false;
    VkDescriptorImageInfo vdii{m_volumeSampler, m_defaultVolumeView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet vwds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    vwds.dstSet = m_defaultVolumeDescSet;
    vwds.dstBinding = 0;
    vwds.descriptorCount = 1;
    vwds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    vwds.pImageInfo = &vdii;
    ::vkUpdateDescriptorSets(m_device, 1, &vwds, 0, nullptr);
    return true;
}

bool VkContext::Create2DPipeline() {
    const VkDeviceSize vbBytes = static_cast<VkDeviceSize>(kMax2DVertsPerFrame) * kMaxFramesInFlight * sizeof(Vertex2D);
    if (!CreateBuffer(vbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      m_vb2D, m_vb2DMemory)) {
        return false;
    }
    ::vkMapMemory(m_device, m_vb2DMemory, 0, vbBytes, 0, reinterpret_cast<void**>(&m_vb2DMapped));

    VkShaderModule vsMod = VK_NULL_HANDLE;
    VkShaderModule psMod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    vci.codeSize = sizeof(kBuiltin2DVsSpirv);
    vci.pCode = kBuiltin2DVsSpirv;
    if (::vkCreateShaderModule(m_device, &vci, nullptr, &vsMod) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo pci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    pci.codeSize = sizeof(kBuiltin2DPsSpirv);
    pci.pCode = kBuiltin2DPsSpirv;
    if (::vkCreateShaderModule(m_device, &pci, nullptr, &psMod) != VK_SUCCESS) {
        ::vkDestroyShaderModule(m_device, vsMod, nullptr);
        return false;
    }

    VkDescriptorSetLayout setLayouts2D[2] = {m_texSetLayout, m_texSetLayout};
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 48};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 2;
    plci.pSetLayouts = setLayouts2D;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (::vkCreatePipelineLayout(m_device, &plci, nullptr, &m_pipeline2DLayout) != VK_SUCCESS) {
        ::vkDestroyShaderModule(m_device, vsMod, nullptr);
        ::vkDestroyShaderModule(m_device, psMod, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vsMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = psMod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vBind{0, sizeof(Vertex2D), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vAttrs[3]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(Vertex2D, x)},
        {1, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(Vertex2D, u)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex2D, r)},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vBind;
    vi.vertexAttributeDescriptionCount = 3;
    vi.pVertexAttributeDescriptions = vAttrs;

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;

    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.blendEnable = VK_TRUE;
    cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
    cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
    cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cbAtt;

    const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = m_pipeline2DLayout;
    gpci.renderPass = m_renderPass;
    gpci.subpass = 0;

    const bool okTri = (::vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &gpci, nullptr, &m_pipeline2DTri) == VK_SUCCESS);
    ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    const bool okLine = (::vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &gpci, nullptr, &m_pipeline2DLine) == VK_SUCCESS);

    ::vkDestroyShaderModule(m_device, vsMod, nullptr);
    ::vkDestroyShaderModule(m_device, psMod, nullptr);
    return okTri && okLine;
}

bool VkContext::Init3DPipeline(VkShaderCompiler* shaders) {
    if (m_device == VK_NULL_HANDLE) return false;
    m_shaders = shaders;

    VkDescriptorSetLayoutBinding uboBindings[2]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo uboLci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    uboLci.bindingCount = 2;
    uboLci.pBindings = uboBindings;
    if (::vkCreateDescriptorSetLayout(m_device, &uboLci, nullptr, &m_ubo3DLayout) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding texBindings[kMaxMeshSamplers]{};
    for (uint32_t i = 0; i < kMaxMeshSamplers; ++i) {
        texBindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                          VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo texLci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    texLci.bindingCount = kMaxMeshSamplers;
    texLci.pBindings = texBindings;
    if (::vkCreateDescriptorSetLayout(m_device, &texLci, nullptr, &m_meshTexLayout) != VK_SUCCESS) return false;

    VkDescriptorPoolSize poolSizes[2]{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 16},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 65536},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 4096;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = poolSizes;
    if (::vkCreateDescriptorPool(m_device, &dpci, nullptr, &m_meshDescPool) != VK_SUCCESS) return false;

    const VkDeviceSize uboBytes = static_cast<VkDeviceSize>(kMax3DDrawsPerFrame) * 2u * kMaxFramesInFlight * m_ubo3DSliceBytes;
    if (!CreateBuffer(uboBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      m_ubo3DBuffer, m_ubo3DMemory)) {
        return false;
    }
    ::vkMapMemory(m_device, m_ubo3DMemory, 0, uboBytes, 0, reinterpret_cast<void**>(&m_ubo3DMapped));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = m_meshDescPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &m_ubo3DLayout;
    if (::vkAllocateDescriptorSets(m_device, &dsai, &m_ubo3DDescSet) != VK_SUCCESS) return false;

    dsai.pSetLayouts = &m_meshTexLayout;
    if (::vkAllocateDescriptorSets(m_device, &dsai, &m_defaultMeshTexSet) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo dbis[2]{
        {m_ubo3DBuffer, 0, m_ubo3DSliceBytes},
        {m_ubo3DBuffer, 0, m_ubo3DSliceBytes},
    };
    VkWriteDescriptorSet uboWrites[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        uboWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        uboWrites[i].dstSet = m_ubo3DDescSet;
        uboWrites[i].dstBinding = i;
        uboWrites[i].descriptorCount = 1;
        uboWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        uboWrites[i].pBufferInfo = &dbis[i];
    }
    ::vkUpdateDescriptorSets(m_device, 2, uboWrites, 0, nullptr);

    VkDescriptorImageInfo imgInfos[kMaxMeshSamplers]{};
    VkWriteDescriptorSet imgWrites[kMaxMeshSamplers]{};
    for (uint32_t i = 0; i < kMaxMeshSamplers; ++i) {
        imgInfos[i] = {m_linearSampler, m_defaultWhiteView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        imgWrites[i].dstSet = m_defaultMeshTexSet;
        imgWrites[i].dstBinding = i;
        imgWrites[i].descriptorCount = 1;
        imgWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        imgWrites[i].pImageInfo = &imgInfos[i];
    }
    ::vkUpdateDescriptorSets(m_device, kMaxMeshSamplers, imgWrites, 0, nullptr);
    m_terrain.SetContext(this);

    VkDescriptorSetLayout setLayouts[2] = { m_ubo3DLayout, m_meshTexLayout };
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 2;
    plci.pSetLayouts = setLayouts;
    if (::vkCreatePipelineLayout(m_device, &plci, nullptr, &m_pipeline3DLayout) != VK_SUCCESS) return false;

    m_meshVsMod = VK_NULL_HANDLE;
    m_meshSkinnedVsMod = VK_NULL_HANDLE;
    m_meshPsMod = VK_NULL_HANDLE;
    m_meshTexkillPsMod = VK_NULL_HANDLE;
    m_meshLitPsMod = VK_NULL_HANDLE;
    m_meshLitTexkillPsMod = VK_NULL_HANDLE;
    m_ownsFallbackMeshVs = false;
    m_ownsFallbackMeshPs = false;

    if (m_shaders) {
        auto compileMeshFallbacks = [&](bool fow) {
            const std::wstring suf = fow ? L"#fow1" : L"";
            const std::wstring fowDef = fow ? L"-DFOG_OF_WAR=1" : L"-DFOG_OF_WAR=0";
            auto& vsIdx      = fow ? m_meshFowVsIdx           : m_meshVsIdx;
            auto& skVsIdx    = fow ? m_meshFowSkinnedVsIdx    : m_meshSkinnedVsIdx;
            auto& psIdx      = fow ? m_meshFowPsIdx           : m_meshPsIdx;
            auto& psTkIdx    = fow ? m_meshFowTexkillPsIdx    : m_meshTexkillPsIdx;
            auto& psLitIdx   = fow ? m_meshFowLitPsIdx        : m_meshLitPsIdx;
            auto& psLitTkIdx = fow ? m_meshFowLitTexkillPsIdx : m_meshLitTexkillPsIdx;
            vsIdx = m_shaders->CompileBuiltinOrFileWithDefines(L"mesh_color.vsh", false, suf, {fowDef});
            skVsIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                L"mesh_color.vsh", false, L"#skinned72" + suf,
                {fowDef, L"-DNUM_BONES=72", L"-DNUM_BONE_WEIGHTS=4",
                 L"-DTEXCOORD_BONEINDEX=TEXCOORD2", L"-DTEXCOORD_BONEWEIGHT=TEXCOORD3"});
            psIdx = m_shaders->CompileBuiltinOrFileWithDefines(L"mesh_color.psh", true, suf, {fowDef});
            psTkIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                L"mesh_color.psh", true, L"#texkill" + suf, {fowDef, L"-DTEXKILL=1"});
            psLitIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                L"mesh_color.psh", true, L"#lit_rxgb" + suf, {fowDef, L"-DLIGHTING=1", L"-DRXGB_NORMALMAP=1"});
            psLitTkIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                L"mesh_color.psh", true, L"#lit_rxgb_texkill" + suf,
                {fowDef, L"-DLIGHTING=1", L"-DRXGB_NORMALMAP=1", L"-DTEXKILL=1"});
        };
        compileMeshFallbacks(false);
        compileMeshFallbacks(true);
        if (const auto* s = m_shaders->GetShaderSlot(m_meshVsIdx, false))          m_meshVsMod = s->module;
        if (const auto* s = m_shaders->GetShaderSlot(m_meshSkinnedVsIdx, false))   m_meshSkinnedVsMod = s->module;
        if (const auto* s = m_shaders->GetShaderSlot(m_meshPsIdx, true))           m_meshPsMod = s->module;
        if (const auto* s = m_shaders->GetShaderSlot(m_meshTexkillPsIdx, true))    m_meshTexkillPsMod = s->module;
        if (const auto* s = m_shaders->GetShaderSlot(m_meshLitPsIdx, true))        m_meshLitPsMod = s->module;
        if (const auto* s = m_shaders->GetShaderSlot(m_meshLitTexkillPsIdx, true)) m_meshLitTexkillPsMod = s->module;
        if (m_meshTexkillPsMod != VK_NULL_HANDLE) {
            g_k2.LogInfo(L"Init3DPipeline: compiled TEXKILL=1 mesh pixel shader");
        } else {
            g_k2.LogWarning(L"Init3DPipeline: failed compiling TEXKILL=1 mesh pixel shader");
        }
        if (const auto* litSh = m_shaders->GetShaderSlot(m_meshLitTexkillPsIdx, true);
            litSh && m_meshLitPsMod != VK_NULL_HANDLE && m_meshLitTexkillPsMod != VK_NULL_HANDLE) {
            std::wstring smsg = L"Init3DPipeline: compiled LIGHTING=1 RXGB_NORMALMAP=1 mesh pixel shaders; samplers:";
            for (const auto& sp : litSh->samplers) {
                wchar_t buf[96]{};
                ::swprintf_s(buf, L" %S(s%u,b%u)", sp.name.c_str(), sp.set, sp.binding);
                smsg += buf;
            }
            g_k2.LogInfo(smsg.c_str());
        } else {
            g_k2.LogWarning(L"Init3DPipeline: failed compiling RXGB_NORMALMAP=1 mesh pixel shader");
        }
    }
    if (m_meshVsMod == VK_NULL_HANDLE) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sizeof(kBuiltinMesh3DVsSpirv);
        smci.pCode = kBuiltinMesh3DVsSpirv;
        if (::vkCreateShaderModule(m_device, &smci, nullptr, &m_meshVsMod) != VK_SUCCESS) return false;
        m_fallbackMeshVsSpirv.assign(std::begin(kBuiltinMesh3DVsSpirv), std::end(kBuiltinMesh3DVsSpirv));
        m_ownsFallbackMeshVs = true;
    }
    if (m_meshPsMod == VK_NULL_HANDLE) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sizeof(kBuiltinMesh3DPsSpirv);
        smci.pCode = kBuiltinMesh3DPsSpirv;
        if (::vkCreateShaderModule(m_device, &smci, nullptr, &m_meshPsMod) != VK_SUCCESS) {
            if (m_ownsFallbackMeshVs) { ::vkDestroyShaderModule(m_device, m_meshVsMod, nullptr); m_meshVsMod = VK_NULL_HANDLE; m_ownsFallbackMeshVs = false; }
            return false;
        }
        m_fallbackMeshPsSpirv.assign(std::begin(kBuiltinMesh3DPsSpirv), std::end(kBuiltinMesh3DPsSpirv));
        m_ownsFallbackMeshPs = true;
    }

    VkCompiledShader fallbackInitVs{}, fallbackInitPs{};
    const VkCompiledShader* initVs = m_shaders ? m_shaders->GetShaderSlot(m_meshVsIdx, false) : nullptr;
    const VkCompiledShader* initSkVs = m_shaders ? m_shaders->GetShaderSlot(m_meshSkinnedVsIdx, false) : nullptr;
    const VkCompiledShader* initPs = m_shaders ? m_shaders->GetShaderSlot(m_meshPsIdx, true) : nullptr;
    if (!initVs && !m_fallbackMeshVsSpirv.empty()) {
        VkShaderCompiler::ReflectSpirv(m_fallbackMeshVsSpirv, fallbackInitVs);
        fallbackInitVs.module = m_meshVsMod;
        initVs = &fallbackInitVs;
    }
    if (!initPs && !m_fallbackMeshPsSpirv.empty()) {
        fallbackInitPs.isPixel = true;
        VkShaderCompiler::ReflectSpirv(m_fallbackMeshPsSpirv, fallbackInitPs);
        fallbackInitPs.module = m_meshPsMod;
        initPs = &fallbackInitPs;
    }

    m_pipeline3DMesh = GetOrCreateMeshPipeline(
        initVs, initPs, false, true, true, true, K2_BLEND_SRC_ALPHA, K2_BLEND_ONE_MINUS_SRC_ALPHA, true, K2_CULL_NONE);
    if (m_pipeline3DMesh == VK_NULL_HANDLE) return false;

    if (initSkVs && initSkVs->module != VK_NULL_HANDLE) {
        m_pipeline3DMeshSkinned = GetOrCreateMeshPipeline(
            initSkVs, initPs, true, true, true, true, K2_BLEND_SRC_ALPHA, K2_BLEND_ONE_MINUS_SRC_ALPHA, true, K2_CULL_NONE);
        if (m_pipeline3DMeshSkinned != VK_NULL_HANDLE) {
            g_k2.LogInfo(L"Init3DPipeline: compiled skinned mesh pipeline (NUM_BONES=72)");
        } else {
            g_k2.LogWarning(L"Init3DPipeline: failed creating skinned mesh pipeline");
        }
    }

    // 3D Effect Pipeline (billboards, beams, particle quads) using existing m_texSetLayout descriptors.
    const VkDeviceSize effVbBytes = static_cast<VkDeviceSize>(kMaxEffect3DVertsPerFrame) * kMaxFramesInFlight * sizeof(VertexEffect3D);
    if (!CreateBuffer(effVbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      m_vbEffect3D, m_vbEffect3DMemory)) {
        return false;
    }
    ::vkMapMemory(m_device, m_vbEffect3DMemory, 0, effVbBytes, 0, reinterpret_cast<void**>(&m_vbEffect3DMapped));

    VkDescriptorSetLayout effSetLayouts[4] = {m_texSetLayout, m_texSetLayout, m_texSetLayout, m_texSetLayout};
    VkPushConstantRange effPcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 112};
    VkPipelineLayoutCreateInfo effPlci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    effPlci.setLayoutCount = 4;
    effPlci.pSetLayouts = effSetLayouts;
    effPlci.pushConstantRangeCount = 1;
    effPlci.pPushConstantRanges = &effPcr;
    if (::vkCreatePipelineLayout(m_device, &effPlci, nullptr, &m_pipeline3DEffectLayout) != VK_SUCCESS) return false;

    if (m_shaders) {
        static const char* kEffectVsHlsl =
            "struct EffectPush {\n"
            "    row_major float4x4 mViewProj;\n"
            "    float fBorderSharpness;\n"
            "    float fShaderMode;\n"
            "    float fTime;\n"
            "    float fSrcBlendIsOne;\n"
            "    float2 vUVScroll;\n"
            "    float2 vUVScale;\n"
            "    float2 vInvScreenSize;\n"
            "    float2 vSceneScale;\n"
            "};\n"
            "[[vk::push_constant]] EffectPush pc;\n"
            "struct VSIn {\n"
            "    [[vk::location(0)]] float3 pos : POSITION;\n"
            "    [[vk::location(1)]] float4 col : COLOR0;\n"
            "    [[vk::location(2)]] float4 uv  : TEXCOORD0;\n"
            "};\n"
            "struct VSOut {\n"
            "    float4 pos : SV_Position;\n"
            "    float4 col : COLOR0;\n"
            "    float4 uv  : TEXCOORD0;\n"
            "};\n"
            "VSOut VS(VSIn i) {\n"
            "    VSOut o;\n"
            "    o.pos = mul(float4(i.pos, 1.0f), pc.mViewProj);\n"
            "    o.col = i.col;\n"
            "    o.uv = i.uv;\n"
            "    return o;\n"
            "}\n";
        static const char* kEffectPsHlsl =
            "struct EffectPush {\n"
            "    row_major float4x4 mViewProj;\n"
            "    float fBorderSharpness;\n"
            "    float fShaderMode;\n"
            "    float fTime;\n"
            "    float fSrcBlendIsOne;\n"
            "    float2 vUVScroll;\n"
            "    float2 vUVScale;\n"
            "    float2 vInvScreenSize;\n"
            "    float2 vSceneScale;\n"
            "};\n"
            "[[vk::push_constant]] EffectPush pc;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 0)]] Texture2D<float4> texDiffuse;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 0)]] SamplerState texDiffuse__smp;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 1)]] Texture2D<float4> texReveal;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 1)]] SamplerState texReveal__smp;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 2)]] Texture3D<float4> texVolume;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 2)]] SamplerState texVolume__smp;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 3)]] Texture2D<float4> texScene;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 3)]] SamplerState texScene__smp;\n"
            "struct PSIn {\n"
            "    float4 pos : SV_Position;\n"
            "    float4 col : COLOR0;\n"
            "    float4 uv  : TEXCOORD0;\n"
            "};\n"
            "float4 PS(PSIn i) : SV_Target0 {\n"
            "    int mode = (int)(pc.fShaderMode + 0.5f);\n"
            "    if (mode == 8 || mode == 9) {\n"
            "        float2 tc = (mode == 9) ? (i.uv.xy + pc.vUVScroll * pc.fTime) : i.uv.xy;\n"
            "        float4 vRefr = texDiffuse.Sample(texDiffuse__smp, tc);\n"
            "        float2 disp = (vRefr.xy * 2.0f - 1.0f) * pc.vSceneScale * i.uv.w;\n"
            "        float2 sceneUv = i.pos.xy * pc.vInvScreenSize + disp;\n"
            "        float4 outCol;\n"
            "        outCol.rgb = texScene.Sample(texScene__smp, sceneUv).rgb;\n"
            "        outCol.a = vRefr.a;\n"
            "        return outCol * i.col;\n"
            "    }\n"
            "    if (mode == 10) {\n"
            "        float4 vDiff = texDiffuse.Sample(texDiffuse__smp, i.uv.xy + pc.vUVScroll * pc.fTime);\n"
            "        float2 disp = (vDiff.ag * 2.0f - 1.0f) * pc.vSceneScale * max(i.uv.w, 0.02f);\n"
            "        float2 sceneUv = i.pos.xy * pc.vInvScreenSize + disp;\n"
            "        float3 sc = texScene.Sample(texScene__smp, sceneUv).rgb;\n"
            "        return float4(sc + vDiff.rgb * i.col.rgb, vDiff.a * i.col.a);\n"
            "    }\n"
            "    if (mode == 7 || mode == 11) {\n"
            "        return texVolume.Sample(texVolume__smp, i.uv.xyz) * i.col;\n"
            "    }\n"
            "    if (mode == 3) {\n"
            "        float2 tc = frac(i.uv.xy * pc.vUVScale * (1.0f + i.uv.w) + pc.vUVScroll * pc.fTime);\n"
            "        float rA = texDiffuse.Sample(texDiffuse__smp, tc).a;\n"
            "        float fRev = rA - i.uv.y;\n"
            "        float4 cRamp = texDiffuse.Sample(texDiffuse__smp, float2(0.0f, clamp(1.0f - fRev, 0.01f, 1.0f)));\n"
            "        float aMask = saturate(fRev * pc.fBorderSharpness);\n"
            "        float4 outCol = float4(cRamp.rgb * i.col.rgb, i.col.a * aMask);\n"
            "        if (pc.fSrcBlendIsOne > 0.5f) outCol.rgb *= aMask;\n"
            "        return outCol;\n"
            "    }\n"
            "    if (mode == 4) {\n"
            "        float2 tc = frac(i.uv.xy * pc.vUVScale.yx * (1.0f + i.uv.w) - pc.vUVScroll * pc.fTime);\n"
            "        float rA = texDiffuse.Sample(texDiffuse__smp, tc.yx).a;\n"
            "        float soft = saturate(10.0f * (0.5f - abs(i.uv.x - 0.5f)));\n"
            "        float fRev = rA * soft - i.uv.y;\n"
            "        float4 cRamp = texDiffuse.Sample(texDiffuse__smp, float2(0.0f, clamp(1.0f - fRev, 0.01f, 1.0f)));\n"
            "        float aMask = saturate(fRev * pc.fBorderSharpness);\n"
            "        float4 outCol = float4(cRamp.rgb * i.col.rgb, i.col.a * aMask);\n"
            "        if (pc.fSrcBlendIsOne > 0.5f) outCol.rgb *= aMask;\n"
            "        return outCol;\n"
            "    }\n"
            "    if (mode == 2) {\n"
            "        bool hasScroll = (abs(pc.vUVScroll.x) > 1e-6f || abs(pc.vUVScroll.y) > 1e-6f);\n"
            "        float2 tcDiff = hasScroll ? frac(i.uv.xy + pc.vUVScroll * pc.fTime) : i.uv.xy;\n"
            "        float4 cDiff = texDiffuse.Sample(texDiffuse__smp, tcDiff);\n"
            "        float rA = texDiffuse.Sample(texDiffuse__smp, i.uv.xy).a;\n"
            "        float rev = saturate((rA - i.uv.z) * pc.fBorderSharpness);\n"
            "        float4 outCol = float4(cDiff.rgb * i.col.rgb, i.col.a * rev);\n"
            "        if (pc.fSrcBlendIsOne > 0.5f) outCol.rgb *= rev;\n"
            "        return outCol;\n"
            "    }\n"
            "    float4 c = texDiffuse.Sample(texDiffuse__smp, i.uv.xy) * i.col;\n"
            "    if (mode == 1) {\n"
            "        float rA = texReveal.Sample(texReveal__smp, i.uv.xy).a;\n"
            "        float rev = saturate((rA - i.uv.z) * pc.fBorderSharpness);\n"
            "        c.a *= rev;\n"
            "        if (pc.fSrcBlendIsOne > 0.5f) c.rgb *= rev;\n"
            "    } else if (mode == 5 || mode == 6) {\n"
            "        if (mode == 6) {\n"
            "            float rA = texReveal.Sample(texReveal__smp, i.uv.xy).a;\n"
            "            c *= saturate((rA - i.uv.z) * 255.0f);\n"
            "        }\n"
            "        c.rgb = (c.rgb - 0.5f) * c.a + 0.5f;\n"
            "    }\n"
            "    return c;\n"
            "}\n";

        std::vector<uint32_t> effVsSpv, effPsSpv;
        if (m_shaders->CompileHlslToSpirv(kEffectVsHlsl, L"vs_6_0", L"VS", false, effVsSpv) &&
            m_shaders->CompileHlslToSpirv(kEffectPsHlsl, L"ps_6_0", L"PS", false, effPsSpv)) {
            VkShaderModuleCreateInfo esm0{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            esm0.codeSize = effVsSpv.size() * sizeof(uint32_t);
            esm0.pCode = effVsSpv.data();
            VkShaderModuleCreateInfo esm1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            esm1.codeSize = effPsSpv.size() * sizeof(uint32_t);
            esm1.pCode = effPsSpv.data();
            if (::vkCreateShaderModule(m_device, &esm0, nullptr, &m_effectVsMod) == VK_SUCCESS &&
                ::vkCreateShaderModule(m_device, &esm1, nullptr, &m_effectPsMod) == VK_SUCCESS) {
                g_k2.LogInfo(L"Init3DPipeline: compiled Effect3D shaders (dynamic blend/reveal/fire)");
            } else {
                if (m_effectVsMod != VK_NULL_HANDLE) { ::vkDestroyShaderModule(m_device, m_effectVsMod, nullptr); m_effectVsMod = VK_NULL_HANDLE; }
                if (m_effectPsMod != VK_NULL_HANDLE) { ::vkDestroyShaderModule(m_device, m_effectPsMod, nullptr); m_effectPsMod = VK_NULL_HANDLE; }
                g_k2.LogWarning(L"Init3DPipeline: failed creating Effect3D shader modules");
            }
        } else {
            g_k2.LogWarning(L"Init3DPipeline: CompileHlslToSpirv failed for Effect3D shaders");
        }
        UpdateSceneCopyDescSet();

        static constexpr const char* kGui2DVsHlsl =
            "struct Gui2DPush {\n"
            "    float2 invHalfExtent;\n"
            "    float2 offset;\n"
            "    uint   flags;\n"
            "    float  texelSize;\n"
            "    float2 pad;\n"
            "    float4 channels;\n"
            "};\n"
            "[[vk::push_constant]] Gui2DPush pc;\n"
            "struct VSIn {\n"
            "    [[vk::location(0)]] float2 pos : POSITION;\n"
            "    [[vk::location(1)]] float2 uv  : TEXCOORD0;\n"
            "    [[vk::location(2)]] float4 col : COLOR0;\n"
            "};\n"
            "struct VSOut {\n"
            "    float4 pos : SV_Position;\n"
            "    [[vk::location(0)]] float2 uv  : TEXCOORD0;\n"
            "    [[vk::location(1)]] float4 col : COLOR0;\n"
            "};\n"
            "VSOut VS(VSIn i) {\n"
            "    VSOut o;\n"
            "    float2 ndc = (i.pos + pc.offset) * pc.invHalfExtent - float2(1.0f, 1.0f);\n"
            "    o.pos = float4(ndc, 0.0f, 1.0f);\n"
            "    o.uv = i.uv;\n"
            "    o.col = i.col;\n"
            "    return o;\n"
            "}\n";

        static constexpr const char* kGui2DPsHlsl =
            "struct Gui2DPush {\n"
            "    float2 invHalfExtent;\n"
            "    float2 offset;\n"
            "    uint   flags;\n"
            "    float  texelSize;\n"
            "    float2 pad;\n"
            "    float4 channels;\n"
            "};\n"
            "[[vk::push_constant]] Gui2DPush pc;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 0)]] Texture2D<float4> texImage;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 0)]] SamplerState texImage__smp;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 1)]] Texture2D<float4> texMask;\n"
            "[[vk::combinedImageSampler]][[vk::binding(0, 1)]] SamplerState texMask__smp;\n"
            "struct PSIn {\n"
            "    [[vk::location(0)]] float2 uv  : TEXCOORD0;\n"
            "    [[vk::location(1)]] float4 col : COLOR0;\n"
            "};\n"
            "float4 PS(PSIn i) : SV_Target0 {\n"
            "    const bool isGray = (pc.flags & 0x004u) != 0u;\n"
            "    const bool isFog  = (pc.flags & 0x008u) != 0u;\n"
            "    const bool isBlur = (pc.flags & 0x080u) != 0u;\n"
            "    const bool isMask = (pc.flags & 0x200u) != 0u;\n"
            "    float4 vColor;\n"
            "    if (isBlur && !isFog) {\n"
            "        const float h = pc.texelSize * 0.5f;\n"
            "        const float2 o0 = float2(-h, -h);\n"
            "        const float2 o1 = float2(-h,  h);\n"
            "        const float2 o2 = float2( h,  h);\n"
            "        const float2 o3 = float2( h, -h);\n"
            "        float4 c0 = texImage.Sample(texImage__smp, i.uv + o0);\n"
            "        float4 c1 = texImage.Sample(texImage__smp, i.uv + o1);\n"
            "        float4 c2 = texImage.Sample(texImage__smp, i.uv + o2);\n"
            "        float4 c3 = texImage.Sample(texImage__smp, i.uv + o3);\n"
            "        if (isMask) {\n"
            "            c0.a = max(c0.a - (1.0f - texMask.Sample(texMask__smp, i.uv + o0).a), 0.0f);\n"
            "            c1.a = max(c1.a - (1.0f - texMask.Sample(texMask__smp, i.uv + o1).a), 0.0f);\n"
            "            c2.a = max(c2.a - (1.0f - texMask.Sample(texMask__smp, i.uv + o2).a), 0.0f);\n"
            "            c3.a = max(c3.a - (1.0f - texMask.Sample(texMask__smp, i.uv + o3).a), 0.0f);\n"
            "        }\n"
            "        vColor = (c0 + c1 + c2 + c3) * 0.25f;\n"
            "        if (isGray) {\n"
            "            float g = dot(vColor.rgb, float3(0.30f, 0.59f, 0.11f));\n"
            "            vColor.rgb = float3(g, g, g);\n"
            "        }\n"
            "        return lerp(float4(1.0f, 1.0f, 1.0f, 1.0f), vColor, pc.channels) * i.col;\n"
            "    }\n"
            "    vColor = texImage.Sample(texImage__smp, i.uv);\n"
            "    if (isFog) {\n"
            "        vColor = max(0.7f, vColor);\n"
            "        vColor = max(vColor * vColor, 0.6f);\n"
            "    } else if (isGray) {\n"
            "        float g = dot(vColor.rgb, float3(0.30f, 0.59f, 0.11f));\n"
            "        vColor.rgb = float3(g, g, g);\n"
            "    }\n"
            "    float4 outCol = lerp(float4(1.0f, 1.0f, 1.0f, 1.0f), vColor, pc.channels) * i.col;\n"
            "    if (isMask && !isFog) {\n"
            "        float mA = texMask.Sample(texMask__smp, i.uv).a;\n"
            "        outCol.a = max(outCol.a - (1.0f - mA), 0.0f);\n"
            "    }\n"
            "    return outCol;\n"
            "}\n";

        std::vector<uint32_t> guiVsSpv, guiPsSpv;
        if (m_pipeline2DLayout != VK_NULL_HANDLE && m_renderPass != VK_NULL_HANDLE &&
            m_shaders->CompileHlslToSpirv(kGui2DVsHlsl, L"vs_6_0", L"VS", false, guiVsSpv) &&
            m_shaders->CompileHlslToSpirv(kGui2DPsHlsl, L"ps_6_0", L"PS", false, guiPsSpv)) {
            VkShaderModule guiVsMod = VK_NULL_HANDLE, guiPsMod = VK_NULL_HANDLE;
            VkShaderModuleCreateInfo g0{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            g0.codeSize = guiVsSpv.size() * sizeof(uint32_t);
            g0.pCode = guiVsSpv.data();
            VkShaderModuleCreateInfo g1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            g1.codeSize = guiPsSpv.size() * sizeof(uint32_t);
            g1.pCode = guiPsSpv.data();
            if (::vkCreateShaderModule(m_device, &g0, nullptr, &guiVsMod) == VK_SUCCESS &&
                ::vkCreateShaderModule(m_device, &g1, nullptr, &guiPsMod) == VK_SUCCESS) {
                VkPipelineShaderStageCreateInfo gStages[2]{};
                gStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                gStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
                gStages[0].module = guiVsMod;
                gStages[0].pName = "VS";
                gStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                gStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                gStages[1].module = guiPsMod;
                gStages[1].pName = "PS";

                VkVertexInputBindingDescription vBind{0, sizeof(Vertex2D), VK_VERTEX_INPUT_RATE_VERTEX};
                VkVertexInputAttributeDescription vAttrs[3]{
                    {0, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(Vertex2D, x)},
                    {1, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(Vertex2D, u)},
                    {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex2D, r)},
                };
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                vi.vertexBindingDescriptionCount = 1;
                vi.pVertexBindingDescriptions = &vBind;
                vi.vertexAttributeDescriptionCount = 3;
                vi.pVertexAttributeDescriptions = vAttrs;

                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
                ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
                vp.viewportCount = 1;
                vp.scissorCount = 1;
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
                rs.polygonMode = VK_POLYGON_MODE_FILL;
                rs.cullMode = VK_CULL_MODE_NONE;
                rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
                rs.lineWidth = 1.0f;
                VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
                ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
                ds.depthTestEnable = VK_FALSE;
                ds.depthWriteEnable = VK_FALSE;
                ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;

                static constexpr struct {
                    VkBlendFactor srcC;
                    VkBlendFactor dstC;
                    VkBlendFactor srcA;
                    VkBlendFactor dstA;
                } kGuiBlends[4] = {
                    {VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE,  VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA}, // 0: normal
                    {VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE,                 VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE},                 // 1: additive (0x1)
                    {VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_SRC_COLOR,           VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE},                 // 2: mult (0x2)
                    {VK_BLEND_FACTOR_ZERO,      VK_BLEND_FACTOR_SRC_ALPHA,           VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE},                 // 3: fog (0x8)
                };

                const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
                dyn.dynamicStateCount = 2;
                dyn.pDynamicStates = dynStates;

                bool allOk = true;
                for (int bi = 0; bi < 4; ++bi) {
                    VkPipelineColorBlendAttachmentState cbAtt{};
                    cbAtt.blendEnable = VK_TRUE;
                    cbAtt.srcColorBlendFactor = kGuiBlends[bi].srcC;
                    cbAtt.dstColorBlendFactor = kGuiBlends[bi].dstC;
                    cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
                    cbAtt.srcAlphaBlendFactor = kGuiBlends[bi].srcA;
                    cbAtt.dstAlphaBlendFactor = kGuiBlends[bi].dstA;
                    cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
                    cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
                    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                    cb.attachmentCount = 1;
                    cb.pAttachments = &cbAtt;

                    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
                    gpci.stageCount = 2;
                    gpci.pStages = gStages;
                    gpci.pVertexInputState = &vi;
                    gpci.pInputAssemblyState = &ia;
                    gpci.pViewportState = &vp;
                    gpci.pRasterizationState = &rs;
                    gpci.pMultisampleState = &ms;
                    gpci.pDepthStencilState = &ds;
                    gpci.pColorBlendState = &cb;
                    gpci.pDynamicState = &dyn;
                    gpci.layout = m_pipeline2DLayout;
                    gpci.renderPass = m_renderPass;
                    gpci.subpass = 0;
                    if (::vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &gpci, nullptr, &m_pipeline2DTriVariants[bi]) != VK_SUCCESS) {
                        allOk = false;
                    }
                }
                if (allOk) {
                    g_k2.LogInfo(L"Init3DPipeline: compiled GUI 2D shader variants (masked/grayscale/blur/fog/blends)");
                }
            }
            if (guiVsMod != VK_NULL_HANDLE) ::vkDestroyShaderModule(m_device, guiVsMod, nullptr);
            if (guiPsMod != VK_NULL_HANDLE) ::vkDestroyShaderModule(m_device, guiPsMod, nullptr);
        } else {
            g_k2.LogWarning(L"Init3DPipeline: CompileHlslToSpirv failed for GUI 2D shaders");
        }
    }
    return true;
}

void VkContext::DestroySwapchain() {
    DestroySceneOffscreenTargets();
    for (VkFramebuffer fb : m_swapFramebuffers) {
        if (fb != VK_NULL_HANDLE) ::vkDestroyFramebuffer(m_device, fb, nullptr);
    }
    m_swapFramebuffers.clear();
    for (VkImageView iv : m_swapViews) {
        if (iv != VK_NULL_HANDLE) ::vkDestroyImageView(m_device, iv, nullptr);
    }
    m_swapViews.clear();
    if (m_swapchain != VK_NULL_HANDLE) {
        ::vkDestroySwapchainKHR(m_device, m_swapchain, nullptr);
        m_swapchain = VK_NULL_HANDLE;
    }
}

void VkContext::DestroyTextureSlotResources(VkTextureSlot& slot) {
    if (m_device == VK_NULL_HANDLE) return;
    if (slot.framebuffer != VK_NULL_HANDLE) { ::vkDestroyFramebuffer(m_device, slot.framebuffer, nullptr); slot.framebuffer = VK_NULL_HANDLE; }
    if (slot.view != VK_NULL_HANDLE) {
        ::vkDestroyImageView(m_device, slot.view, nullptr);
        slot.view = VK_NULL_HANDLE;
    }
    ++slot.viewGen;
    if (slot.image != VK_NULL_HANDLE) { ::vkDestroyImage(m_device, slot.image, nullptr); slot.image = VK_NULL_HANDLE; }
    if (slot.memory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, slot.memory, nullptr); slot.memory = VK_NULL_HANDLE; }
}

void VkContext::DestroyMeshResources(VkMeshGpu& mesh) {
    if (m_device == VK_NULL_HANDLE) return;
    if (mesh.ib != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_device, mesh.ib, nullptr); mesh.ib = VK_NULL_HANDLE; }
    if (mesh.ibMem != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, mesh.ibMem, nullptr); mesh.ibMem = VK_NULL_HANDLE; }
    if (mesh.vb != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_device, mesh.vb, nullptr); mesh.vb = VK_NULL_HANDLE; }
    if (mesh.vbMem != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, mesh.vbMem, nullptr); mesh.vbMem = VK_NULL_HANDLE; }
    mesh.valid = false;
}

bool VkContext::RecreateSwapchain() {
    if (m_device == VK_NULL_HANDLE || m_hWnd == nullptr) return false;
    ::vkDeviceWaitIdle(m_device);
    DestroySwapchain();
    DestroyDepthResources();
    if (!CreateSwapchain(static_cast<uint32_t>(m_curMode.w), static_cast<uint32_t>(m_curMode.h))) return false;
    if (!CreateDepthResources()) return false;
    return CreateFramebuffers();
}

int VkContext::SetMode(int width, int height, int bpp, int refreshRate, bool fullscreen) {
    if (m_modes.empty()) {
        EnumerateDisplayAndAAModes();
    }

    const auto& desktop = m_modes[0];
    const int32_t reqW = width > 0 ? width : desktop.w;
    const int32_t reqH = height > 0 ? height : desktop.h;
    const int32_t reqBpp = bpp > 0 ? bpp : desktop.bpp;
    const int32_t reqHz = refreshRate > 0 ? refreshRate : desktop.hz;

    auto findMode = [&](bool matchHz) -> int {
        for (size_t i = 0; i < m_modes.size(); ++i) {
            const auto& m = m_modes[i];
            if (m.w == reqW && m.h == reqH && m.bpp == reqBpp && (!matchHz || m.hz == reqHz)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    int iMode = findMode(true);
    if (iMode < 0) {
        iMode = findMode(false);
    }
    // In fullscreen, invalid or unsupported resolutions (< 800x600 like 640x480) must
    // fall back to Desktop (mode 0) rather than rendering a small borderless box.
    if (iMode < 0 && fullscreen) {
        iMode = 0;
    }

    if (iMode >= 0) {
        m_curMode = m_modes[static_cast<size_t>(iMode)];
    } else {
        wchar_t buf[64]{};
        ::swprintf_s(buf, L"%dx%dx%d", reqW, reqH, reqBpp);
        m_curMode = {buf, reqW, reqH, reqBpp, reqHz};
    }
    m_fullscreen = fullscreen;

    const bool needsDisplaySwitch = m_fullscreen &&
        (m_curMode.w != desktop.w || m_curMode.h != desktop.h ||
         m_curMode.bpp != desktop.bpp || m_curMode.hz != desktop.hz);
    if (needsDisplaySwitch) {
        DEVMODEW dm{};
        dm.dmSize = sizeof(dm);
        dm.dmFields = DM_BITSPERPEL | DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY;
        dm.dmBitsPerPel = static_cast<DWORD>(m_curMode.bpp);
        dm.dmPelsWidth = static_cast<DWORD>(m_curMode.w);
        dm.dmPelsHeight = static_cast<DWORD>(m_curMode.h);
        dm.dmDisplayFrequency = static_cast<DWORD>(m_curMode.hz);
        if (::ChangeDisplaySettingsW(&dm, CDS_FULLSCREEN) == DISP_CHANGE_SUCCESSFUL) {
            m_displayModeChanged = true;
        } else {
            if (m_displayModeChanged) {
                ::ChangeDisplaySettingsW(nullptr, 0);
                m_displayModeChanged = false;
            }
            iMode = 0;
            m_curMode = desktop;
        }
    } else if (m_displayModeChanged) {
        ::ChangeDisplaySettingsW(nullptr, 0);
        m_displayModeChanged = false;
    }

    if (m_hWnd) {
        const bool allowResize = g_k2.GetCvarBool("?vid_windowResize@@3V?$CCvar@_N_N@@A", false);
        const DWORD style = m_fullscreen
            ? (WS_POPUP | WS_VISIBLE)
            : (WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE |
               (allowResize ? WS_THICKFRAME : 0u));
        ::SetWindowLongPtrW(m_hWnd, GWL_STYLE, static_cast<LONG_PTR>(style));
        RECT winRect{0, 0, m_curMode.w, m_curMode.h};
        if (!m_fullscreen) {
            ::AdjustWindowRectEx(&winRect, style, FALSE, 0);
        }
        ::ShowWindow(m_hWnd, SW_SHOW);
        ::SetWindowPos(
            m_hWnd, HWND_TOP,
            0, 0, winRect.right - winRect.left, winRect.bottom - winRect.top,
            SWP_FRAMECHANGED | SWP_SHOWWINDOW | (m_fullscreen ? 0u : SWP_NOMOVE));
        ::SetForegroundWindow(m_hWnd);
        ::SetFocus(m_hWnd);
    }

    if (m_device != VK_NULL_HANDLE && m_swapchain != VK_NULL_HANDLE) {
        RecreateSwapchain();
    }
    return iMode;
}

void VkContext::Shutdown() {
    if (m_device != VK_NULL_HANDLE) {
        ::vkDeviceWaitIdle(m_device);
        m_terrain.DestroyWorld();
        for (auto& slot : m_textures) {
            DestroyTextureSlotResources(slot);
        }
        m_textures.clear();
        m_freeTexSlots.clear();
        m_texPathCache.clear();
        m_texArchive.CloseArchives();
        m_meshTexComboCache.clear();
        m_fowTexIndex = -1;
        m_fowPrevAlpha.clear();
        m_fowCurrAlpha.clear();
        m_fowMapW = 0;
        m_fowMapH = 0;
        m_fowHasMap = false;
        m_fowActive = false;
        m_fowClear = 1.0f;
        m_fowGeneration = 0;
        m_fowUploadedGen = 0;
        m_fowUploadedTex = false;
        m_fowUploadedBlur = false;
        m_fowUploadedLerp = -1.0f;
        m_fowUploadedClear = -1.0f;
        m_transBlackTexId = -1;
        m_flatNormalRxgbTexId = -1;
        m_flatBlackTexId = -1;

        for (auto& mdl : m_models) {
            for (auto& mesh : mdl.meshes) DestroyMeshResources(mesh);
        }
        m_models.clear();
        m_freeModelSlots.clear();
        m_modelMap.clear();

        if (m_ubo3DMapped && m_ubo3DMemory != VK_NULL_HANDLE) {
            ::vkUnmapMemory(m_device, m_ubo3DMemory);
            m_ubo3DMapped = nullptr;
        }
        if (m_ubo3DBuffer != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_device, m_ubo3DBuffer, nullptr); m_ubo3DBuffer = VK_NULL_HANDLE; }
        if (m_ubo3DMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_ubo3DMemory, nullptr); m_ubo3DMemory = VK_NULL_HANDLE; }
        for (auto& [k, pipe] : m_meshPipelines) {
            if (pipe != VK_NULL_HANDLE) ::vkDestroyPipeline(m_device, pipe, nullptr);
        }
        m_meshPipelines.clear();
        m_pipeline3DMeshSkinned = VK_NULL_HANDLE;
        m_pipeline3DMesh = VK_NULL_HANDLE;
        if (m_ownsFallbackMeshVs && m_meshVsMod != VK_NULL_HANDLE) { ::vkDestroyShaderModule(m_device, m_meshVsMod, nullptr); }
        if (m_ownsFallbackMeshPs && m_meshPsMod != VK_NULL_HANDLE) { ::vkDestroyShaderModule(m_device, m_meshPsMod, nullptr); }
        m_meshVsMod = VK_NULL_HANDLE;
        m_meshSkinnedVsMod = VK_NULL_HANDLE;
        m_meshPsMod = VK_NULL_HANDLE;
        m_meshTexkillPsMod = VK_NULL_HANDLE;
        m_meshLitPsMod = VK_NULL_HANDLE;
        m_meshLitTexkillPsMod = VK_NULL_HANDLE;
        m_ownsFallbackMeshVs = false;
        m_ownsFallbackMeshPs = false;
        for (auto& kv : m_effectPipelines) {
            if (kv.second != VK_NULL_HANDLE) ::vkDestroyPipeline(m_device, kv.second, nullptr);
        }
        m_effectPipelines.clear();
        if (m_effectVsMod != VK_NULL_HANDLE) { ::vkDestroyShaderModule(m_device, m_effectVsMod, nullptr); m_effectVsMod = VK_NULL_HANDLE; }
        if (m_effectPsMod != VK_NULL_HANDLE) { ::vkDestroyShaderModule(m_device, m_effectPsMod, nullptr); m_effectPsMod = VK_NULL_HANDLE; }
        if (m_pipeline3DEffectLayout != VK_NULL_HANDLE) { ::vkDestroyPipelineLayout(m_device, m_pipeline3DEffectLayout, nullptr); m_pipeline3DEffectLayout = VK_NULL_HANDLE; }
        if (m_vbEffect3DMapped && m_vbEffect3DMemory != VK_NULL_HANDLE) {
            ::vkUnmapMemory(m_device, m_vbEffect3DMemory);
            m_vbEffect3DMapped = nullptr;
        }
        if (m_vbEffect3D != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_device, m_vbEffect3D, nullptr); m_vbEffect3D = VK_NULL_HANDLE; }
        if (m_vbEffect3DMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_vbEffect3DMemory, nullptr); m_vbEffect3DMemory = VK_NULL_HANDLE; }
        if (m_pipeline3DLayout != VK_NULL_HANDLE) { ::vkDestroyPipelineLayout(m_device, m_pipeline3DLayout, nullptr); m_pipeline3DLayout = VK_NULL_HANDLE; }
        if (m_meshDescPool != VK_NULL_HANDLE) { ::vkDestroyDescriptorPool(m_device, m_meshDescPool, nullptr); m_meshDescPool = VK_NULL_HANDLE; }
        if (m_meshTexLayout != VK_NULL_HANDLE) { ::vkDestroyDescriptorSetLayout(m_device, m_meshTexLayout, nullptr); m_meshTexLayout = VK_NULL_HANDLE; }
        if (m_ubo3DLayout != VK_NULL_HANDLE) { ::vkDestroyDescriptorSetLayout(m_device, m_ubo3DLayout, nullptr); m_ubo3DLayout = VK_NULL_HANDLE; }

        if (m_vb2DMapped && m_vb2DMemory != VK_NULL_HANDLE) {
            ::vkUnmapMemory(m_device, m_vb2DMemory);
            m_vb2DMapped = nullptr;
        }
        if (m_vb2D != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_device, m_vb2D, nullptr); m_vb2D = VK_NULL_HANDLE; }
        if (m_vb2DMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_vb2DMemory, nullptr); m_vb2DMemory = VK_NULL_HANDLE; }
        for (VkPipeline& p : m_pipeline2DTriVariants) {
            if (p != VK_NULL_HANDLE) { ::vkDestroyPipeline(m_device, p, nullptr); p = VK_NULL_HANDLE; }
        }
        if (m_pipeline2DTri != VK_NULL_HANDLE) { ::vkDestroyPipeline(m_device, m_pipeline2DTri, nullptr); m_pipeline2DTri = VK_NULL_HANDLE; }
        if (m_pipeline2DLine != VK_NULL_HANDLE) { ::vkDestroyPipeline(m_device, m_pipeline2DLine, nullptr); m_pipeline2DLine = VK_NULL_HANDLE; }
        if (m_pipeline2DLayout != VK_NULL_HANDLE) { ::vkDestroyPipelineLayout(m_device, m_pipeline2DLayout, nullptr); m_pipeline2DLayout = VK_NULL_HANDLE; }

        if (m_defaultVolumeView != VK_NULL_HANDLE) { ::vkDestroyImageView(m_device, m_defaultVolumeView, nullptr); m_defaultVolumeView = VK_NULL_HANDLE; }
        if (m_defaultVolumeImage != VK_NULL_HANDLE) { ::vkDestroyImage(m_device, m_defaultVolumeImage, nullptr); m_defaultVolumeImage = VK_NULL_HANDLE; }
        if (m_defaultVolumeMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_defaultVolumeMemory, nullptr); m_defaultVolumeMemory = VK_NULL_HANDLE; }
        if (m_defaultBlackCubeView != VK_NULL_HANDLE) { ::vkDestroyImageView(m_device, m_defaultBlackCubeView, nullptr); m_defaultBlackCubeView = VK_NULL_HANDLE; }
        if (m_defaultBlackCubeImage != VK_NULL_HANDLE) { ::vkDestroyImage(m_device, m_defaultBlackCubeImage, nullptr); m_defaultBlackCubeImage = VK_NULL_HANDLE; }
        if (m_defaultBlackCubeMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_defaultBlackCubeMemory, nullptr); m_defaultBlackCubeMemory = VK_NULL_HANDLE; }
        if (m_defaultBlackView != VK_NULL_HANDLE) { ::vkDestroyImageView(m_device, m_defaultBlackView, nullptr); m_defaultBlackView = VK_NULL_HANDLE; }
        if (m_defaultBlackImage != VK_NULL_HANDLE) { ::vkDestroyImage(m_device, m_defaultBlackImage, nullptr); m_defaultBlackImage = VK_NULL_HANDLE; }
        if (m_defaultBlackMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_defaultBlackMemory, nullptr); m_defaultBlackMemory = VK_NULL_HANDLE; }
        if (m_defaultWhiteView != VK_NULL_HANDLE) { ::vkDestroyImageView(m_device, m_defaultWhiteView, nullptr); m_defaultWhiteView = VK_NULL_HANDLE; }
        if (m_defaultWhiteImage != VK_NULL_HANDLE) { ::vkDestroyImage(m_device, m_defaultWhiteImage, nullptr); m_defaultWhiteImage = VK_NULL_HANDLE; }
        if (m_defaultWhiteMemory != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, m_defaultWhiteMemory, nullptr); m_defaultWhiteMemory = VK_NULL_HANDLE; }
        if (m_texDescPool != VK_NULL_HANDLE) { ::vkDestroyDescriptorPool(m_device, m_texDescPool, nullptr); m_texDescPool = VK_NULL_HANDLE; }
        m_sceneCopyDescSet = VK_NULL_HANDLE;
        if (m_texSetLayout != VK_NULL_HANDLE) { ::vkDestroyDescriptorSetLayout(m_device, m_texSetLayout, nullptr); m_texSetLayout = VK_NULL_HANDLE; }
        if (m_volumeSampler != VK_NULL_HANDLE) { ::vkDestroySampler(m_device, m_volumeSampler, nullptr); m_volumeSampler = VK_NULL_HANDLE; }
        if (m_repeatSampler != VK_NULL_HANDLE) { ::vkDestroySampler(m_device, m_repeatSampler, nullptr); m_repeatSampler = VK_NULL_HANDLE; }
        if (m_linearSampler != VK_NULL_HANDLE) { ::vkDestroySampler(m_device, m_linearSampler, nullptr); m_linearSampler = VK_NULL_HANDLE; }

        DestroySwapchain();
        DestroyDepthResources();
        if (m_offscreenRenderPass != VK_NULL_HANDLE) { ::vkDestroyRenderPass(m_device, m_offscreenRenderPass, nullptr); m_offscreenRenderPass = VK_NULL_HANDLE; }
        if (m_renderPassLoad != VK_NULL_HANDLE) { ::vkDestroyRenderPass(m_device, m_renderPassLoad, nullptr); m_renderPassLoad = VK_NULL_HANDLE; }
        if (m_renderPass != VK_NULL_HANDLE) { ::vkDestroyRenderPass(m_device, m_renderPass, nullptr); m_renderPass = VK_NULL_HANDLE; }

        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            if (m_inFlight[i]) ::vkDestroyFence(m_device, m_inFlight[i], nullptr);
            if (m_renderFinished[i]) ::vkDestroySemaphore(m_device, m_renderFinished[i], nullptr);
            if (m_imageAvailable[i]) ::vkDestroySemaphore(m_device, m_imageAvailable[i], nullptr);
        }
        if (m_cmdPool != VK_NULL_HANDLE) {
            ::vkDestroyCommandPool(m_device, m_cmdPool, nullptr);
            m_cmdPool = VK_NULL_HANDLE;
        }
        ::vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
    }
    if (m_surface != VK_NULL_HANDLE) {
        ::vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        m_surface = VK_NULL_HANDLE;
    }
    if (m_hWnd) {
        ::SetClassLongPtrW(m_hWnd, GCLP_HCURSOR, 0);
        DestroyCursorCache();
        g_k2.SetSystemWindowHandle(nullptr);
        ::DestroyWindow(m_hWnd);
        m_hWnd = nullptr;
    } else {
        DestroyCursorCache();
    }
    if (m_displayModeChanged) {
        ::ChangeDisplaySettingsW(nullptr, 0);
        m_displayModeChanged = false;
    }
    if (m_instance != VK_NULL_HANDLE) {
        ::vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
}

void VkContext::DestroyCursorCache() {
    m_activeHCursor = nullptr;
    for (auto& kv : m_cursorCache) {
        if (kv.second) {
            ::DestroyIcon(kv.second);
        }
    }
    m_cursorCache.clear();
}

void VkContext::SetCursorVisible(bool bShow) {
    if (bShow == cursorVisible) {
        return;
    }
    cursorVisible = bShow;
    if (bShow) {
        for (int i = 0; i < 8 && ::ShowCursor(TRUE) < 0; ++i) {}
        if (m_activeHCursor) {
            ::SetCursor(m_activeHCursor);
        }
    } else {
        for (int i = 0; i < 8 && ::ShowCursor(FALSE) >= 0; ++i) {}
        ::SetCursor(nullptr);
    }
}

void VkContext::SetCursorResource(ResHandle hCursor) {
    if (hCursor == 0xffffffffu) {
        cursorHandle = hCursor;
        m_activeHCursor = nullptr;
        if (m_hWnd) {
            ::SetClassLongPtrW(m_hWnd, GCLP_HCURSOR, 0);
        }
        ::SetCursor(nullptr);
        return;
    }
    if (hCursor == cursorHandle && m_activeHCursor != nullptr) {
        if (cursorVisible) {
            ::SetCursor(m_activeHCursor);
        }
        return;
    }
    cursorHandle = hCursor;

    HCURSOR hCur = nullptr;
    auto it = m_cursorCache.find(hCursor);
    if (it != m_cursorCache.end()) {
        hCur = it->second;
    } else {
        const uint8_t* pixels = nullptr;
        int32_t w = 0, h = 0, bmpType = 0, hotX = 0, hotY = 0;
        if (g_k2.GetCursorBitmapInfo(hCursor, pixels, w, h, bmpType, hotX, hotY) &&
            (bmpType == 4 || bmpType == 3)) {
            std::vector<uint8_t> bgra(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
            const int32_t bpp = (bmpType == 4) ? 4 : 3;
            for (int32_t y = 0; y < h; ++y) {
                const uint8_t* srcRow = pixels + static_cast<size_t>(h - 1 - y) * static_cast<size_t>(w) * static_cast<size_t>(bpp);
                uint8_t* dstRow = bgra.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
                for (int32_t x = 0; x < w; ++x) {
                    const uint8_t* s = srcRow + static_cast<size_t>(x) * static_cast<size_t>(bpp);
                    uint8_t* d = dstRow + static_cast<size_t>(x) * 4u;
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = (bpp == 4) ? s[3] : 255u;
                }
            }
            const size_t maskStride = static_cast<size_t>(((w + 15) / 16) * 2);
            std::vector<uint8_t> zerosMask(maskStride * static_cast<size_t>(h), 0u);
            HBITMAP hbmMask = ::CreateBitmap(w, h, 1, 1, zerosMask.data());
            HBITMAP hbmColor = ::CreateBitmap(w, h, 1, 32, bgra.data());
            if (hbmMask && hbmColor) {
                ICONINFO ii{};
                ii.fIcon = FALSE;
                ii.xHotspot = static_cast<DWORD>(std::clamp(hotX, 0, w - 1));
                ii.yHotspot = static_cast<DWORD>(std::clamp(hotY, 0, h - 1));
                ii.hbmMask = hbmMask;
                ii.hbmColor = hbmColor;
                hCur = ::CreateIconIndirect(&ii);
            }
            if (hbmMask) ::DeleteObject(hbmMask);
            if (hbmColor) ::DeleteObject(hbmColor);
            if (hCur) {
                m_cursorCache.emplace(hCursor, hCur);
            }
        }
    }

    if (hCur) {
        m_activeHCursor = hCur;
        if (m_hWnd) {
            ::SetClassLongPtrW(m_hWnd, GCLP_HCURSOR, reinterpret_cast<LONG_PTR>(hCur));
        }
        if (cursorVisible) {
            ::SetCursor(hCur);
        }
    }
}

void VkContext::BeginMainPassIfNeeded() {
    if (!m_frameActive || m_mainPassActive) return;
    VkCommandBuffer cmd = m_cmdBuffers[m_frameIndex];
    VkClearValue clearVals[2]{};
    clearVals[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    clearVals[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = (m_frameCleared && m_renderPassLoad != VK_NULL_HANDLE) ? m_renderPassLoad : m_renderPass;
    rpbi.framebuffer = m_swapFramebuffers[m_currentImageIndex];
    rpbi.renderArea = {{0, 0}, m_swapExtent};
    rpbi.clearValueCount = 2;
    rpbi.pClearValues = clearVals;
    ::vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(m_swapExtent.width), static_cast<float>(m_swapExtent.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, m_swapExtent};
    ::vkCmdSetViewport(cmd, 0, 1, &vp);
    ::vkCmdSetScissor(cmd, 0, 1, &sc);
    m_mainPassActive = true;
    m_frameCleared = true;
}

void VkContext::EndMainPassIfNeeded() {
    if (!m_frameActive || !m_mainPassActive) return;
    ::vkCmdEndRenderPass(m_cmdBuffers[m_frameIndex]);
    m_mainPassActive = false;
}

bool VkContext::CreateOffscreenRT(OffscreenRT& rt, uint32_t w, uint32_t h,
                                  VkImageUsageFlags colorUsage, bool withDepthAndFb) {
    DestroyOffscreenRT(rt);
    if (m_device == VK_NULL_HANDLE || w == 0 || h == 0) return false;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = m_swapFormat;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = colorUsage;
    if (::vkCreateImage(m_device, &ici, nullptr, &rt.colorImage) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    ::vkGetImageMemoryRequirements(m_device, rt.colorImage, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (::vkAllocateMemory(m_device, &mai, nullptr, &rt.colorMem) != VK_SUCCESS) {
        DestroyOffscreenRT(rt);
        return false;
    }
    ::vkBindImageMemory(m_device, rt.colorImage, rt.colorMem, 0);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = rt.colorImage;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = m_swapFormat;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (::vkCreateImageView(m_device, &ivci, nullptr, &rt.colorView) != VK_SUCCESS) {
        DestroyOffscreenRT(rt);
        return false;
    }

    SubmitImmediate([&](VkCommandBuffer cmd) {
        TransitionImageLayout(cmd, rt.colorImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
    });

    if (withDepthAndFb && m_offscreenRenderPass != VK_NULL_HANDLE) {
        VkImageCreateInfo dici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        dici.imageType = VK_IMAGE_TYPE_2D;
        dici.format = m_depthFormat;
        dici.extent = {w, h, 1};
        dici.mipLevels = 1;
        dici.arrayLayers = 1;
        dici.samples = VK_SAMPLE_COUNT_1_BIT;
        dici.tiling = VK_IMAGE_TILING_OPTIMAL;
        dici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        if (::vkCreateImage(m_device, &dici, nullptr, &rt.depthImage) != VK_SUCCESS) {
            DestroyOffscreenRT(rt);
            return false;
        }
        VkMemoryRequirements dreq{};
        ::vkGetImageMemoryRequirements(m_device, rt.depthImage, &dreq);
        VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        dmai.allocationSize = dreq.size;
        dmai.memoryTypeIndex = FindMemoryType(dreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (::vkAllocateMemory(m_device, &dmai, nullptr, &rt.depthMem) != VK_SUCCESS) {
            DestroyOffscreenRT(rt);
            return false;
        }
        ::vkBindImageMemory(m_device, rt.depthImage, rt.depthMem, 0);

        VkImageViewCreateInfo divci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        divci.image = rt.depthImage;
        divci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        divci.format = m_depthFormat;
        divci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        if (::vkCreateImageView(m_device, &divci, nullptr, &rt.depthView) != VK_SUCCESS) {
            DestroyOffscreenRT(rt);
            return false;
        }

        VkImageView atts[2] = {rt.colorView, rt.depthView};
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = m_offscreenRenderPass;
        fci.attachmentCount = 2;
        fci.pAttachments = atts;
        fci.width = w;
        fci.height = h;
        fci.layers = 1;
        if (::vkCreateFramebuffer(m_device, &fci, nullptr, &rt.framebuffer) != VK_SUCCESS) {
            DestroyOffscreenRT(rt);
            return false;
        }
        rt.hasDepth = true;
    }

    rt.width = w;
    rt.height = h;
    return true;
}

void VkContext::DestroyOffscreenRT(OffscreenRT& rt) {
    if (m_device == VK_NULL_HANDLE) return;
    if (rt.framebuffer != VK_NULL_HANDLE) { ::vkDestroyFramebuffer(m_device, rt.framebuffer, nullptr); rt.framebuffer = VK_NULL_HANDLE; }
    if (rt.depthView != VK_NULL_HANDLE)   { ::vkDestroyImageView(m_device, rt.depthView, nullptr);   rt.depthView = VK_NULL_HANDLE; }
    if (rt.depthImage != VK_NULL_HANDLE)  { ::vkDestroyImage(m_device, rt.depthImage, nullptr);      rt.depthImage = VK_NULL_HANDLE; }
    if (rt.depthMem != VK_NULL_HANDLE)    { ::vkFreeMemory(m_device, rt.depthMem, nullptr);          rt.depthMem = VK_NULL_HANDLE; }
    if (rt.colorView != VK_NULL_HANDLE)   { ::vkDestroyImageView(m_device, rt.colorView, nullptr);   rt.colorView = VK_NULL_HANDLE; }
    if (rt.colorImage != VK_NULL_HANDLE)  { ::vkDestroyImage(m_device, rt.colorImage, nullptr);      rt.colorImage = VK_NULL_HANDLE; }
    if (rt.colorMem != VK_NULL_HANDLE)    { ::vkFreeMemory(m_device, rt.colorMem, nullptr);          rt.colorMem = VK_NULL_HANDLE; }
    rt.width = 0;
    rt.height = 0;
    rt.hasDepth = false;
}

bool VkContext::CreateSceneOffscreenTargets() {
    DestroySceneOffscreenTargets();
    if (m_device == VK_NULL_HANDLE || m_swapExtent.width == 0 || m_swapExtent.height == 0) return false;
    const uint32_t sw = std::max(1u, m_swapExtent.width);
    const uint32_t sh = std::max(1u, m_swapExtent.height);
    const int disShift = std::clamp(g_k2.GetNamedCvarInt(L"vid_waterDisMapSize", 1), 0, 2);
    const int reflShift = std::clamp(g_k2.GetNamedCvarInt(L"vid_reflectionMapSize", 1), 0, 2);
    const uint32_t dw = std::max(1u, sw >> disShift);
    const uint32_t dh = std::max(1u, sh >> disShift);
    const uint32_t rw = std::max(1u, sw >> reflShift);
    const uint32_t rh = std::max(1u, sh >> reflShift);

    CreateOffscreenRT(m_sceneCopyRT, sw, sh,
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false);
    CreateOffscreenRT(m_waterDistortionRT, dw, dh,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, true);
    CreateOffscreenRT(m_reflectionRT, rw, rh,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, true);
    ++m_rtViewsGeneration;
    UpdateSceneCopyDescSet();
    return true;
}

void VkContext::DestroySceneOffscreenTargets() {
    m_meshTexComboCache.clear();
    DestroyOffscreenRT(m_sceneCopyRT);
    DestroyOffscreenRT(m_waterDistortionRT);
    DestroyOffscreenRT(m_reflectionRT);
}

void VkContext::UpdateSceneCopyDescSet() {
    if (m_device == VK_NULL_HANDLE || m_texDescPool == VK_NULL_HANDLE ||
        m_texSetLayout == VK_NULL_HANDLE || m_linearSampler == VK_NULL_HANDLE) {
        return;
    }
    VkImageView targetView = (m_sceneCopyRT.colorView != VK_NULL_HANDLE) ? m_sceneCopyRT.colorView : m_defaultBlackView;
    if (targetView == VK_NULL_HANDLE) return;
    if (m_sceneCopyDescSet == VK_NULL_HANDLE) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = m_texDescPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &m_texSetLayout;
        if (::vkAllocateDescriptorSets(m_device, &dsai, &m_sceneCopyDescSet) != VK_SUCCESS) {
            m_sceneCopyDescSet = VK_NULL_HANDLE;
            return;
        }
    }
    VkDescriptorImageInfo dii{m_linearSampler, targetView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wds.dstSet = m_sceneCopyDescSet;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &dii;
    ::vkUpdateDescriptorSets(m_device, 1, &wds, 0, nullptr);
}

void VkContext::ComputeCameraViewport(const CCameraAbiView* cam, int32_t& outX, int32_t& outY,
                                      uint32_t& outW, uint32_t& outH) const noexcept {
    const uint32_t sw = std::max(1u, m_swapExtent.width);
    const uint32_t sh = std::max(1u, m_swapExtent.height);
    if (!cam || cam->fWidth <= 0.0f || cam->fHeight <= 0.0f) {
        outX = 0; outY = 0; outW = sw; outH = sh;
        return;
    }
    const int32_t rx = std::clamp(static_cast<int32_t>(std::lround(cam->fX)), 0, static_cast<int32_t>(sw));
    const int32_t ry = std::clamp(static_cast<int32_t>(std::lround(cam->fY)), 0, static_cast<int32_t>(sh));
    const int32_t rw = std::clamp(static_cast<int32_t>(std::lround(cam->fWidth)), 1, static_cast<int32_t>(sw) - rx);
    const int32_t rh = std::clamp(static_cast<int32_t>(std::lround(cam->fHeight)), 1, static_cast<int32_t>(sh) - ry);
    outX = rx;
    outY = ry;
    outW = static_cast<uint32_t>(rw);
    outH = static_cast<uint32_t>(rh);
}

void VkContext::CaptureSceneCopyRect(VkCommandBuffer cmd, int32_t vx, int32_t vy, uint32_t vw, uint32_t vh) {
    if (!m_frameActive || m_sceneCopyRT.colorImage == VK_NULL_HANDLE || m_swapImages.empty()) return;
    if (vw == 0 || vh == 0) return;

    const bool wasActive = m_mainPassActive;
    EndMainPassIfNeeded();

    auto imgBarrier = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL,
                          VkAccessFlags srcA, VkAccessFlags dstA,
                          VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ::vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    VkImage swapImg = m_swapImages[m_currentImageIndex];
    imgBarrier(swapImg, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    imgBarrier(m_sceneCopyRT.colorImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffset = {vx, vy, 0};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffset = {vx, vy, 0};
    region.extent = {vw, vh, 1};
    ::vkCmdCopyImage(cmd, swapImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     m_sceneCopyRT.colorImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    imgBarrier(m_sceneCopyRT.colorImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    imgBarrier(swapImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

    m_sceneCopyCapturedInScene = true;
    if (wasActive) {
        BeginMainPassIfNeeded();
        VkViewport vp{static_cast<float>(vx), static_cast<float>(vy),
                      static_cast<float>(vw), static_cast<float>(vh), 0.0f, 1.0f};
        VkRect2D sc{{vx, vy}, {vw, vh}};
        ::vkCmdSetViewport(cmd, 0, 1, &vp);
        ::vkCmdSetScissor(cmd, 0, 1, &sc);
    }
}

bool VkContext::BeginFrame() {
    if (m_device == VK_NULL_HANDLE || m_swapchain == VK_NULL_HANDLE) return false;
    if (m_swapExtent.width == 0 || m_swapExtent.height == 0) return false;

    if (m_frameActive) {
        static bool s_loggedReenter = false;
        if (!s_loggedReenter) {
            s_loggedReenter = true;
            g_k2.LogInfo(L"BeginFrame: frame already active (skipped EndFrame); resetting command buffer");
        }
        ::vkResetCommandBuffer(m_cmdBuffers[m_frameIndex], 0);
    } else {
        ::vkWaitForFences(m_device, 1, &m_inFlight[m_frameIndex], VK_TRUE, UINT64_MAX);
        VkResult res = ::vkAcquireNextImageKHR(
            m_device, m_swapchain, UINT64_MAX, m_imageAvailable[m_frameIndex], VK_NULL_HANDLE, &m_currentImageIndex);
        if (res == VK_ERROR_OUT_OF_DATE_KHR) {
            RecreateSwapchain();
            return false;
        }
        if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
            return false;
        }
        ::vkResetFences(m_device, 1, &m_inFlight[m_frameIndex]);
        ::vkResetCommandBuffer(m_cmdBuffers[m_frameIndex], 0);
    }
    m_frameCleared = false;
    m_sceneCopyCapturedInScene = false;
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ::vkBeginCommandBuffer(m_cmdBuffers[m_frameIndex], &cbi);

    state.verts2d.clear();
    state.batches2d.clear();
    state.points3d.clear();
    state.lines3d.clear();
    state.queuedMeshes3d.clear();
    state.effectVerts3d.clear();
    state.effectBatches3d.clear();
    m_flushedVertIdx = 0;
    m_flushedBatchIdx = 0;
    m_frameVbVertexCursor = 0;
    m_frameEffectVbCursor = 0;
    m_frameUbo3DCursor = 0;
    m_mainPassActive = false;
    m_frameActive = true;
    return true;
}

void VkContext::Clear() {
    if (!m_frameActive) return;
    if (!m_mainPassActive) {
        BeginMainPassIfNeeded();
        return;
    }
    VkClearAttachment atts[2]{};
    atts[0].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    atts[0].colorAttachment = 0;
    atts[0].clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    atts[1].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    atts[1].clearValue.depthStencil = {1.0f, 0};
    VkClearRect rect{{{0, 0}, m_swapExtent}, 0, 1};
    ::vkCmdClearAttachments(m_cmdBuffers[m_frameIndex], 2, atts, 1, &rect);
}

void VkContext::Flush2D(VkCommandBuffer cmd) {
    if (m_flushedBatchIdx >= state.batches2d.size() || !m_vb2DMapped || m_pipeline2DTri == VK_NULL_HANDLE) {
        return;
    }
    const size_t newVertCount = state.verts2d.size() - m_flushedVertIdx;
    if (newVertCount == 0) {
        m_flushedBatchIdx = state.batches2d.size();
        return;
    }
    const uint32_t frameBase = m_frameIndex * kMax2DVertsPerFrame;
    const uint32_t remaining = kMax2DVertsPerFrame - m_frameVbVertexCursor;
    if (newVertCount > remaining) {
        m_flushedVertIdx = state.verts2d.size();
        m_flushedBatchIdx = state.batches2d.size();
        return;
    }

    const uint32_t uploadStart = frameBase + m_frameVbVertexCursor;
    std::memcpy(m_vb2DMapped + uploadStart, state.verts2d.data() + m_flushedVertIdx, newVertCount * sizeof(Vertex2D));

    const VkDeviceSize vbOffset = static_cast<VkDeviceSize>(uploadStart) * sizeof(Vertex2D);
    ::vkCmdBindVertexBuffers(cmd, 0, 1, &m_vb2D, &vbOffset);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(m_swapExtent.width), static_cast<float>(m_swapExtent.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, m_swapExtent};
    ::vkCmdSetViewport(cmd, 0, 1, &vp);
    ::vkCmdSetScissor(cmd, 0, 1, &sc);

    struct Push2DConstants {
        float    invHalfExtent[2];
        float    offset[2];
        uint32_t flags;
        float    texelSize;
        float    pad[2];
        float    channels[4];
    };
    static_assert(sizeof(Push2DConstants) == 48);

    const float invHalfW = 2.0f / static_cast<float>(std::max(1u, m_swapExtent.width));
    const float invHalfH = 2.0f / static_cast<float>(std::max(1u, m_swapExtent.height));

    VkPipeline boundPipe = VK_NULL_HANDLE;
    VkDescriptorSet boundImgSet = VK_NULL_HANDLE;
    VkDescriptorSet boundMaskSet = VK_NULL_HANDLE;

    auto resolveTexDesc = [&](int32_t idx, uint32_t& outMaxDim) -> VkDescriptorSet {
        if (idx >= 0 && idx < static_cast<int32_t>(m_textures.size())) {
            const auto& slot = m_textures[idx];
            if (slot.inUse && slot.type != TEXTURE_CUBE && slot.descSet != VK_NULL_HANDLE) {
                outMaxDim = std::max({1u, slot.width, slot.height});
                return slot.descSet;
            }
        }
        outMaxDim = 1u;
        return m_defaultWhiteDescSet;
    };

    for (size_t i = m_flushedBatchIdx; i < state.batches2d.size(); ++i) {
        const auto& b = state.batches2d[i];
        VkPipeline pipe = m_pipeline2DLine;
        if (!b.isLine) {
            uint32_t blendIdx = 0u;
            if ((b.flags & 0x1) != 0) blendIdx = 1u;
            else if ((b.flags & 0x2) != 0) blendIdx = 2u;
            else if ((b.flags & 0x8) != 0) blendIdx = 3u;
            pipe = (m_pipeline2DTriVariants[blendIdx] != VK_NULL_HANDLE)
                ? m_pipeline2DTriVariants[blendIdx]
                : m_pipeline2DTri;
        }
        if (pipe != boundPipe) {
            ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            boundPipe = pipe;
        }

        uint32_t imgDim = 1u;
        uint32_t maskDim = 1u;
        VkDescriptorSet imgSet = resolveTexDesc(b.texIndex, imgDim);
        VkDescriptorSet maskSet = ((b.flags & 0x200) != 0)
            ? resolveTexDesc(b.maskTexIndex, maskDim)
            : m_defaultWhiteDescSet;

        if (imgSet != boundImgSet || maskSet != boundMaskSet) {
            VkDescriptorSet sets[2] = {imgSet, maskSet};
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline2DLayout, 0, 2, sets, 0, nullptr);
            boundImgSet = imgSet;
            boundMaskSet = maskSet;
        }

        const Push2DConstants pc{
            {invHalfW, invHalfH},
            {0.0f, 0.0f},
            static_cast<uint32_t>(b.flags),
            1.0f / static_cast<float>(std::max(16u, imgDim)),
            {0.0f, 0.0f},
            {b.colorChannels.x, b.colorChannels.y, b.colorChannels.z, b.colorChannels.w}
        };
        ::vkCmdPushConstants(cmd, m_pipeline2DLayout,
                             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                             0, sizeof(pc), &pc);

        const uint32_t relFirst = static_cast<uint32_t>(b.firstVertex - m_flushedVertIdx);
        ::vkCmdDraw(cmd, b.vertexCount, 1, relFirst, 0);
    }

    m_frameVbVertexCursor += static_cast<uint32_t>(newVertCount);
    m_flushedVertIdx = state.verts2d.size();
    m_flushedBatchIdx = state.batches2d.size();
}

void VkContext::WriteMeshUniforms(const VkCompiledShader* sh, const CCameraAbiView* cam,
                                  const float modelMat[16], const CVec4f& color, uint8_t* dst,
                                  const float* vBones64, uint32_t numBones,
                                  const SceneLightingParams* lighting) const {
    if (!dst) return;
    std::memset(dst, 0, m_ubo3DSliceBytes);

    float view[16]{}, viewOffset[16]{}, proj[16]{};
    BuildCameraViewMatrices(cam, m_swapExtent, view, viewOffset, proj);

    float worldView[16]{}, worldViewProj[16]{}, worldViewOff[16]{}, viewProj[16]{};
    MulMat4(modelMat, view, worldView);
    MulMat4(worldView, proj, worldViewProj);
    MulMat4(modelMat, viewOffset, worldViewOff);
    MulMat4(view, proj, viewProj);

    // Normalize 3x3 world rotation basis so scaled meshes keep orthonormal TBN frames.
    auto normRow = [](float x, float y, float z, float out[4]) {
        const float len = std::sqrt(x * x + y * y + z * z);
        if (len > 1e-6f) {
            const float inv = 1.0f / len;
            out[0] = x * inv; out[1] = y * inv; out[2] = z * inv;
        } else {
            out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f;
        }
        out[3] = 0.0f;
    };
    float worldRotateRows[12]{};
    normRow(modelMat[0], modelMat[1], modelMat[2], &worldRotateRows[0]);
    normRow(modelMat[4], modelMat[5], modelMat[6], &worldRotateRows[4]);
    normRow(modelMat[8], modelMat[9], modelMat[10], &worldRotateRows[8]);

    const float worldInverseRotateRows[12] = {
        worldRotateRows[0], worldRotateRows[4], worldRotateRows[8],  0.0f,
        worldRotateRows[1], worldRotateRows[5], worldRotateRows[9],  0.0f,
        worldRotateRows[2], worldRotateRows[6], worldRotateRows[10], 0.0f
    };

    float worldViewRotateRows[12]{};
    for (int rIdx = 0; rIdx < 3; ++rIdx) {
        const float* wr = &worldRotateRows[rIdx * 4];
        for (int cIdx = 0; cIdx < 3; ++cIdx) {
            worldViewRotateRows[rIdx * 4 + cIdx] =
                wr[0] * view[0 * 4 + cIdx] + wr[1] * view[1 * 4 + cIdx] + wr[2] * view[2 * 4 + cIdx];
        }
    }

    const float sunDir[4] = {
        lighting ? lighting->sunDir.x : 0.57735f,
        lighting ? lighting->sunDir.y : 0.57735f,
        lighting ? lighting->sunDir.z : 0.57735f,
        0.0f
    };
    const float sunDirView[4] = {
        sunDir[0] * view[0] + sunDir[1] * view[4] + sunDir[2] * view[8],
        sunDir[0] * view[1] + sunDir[1] * view[5] + sunDir[2] * view[9],
        sunDir[0] * view[2] + sunDir[1] * view[6] + sunDir[2] * view[10],
        0.0f
    };
    const bool litOn = !lighting || lighting->lightingEnabled;
    const float ambient[3] = {
        litOn ? (lighting ? lighting->ambient.x : 0.35f) : 1.0f,
        litOn ? (lighting ? lighting->ambient.y : 0.35f) : 1.0f,
        litOn ? (lighting ? lighting->ambient.z : 0.40f) : 1.0f
    };
    const float sunCol[3] = {
        litOn ? (lighting ? lighting->sunColor.x : 0.95f) : 0.0f,
        litOn ? (lighting ? lighting->sunColor.y : 0.90f) : 0.0f,
        litOn ? (lighting ? lighting->sunColor.z : 0.85f) : 0.0f
    };
    const float spec[2] = {
        litOn ? (lighting ? lighting->specLevel : 1.0f) : 0.0f,
        lighting ? lighting->glossiness : 16.0f
    };
    const float reflectVal = lighting ? lighting->reflect : 1.0f;
    const float teamCol[4] = {
        lighting ? lighting->teamColor[0] : 1.0f,
        lighting ? lighting->teamColor[1] : 1.0f,
        lighting ? lighting->teamColor[2] : 1.0f,
        lighting ? lighting->teamColor[3] : 1.0f
    };
    const float diffuseCol[4] = {
        lighting ? lighting->diffuseColor[0] : 1.0f,
        lighting ? lighting->diffuseColor[1] : 1.0f,
        lighting ? lighting->diffuseColor[2] : 1.0f,
        lighting ? lighting->diffuseColor[3] : 1.0f
    };
    const CVec4f vColorOut{
        color.x * diffuseCol[0],
        color.y * diffuseCol[1],
        color.z * diffuseCol[2],
        color.w * diffuseCol[3]
    };
    auto toLocalVec = [&](const float wv[3], float outLocal[3]) {
        outLocal[0] = wv[0] * worldRotateRows[0] + wv[1] * worldRotateRows[1] + wv[2] * worldRotateRows[2];
        outLocal[1] = wv[0] * worldRotateRows[4] + wv[1] * worldRotateRows[5] + wv[2] * worldRotateRows[6];
        outLocal[2] = wv[0] * worldRotateRows[8] + wv[1] * worldRotateRows[9] + wv[2] * worldRotateRows[10];
    };
    const float camPosWorld[3] = {
        cam ? cam->v3Origin[0] : 0.0f,
        cam ? cam->v3Origin[1] : 0.0f,
        cam ? cam->v3Origin[2] : 0.0f
    };
    const float dxCam = camPosWorld[0] - modelMat[12];
    const float dyCam = camPosWorld[1] - modelMat[13];
    const float dzCam = camPosWorld[2] - modelMat[14];
    auto camToLocalCoord = [&](int r0) -> float {
        const float axSq = modelMat[r0] * modelMat[r0] +
                           modelMat[r0 + 1] * modelMat[r0 + 1] +
                           modelMat[r0 + 2] * modelMat[r0 + 2];
        if (axSq < 1e-8f) return 0.0f;
        return (dxCam * modelMat[r0] + dyCam * modelMat[r0 + 1] + dzCam * modelMat[r0 + 2]) / axSq;
    };
    const float camPosLocal[4] = {
        camToLocalCoord(0), camToLocalCoord(4), camToLocalCoord(8), 1.0f
    };
    const float camFwdWorld[3] = {
        cam ? cam->vAxisForward[0] : 0.0f,
        cam ? cam->vAxisForward[1] : 1.0f,
        cam ? cam->vAxisForward[2] : 0.0f
    };
    const float camRightWorld[3] = {
        cam ? cam->vAxisRight[0] : 1.0f,
        cam ? cam->vAxisRight[1] : 0.0f,
        cam ? cam->vAxisRight[2] : 0.0f
    };
    const float camUpWorld[3] = {
        cam ? cam->vAxisUp[0] : 0.0f,
        cam ? cam->vAxisUp[1] : 0.0f,
        cam ? cam->vAxisUp[2] : 1.0f
    };
    float camFwdLocal[3]{}, camRightLocal[3]{}, camUpLocal[3]{};
    toLocalVec(camFwdWorld, camFwdLocal);
    toLocalVec(camRightWorld, camRightLocal);
    toLocalVec(camUpWorld, camUpLocal);
    const float viewUp[3] = {view[8], view[9], view[10]};
    const float camTime = (cam && cam->fTime > 0.001f)
        ? cam->fTime
        : (static_cast<float>(::GetTickCount64() % 3600000ULL) * 0.001f);

    static constexpr float kOneVec4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    static constexpr float kFresnelDef[3] = {0.8f, 0.0f, 0.0f};
    static constexpr float kZeroVec4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    static constexpr float kHalfFloat = 0.5f;
    static constexpr float kOneFloat = 1.0f;

    auto writeBytes = [&](uint32_t off, const void* data, size_t sz) {
        if (off + sz <= m_ubo3DSliceBytes) std::memcpy(dst + off, data, sz);
    };
    auto writeSized = [&](const ShaderUniformField& u, const void* data, size_t maxBytes) {
        const size_t sz = (u.size > 0u) ? std::min(maxBytes, static_cast<size_t>(u.size)) : maxBytes;
        writeBytes(u.offset, data, sz);
    };

    if (sh && !sh->uniforms.empty()) {
        for (const auto& u : sh->uniforms) {
            bool wroteCustom = false;
            if (lighting && lighting->customParams) {
                for (const auto& cp : *lighting->customParams) {
                    if (cp.name == u.name) {
                        writeSized(u, cp.values, sizeof(cp.values));
                        wroteCustom = true;
                        break;
                    }
                }
            }
            if (wroteCustom) continue;

            if (u.name == "mWorldViewProj")           writeBytes(u.offset, worldViewProj, sizeof(worldViewProj));
            else if (u.name == "mWorldViewOffset")    writeBytes(u.offset, worldViewOff, sizeof(worldViewOff));
            else if (u.name == "mWorldView")          writeBytes(u.offset, worldView, sizeof(worldView));
            else if (u.name == "mViewProj")           writeBytes(u.offset, viewProj, sizeof(viewProj));
            else if (u.name == "mWorld")              writeBytes(u.offset, modelMat, 64u);
            else if (u.name == "mView")               writeBytes(u.offset, view, sizeof(view));
            else if (u.name == "mProj")               writeBytes(u.offset, proj, sizeof(proj));
            else if (u.name == "mFowProj") {
                float worldW = 0.0f, worldH = 0.0f;
                m_terrain.GetWorldDimensions(worldW, worldH);
                float fowProj[16]{};
                if (worldW > 1.0f && worldH > 1.0f) {
                    const float invW = 1.0f / worldW;
                    const float invH = 1.0f / worldH;
                    fowProj[0]  = modelMat[0]  * invW; fowProj[1]  = modelMat[1]  * invH; fowProj[2]  = modelMat[2];  fowProj[3]  = modelMat[3];
                    fowProj[4]  = modelMat[4]  * invW; fowProj[5]  = modelMat[5]  * invH; fowProj[6]  = modelMat[6];  fowProj[7]  = modelMat[7];
                    fowProj[8]  = modelMat[8]  * invW; fowProj[9]  = modelMat[9]  * invH; fowProj[10] = modelMat[10]; fowProj[11] = modelMat[11];
                    fowProj[12] = modelMat[12] * invW; fowProj[13] = modelMat[13] * invH; fowProj[14] = modelMat[14]; fowProj[15] = modelMat[15];
                } else {
                    fowProj[0] = fowProj[5] = fowProj[10] = fowProj[15] = 1.0f;
                }
                writeBytes(u.offset, fowProj, sizeof(fowProj));
            }
            else if (u.name == "mSceneProj") {
                int32_t vx = 0, vy = 0;
                uint32_t vw = 1, vh = 1;
                ComputeCameraViewport(cam, vx, vy, vw, vh);
                const float swapW = static_cast<float>(std::max(1u, m_swapExtent.width));
                const float swapH = static_cast<float>(std::max(1u, m_swapExtent.height));
                float sceneProj[16]{};
                sceneProj[0]  = 0.5f * static_cast<float>(vw) / swapW;
                sceneProj[5]  = 0.5f * static_cast<float>(vh) / swapH;
                sceneProj[10] = 1.0f;
                sceneProj[12] = (static_cast<float>(vx) + 0.5f * static_cast<float>(vw)) / swapW;
                sceneProj[13] = (static_cast<float>(vy) + 0.5f * static_cast<float>(vh)) / swapH;
                sceneProj[15] = 1.0f;
                writeBytes(u.offset, sceneProj, sizeof(sceneProj));
            }
            else if (u.name == "vScene") {
                int32_t vx = 0, vy = 0;
                uint32_t vw = 1, vh = 1;
                ComputeCameraViewport(cam, vx, vy, vw, vh);
                const float swapW = static_cast<float>(std::max(1u, m_swapExtent.width));
                const float swapH = static_cast<float>(std::max(1u, m_swapExtent.height));
                float vSceneVec[2]{0.01f, 0.01f};
                if (cam && cam->fAspect > 1e-4f && cam->fFovX > 0.1f && cam->fFovY > 0.1f) {
                    const float tY = std::tanf(cam->fFovY * kPiOver360);
                    const float tX = std::tanf(cam->fFovX * kPiOver360);
                    const float area = std::max(1e-6f, tY * tX * 4.0f);
                    const float rootArea = std::sqrtf(area);
                    const float b = std::sqrtf(cam->fAspect * 4.0f * area) / (2.0f * cam->fAspect);
                    if (b > 1e-6f) {
                        vSceneVec[0] = (rootArea / (area / b)) * (static_cast<float>(vw) / swapW);
                        vSceneVec[1] = (rootArea / b) * (static_cast<float>(vh) / swapH);
                    }
                }
                writeSized(u, vSceneVec, sizeof(vSceneVec));
            }
            else if (u.name == "mWorldRotate")        writeBytes(u.offset, worldRotateRows, sizeof(worldRotateRows) - 4u);
            else if (u.name == "mWorldInverseRotate") writeBytes(u.offset, worldInverseRotateRows, sizeof(worldInverseRotateRows) - 4u);
            else if (u.name == "mWorldViewRotate")    writeBytes(u.offset, worldViewRotateRows, sizeof(worldViewRotateRows) - 4u);
            else if (u.name == "fTime")               writeBytes(u.offset, &camTime, sizeof(camTime));
            else if (u.name == "vViewUp")             writeBytes(u.offset, viewUp, sizeof(viewUp));
            else if (u.name == "vSunPositionWorld")   writeSized(u, sunDir, sh->isPixel ? 12u : 16u);
            else if (u.name == "vSunPositionView")    writeSized(u, sunDirView, sh->isPixel ? 12u : 16u);
            else if (u.name == "vAmbient")            writeSized(u, ambient, sizeof(ambient));
            else if (u.name == "vSunColor")           writeSized(u, sunCol, sizeof(sunCol));
            else if (u.name == "vDiffuseColor")       writeSized(u, diffuseCol, sizeof(diffuseCol));
            else if (u.name == "vObjectColor")        writeSized(u, &color, sizeof(color));
            else if (u.name == "vColor")              writeSized(u, &vColorOut, sizeof(vColorOut));
            else if (u.name == "vSpec")               writeSized(u, spec, sizeof(spec));
            else if (u.name == "fSpecularLevel")      writeBytes(u.offset, &spec[0], sizeof(spec[0]));
            else if (u.name == "vTeamColor")          writeSized(u, teamCol, sizeof(teamCol));
            else if (u.name == "fReflect")            writeBytes(u.offset, &reflectVal, sizeof(reflectVal));
            else if (u.name == "fReflectScale")       writeBytes(u.offset, &kOneFloat, sizeof(kOneFloat));
            else if (u.name == "vReflectColor")       writeSized(u, kOneVec4, sizeof(kOneVec4));
            else if (u.name == "vReflectFresnel")     writeSized(u, kFresnelDef, sizeof(kFresnelDef));
            else if (u.name == "fGlowBrightness")     writeBytes(u.offset, &kOneFloat, sizeof(kOneFloat));
            else if (u.name == "fSpeed")              writeBytes(u.offset, &kOneFloat, sizeof(kOneFloat));
            else if (u.name == "fDelay")              writeBytes(u.offset, &kHalfFloat, sizeof(kHalfFloat));
            else if (u.name == "fTexRotate")          writeBytes(u.offset, kZeroVec4, sizeof(float));
            else if (u.name == "vRimAlpha")           writeSized(u, kZeroVec4, sizeof(kZeroVec4));
            else if (u.name == "vCameraPosition")     writeSized(u, camPosLocal, sh->isPixel ? 12u : 16u);
            else if (u.name == "vCameraPositionWorld") writeSized(u, camPosWorld, 12u);
            else if (u.name == "vCameraForward")      writeSized(u, camFwdLocal, sizeof(camFwdLocal));
            else if (u.name == "vCameraRight")        writeSized(u, camRightLocal, sizeof(camRightLocal));
            else if (u.name == "vCameraUp")           writeSized(u, camUpLocal, sizeof(camUpLocal));
            else if (u.name == "vBones" && vBones64 && numBones > 0) {
                const uint32_t cnt = std::min(numBones, kMaxGpuBones);
                writeBytes(u.offset, vBones64, static_cast<size_t>(cnt) * 64u);
            }
        }
    } else if (sh && !sh->isPixel) {
        // Fallback layout reflected from mesh_color.vsh: mWorldViewProj is at offset 48 (after fog).
        writeBytes(48u, worldViewProj, sizeof(worldViewProj));
        writeBytes(112u, worldViewOff, sizeof(worldViewOff));
        writeBytes(176u, worldRotateRows, sizeof(worldRotateRows) - 4u);
        writeBytes(224u, sunDir, sizeof(sunDir));
        writeBytes(240u, ambient, sizeof(ambient));
        writeBytes(256u, sunCol, sizeof(sunCol));
        writeBytes(272u, &vColorOut, sizeof(vColorOut));
        if (vBones64 && numBones > 0) {
            const uint32_t cnt = std::min(numBones, kMaxGpuBones);
            writeBytes(288u, vBones64, static_cast<size_t>(cnt) * 64u);
        }
    }
}

VkCullModeFlags VkContext::ToVkCullMode(uint8_t k2Cull, bool noCull) noexcept {
    if (noCull) return VK_CULL_MODE_NONE;
    switch (k2Cull) {
    case K2_CULL_BACK:  return VK_CULL_MODE_BACK_BIT;
    case K2_CULL_FRONT: return VK_CULL_MODE_FRONT_BIT;
    case K2_CULL_NONE:  return VK_CULL_MODE_NONE;
    default:            return VK_CULL_MODE_NONE;
    }
}

VkDescriptorSet VkContext::GetMeshTexDescriptorSet(const VkCompiledShader* psSh,
                                                   const MaterialPhaseInfo* matInfo,
                                                   int32_t overrideDiffIdx,
                                                   int32_t norm0Index,
                                                   int32_t norm1Index,
                                                   const TerrainSamplerOverrides* terrainOv) {
    if (m_device == VK_NULL_HANDLE || m_meshDescPool == VK_NULL_HANDLE || m_meshTexLayout == VK_NULL_HANDLE) {
        return m_defaultMeshTexSet;
    }

    const int32_t fallbackN0 = EnsureSolidHelperTexture(
        m_flatNormalRxgbTexId, TEXFMT_NORMALMAP_RXGB, 0x80FF80FFu, {0.5f, 0.5f, 1.0f, 1.0f}, L"$rxgb_flat_n");
    const int32_t fallbackN1 = EnsureSolidHelperTexture(
        m_flatBlackTexId, TEXFMT_NORMALMAP_S, 0xFF000000u, {0.0f, 0.0f, 0.0f, 1.0f}, L"$rxgb_s_black");

    auto getViewIfValid = [&](int32_t idx, ETextureType reqType) -> VkImageView {
        if (idx >= 0 && idx < static_cast<int32_t>(m_textures.size())) {
            const auto& sl = m_textures[idx];
            if (sl.inUse && sl.type == reqType && sl.view != VK_NULL_HANDLE) {
                return sl.view;
            }
        }
        return VK_NULL_HANDLE;
    };

    const VkImageView flatN0View = getViewIfValid(fallbackN0, TEXTURE_2D) ? getViewIfValid(fallbackN0, TEXTURE_2D) : m_defaultWhiteView;
    const VkImageView flatN1View = getViewIfValid(fallbackN1, TEXTURE_2D) ? getViewIfValid(fallbackN1, TEXTURE_2D) : m_defaultBlackView;
    const VkSampler meshSmp2D = (m_repeatSampler != VK_NULL_HANDLE) ? m_repeatSampler : m_linearSampler;

    const int32_t psId = psSh ? psSh->id : -1;
    MeshTexComboKey key{};
    key.psId = psId;

    std::array<VkImageView, kMaxMeshSamplers> views{};
    std::array<uint64_t, kMaxMeshSamplers> viewGens{};
    std::array<VkSampler, kMaxMeshSamplers> samplers{};
    views.fill(m_defaultWhiteView);
    samplers.fill(meshSmp2D);

    auto findMatTex = [&](const std::string& name, bool allowFallbackTex) -> int32_t {
        if (!matInfo) return -1;
        if (const auto* s = matInfo->FindSampler(name.c_str())) {
            if (s->texIndex >= 0 && s->texIndex < static_cast<int32_t>(m_textures.size())) {
                if (!m_textures[s->texIndex].isFallback || allowFallbackTex) {
                    return s->texIndex;
                }
            }
        }
        return -1;
    };

    auto assignSlot = [&](uint32_t b, int32_t idx, ETextureType reqType, VkImageView fallbackView, int32_t fallbackSentinel, VkSampler smp) {
        if (b >= kMaxMeshSamplers) return;
        VkImageView v = getViewIfValid(idx, reqType);
        if (v != VK_NULL_HANDLE) {
            key.texIds[b] = idx;
            views[b] = v;
            viewGens[b] = (idx >= 0 && idx < static_cast<int32_t>(m_textures.size())) ? m_textures[idx].viewGen : 0u;
        } else {
            key.texIds[b] = fallbackSentinel;
            views[b] = fallbackView;
            viewGens[b] = 0u;
        }
        samplers[b] = smp;
    };

    if (psSh && !psSh->samplers.empty()) {
        for (const auto& sp : psSh->samplers) {
            if (sp.set != 1u || sp.binding >= kMaxMeshSamplers) continue;
            const uint32_t b = sp.binding;
            if (sp.dim == 3u) { // TextureCube
                int32_t cIdx = findMatTex(sp.name, false);
                if (cIdx < 0) cIdx = findMatTex("cube", false);
                assignSlot(b, cIdx, TEXTURE_CUBE, m_defaultBlackCubeView, -5, m_linearSampler);
            } else if (sp.dim == 2u) { // Texture3D
                const int32_t vIdx = findMatTex(sp.name, false);
                assignSlot(b, vIdx, TEXTURE_VOLUME, m_defaultVolumeView, -6, m_volumeSampler);
            } else { // Texture2D
                if (sp.name == "waterdistortion") {
                    VkImageView v = (m_waterDistortionRT.colorView != VK_NULL_HANDLE)
                        ? m_waterDistortionRT.colorView
                        : ((m_sceneCopyRT.colorView != VK_NULL_HANDLE) ? m_sceneCopyRT.colorView : m_defaultBlackView);
                    assignSlot(b, -2, TEXTURE_2D, v, -2, m_linearSampler);
                } else if (sp.name == "reflection") {
                    VkImageView v = (m_reflectionRT.colorView != VK_NULL_HANDLE)
                        ? m_reflectionRT.colorView : m_defaultBlackView;
                    assignSlot(b, -2, TEXTURE_2D, v, -2, m_linearSampler);
                } else if (sp.name == "scene") {
                    VkImageView v = (m_sceneCopyRT.colorView != VK_NULL_HANDLE)
                        ? m_sceneCopyRT.colorView : m_defaultBlackView;
                    assignSlot(b, -2, TEXTURE_2D, v, -2, m_linearSampler);
                } else if (sp.name == "fogofwar") {
                    assignSlot(b, m_fowTexIndex, TEXTURE_2D, m_defaultWhiteView, -1, m_linearSampler);
                } else if (sp.name == "alpha") {
                    assignSlot(b, terrainOv ? terrainOv->alpha : -1, TEXTURE_2D, m_defaultWhiteView, -1, m_linearSampler);
                } else if (sp.name == "waterflowmap") {
                    assignSlot(b, terrainOv ? terrainOv->waterFlowmap : -1, TEXTURE_2D, m_defaultBlackView, -2, m_linearSampler);
                } else if (terrainOv && sp.name == "terrain_diffuse0") {
                    assignSlot(b, terrainOv->terrainDiff0, TEXTURE_2D, m_defaultWhiteView, -1, meshSmp2D);
                } else if (terrainOv && sp.name == "terrain_diffuse1") {
                    assignSlot(b, terrainOv->terrainDiff1, TEXTURE_2D, m_defaultBlackView, -2, meshSmp2D);
                } else if (terrainOv && (sp.name == "terrain_normalmap0" || sp.name == "terrain_normalmap0_0")) {
                    const int32_t idx = (terrainOv->terrainNorm0 >= 0) ? terrainOv->terrainNorm0 : fallbackN0;
                    assignSlot(b, idx, TEXTURE_2D, flatN0View, -3, meshSmp2D);
                } else if (terrainOv && sp.name == "terrain_normalmap0_1") {
                    const int32_t idx = (terrainOv->terrainNorm0Spec >= 0) ? terrainOv->terrainNorm0Spec : fallbackN1;
                    assignSlot(b, idx, TEXTURE_2D, flatN1View, -4, meshSmp2D);
                } else if (terrainOv && (sp.name == "terrain_normalmap1" || sp.name == "terrain_normalmap1_0")) {
                    const int32_t idx = (terrainOv->terrainNorm1 >= 0) ? terrainOv->terrainNorm1 : fallbackN0;
                    assignSlot(b, idx, TEXTURE_2D, flatN0View, -3, meshSmp2D);
                } else if (terrainOv && sp.name == "terrain_normalmap1_1") {
                    const int32_t idx = (terrainOv->terrainNorm1Spec >= 0) ? terrainOv->terrainNorm1Spec : fallbackN1;
                    assignSlot(b, idx, TEXTURE_2D, flatN1View, -4, meshSmp2D);
                } else if (terrainOv && (sp.name == "normalmap0" || sp.name == "normalmap0_0") && terrainOv->norm0 >= 0) {
                    assignSlot(b, terrainOv->norm0, TEXTURE_2D, flatN0View, -3, meshSmp2D);
                } else if (terrainOv && sp.name == "normalmap0_1" && terrainOv->norm0Spec >= 0) {
                    assignSlot(b, terrainOv->norm0Spec, TEXTURE_2D, flatN1View, -4, meshSmp2D);
                } else if (terrainOv && (sp.name == "normalmap1" || sp.name == "normalmap1_0") && terrainOv->norm1 >= 0) {
                    assignSlot(b, terrainOv->norm1, TEXTURE_2D, flatN0View, -3, meshSmp2D);
                } else if (terrainOv && sp.name == "normalmap1_1" && terrainOv->norm1Spec >= 0) {
                    assignSlot(b, terrainOv->norm1Spec, TEXTURE_2D, flatN1View, -4, meshSmp2D);
                } else if (sp.name.find("normalmap") != std::string::npos) {
                    bool isSpecSmp = false;
                    std::string base = sp.name;
                    if (base.size() > 2 && base.compare(base.size() - 2, 2, "_1") == 0) {
                        isSpecSmp = true;
                        base.resize(base.size() - 2);
                    } else if (base.size() > 2 && base.compare(base.size() - 2, 2, "_0") == 0) {
                        base.resize(base.size() - 2);
                    }
                    int32_t resolved = findMatTex(sp.name, false);
                    if (resolved < 0 && base != sp.name) {
                        resolved = findMatTex(base, false);
                    }
                    if (isSpecSmp) {
                        int32_t specId = -1;
                        if (resolved >= 0 && resolved < static_cast<int32_t>(m_textures.size())) {
                            specId = m_textures[resolved].pairedSlotId;
                        }
                        if (specId < 0 && base == "normalmap") specId = norm1Index;
                        const int32_t n1 = (specId >= 0) ? specId : fallbackN1;
                        assignSlot(b, n1, TEXTURE_2D, flatN1View, -4, meshSmp2D);
                    } else {
                        if (resolved < 0) resolved = norm0Index;
                        const int32_t n0 = (resolved >= 0) ? resolved : fallbackN0;
                        assignSlot(b, n0, TEXTURE_2D, flatN0View, -3, meshSmp2D);
                    }
                } else if (sp.name.rfind("diffuse", 0) == 0) {
                    int32_t dIdx = -1;
                    if (terrainOv && sp.name == "diffuse0" && terrainOv->diff0 >= 0) dIdx = terrainOv->diff0;
                    else if (terrainOv && sp.name == "diffuse1" && terrainOv->diff1 >= 0) dIdx = terrainOv->diff1;
                    else {
                        dIdx = (sp.name == "diffuse" || sp.name == "diffuse0") ? overrideDiffIdx : findMatTex(sp.name, true);
                        if (dIdx < 0) dIdx = overrideDiffIdx;
                    }
                    assignSlot(b, dIdx, TEXTURE_2D, m_defaultWhiteView, -1, meshSmp2D);
                } else if (sp.name.rfind("opacity", 0) == 0) {
                    int32_t oIdx = findMatTex(sp.name, true);
                    if (oIdx >= 0 && oIdx < static_cast<int32_t>(m_textures.size()) && m_textures[oIdx].isFallback) {
                        oIdx = EnsureSolidHelperTexture(
                            m_transBlackTexId, TEXFMT_A8R8G8B8, 0x00000000u, {0.0f, 0.0f, 0.0f, 0.0f}, L"$transblack_3d_fallback");
                    }
                    if (oIdx < 0) oIdx = overrideDiffIdx;
                    assignSlot(b, oIdx, TEXTURE_2D, m_defaultWhiteView, -1, meshSmp2D);
                } else {
                    const int32_t eIdx = findMatTex(sp.name, false);
                    assignSlot(b, eIdx, TEXTURE_2D, m_defaultBlackView, -2, meshSmp2D);
                }
            }
        }
    } else {
        assignSlot(0, overrideDiffIdx, TEXTURE_2D, m_defaultWhiteView, -1, meshSmp2D);
    }

    auto& entry = m_meshTexComboCache[key];
    bool needsUpdate = false;
    if (entry.descSet == VK_NULL_HANDLE) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = m_meshDescPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &m_meshTexLayout;
        if (::vkAllocateDescriptorSets(m_device, &dsai, &entry.descSet) != VK_SUCCESS) {
            m_meshTexComboCache.erase(key);
            return m_defaultMeshTexSet;
        }
        needsUpdate = true;
    } else if (entry.views != views || entry.viewGens != viewGens) {
        needsUpdate = true;
    }

    if (needsUpdate) {
        VkDescriptorImageInfo imgInfos[kMaxMeshSamplers]{};
        VkWriteDescriptorSet imgWrites[kMaxMeshSamplers]{};
        for (uint32_t i = 0; i < kMaxMeshSamplers; ++i) {
            imgInfos[i] = {samplers[i], views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            imgWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            imgWrites[i].dstSet = entry.descSet;
            imgWrites[i].dstBinding = i;
            imgWrites[i].descriptorCount = 1;
            imgWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            imgWrites[i].pImageInfo = &imgInfos[i];
        }
        ::vkUpdateDescriptorSets(m_device, kMaxMeshSamplers, imgWrites, 0, nullptr);
        entry.views = views;
        entry.viewGens = viewGens;
    }
    return entry.descSet;
}

VkPipeline VkContext::GetOrCreateMeshPipeline(const VkCompiledShader* vsSh, const VkCompiledShader* psSh,
                                              bool skinned, bool depthTest, bool depthWrite,
                                              bool blendEnable, uint8_t srcBlend, uint8_t dstBlend,
                                              bool colorWrite, uint8_t cullMode,
                                              VertexLayoutKind vtxLayout) {
    if (m_device == VK_NULL_HANDLE || m_pipeline3DLayout == VK_NULL_HANDLE || m_renderPass == VK_NULL_HANDLE ||
        !vsSh || vsSh->module == VK_NULL_HANDLE || !psSh || psSh->module == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }

    const uint8_t effSrc = blendEnable ? srcBlend : static_cast<uint8_t>(K2_BLEND_ONE);
    const uint8_t effDst = blendEnable ? dstBlend : static_cast<uint8_t>(K2_BLEND_ZERO);
    const uint8_t effCull = static_cast<uint8_t>(std::clamp<int>(cullMode, 0, 2));

    MeshPipelineKey key{};
    key.vsId = vsSh->id;
    key.psId = psSh->id;
    key.stateBits =
        (skinned ? 1ull : 0ull) |
        ((depthWrite ? 1ull : 0ull) << 1) |
        ((blendEnable ? 1ull : 0ull) << 2) |
        ((depthTest ? 1ull : 0ull) << 3) |
        ((colorWrite ? 1ull : 0ull) << 4) |
        (static_cast<uint64_t>(effSrc) << 8) |
        (static_cast<uint64_t>(effDst) << 16) |
        (static_cast<uint64_t>(effCull) << 24) |
        (static_cast<uint64_t>(static_cast<uint8_t>(vtxLayout)) << 32);

    if (auto it = m_meshPipelines.find(key); it != m_meshPipelines.end()) {
        return it->second;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vsSh->module;
    stages[0].pName = "VS";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = psSh->module;
    stages[1].pName = "PS";

    uint32_t vStride = sizeof(Vertex3D);
    if (vtxLayout == VertexLayoutKind::Terrain) vStride = sizeof(TerrainVertexGpu);
    else if (vtxLayout == VertexLayoutKind::Water) vStride = sizeof(WaterVertexGpu);
    else if (vtxLayout == VertexLayoutKind::Cliff) vStride = sizeof(CliffVertexGpu);
    else if (vtxLayout == VertexLayoutKind::Foliage) vStride = sizeof(FoliageVertexGpu);

    VkVertexInputBindingDescription vBind{0, vStride, VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> vAttrs;
    if (!vsSh->inputs.empty()) {
        vAttrs.reserve(vsSh->inputs.size());
        for (const auto& inp : vsSh->inputs) {
            VkVertexInputAttributeDescription attr{};
            attr.location = inp.location;
            attr.binding = 0;
            if (vtxLayout == VertexLayoutKind::Terrain) {
                if (inp.semantic == "POSITION" || inp.semantic == "POSITION0") {
                    attr.format = VK_FORMAT_R32_SFLOAT;
                    attr.offset = offsetof(TerrainVertexGpu, height);
                } else if (inp.semantic == "COLOR" || inp.semantic == "COLOR0") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(TerrainVertexGpu, color);
                } else if (inp.semantic == "TEXCOORD" || inp.semantic == "TEXCOORD0") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(TerrainVertexGpu, data0);
                } else {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(TerrainVertexGpu, data1);
                }
            } else if (vtxLayout == VertexLayoutKind::Water) {
                if (inp.semantic == "POSITION" || inp.semantic == "POSITION0") {
                    attr.format = VK_FORMAT_R32_SFLOAT;
                    attr.offset = offsetof(WaterVertexGpu, height);
                } else if (inp.semantic == "TEXCOORD" || inp.semantic == "TEXCOORD0") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(WaterVertexGpu, data0);
                } else {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(WaterVertexGpu, data1);
                }
            } else if (vtxLayout == VertexLayoutKind::Cliff) {
                if (inp.semantic == "POSITION" || inp.semantic == "POSITION0") {
                    attr.format = VK_FORMAT_R32G32B32_SFLOAT;
                    attr.offset = offsetof(CliffVertexGpu, pos);
                } else if (inp.semantic == "NORMAL" || inp.semantic == "NORMAL0") {
                    attr.format = VK_FORMAT_R32G32B32_SFLOAT;
                    attr.offset = offsetof(CliffVertexGpu, normal);
                } else if (inp.semantic == "COLOR" || inp.semantic == "COLOR0") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(CliffVertexGpu, color);
                } else if (inp.semantic == "TEXCOORD" || inp.semantic == "TEXCOORD0") {
                    attr.format = VK_FORMAT_R32G32_SFLOAT;
                    attr.offset = offsetof(CliffVertexGpu, uv);
                } else {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(CliffVertexGpu, tangent);
                }
            } else if (vtxLayout == VertexLayoutKind::Foliage) {
                if (inp.semantic == "POSITION" || inp.semantic == "POSITION0") {
                    attr.format = VK_FORMAT_R32G32B32_SFLOAT;
                    attr.offset = offsetof(FoliageVertexGpu, pos);
                } else if (inp.semantic == "TEXCOORD" || inp.semantic == "TEXCOORD0") {
                    attr.format = VK_FORMAT_R32G32B32_SFLOAT;
                    attr.offset = offsetof(FoliageVertexGpu, normal);
                } else {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(FoliageVertexGpu, data);
                }
            } else {
                if (inp.semantic == "POSITION") {
                    attr.format = VK_FORMAT_R32G32B32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, px);
                } else if (inp.semantic == "NORMAL") {
                    attr.format = VK_FORMAT_R32G32B32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, nx);
                } else if (inp.semantic == "COLOR" || inp.semantic == "COLOR0") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, cr);
                } else if (inp.semantic == "TEXCOORD" || inp.semantic == "TEXCOORD0") {
                    attr.format = VK_FORMAT_R32G32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, u);
                } else if (inp.semantic == "TEXCOORD1") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, tx);
                } else if (inp.semantic == "TEXCOORD2") {
                    attr.format = VK_FORMAT_R32G32B32A32_SINT;
                    attr.offset = offsetof(Vertex3D, bidx);
                } else if (inp.semantic == "TEXCOORD3") {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, bwgt);
                } else {
                    attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attr.offset = offsetof(Vertex3D, tx);
                }
            }
            vAttrs.push_back(attr);
        }
    } else {
        vAttrs = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(Vertex3D, px)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(Vertex3D, nx)},
            {2, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(Vertex3D, u)},
            {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex3D, tx)},
        };
        if (skinned) {
            vAttrs.push_back({4, 0, VK_FORMAT_R32G32B32A32_SINT,   offsetof(Vertex3D, bidx)});
            vAttrs.push_back({5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex3D, bwgt)});
        }
    }

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vBind;
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(vAttrs.size());
    vi.pVertexAttributeDescriptions = vAttrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = ToVkCullMode(effCull, false);
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = depthTest ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = (depthTest && depthWrite) ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.blendEnable = blendEnable ? VK_TRUE : VK_FALSE;
    cbAtt.srcColorBlendFactor = ToVkBlendFactor(effSrc);
    cbAtt.dstColorBlendFactor = ToVkBlendFactor(effDst);
    cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
    cbAtt.srcAlphaBlendFactor = (effDst == K2_BLEND_ONE) ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
    cbAtt.dstAlphaBlendFactor = (effDst == K2_BLEND_ONE) ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
    cbAtt.colorWriteMask = colorWrite
        ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT)
        : 0u;

    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cbAtt;

    const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = m_pipeline3DLayout;
    gpci.renderPass = m_renderPass;
    gpci.subpass = 0;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (::vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    m_meshPipelines[key] = pipe;
    return pipe;
}

VkBlendFactor VkContext::ToVkBlendFactor(uint8_t k2Blend) noexcept {
    switch (k2Blend) {
    case K2_BLEND_ZERO:                 return VK_BLEND_FACTOR_ZERO;
    case K2_BLEND_ONE:                  return VK_BLEND_FACTOR_ONE;
    case K2_BLEND_SRC_COLOR:            return VK_BLEND_FACTOR_SRC_COLOR;
    case K2_BLEND_DEST_COLOR:           return VK_BLEND_FACTOR_DST_COLOR;
    case K2_BLEND_ONE_MINUS_SRC_COLOR:  return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case K2_BLEND_ONE_MINUS_DEST_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case K2_BLEND_SRC_ALPHA:            return VK_BLEND_FACTOR_SRC_ALPHA;
    case K2_BLEND_DEST_ALPHA:           return VK_BLEND_FACTOR_DST_ALPHA;
    case K2_BLEND_ONE_MINUS_SRC_ALPHA:  return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case K2_BLEND_ONE_MINUS_DEST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    default:                            return VK_BLEND_FACTOR_ONE;
    }
}

VkPipeline VkContext::GetOrCreateEffectPipeline(bool blendEnable, uint8_t srcBlend, uint8_t dstBlend,
                                                bool depthTest, bool depthWrite, uint8_t cullMode) {
    if (m_device == VK_NULL_HANDLE || m_pipeline3DEffectLayout == VK_NULL_HANDLE || m_renderPass == VK_NULL_HANDLE ||
        m_effectVsMod == VK_NULL_HANDLE || m_effectPsMod == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }

    const uint8_t effSrc = blendEnable ? srcBlend : static_cast<uint8_t>(K2_BLEND_ONE);
    const uint8_t effDst = blendEnable ? dstBlend : static_cast<uint8_t>(K2_BLEND_ZERO);
    const uint64_t key =
        (blendEnable ? 1ull : 0ull) |
        ((depthTest ? 1ull : 0ull) << 1) |
        ((depthWrite ? 1ull : 0ull) << 2) |
        (static_cast<uint64_t>(effSrc) << 8) |
        (static_cast<uint64_t>(effDst) << 16) |
        (static_cast<uint64_t>(cullMode) << 24);

    if (auto it = m_effectPipelines.find(key); it != m_effectPipelines.end()) {
        return it->second;
    }

    VkPipelineShaderStageCreateInfo effStages[2]{};
    effStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    effStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    effStages[0].module = m_effectVsMod;
    effStages[0].pName = "VS";
    effStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    effStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    effStages[1].module = m_effectPsMod;
    effStages[1].pName = "PS";

    VkVertexInputBindingDescription evBind{0, sizeof(VertexEffect3D), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription evAttrs[3]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(VertexEffect3D, px)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(VertexEffect3D, r)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(VertexEffect3D, u)},
    };
    VkPipelineVertexInputStateCreateInfo evi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    evi.vertexBindingDescriptionCount = 1;
    evi.pVertexBindingDescriptions = &evBind;
    evi.vertexAttributeDescriptionCount = 3;
    evi.pVertexAttributeDescriptions = evAttrs;

    VkPipelineInputAssemblyStateCreateInfo eia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    eia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo evp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    evp.viewportCount = 1;
    evp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo ers{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    ers.polygonMode = VK_POLYGON_MODE_FILL;
    ers.cullMode = ToVkCullMode(cullMode, false);
    ers.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    ers.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ems{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ems.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo eds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    eds.depthTestEnable = depthTest ? VK_TRUE : VK_FALSE;
    eds.depthWriteEnable = (depthTest && depthWrite) ? VK_TRUE : VK_FALSE;
    eds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState effCbAtt{};
    effCbAtt.blendEnable = blendEnable ? VK_TRUE : VK_FALSE;
    effCbAtt.srcColorBlendFactor = ToVkBlendFactor(effSrc);
    effCbAtt.dstColorBlendFactor = ToVkBlendFactor(effDst);
    effCbAtt.colorBlendOp = VK_BLEND_OP_ADD;
    effCbAtt.srcAlphaBlendFactor = (effDst == K2_BLEND_ONE) ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
    effCbAtt.dstAlphaBlendFactor = (effDst == K2_BLEND_ONE) ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    effCbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
    effCbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo effCb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    effCb.attachmentCount = 1;
    effCb.pAttachments = &effCbAtt;

    const VkDynamicState effDynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo edyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    edyn.dynamicStateCount = 2;
    edyn.pDynamicStates = effDynStates;

    VkGraphicsPipelineCreateInfo egpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    egpci.stageCount = 2;
    egpci.pStages = effStages;
    egpci.pVertexInputState = &evi;
    egpci.pInputAssemblyState = &eia;
    egpci.pViewportState = &evp;
    egpci.pRasterizationState = &ers;
    egpci.pMultisampleState = &ems;
    egpci.pDepthStencilState = &eds;
    egpci.pColorBlendState = &effCb;
    egpci.pDynamicState = &edyn;
    egpci.layout = m_pipeline3DEffectLayout;
    egpci.renderPass = m_renderPass;
    egpci.subpass = 0;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (::vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &egpci, nullptr, &pipe) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    m_effectPipelines[key] = pipe;
    return pipe;
}

void VkContext::RenderScene3D(VkCommandBuffer cmd, const CCameraAbiView* cam) {
    m_sceneCopyCapturedInScene = false;
    if (m_pipeline3DMesh == VK_NULL_HANDLE || !m_ubo3DMapped) {
        return;
    }
    if (cam && cam->pWorld && pWorld != cam->pWorld) {
        pWorld = cam->pWorld;
        m_terrain.RebuildWorld(pWorld);
    }
    m_terrain.PreparePendingUpdates();
    const bool hasWorld = (pWorld != nullptr) && (!cam || (cam->iFlags & (1 | K2_CAM_NO_WORLD)) == 0);
    if (state.queuedMeshes3d.empty() && !hasWorld) {
        return;
    }

    const bool fowActive = IsFogOfWarShaderActive(cam);
    auto getSh = [&](int32_t fowIdx, int32_t baseIdx, bool isPs) -> const VkCompiledShader* {
        if (!m_shaders) return nullptr;
        const VkCompiledShader* s = fowActive ? m_shaders->GetShaderSlot(fowIdx, isPs) : nullptr;
        if (!s || s->module == VK_NULL_HANDLE) s = m_shaders->GetShaderSlot(baseIdx, isPs);
        return s;
    };
    const VkCompiledShader* vsStaticSh = getSh(m_meshFowVsIdx, m_meshVsIdx, false);
    const VkCompiledShader* vsSkinnedSh = getSh(m_meshFowSkinnedVsIdx, m_meshSkinnedVsIdx, false);
    const VkCompiledShader* psSh = getSh(m_meshFowPsIdx, m_meshPsIdx, true);
    const VkCompiledShader* psTexkillSh = getSh(m_meshFowTexkillPsIdx, m_meshTexkillPsIdx, true);
    const VkCompiledShader* psLitSh = getSh(m_meshFowLitPsIdx, m_meshLitPsIdx, true);
    const VkCompiledShader* psLitTexkillSh = getSh(m_meshFowLitTexkillPsIdx, m_meshLitTexkillPsIdx, true);
    VkCompiledShader fallbackVs{}, fallbackPs{};
    if (!vsStaticSh && !m_fallbackMeshVsSpirv.empty()) {
        VkShaderCompiler::ReflectSpirv(m_fallbackMeshVsSpirv, fallbackVs);
        vsStaticSh = &fallbackVs;
    }
    if (!psSh && !m_fallbackMeshPsSpirv.empty()) {
        fallbackPs.isPixel = true;
        VkShaderCompiler::ReflectSpirv(m_fallbackMeshPsSpirv, fallbackPs);
        psSh = &fallbackPs;
    }

    SceneLightingParams frameLighting{};
    if (g_k2.GetEntityLighting(frameLighting.sunDir, frameLighting.ambient, frameLighting.sunColor)) {
        const float maxC = std::max({
            frameLighting.ambient.x, frameLighting.ambient.y, frameLighting.ambient.z,
            frameLighting.sunColor.x, frameLighting.sunColor.y, frameLighting.sunColor.z
        });
        if (maxC <= 0.01f) {
            frameLighting.ambient = {0.45f, 0.45f, 0.50f};
            frameLighting.sunColor = {0.95f, 0.92f, 0.88f};
        }
        static bool s_loggedLight = false;
        if (!s_loggedLight) {
            s_loggedLight = true;
            wchar_t lmsg[256]{};
            ::swprintf_s(lmsg, L"RenderScene3D: scene lighting sunDir=(%.2f,%.2f,%.2f) amb=(%.2f,%.2f,%.2f) sun=(%.2f,%.2f,%.2f)",
                         frameLighting.sunDir.x, frameLighting.sunDir.y, frameLighting.sunDir.z,
                         frameLighting.ambient.x, frameLighting.ambient.y, frameLighting.ambient.z,
                         frameLighting.sunColor.x, frameLighting.sunColor.y, frameLighting.sunColor.z);
            g_k2.LogInfo(lmsg);
        }
    }

    const int waterQuality = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderWaterQuality", 1), 0, 2);
    const int lightingQuality = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderLightingQuality", 0), 0, 2);
    const int falloffQuality = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFalloffQuality", 0), 0, 1);
    const int fogQuality = std::clamp(g_k2.GetNamedCvarInt(L"vid_shaderFogQuality", 0), 0, 1);
    const bool reflectionsEnabled = g_k2.GetNamedCvarBool(L"vid_reflections", true) || (cam && cam->iFlags < 0);
    const bool rimLighting = g_k2.GetNamedCvarBool(L"vid_shaderRimLighting", true);
    const bool smoothSelfOcclude = g_k2.GetNamedCvarBool(L"vid_shaderSmoothSelfOcclude", true);
    const bool fakeSpec = g_k2.GetNamedCvarBool(L"vid_shaderFakeSpec", true);

    struct PreparedSubmesh {
        uint32_t          drawIdx = 0;
        uint32_t          meshIdx = 0;
        ResHandle         hMat = 0xffffffffu;
        int32_t           texIndex = -1;
        MaterialPhaseInfo matInfo{};
        uint32_t          matFlags = 0;
        uint8_t           srcBlend = K2_BLEND_ONE;
        uint8_t           dstBlend = K2_BLEND_ZERO;
        uint8_t           cullMode = K2_CULL_NONE;
        bool              texkill = false;
        bool              blendEnable = false;
        bool              depthTest = true;
        bool              depthWrite = true;
        bool              colorWrite = true;
        bool              lit = false;
    };
    std::vector<PreparedSubmesh> opaqueSubs;
    std::vector<PreparedSubmesh> transSubs;
    const size_t totalDraws = state.queuedMeshes3d.size();
    opaqueSubs.reserve(totalDraws * 2u);

    bool anyClippedOrSkinned = (cam && cam->bClipped != 0);
    for (uint32_t di = 0; di < static_cast<uint32_t>(totalDraws); ++di) {
        const auto& draw = state.queuedMeshes3d[di];
        if (draw.modelIndex < 0 || draw.modelIndex >= static_cast<int32_t>(m_models.size())) continue;
        const auto& mdl = m_models[draw.modelIndex];
        if (!mdl.inUse || mdl.meshes.empty()) continue;

        const auto* skel = static_cast<const CSkeletonAbiView*>(draw.skeleton);
        const bool skelValid = (skel != nullptr && skel->isValid != 0 && skel->boneStates != nullptr && skel->numBones > 0);
        if (skelValid) anyClippedOrSkinned = true;

        for (uint32_t mi = 0; mi < static_cast<uint32_t>(mdl.meshes.size()); ++mi) {
            const auto& mesh = mdl.meshes[mi];
            if (!mesh.valid || mesh.indexCount == 0) continue;

            ResHandle hMat = 0xffffffffu;
            uint32_t numPasses = 1u;
            if (draw.modelData) {
                hMat = draw.singleMaterial
                    ? draw.hSkin
                    : g_k2.GetMeshMaterialHandle(draw.modelData, draw.hSkin, mi);
                if (hMat != 0 && hMat != 0xffffffffu) {
                    const uint32_t n = g_k2.GetMaterialNumPasses(hMat, 0);
                    if (n > 0u) numPasses = n;
                }
            }

            for (uint32_t passIdx = 0; passIdx < numPasses; ++passIdx) {
                PreparedSubmesh psSub{};
                psSub.drawIdx = di;
                psSub.meshIdx = mi;
                psSub.hMat = hMat;
                psSub.texIndex = draw.texIndex;

                if (hMat != 0 && hMat != 0xffffffffu) {
                    g_k2.ResolveMaterialPhasePass(hMat, 0, passIdx, psSub.matInfo, cam ? cam->fTime : 0.0f);
                }
                if (psSub.texIndex < 0 && psSub.matInfo.valid) {
                    psSub.texIndex = psSub.matInfo.diffuseTexIndex;
                }
                if (psSub.matInfo.valid) {
                    psSub.matFlags = static_cast<uint32_t>(psSub.matInfo.flags);
                    psSub.cullMode = static_cast<uint8_t>(std::clamp(psSub.matInfo.cullMode, 0, 2));
                    psSub.texkill = (psSub.matInfo.flags & 0x04) != 0;
                    psSub.blendEnable = (psSub.matInfo.flags & 0x02) != 0;
                    psSub.depthWrite = (psSub.matInfo.flags & 0x08) != 0;
                    psSub.colorWrite = (psSub.matInfo.flags & 0x400) != 0;
                    if (psSub.blendEnable) {
                        psSub.srcBlend = static_cast<uint8_t>(std::clamp(psSub.matInfo.srcBlend, 0, 9));
                        psSub.dstBlend = static_cast<uint8_t>(std::clamp(psSub.matInfo.dstBlend, 0, 9));
                    }
                } else if (passIdx > 0u || (hMat != 0 && hMat != 0xffffffffu && psSub.texIndex < 0)) {
                    continue;
                }
                if (draw.entFlags & K2_SCENEENT_NO_ALPHATEST) psSub.texkill = false;
                if (draw.entFlags & K2_SCENEENT_NO_ZWRITE)    psSub.depthWrite = false;
                if (draw.entFlags & K2_SCENEENT_NO_ZTEST)     psSub.depthTest = false;
                if ((draw.alwaysBlend || (draw.color.w * psSub.matInfo.diffuseColor[3]) < 0.999f) && !psSub.blendEnable && psSub.colorWrite) {
                    psSub.blendEnable = true;
                    psSub.srcBlend = K2_BLEND_SRC_ALPHA;
                    psSub.dstBlend = K2_BLEND_ONE_MINUS_SRC_ALPHA;
                }
                const bool noLighting = (draw.entFlags & K2_SCENEENT_NO_LIGHTING) != 0 || (psSub.matFlags & 0x80u) != 0;
                const bool additiveGlow = (psSub.blendEnable && psSub.dstBlend == K2_BLEND_ONE && psSub.matInfo.normalTexIndex < 0);
                psSub.lit = !noLighting && !additiveGlow && psSub.colorWrite;

                if (psSub.blendEnable) transSubs.push_back(std::move(psSub));
                else opaqueSubs.push_back(std::move(psSub));
            }
        }
    }

    static std::unordered_set<uint64_t> s_seenDiagCams;
    const int64_t cx = cam ? static_cast<int64_t>(std::lround(cam->fX)) : 0;
    const int64_t cy = cam ? static_cast<int64_t>(std::lround(cam->fY)) : 0;
    const int64_t cw = cam ? static_cast<int64_t>(std::lround(cam->fWidth)) : 0;
    const int64_t ch = cam ? static_cast<int64_t>(std::lround(cam->fHeight)) : 0;
    const uint64_t camKey =
        ((static_cast<uint64_t>(cx & 0xFFFF)) << 0) |
        ((static_cast<uint64_t>(cy & 0xFFFF)) << 16) |
        ((static_cast<uint64_t>(cw & 0xFFFF)) << 32) |
        ((static_cast<uint64_t>(ch & 0xFFFF)) << 48);
    const uint64_t firstMdl = (!state.queuedMeshes3d.empty()) ? static_cast<uint64_t>(state.queuedMeshes3d[0].modelIndex) : 0ull;
    const uint64_t diagKey = camKey ^ (firstMdl * 0x9e3779b97f4a7c15ull) ^ (static_cast<uint64_t>(totalDraws) * 0x517cc1b727220a95ull);
    const uint32_t diagSeq = static_cast<uint32_t>(s_seenDiagCams.size() + 1u);
    const bool logDiag = (anyClippedOrSkinned && s_seenDiagCams.size() < 48u &&
                          (!opaqueSubs.empty() || !transSubs.empty()) &&
                          s_seenDiagCams.insert(diagKey).second);
    if (logDiag) {
        wchar_t cmsg[320]{};
        ::swprintf_s(cmsg, L"Store3DDiag#%u cam=(%.0f,%.0f,%.0fx%.0f asp=%.3f) clipped=%u crop=(%.3f,%.3f,%.3f,%.3f) draws=%zu subs=%zu+%zu",
                     diagSeq,
                     cam ? cam->fX : 0.0f, cam ? cam->fY : 0.0f, cam ? cam->fWidth : 0.0f, cam ? cam->fHeight : 0.0f,
                     cam ? cam->fAspect : 0.0f,
                     cam ? static_cast<uint32_t>(cam->bClipped) : 0u,
                     cam ? cam->fCropLeft : 0.0f, cam ? cam->fCropTop : 0.0f,
                     cam ? cam->fCropRightAdd : 0.0f, cam ? cam->fCropBottomAdd : 0.0f,
                     totalDraws, opaqueSubs.size(), transSubs.size());
        g_k2.LogInfo(cmsg);
        for (uint32_t di = 0; di < static_cast<uint32_t>(totalDraws) && di < 16u; ++di) {
            const auto& d = state.queuedMeshes3d[di];
            const wchar_t* mp = (d.modelIndex >= 0 && d.modelIndex < static_cast<int32_t>(m_models.size()) && !m_models[d.modelIndex].modelPath.empty())
                ? m_models[d.modelIndex].modelPath.c_str() : L"?";
            const CIModelAbiView* skelMdl = g_k2.GetSkeletonModelData(d.skeleton);
            wchar_t emsg[416]{};
            ::swprintf_s(emsg, L"StoreEnt#%u[%u] mdl=%ls flags=0x%x hSkin=0x%x single=%u sc=%.2f col=(%.2f,%.2f,%.2f,%.2f) tcol=(%.2f,%.2f,%.2f,%.2f) ang=(%.0f,%.0f,%.0f) skel=%p skelMdl=%p mdlData=%p cmap=%p",
                         diagSeq, di, mp, d.entFlags, d.hSkin, d.singleMaterial ? 1u : 0u, d.scale,
                         d.color.x, d.color.y, d.color.z, d.color.w,
                         d.teamcolor.x, d.teamcolor.y, d.teamcolor.z, d.teamcolor.w,
                         d.angle.x, d.angle.y, d.angle.z, d.skeleton, skelMdl, d.modelData, d.customMapping);
            g_k2.LogInfo(emsg);
        }
    }

    VkPipeline lastPipe = VK_NULL_HANDLE;
    VkDescriptorSet lastTexSet = VK_NULL_HANDLE;
    static bool s_loggedSkinnedOnce = false;
    static bool s_loggedBoneLinkOnce = false;
    const uint32_t frameUboBase = m_frameIndex * kMax3DDrawsPerFrame * 2u;

    auto emitSubmesh = [&](const PreparedSubmesh& item, uint32_t diagIdx,
                           const CCameraAbiView* activeCam, bool passFlipCull) {
        if (m_frameUbo3DCursor >= kMax3DDrawsPerFrame) return;
        const auto& draw = state.queuedMeshes3d[item.drawIdx];
        const auto& mdl = m_models[draw.modelIndex];
        const auto& mesh = mdl.meshes[item.meshIdx];

        const auto* skel = static_cast<const CSkeletonAbiView*>(draw.skeleton);
        const bool skelValid = (skel != nullptr && skel->isValid != 0 && skel->boneStates != nullptr && skel->numBones > 0);
        const int32_t* mapping = draw.customMapping;
        uint32_t numModelBones = draw.modelData ? g_k2.GetK2ModelNumBones(draw.modelData) : 0u;
        if (!mapping && skelValid && draw.modelData && numModelBones > 0u) {
            const CIModelAbiView* skelModel = g_k2.GetSkeletonModelData(draw.skeleton);
            if (skelModel && skelModel != draw.modelData) {
                const uint64_t pairKey = reinterpret_cast<uintptr_t>(draw.modelData) ^
                    (reinterpret_cast<uintptr_t>(skelModel) * 0x9e3779b97f4a7c15ull);
                auto it = m_customBoneMapCache.find(pairKey);
                if (it == m_customBoneMapCache.end() ||
                    it->second.model != draw.modelData ||
                    it->second.skelModel != skelModel) {
                    BoneMapCacheEntry entry{};
                    entry.model = draw.modelData;
                    entry.skelModel = skelModel;
                    g_k2.BuildBoneNameMapping(draw.modelData, skelModel, entry.mapping);
                    it = m_customBoneMapCache.insert_or_assign(pairKey, std::move(entry)).first;
                }
                if (!it->second.mapping.empty()) {
                    mapping = it->second.mapping.data();
                    numModelBones = static_cast<uint32_t>(it->second.mapping.size());
                }
            }
        }
        if (!mapping) {
            mapping = g_k2.GetK2ModelBoneMapping(draw.modelData);
        }

        float subWorld[16]{};
        std::memcpy(subWorld, draw.world, sizeof(subWorld));

        bool useSkinned = false;
        float vBonesBuf[kMaxGpuBones * 16]{};
        uint32_t activeBones = 0;
        uint32_t zeroAxisBones = 0;
        uint32_t badSkelBones = 0;
        uint32_t hiddenBones = 0;
        float    maxBoneTrans = 0.0f;

        if (skelValid && mapping && mesh.bonelink >= 0) {
            const bool inModelBounds = (numModelBones == 0u || static_cast<uint32_t>(mesh.bonelink) < numModelBones);
            const int32_t skelBone = inModelBounds ? mapping[mesh.bonelink] : -1;
            if (skelBone >= 0 && static_cast<uint32_t>(skelBone) < skel->numBones) {
                const auto& bs = skel->boneStates[skelBone];
                if (bs.visibility == 0) return;

                const float* tm = bs.tmWorld;
                const float boneMat[16] = {
                    tm[0], tm[1], tm[2],  0.0f,
                    tm[3], tm[4], tm[5],  0.0f,
                    tm[6], tm[7], tm[8],  0.0f,
                    tm[9], tm[10], tm[11], 1.0f,
                };
                MulMat4(boneMat, draw.world, subWorld);
                if (!s_loggedBoneLinkOnce) {
                    s_loggedBoneLinkOnce = true;
                    wchar_t bmsg[160]{};
                    ::swprintf_s(bmsg, L"RenderScene3D: first bonelink mesh drawn (bonelink=%d -> skelBone=%d/%u)",
                                 mesh.bonelink, skelBone, skel->numBones);
                    g_k2.LogInfo(bmsg);
                }
            } else {
                ++badSkelBones;
            }
        } else if (skelValid && mapping && mesh.bonelink == -1 && !mesh.boneRemap.empty() &&
                   m_pipeline3DMeshSkinned != VK_NULL_HANDLE && vsSkinnedSh != nullptr) {
            useSkinned = true;
            activeBones = std::min(static_cast<uint32_t>(mesh.boneRemap.size()), kMaxGpuBones);
            for (uint32_t b = 0; b < activeBones; ++b) {
                const int32_t modelBone = mesh.boneRemap[b];
                const bool validModelBone = (modelBone >= 0) &&
                    (numModelBones == 0u || static_cast<uint32_t>(modelBone) < numModelBones);
                const int32_t skelBone = validModelBone ? mapping[modelBone] : -1;
                float* dstBone = vBonesBuf + static_cast<size_t>(b) * 16u;
                if (skelBone >= 0 && static_cast<uint32_t>(skelBone) < skel->numBones) {
                    const auto& bs = skel->boneStates[skelBone];
                    const float* tm = bs.tmWorld;
                    const float axLen =
                        tm[0] * tm[0] + tm[1] * tm[1] + tm[2] * tm[2] +
                        tm[3] * tm[3] + tm[4] * tm[4] + tm[5] * tm[5] +
                        tm[6] * tm[6] + tm[7] * tm[7] + tm[8] * tm[8];
                    const float tMag = std::fabs(tm[9]) + std::fabs(tm[10]) + std::fabs(tm[11]);
                    if (bs.visibility == 0) ++hiddenBones;
                    if (axLen < 1e-6f) ++zeroAxisBones;
                    // Copy valid CSkeleton tmWorld verbatim (even near-zero scale): D3D9 passes scaled-to-zero
                    // limb chains directly so collapsed geometry stays hidden at the joint instead of snapping to bind pose.
                    if (!std::isfinite(axLen) || !std::isfinite(tMag)) {
                        ++badSkelBones;
                        dstBone[0] = 1.0f; dstBone[5] = 1.0f; dstBone[10] = 1.0f; dstBone[15] = 1.0f;
                    } else {
                        dstBone[0]  = tm[0];  dstBone[1]  = tm[1];  dstBone[2]  = tm[2];  dstBone[3]  = 0.0f;
                        dstBone[4]  = tm[3];  dstBone[5]  = tm[4];  dstBone[6]  = tm[5];  dstBone[7]  = 0.0f;
                        dstBone[8]  = tm[6];  dstBone[9]  = tm[7];  dstBone[10] = tm[8];  dstBone[11] = 0.0f;
                        dstBone[12] = tm[9];  dstBone[13] = tm[10]; dstBone[14] = tm[11]; dstBone[15] = 1.0f;
                        if (tMag > maxBoneTrans) maxBoneTrans = tMag;
                    }
                } else {
                    ++badSkelBones;
                    dstBone[0] = 1.0f; dstBone[5] = 1.0f; dstBone[10] = 1.0f; dstBone[15] = 1.0f;
                }
            }
            if (!s_loggedSkinnedOnce) {
                s_loggedSkinnedOnce = true;
                wchar_t smsg[512]{};
                const int b0 = (activeBones > 0) ? mesh.boneRemap[0] : -1;
                const int s0 = (b0 >= 0 && (numModelBones == 0u || static_cast<uint32_t>(b0) < numModelBones)) ? mapping[b0] : -1;
                uint32_t vbOffUbo = UINT32_MAX, mvpOffUbo = UINT32_MAX;
                for (const auto& u : vsSkinnedSh->uniforms) {
                    if (u.name == "vBones") vbOffUbo = u.offset;
                    else if (u.name == "mWorldViewProj") mvpOffUbo = u.offset;
                }
                ::swprintf_s(smsg,
                             L"RenderScene3D: skinned0 activeBones=%u skelBones=%u modelBones=%u uboSlice=%u mvp=%u vBonesOff=%u unifCnt=%zu b0=%d->s0=%d tm0=(%.2f,%.2f,%.2f|%.2f,%.2f,%.2f|%.2f,%.2f,%.2f|%.2f,%.2f,%.2f)",
                             activeBones, skel->numBones, numModelBones, m_ubo3DSliceBytes,
                             mvpOffUbo, vbOffUbo, vsSkinnedSh->uniforms.size(),
                             b0, s0,
                             vBonesBuf[0], vBonesBuf[1], vBonesBuf[2],
                             vBonesBuf[4], vBonesBuf[5], vBonesBuf[6],
                             vBonesBuf[8], vBonesBuf[9], vBonesBuf[10],
                             vBonesBuf[12], vBonesBuf[13], vBonesBuf[14]);
                g_k2.LogInfo(smsg);
            }
        }

        int32_t effectiveTexIndex = item.texIndex;
        if (effectiveTexIndex >= 0 &&
            effectiveTexIndex < static_cast<int32_t>(m_textures.size()) &&
            m_textures[effectiveTexIndex].isFallback) {
            effectiveTexIndex = EnsureSolidHelperTexture(
                m_transBlackTexId, TEXFMT_A8R8G8B8, 0x00000000u, {0.0f, 0.0f, 0.0f, 0.0f}, L"$transblack_3d_fallback");
        }

        const bool logMainOrWhite = (diagSeq == 5u && (mdl.modelPath.find(L"main") != std::wstring::npos || effectiveTexIndex == 3));
        if ((logDiag && diagIdx < 24u) || logMainOrWhite) {
            wchar_t dmsg[768]{};
            const wchar_t* pathPtr = mdl.modelPath.empty() ? L"?" : mdl.modelPath.c_str();
            const wchar_t* vsPtr = item.matInfo.vsName.empty() ? L"-" : item.matInfo.vsName.c_str();
            const wchar_t* psPtr = item.matInfo.psName.empty() ? L"-" : item.matInfo.psName.c_str();
            const VkTextureSlot* ts = (item.texIndex >= 0 && item.texIndex < static_cast<int32_t>(m_textures.size()))
                ? &m_textures[item.texIndex] : nullptr;
            ::swprintf_s(dmsg,
                         L"StoreSub#%u[%u] d=%u mdl=%ls mi=%u vs=%ls ps=%ls cull=%u mode=%d flg=0x%x verts=%u blink=%d activeB=%zu/%u skelB=%u over72=%u zeroW=%u matF=0x%x src=%u dst=%u tk=%u bl=%u dt=%u dw=%u cw=%u lit=%u norm=%d:%d tex=%d->%d(%ux%u fb=%u '%ls') dc=(%.2f,%.2f,%.2f,%.2f) gl=%.1f",
                         diagSeq, diagIdx, item.drawIdx, pathPtr, item.meshIdx, vsPtr, psPtr,
                         static_cast<uint32_t>(item.cullMode),
                         mesh.meshMode, mesh.meshFlags, mesh.vertexCount,
                         mesh.bonelink, mesh.boneRemap.size(), activeBones,
                         skelValid ? skel->numBones : 0u,
                         mesh.over72Verts, mesh.zeroWeightVerts,
                         item.matFlags, item.srcBlend, item.dstBlend,
                         item.texkill ? 1u : 0u, item.blendEnable ? 1u : 0u,
                         item.depthTest ? 1u : 0u, item.depthWrite ? 1u : 0u,
                         item.colorWrite ? 1u : 0u, item.lit ? 1u : 0u,
                         item.matInfo.normalTexIndex, item.matInfo.normalSpecTexIndex,
                         item.texIndex, effectiveTexIndex,
                         ts ? ts->width : 0u, ts ? ts->height : 0u, ts ? (ts->isFallback ? 1u : 0u) : 0u,
                         (ts && !ts->debugPath.empty()) ? ts->debugPath.c_str() : L"-",
                         item.matInfo.diffuseColor[0], item.matInfo.diffuseColor[1],
                         item.matInfo.diffuseColor[2], item.matInfo.diffuseColor[3],
                         item.matInfo.glossiness);
            g_k2.LogInfo(dmsg);
        }

        const VkCompiledShader* vsToUse = nullptr;
        const VkCompiledShader* psToUse = nullptr;
        bool unlitUsingLitShader = false;
        if (m_shaders && item.matInfo.valid) {
            std::vector<std::wstring> commonDefs = {
                L"-DLIGHTING_QUALITY=" + std::to_wstring(lightingQuality),
                L"-DFALLOFF_QUALITY=" + std::to_wstring(falloffQuality),
                L"-DFOG_QUALITY=" + std::to_wstring(fogQuality),
                L"-DWATER_QUALITY=" + std::to_wstring(waterQuality),
            };
            if (reflectionsEnabled) commonDefs.push_back(L"-DREFLECTIONS=1");
            if (rimLighting)        commonDefs.push_back(L"-DRIM_LIGHTING=1");
            if (smoothSelfOcclude)  commonDefs.push_back(L"-DSMOOTH_SELF_OCCLUDE=1");
            if (fakeSpec)           commonDefs.push_back(L"-DFAKE_SPEC=1");
            commonDefs.push_back(fowActive ? L"-DFOG_OF_WAR=1" : L"-DFOG_OF_WAR=0");

            const std::wstring commonSuf =
                L"_lq" + std::to_wstring(lightingQuality) +
                L"_fq" + std::to_wstring(falloffQuality) +
                L"_wq" + std::to_wstring(waterQuality) +
                (reflectionsEnabled ? L"_rf1" : L"_rf0") +
                (fowActive ? L"_fow1" : L"_fow0");

            if (!item.matInfo.vsName.empty()) {
                std::vector<std::wstring> vsDefs = commonDefs;
                vsDefs.push_back(item.lit ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
                std::wstring vsSuf = commonSuf + (item.lit ? L"#lit1" : L"#lit0");
                if (useSkinned) {
                    vsDefs.push_back(L"-DNUM_BONES=72");
                    vsDefs.push_back(L"-DNUM_BONE_WEIGHTS=4");
                    vsDefs.push_back(L"-DTEXCOORD_BONEINDEX=TEXCOORD2");
                    vsDefs.push_back(L"-DTEXCOORD_BONEWEIGHT=TEXCOORD3");
                    vsSuf += L"#skinned72";
                }
                const int32_t matVsIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                    item.matInfo.vsName, false, vsSuf, vsDefs);
                if (const auto* s = m_shaders->GetShaderSlot(matVsIdx, false); s && s->module != VK_NULL_HANDLE) {
                    vsToUse = s;
                }
            }
            if (!item.matInfo.psName.empty()) {
                bool useRxgb = true;
                if (item.matInfo.normalTexIndex >= 0 &&
                    item.matInfo.normalTexIndex < static_cast<int32_t>(m_textures.size())) {
                    const auto nfmt = m_textures[item.matInfo.normalTexIndex].format;
                    if (nfmt != TEXFMT_NORMALMAP && nfmt != TEXFMT_NORMALMAP_RXGB && nfmt != TEXFMT_INVALID) {
                        useRxgb = false;
                    }
                }
                const std::wstring tkDef = item.texkill ? L"-DTEXKILL=1" : L"-DTEXKILL=0";
                const std::wstring psSufBase = commonSuf +
                    (useRxgb ? L"_rxgb1" : L"_rxgb0") +
                    (item.texkill ? L"_tk1" : L"_tk0");
                std::vector<std::wstring> psDefs = commonDefs;
                psDefs.push_back(item.lit ? L"-DLIGHTING=1" : L"-DLIGHTING=0");
                if (useRxgb) psDefs.push_back(L"-DRXGB_NORMALMAP=1");
                psDefs.push_back(tkDef);

                const int32_t matPsIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                    item.matInfo.psName, true,
                    std::wstring(L"#lit") + (item.lit ? L"1" : L"0") + psSufBase,
                    psDefs, !item.lit);
                if (const auto* s = m_shaders->GetShaderSlot(matPsIdx, true); s && s->module != VK_NULL_HANDLE) {
                    psToUse = s;
                } else if (!item.lit) {
                    // Some enviromap/reflection shaders lack LIGHTING=0 guards; compile lit=1 with ambient=(1,1,1).
                    psDefs[commonDefs.size()] = L"-DLIGHTING=1";
                    const int32_t litPsIdx = m_shaders->CompileBuiltinOrFileWithDefines(
                        item.matInfo.psName, true, std::wstring(L"#lit1") + psSufBase, psDefs);
                    if (const auto* s2 = m_shaders->GetShaderSlot(litPsIdx, true); s2 && s2->module != VK_NULL_HANDLE) {
                        psToUse = s2;
                        unlitUsingLitShader = true;
                    }
                }
            }
        }
        if (!vsToUse || vsToUse->module == VK_NULL_HANDLE) {
            vsToUse = useSkinned ? vsSkinnedSh : vsStaticSh;
        }
        if (!psToUse || psToUse->module == VK_NULL_HANDLE) {
            const bool useLitFallback = item.lit && (psLitSh != nullptr) && (m_meshLitPsMod != VK_NULL_HANDLE);
            const bool useTexkillFallback = item.texkill &&
                (useLitFallback ? (psLitTexkillSh != nullptr && m_meshLitTexkillPsMod != VK_NULL_HANDLE)
                                : (psTexkillSh != nullptr && m_meshTexkillPsMod != VK_NULL_HANDLE));
            psToUse = useLitFallback
                ? (useTexkillFallback ? psLitTexkillSh : psLitSh)
                : (useTexkillFallback ? psTexkillSh : psSh);
        }

        uint8_t baseCull = item.cullMode;
        if (passFlipCull) {
            if (baseCull == K2_CULL_BACK) baseCull = K2_CULL_FRONT;
            else if (baseCull == K2_CULL_FRONT) baseCull = K2_CULL_BACK;
        }
        const bool camNoCull = (activeCam && (activeCam->iFlags & K2_CAM_NO_CULL) != 0);
        const uint8_t effCull = camNoCull ? static_cast<uint8_t>(K2_CULL_NONE) : baseCull;
        VkPipeline targetPipe = GetOrCreateMeshPipeline(
            vsToUse, psToUse, useSkinned, item.depthTest, item.depthWrite,
            item.blendEnable, item.srcBlend, item.dstBlend, item.colorWrite, effCull);
        if (targetPipe == VK_NULL_HANDLE) {
            targetPipe = useSkinned ? m_pipeline3DMeshSkinned : m_pipeline3DMesh;
        }
        if (targetPipe != lastPipe) {
            ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipe);
            lastPipe = targetPipe;
        }

        if (m_frameUbo3DCursor >= kMax3DDrawsPerFrame) {
            return;
        }
        const uint32_t vsSlice = frameUboBase + m_frameUbo3DCursor * 2u;
        const uint32_t psSlice = vsSlice + 1u;
        const uint32_t vsOff = vsSlice * m_ubo3DSliceBytes;
        const uint32_t psOff = psSlice * m_ubo3DSliceBytes;
        ++m_frameUbo3DCursor;

        static auto isBuiltinUniform = [](const std::string& n) -> bool {
            return n == "mWorldViewProj" || n == "mWorldViewOffset" || n == "mWorldView" ||
                   n == "mViewProj" || n == "mWorld" || n == "mView" || n == "mProj" ||
                   n == "mFowProj" || n == "mSceneProj" || n == "vScene" ||
                   n == "mWorldRotate" || n == "mWorldInverseRotate" || n == "mWorldViewRotate" ||
                   n == "fTime" || n == "vViewUp" || n == "vSunPositionWorld" || n == "vSunPositionView" ||
                   n == "vAmbient" || n == "vSunColor" || n == "vDiffuseColor" || n == "vObjectColor" ||
                   n == "vColor" || n == "vSpec" || n == "fSpecularLevel" || n == "fReflect" ||
                   n == "vCameraPosition" || n == "vCameraForward" || n == "vCameraRight" ||
                   n == "vCameraUp" || n == "vBones";
        };
        std::vector<CustomUniformParam> customParams;
        if (item.hMat != 0 && item.hMat != 0xffffffffu) {
            const float paramTime = activeCam ? activeCam->fTime : 0.0f;
            auto collectFrom = [&](const VkCompiledShader* sh) {
                if (!sh) return;
                for (const auto& u : sh->uniforms) {
                    if (isBuiltinUniform(u.name)) continue;
                    bool dup = false;
                    for (const auto& existing : customParams) {
                        if (existing.name == u.name) { dup = true; break; }
                    }
                    if (dup) continue;
                    CustomUniformParam cp{};
                    int dims = 0;
                    if (g_k2.QueryMaterialParameter(item.hMat, u.name.c_str(), paramTime, cp.values, dims)) {
                        cp.name = u.name;
                        cp.dims = static_cast<uint8_t>(dims);
                        customParams.push_back(std::move(cp));
                    }
                }
            };
            collectFrom(vsToUse);
            collectFrom(psToUse);
        }

        SceneLightingParams subLighting = frameLighting;
        subLighting.specLevel = item.matInfo.specularLevel;
        subLighting.glossiness = item.matInfo.glossiness;
        subLighting.reflect = item.matInfo.reflect;
        subLighting.lightingEnabled = item.lit || !unlitUsingLitShader;
        std::memcpy(subLighting.diffuseColor, item.matInfo.diffuseColor, sizeof(subLighting.diffuseColor));
        subLighting.teamColor[0] = draw.teamcolor.x;
        subLighting.teamColor[1] = draw.teamcolor.y;
        subLighting.teamColor[2] = draw.teamcolor.z;
        subLighting.teamColor[3] = draw.teamcolor.w;
        subLighting.customParams = customParams.empty() ? nullptr : &customParams;

        WriteMeshUniforms(vsToUse, activeCam, subWorld, draw.color, m_ubo3DMapped + vsOff,
                          useSkinned ? vBonesBuf : nullptr, activeBones, &subLighting);
        WriteMeshUniforms(psToUse, activeCam, subWorld, draw.color, m_ubo3DMapped + psOff,
                          nullptr, 0u, &subLighting);

        const uint32_t dynOffs[2] = {vsOff, psOff};
        ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline3DLayout,
                                  0, 1, &m_ubo3DDescSet, 2, dynOffs);

        VkDescriptorSet texSet = GetMeshTexDescriptorSet(
            psToUse, item.matInfo.valid ? &item.matInfo : nullptr,
            effectiveTexIndex, item.matInfo.normalTexIndex, item.matInfo.normalSpecTexIndex);
        if (texSet != lastTexSet && texSet != VK_NULL_HANDLE) {
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline3DLayout,
                                      1, 1, &texSet, 0, nullptr);
            lastTexSet = texSet;
        }

        const VkDeviceSize vbOff = 0;
        ::vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vb, &vbOff);
        ::vkCmdBindIndexBuffer(cmd, mesh.ib, 0, VK_INDEX_TYPE_UINT32);
        ::vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    };

    auto isWaterOrRefractSub = [](const PreparedSubmesh& s) -> bool {
        if (!s.matInfo.valid) return false;
        if ((s.matFlags & K2_PHASE_REFRACTIVE) != 0) return true;
        return s.matInfo.psName.find(L"water") != std::wstring::npos ||
               s.matInfo.vsName.find(L"water") != std::wstring::npos ||
               s.matInfo.psName.find(L"refract") != std::wstring::npos;
    };

    bool hasWaterOrDistort = false;
    bool hasReflective = false;
    bool hasSceneUser = false;
    float fallbackWaterZ = 0.0f;
    bool hasFallbackWaterZ = false;
    auto inspectSubList = [&](const std::vector<PreparedSubmesh>& subs) {
        for (const auto& s : subs) {
            if (isWaterOrRefractSub(s)) {
                hasWaterOrDistort = true;
                hasReflective = true;
                if (!hasFallbackWaterZ && s.drawIdx < state.queuedMeshes3d.size()) {
                    fallbackWaterZ = state.queuedMeshes3d[s.drawIdx].world[14];
                    hasFallbackWaterZ = true;
                }
            }
            if ((s.matFlags & K2_PHASE_REFRACTIVE) != 0 ||
                (s.matInfo.valid && s.matInfo.psName.find(L"refract") != std::wstring::npos)) {
                hasSceneUser = true;
            }
        }
    };
    inspectSubList(opaqueSubs);
    inspectSubList(transSubs);

    float worldWaterZ = 0.0f;
    if ((!cam || (cam->iFlags & 0x80) == 0) && m_terrain.HasVisibleWater(worldWaterZ)) {
        hasWaterOrDistort = true;
        hasReflective = true;
        if (!hasFallbackWaterZ) {
            fallbackWaterZ = worldWaterZ;
            hasFallbackWaterZ = true;
        }
    }

    int32_t vpX = 0, vpY = 0;
    uint32_t vpW = std::max(1u, m_swapExtent.width), vpH = std::max(1u, m_swapExtent.height);
    ComputeCameraViewport(cam, vpX, vpY, vpW, vpH);
    const float sw = static_cast<float>(std::max(1u, m_swapExtent.width));
    const float sh = static_cast<float>(std::max(1u, m_swapExtent.height));

    const bool hasAnyOpaque = !opaqueSubs.empty() || (pWorld != nullptr);
    const bool doWaterDistort = hasWaterOrDistort && (waterQuality == 0) &&
        (!cam || (cam->iFlags & 0x80) == 0) &&
        m_offscreenRenderPass != VK_NULL_HANDLE &&
        m_waterDistortionRT.framebuffer != VK_NULL_HANDLE && hasAnyOpaque;
    const bool doReflection = hasReflective && reflectionsEnabled &&
        (!cam || ((cam->iFlags >> 27) & 1) == 0) &&
        m_offscreenRenderPass != VK_NULL_HANDLE &&
        m_reflectionRT.framebuffer != VK_NULL_HANDLE && hasAnyOpaque;

    auto runOffscreenPass = [&](const OffscreenRT& rt, const CCameraAbiView* passCam, bool flipCull) {
        EndMainPassIfNeeded();
        VkClearValue clearVals[2]{};
        clearVals[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        clearVals[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = m_offscreenRenderPass;
        rpbi.framebuffer = rt.framebuffer;
        rpbi.renderArea = {{0, 0}, {rt.width, rt.height}};
        rpbi.clearValueCount = 2;
        rpbi.pClearValues = clearVals;
        ::vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        const float scaleX = static_cast<float>(rt.width) / sw;
        const float scaleY = static_cast<float>(rt.height) / sh;
        VkViewport ovp{static_cast<float>(vpX) * scaleX, static_cast<float>(vpY) * scaleY,
                       static_cast<float>(vpW) * scaleX, static_cast<float>(vpH) * scaleY, 0.0f, 1.0f};
        VkRect2D osc{{0, 0}, {rt.width, rt.height}};
        ::vkCmdSetViewport(cmd, 0, 1, &ovp);
        ::vkCmdSetScissor(cmd, 0, 1, &osc);

        lastPipe = VK_NULL_HANDLE;
        lastTexSet = VK_NULL_HANDLE;
        m_terrain.RenderOpaqueTerrainAndCliffs(cmd, passCam, flipCull, m_frameUbo3DCursor, frameUboBase, lastPipe, lastTexSet);
        uint32_t dummyDiag = 1000000u;
        for (const auto& item : opaqueSubs) {
            if (isWaterOrRefractSub(item)) continue;
            emitSubmesh(item, dummyDiag++, passCam, flipCull);
        }
        ::vkCmdEndRenderPass(cmd);
    };

    if (doWaterDistort) {
        runOffscreenPass(m_waterDistortionRT, cam, false);
    }
    if (doReflection) {
        CCameraAbiView reflCam = cam ? *cam : CCameraAbiView{};
        float nx = reflCam.vReflectPlane[0];
        float ny = reflCam.vReflectPlane[1];
        float nz = reflCam.vReflectPlane[2];
        float planeD = reflCam.vReflectPlane[3];
        const float nLen = std::sqrtf(nx * nx + ny * ny + nz * nz);
        if (nLen > 0.25f) {
            nx /= nLen; ny /= nLen; nz /= nLen;
        } else {
            nx = 0.0f; ny = 0.0f; nz = 1.0f;
            planeD = fallbackWaterZ;
        }
        auto reflectVec = [&](float v[3]) {
            const float dp = v[0] * nx + v[1] * ny + v[2] * nz;
            v[0] -= 2.0f * dp * nx;
            v[1] -= 2.0f * dp * ny;
            v[2] -= 2.0f * dp * nz;
        };
        reflectVec(reflCam.vAxisRight);
        reflectVec(reflCam.vAxisForward);
        reflectVec(reflCam.vAxisUp);
        const float distOrig = (reflCam.v3Origin[0] * nx + reflCam.v3Origin[1] * ny + reflCam.v3Origin[2] * nz) - planeD;
        reflCam.v3Origin[0] -= 2.0f * distOrig * nx;
        reflCam.v3Origin[1] -= 2.0f * distOrig * ny;
        reflCam.v3Origin[2] -= 2.0f * distOrig * nz;

        runOffscreenPass(m_reflectionRT, &reflCam, true);
    }

    if (doWaterDistort || doReflection) {
        BeginMainPassIfNeeded();
        VkViewport mvp{static_cast<float>(vpX), static_cast<float>(vpY),
                       static_cast<float>(vpW), static_cast<float>(vpH), 0.0f, 1.0f};
        VkRect2D msc{{vpX, vpY}, {vpW, vpH}};
        ::vkCmdSetViewport(cmd, 0, 1, &mvp);
        ::vkCmdSetScissor(cmd, 0, 1, &msc);
        lastPipe = VK_NULL_HANDLE;
        lastTexSet = VK_NULL_HANDLE;
    }

    m_terrain.RenderOpaqueTerrainAndCliffs(cmd, cam, false, m_frameUbo3DCursor, frameUboBase, lastPipe, lastTexSet);
    m_terrain.RenderFoliage(cmd, cam, m_frameUbo3DCursor, frameUboBase, lastPipe, lastTexSet);

    uint32_t diagCounter = 0;
    for (const auto& item : opaqueSubs) {
        if (isWaterOrRefractSub(item)) continue;
        emitSubmesh(item, diagCounter++, cam, false);
    }
    if (hasSceneUser) {
        CaptureSceneCopyRect(cmd, vpX, vpY, vpW, vpH);
        lastPipe = VK_NULL_HANDLE;
        lastTexSet = VK_NULL_HANDLE;
    }
    m_terrain.RenderWater(cmd, cam, m_frameUbo3DCursor, frameUboBase, lastPipe, lastTexSet);
    for (const auto& item : opaqueSubs) {
        if (!isWaterOrRefractSub(item)) continue;
        emitSubmesh(item, diagCounter++, cam, false);
    }
    for (const auto& item : transSubs) {
        emitSubmesh(item, diagCounter++, cam, false);
    }
}

void VkContext::AppendEffectBatch(uint32_t firstVertex, uint32_t vertexCount, const MaterialPhaseInfo& matInfo) {
    const uint8_t srcBlend = static_cast<uint8_t>(std::clamp(matInfo.srcBlend, 0, 9));
    const uint8_t dstBlend = static_cast<uint8_t>(std::clamp(matInfo.dstBlend, 0, 9));
    const uint8_t cullMode = static_cast<uint8_t>(std::clamp(matInfo.cullMode, 0, 2));
    const bool blendEnable = (matInfo.flags & 0x02) != 0;
    const bool depthTest = (matInfo.flags & 0x10) != 0;
    const bool depthWrite = (matInfo.flags & 0x08) != 0;
    const uint8_t effShader = static_cast<uint8_t>(matInfo.effectShader);

    if (!state.effectBatches3d.empty()) {
        auto& prev = state.effectBatches3d.back();
        if (prev.diffuseTexIndex == matInfo.diffuseTexIndex &&
            prev.revealTexIndex == matInfo.revealTexIndex &&
            prev.srcBlend == srcBlend &&
            prev.dstBlend == dstBlend &&
            prev.cullMode == cullMode &&
            prev.blendEnable == blendEnable &&
            prev.depthTest == depthTest &&
            prev.depthWrite == depthWrite &&
            prev.effectShader == effShader &&
            std::fabs(prev.borderSharpness - matInfo.borderSharpness) < 1e-4f &&
            std::fabs(prev.uvScroll[0] - matInfo.uvScroll[0]) < 1e-4f &&
            std::fabs(prev.uvScroll[1] - matInfo.uvScroll[1]) < 1e-4f &&
            std::fabs(prev.uvScale[0] - matInfo.uvScale[0]) < 1e-4f &&
            std::fabs(prev.uvScale[1] - matInfo.uvScale[1]) < 1e-4f &&
            (prev.firstVertex + prev.vertexCount) == firstVertex) {
            prev.vertexCount += vertexCount;
            return;
        }
    }
    DrawEffectBatch b{};
    b.firstVertex = firstVertex;
    b.vertexCount = vertexCount;
    b.diffuseTexIndex = matInfo.diffuseTexIndex;
    b.revealTexIndex = matInfo.revealTexIndex;
    b.srcBlend = srcBlend;
    b.dstBlend = dstBlend;
    b.cullMode = cullMode;
    b.blendEnable = blendEnable;
    b.depthTest = depthTest;
    b.depthWrite = depthWrite;
    b.effectShader = effShader;
    b.borderSharpness = matInfo.borderSharpness;
    b.uvScroll[0] = matInfo.uvScroll[0];
    b.uvScroll[1] = matInfo.uvScroll[1];
    b.uvScale[0] = matInfo.uvScale[0];
    b.uvScale[1] = matInfo.uvScale[1];
    state.effectBatches3d.push_back(b);
}

void VkContext::QueueEffectQuad3D(const VertexEffect3D v[4], ResHandle hMaterial, float paramTime) {
    MaterialPhaseInfo matInfo{};
    if (!g_k2.ResolveMaterialPhaseInfo(hMaterial, 0, matInfo, paramTime) || !matInfo.valid) {
        return;
    }
    if ((matInfo.flags & K2_PHASE_REFRACTIVE) == 0 && (matInfo.flags & K2_PHASE_COLOR_WRITE) == 0) {
        return;
    }
    const uint32_t firstVertex = static_cast<uint32_t>(state.effectVerts3d.size());
    state.effectVerts3d.push_back(v[0]);
    state.effectVerts3d.push_back(v[1]);
    state.effectVerts3d.push_back(v[2]);
    state.effectVerts3d.push_back(v[0]);
    state.effectVerts3d.push_back(v[2]);
    state.effectVerts3d.push_back(v[3]);
    AppendEffectBatch(firstVertex, 6, matInfo);
}

void VkContext::QueueEffectTri3D(const VertexEffect3D v[3], ResHandle hMaterial, float paramTime) {
    MaterialPhaseInfo matInfo{};
    if (!g_k2.ResolveMaterialPhaseInfo(hMaterial, 0, matInfo, paramTime) || !matInfo.valid) {
        return;
    }
    if ((matInfo.flags & K2_PHASE_REFRACTIVE) == 0 && (matInfo.flags & K2_PHASE_COLOR_WRITE) == 0) {
        return;
    }
    const uint32_t firstVertex = static_cast<uint32_t>(state.effectVerts3d.size());
    state.effectVerts3d.push_back(v[0]);
    state.effectVerts3d.push_back(v[1]);
    state.effectVerts3d.push_back(v[2]);
    AppendEffectBatch(firstVertex, 3, matInfo);
}

void VkContext::AddBillboard3D(const SBillboardAbiView& bb, const CCameraAbiView* cam) {
    auto dot3 = [](const CVec3f& a, const CVec3f& b) -> float {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    auto cross3 = [](const CVec3f& a, const CVec3f& b) -> CVec3f {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto norm3 = [&](const CVec3f& v) -> CVec3f {
        const float len = std::sqrtf(dot3(v, v));
        return (len > 1e-6f) ? CVec3f{v.x / len, v.y / len, v.z / len} : CVec3f{0.0f, 1.0f, 0.0f};
    };
    auto rotateAroundAxis = [&](const CVec3f& v, const CVec3f& axisRaw, float deg) -> CVec3f {
        const CVec3f k = norm3(axisRaw);
        const float rad = deg * (kPiOver360 * 2.0f);
        const float c = std::cosf(rad);
        const float s = std::sinf(rad);
        const CVec3f kxv = cross3(k, v);
        const float kdv = dot3(k, v) * (1.0f - c);
        return {
            v.x * c + kxv.x * s + k.x * kdv,
            v.y * c + kxv.y * s + k.y * kdv,
            v.z * c + kxv.z * s + k.z * kdv
        };
    };

    const CVec3f camRight = cam ? CVec3f{cam->vAxisRight[0], cam->vAxisRight[1], cam->vAxisRight[2]} : CVec3f{1.0f, 0.0f, 0.0f};
    const CVec3f camUp    = cam ? CVec3f{cam->vAxisUp[0],    cam->vAxisUp[1],    cam->vAxisUp[2]}    : CVec3f{0.0f, 0.0f, 1.0f};
    const CVec3f lockRight{bb.aAxis[0], bb.aAxis[1], bb.aAxis[2]};
    const CVec3f lockUp{bb.aAxis[6], bb.aAxis[7], bb.aAxis[8]};

    CVec3f v3Up    = (bb.uiFlags & K2_BBOARD_LOCK_UP)    ? lockUp    : camUp;
    CVec3f v3Right = (bb.uiFlags & K2_BBOARD_LOCK_RIGHT) ? lockRight : camRight;

    if (bb.fYaw != 0.0f) {
        const CVec3f p0 = v3Right;
        const CVec3f p1 = cross3(v3Up, p0);
        const float rad = bb.fYaw * (kPiOver360 * 2.0f);
        const float s = std::sinf(rad), c = std::cosf(rad);
        v3Right = {p0.x * c + p1.x * s, p0.y * c + p1.y * s, p0.z * c + p1.z * s};
        if (bb.fPitch != 0.0f) {
            const CVec3f ax = (bb.uiFlags & K2_BBOARD_LOCK_RIGHT) ? lockRight : camRight;
            v3Right = rotateAroundAxis(v3Right, ax, bb.fPitch);
            v3Up = rotateAroundAxis(v3Up, ax, bb.fPitch);
        }
    } else if (bb.fPitch != 0.0f) {
        const CVec3f p0 = v3Up;
        const CVec3f p1 = cross3(v3Right, p0);
        const float rad = bb.fPitch * (kPiOver360 * 2.0f);
        const float s = std::sinf(rad), c = std::cosf(rad);
        v3Up = {p0.x * c + p1.x * s, p0.y * c + p1.y * s, p0.z * c + p1.z * s};
    }

    if (bb.angle != 0.0f) {
        const CVec3f r0 = v3Right, u0 = v3Up;
        const float rad = bb.angle * (kPiOver360 * 2.0f);
        const float s = std::sinf(rad), c = std::cosf(rad);
        v3Right = {r0.x * c + u0.x * s, r0.y * c + u0.y * s, r0.z * c + u0.z * s};
        v3Up    = {u0.x * c - r0.x * s, u0.y * c - r0.y * s, u0.z * c - r0.z * s};
    }

    CVec3f pos = bb.v3Pos;
    if (bb.fDepthBias != 0.0f && cam) {
        const CVec3f dir = norm3({pos.x - cam->v3Origin[0], pos.y - cam->v3Origin[1], pos.z - cam->v3Origin[2]});
        pos.x += dir.x * bb.fDepthBias;
        pos.y += dir.y * bb.fDepthBias;
        pos.z += dir.z * bb.fDepthBias;
    }

    CVec3f pts[4]{};
    if (bb.uiFlags & K2_BBOARD_FLARE) {
        const float hw = bb.width * 0.5f;
        const CVec3f r{v3Right.x * hw, v3Right.y * hw, v3Right.z * hw};
        const CVec3f u{v3Up.x * bb.height, v3Up.y * bb.height, v3Up.z * bb.height};
        pts[0] = {pos.x + r.x,       pos.y + r.y,       pos.z + r.z};
        pts[1] = {pos.x + r.x + u.x, pos.y + r.y + u.y, pos.z + r.z + u.z};
        pts[2] = {pos.x - r.x + u.x, pos.y - r.y + u.y, pos.z - r.z + u.z};
        pts[3] = {pos.x - r.x,       pos.y - r.y,       pos.z - r.z};
    } else if (bb.uiFlags & K2_BBOARD_OFFCENTER) {
        const float rPos = bb.width * (1.0f - bb.v2Center.x);
        const float rNeg = bb.width * (-bb.v2Center.x);
        const float uPos = bb.height * (1.0f - bb.v2Center.y);
        const float uNeg = bb.height * (-bb.v2Center.y);
        pts[0] = {pos.x + v3Right.x * rPos + v3Up.x * uNeg, pos.y + v3Right.y * rPos + v3Up.y * uNeg, pos.z + v3Right.z * rPos + v3Up.z * uNeg};
        pts[1] = {pos.x + v3Right.x * rPos + v3Up.x * uPos, pos.y + v3Right.y * rPos + v3Up.y * uPos, pos.z + v3Right.z * rPos + v3Up.z * uPos};
        pts[2] = {pos.x + v3Right.x * rNeg + v3Up.x * uPos, pos.y + v3Right.y * rNeg + v3Up.y * uPos, pos.z + v3Right.z * rNeg + v3Up.z * uPos};
        pts[3] = {pos.x + v3Right.x * rNeg + v3Up.x * uNeg, pos.y + v3Right.y * rNeg + v3Up.y * uNeg, pos.z + v3Right.z * rNeg + v3Up.z * uNeg};
    } else {
        const float hw = bb.width * 0.5f;
        const float hh = bb.height * 0.5f;
        const CVec3f r{v3Right.x * hw, v3Right.y * hw, v3Right.z * hw};
        const CVec3f u{v3Up.x * hh,    v3Up.y * hh,    v3Up.z * hh};
        pts[0] = {pos.x + r.x - u.x, pos.y + r.y - u.y, pos.z + r.z - u.z};
        pts[1] = {pos.x + r.x + u.x, pos.y + r.y + u.y, pos.z + r.z + u.z};
        pts[2] = {pos.x - r.x + u.x, pos.y - r.y + u.y, pos.z - r.z + u.z};
        pts[3] = {pos.x - r.x - u.x, pos.y - r.y - u.y, pos.z - r.z - u.z};
    }

    float s1 = bb.s1, t1 = bb.t1, s2 = bb.s2, t2 = bb.t2;
    if (s1 == 0.0f && t1 == 0.0f && s2 == 0.0f && t2 == 0.0f) {
        s2 = 1.0f;
        t2 = 1.0f;
    }
    const float cr = std::clamp(bb.color.x, 0.0f, 1.0f);
    const float cg = std::clamp(bb.color.y, 0.0f, 1.0f);
    const float cb = std::clamp(bb.color.z, 0.0f, 1.0f);
    const float ca = std::clamp(bb.color.w, 0.0f, 1.0f);
    const VertexEffect3D quad[4] = {
        {pts[0].x, pts[0].y, pts[0].z, cr, cg, cb, ca, s2, t1, bb.frame, bb.param},
        {pts[1].x, pts[1].y, pts[1].z, cr, cg, cb, ca, s2, t2, bb.frame, bb.param},
        {pts[2].x, pts[2].y, pts[2].z, cr, cg, cb, ca, s1, t2, bb.frame, bb.param},
        {pts[3].x, pts[3].y, pts[3].z, cr, cg, cb, ca, s1, t1, bb.frame, bb.param},
    };
    QueueEffectQuad3D(quad, bb.hMaterial, cam ? cam->fTime : 0.0f);
}

void VkContext::AddBeam3D(const SBeamAbiView& beam, const CCameraAbiView* cam) {
    if (!cam) return;
    auto worldToView2D = [&](const CVec3f& p, float& ox, float& oy) {
        const float dx = p.x - cam->v3Origin[0];
        const float dy = p.y - cam->v3Origin[1];
        const float dz = p.z - cam->v3Origin[2];
        ox = dx * cam->vAxisRight[0] + dy * cam->vAxisRight[1] + dz * cam->vAxisRight[2];
        oy = dx * cam->vAxisUp[0]    + dy * cam->vAxisUp[1]    + dz * cam->vAxisUp[2];
    };
    float sx = 0.0f, sy = 0.0f, ex = 0.0f, ey = 0.0f;
    worldToView2D(beam.v3Start, sx, sy);
    worldToView2D(beam.v3End, ex, ey);
    float vx = ex - sx, vy = ey - sy;
    const float len = std::sqrtf(vx * vx + vy * vy);
    if (len < 1e-5f) return;
    vx /= len;
    vy /= len;

    const CVec3f dir{
        cam->vAxisRight[0] * vx + cam->vAxisUp[0] * vy,
        cam->vAxisRight[1] * vx + cam->vAxisUp[1] * vy,
        cam->vAxisRight[2] * vx + cam->vAxisUp[2] * vy
    };
    const CVec3f fwd{cam->vAxisForward[0], cam->vAxisForward[1], cam->vAxisForward[2]};
    const CVec3f side{
        dir.y * fwd.z - dir.z * fwd.y,
        dir.z * fwd.x - dir.x * fwd.z,
        dir.x * fwd.y - dir.y * fwd.x
    };

    const float hs = beam.fStartSize * 0.5f;
    const float he = beam.fEndSize * 0.5f;
    const float sr = std::clamp(beam.v4StartColor.x, 0.0f, 1.0f);
    const float sg = std::clamp(beam.v4StartColor.y, 0.0f, 1.0f);
    const float sb = std::clamp(beam.v4StartColor.z, 0.0f, 1.0f);
    const float sa = std::clamp(beam.v4StartColor.w, 0.0f, 1.0f);
    const float er = std::clamp(beam.v4EndColor.x, 0.0f, 1.0f);
    const float eg = std::clamp(beam.v4EndColor.y, 0.0f, 1.0f);
    const float eb = std::clamp(beam.v4EndColor.z, 0.0f, 1.0f);
    const float ea = std::clamp(beam.v4EndColor.w, 0.0f, 1.0f);
    const VertexEffect3D quad[4] = {
        {beam.v3Start.x + side.x * hs, beam.v3Start.y + side.y * hs, beam.v3Start.z + side.z * hs,
         sr, sg, sb, sa,
         0.0f, 0.0f, beam.fStartFrame, beam.fStartParam},
        {beam.v3End.x + side.x * he, beam.v3End.y + side.y * he, beam.v3End.z + side.z * he,
         er, eg, eb, ea,
         beam.fTile, 0.0f, beam.fEndFrame, beam.fEndParam},
        {beam.v3End.x - side.x * he, beam.v3End.y - side.y * he, beam.v3End.z - side.z * he,
         er, eg, eb, ea,
         beam.fTile, 1.0f, beam.fEndFrame, beam.fEndParam},
        {beam.v3Start.x - side.x * hs, beam.v3Start.y - side.y * hs, beam.v3Start.z - side.z * hs,
         sr, sg, sb, sa,
         0.0f, 1.0f, beam.fStartFrame, beam.fStartParam},
    };
    QueueEffectQuad3D(quad, beam.hMaterial, cam ? cam->fTime : 0.0f);
}

void VkContext::RenderEffects3D(VkCommandBuffer cmd, const CCameraAbiView* cam) {
    if (state.effectBatches3d.empty() || state.effectVerts3d.empty() || !m_vbEffect3DMapped ||
        m_pipeline3DEffectLayout == VK_NULL_HANDLE || m_effectVsMod == VK_NULL_HANDLE ||
        m_effectPsMod == VK_NULL_HANDLE) {
        return;
    }

    const uint32_t frameBase = m_frameIndex * kMaxEffect3DVertsPerFrame;
    const uint32_t remaining = kMaxEffect3DVertsPerFrame - m_frameEffectVbCursor;
    const uint32_t vertCount = static_cast<uint32_t>(state.effectVerts3d.size());
    if (vertCount > remaining) {
        return;
    }

    const uint32_t uploadStart = frameBase + m_frameEffectVbCursor;
    std::memcpy(m_vbEffect3DMapped + uploadStart, state.effectVerts3d.data(), vertCount * sizeof(VertexEffect3D));
    m_frameEffectVbCursor += vertCount;

    const VkDeviceSize vbOffset = static_cast<VkDeviceSize>(uploadStart) * sizeof(VertexEffect3D);

    int32_t vpX = 0, vpY = 0;
    uint32_t vpW = std::max(1u, m_swapExtent.width), vpH = std::max(1u, m_swapExtent.height);
    ComputeCameraViewport(cam, vpX, vpY, vpW, vpH);

    bool needsSceneForFx = false;
    for (const auto& b : state.effectBatches3d) {
        if (b.effectShader == static_cast<uint8_t>(EffectShaderKind::Refract) ||
            b.effectShader == static_cast<uint8_t>(EffectShaderKind::RefractScroll) ||
            b.effectShader == static_cast<uint8_t>(EffectShaderKind::Water)) {
            needsSceneForFx = true;
            break;
        }
    }
    if (needsSceneForFx && !m_sceneCopyCapturedInScene) {
        CaptureSceneCopyRect(cmd, vpX, vpY, vpW, vpH);
    }

    ::vkCmdBindVertexBuffers(cmd, 0, 1, &m_vbEffect3D, &vbOffset);

    float view[16]{}, viewOffset[16]{}, proj[16]{}, viewProj[16]{};
    BuildCameraViewMatrices(cam, m_swapExtent, view, viewOffset, proj);
    MulMat4(view, proj, viewProj);

    const float sw = static_cast<float>(std::max(1u, m_swapExtent.width));
    const float sh = static_cast<float>(std::max(1u, m_swapExtent.height));
    float vSceneScale[2]{0.01f * static_cast<float>(vpW) / sw, 0.01f * static_cast<float>(vpH) / sh};
    if (cam && cam->fAspect > 1e-4f && cam->fFovX > 0.1f && cam->fFovY > 0.1f) {
        const float tY = std::tanf(cam->fFovY * kPiOver360);
        const float tX = std::tanf(cam->fFovX * kPiOver360);
        const float area = std::max(1e-6f, tY * tX * 4.0f);
        const float rootArea = std::sqrtf(area);
        const float b = std::sqrtf(cam->fAspect * 4.0f * area) / (2.0f * cam->fAspect);
        if (b > 1e-6f) {
            vSceneScale[0] = (rootArea / (area / b)) * (static_cast<float>(vpW) / sw);
            vSceneScale[1] = (rootArea / b) * (static_cast<float>(vpH) / sh);
        }
    }

    struct EffectPushData {
        float mViewProj[16];
        float fBorderSharpness;
        float fShaderMode;
        float fTime;
        float fSrcBlendIsOne;
        float vUVScroll[2];
        float vUVScale[2];
        float vInvScreenSize[2];
        float vSceneScale[2];
    } pushData{};
    static_assert(sizeof(EffectPushData) == 112);
    std::memcpy(pushData.mViewProj, viewProj, sizeof(viewProj));
    pushData.fTime = cam ? cam->fTime : 0.0f;
    pushData.vInvScreenSize[0] = 1.0f / sw;
    pushData.vInvScreenSize[1] = 1.0f / sh;
    pushData.vSceneScale[0] = vSceneScale[0];
    pushData.vSceneScale[1] = vSceneScale[1];

    VkPipeline boundPipe = VK_NULL_HANDLE;
    VkDescriptorSet boundDiffuse = VK_NULL_HANDLE;
    VkDescriptorSet boundReveal = VK_NULL_HANDLE;
    VkDescriptorSet boundVolume = VK_NULL_HANDLE;
    VkDescriptorSet boundScene = VK_NULL_HANDLE;
    bool pushedOnce = false;

    static std::unordered_set<uint64_t> s_seenFxCams;
    const bool logFx = (cam && cam->fAspect > 2.0f && s_seenFxCams.size() < 16u &&
                        s_seenFxCams.insert(static_cast<uint64_t>(cam->fX) ^ (static_cast<uint64_t>(state.effectBatches3d.size()) << 20)).second);

    for (const auto& b : state.effectBatches3d) {
        if (logFx) {
            const VkTextureSlot* ts = (b.diffuseTexIndex >= 0 && b.diffuseTexIndex < static_cast<int32_t>(m_textures.size()))
                ? &m_textures[b.diffuseTexIndex] : nullptr;
            wchar_t fmsg[384]{};
            ::swprintf_s(fmsg, L"StoreFx cam=(%.0f,%.0f %.0fx%.0f) b=%zu/%zu v=%u bl=%u(%u->%u) sh=%u tex=%d(%ux%u fb=%u '%ls')",
                         cam->fX, cam->fY, cam->fWidth, cam->fHeight,
                         state.effectBatches3d.size(), static_cast<size_t>(vertCount),
                         b.vertexCount, b.blendEnable ? 1u : 0u, b.srcBlend, b.dstBlend, b.effectShader, b.diffuseTexIndex,
                         ts ? ts->width : 0u, ts ? ts->height : 0u, ts ? (ts->isFallback ? 1u : 0u) : 0u,
                         (ts && !ts->debugPath.empty()) ? ts->debugPath.c_str() : L"-");
            g_k2.LogInfo(fmsg);
        }
        VkPipeline pipe = GetOrCreateEffectPipeline(
            b.blendEnable, b.srcBlend, b.dstBlend, b.depthTest, b.depthWrite, b.cullMode);
        if (pipe == VK_NULL_HANDLE) continue;
        if (pipe != boundPipe) {
            ::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            boundPipe = pipe;
        }

        VkDescriptorSet diffSet = m_defaultWhiteDescSet;
        VkDescriptorSet volSet = m_defaultVolumeDescSet;
        uint8_t mode = b.effectShader;
        if (b.diffuseTexIndex >= 0 && b.diffuseTexIndex < static_cast<int32_t>(m_textures.size())) {
            const auto& slot = m_textures[b.diffuseTexIndex];
            if (slot.inUse && slot.descSet != VK_NULL_HANDLE) {
                if (slot.type == TEXTURE_VOLUME && slot.depth > 1u) {
                    volSet = slot.descSet;
                } else if (slot.type == TEXTURE_2D) {
                    diffSet = slot.descSet;
                    if (mode == static_cast<uint8_t>(EffectShaderKind::Effect3D)) {
                        mode = static_cast<uint8_t>(EffectShaderKind::Standard);
                    }
                }
            } else if (mode == static_cast<uint8_t>(EffectShaderKind::Effect3D)) {
                mode = static_cast<uint8_t>(EffectShaderKind::Standard);
            }
        } else if (mode == static_cast<uint8_t>(EffectShaderKind::Effect3D)) {
            mode = static_cast<uint8_t>(EffectShaderKind::Standard);
        }
        VkDescriptorSet revSet = m_defaultWhiteDescSet;
        if (b.revealTexIndex >= 0 && b.revealTexIndex < static_cast<int32_t>(m_textures.size())) {
            const auto& slot = m_textures[b.revealTexIndex];
            if (slot.inUse && slot.type == TEXTURE_2D && slot.descSet != VK_NULL_HANDLE) {
                revSet = slot.descSet;
            } else if (mode == static_cast<uint8_t>(EffectShaderKind::RevealSeparate)) {
                mode = static_cast<uint8_t>(EffectShaderKind::RevealDiffuse);
            } else if (mode == static_cast<uint8_t>(EffectShaderKind::OverlayReveal)) {
                mode = static_cast<uint8_t>(EffectShaderKind::Overlay);
            }
        } else {
            if (mode == static_cast<uint8_t>(EffectShaderKind::RevealSeparate)) {
                mode = static_cast<uint8_t>(EffectShaderKind::RevealDiffuse);
            } else if (mode == static_cast<uint8_t>(EffectShaderKind::OverlayReveal)) {
                mode = static_cast<uint8_t>(EffectShaderKind::Overlay);
            }
        }

        if (diffSet != boundDiffuse) {
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline3DEffectLayout, 0, 1, &diffSet, 0, nullptr);
            boundDiffuse = diffSet;
        }
        if (revSet != boundReveal) {
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline3DEffectLayout, 1, 1, &revSet, 0, nullptr);
            boundReveal = revSet;
        }
        if (volSet != boundVolume && volSet != VK_NULL_HANDLE) {
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline3DEffectLayout, 2, 1, &volSet, 0, nullptr);
            boundVolume = volSet;
        }
        VkDescriptorSet sceneSet = (m_sceneCopyDescSet != VK_NULL_HANDLE) ? m_sceneCopyDescSet : m_defaultWhiteDescSet;
        if (sceneSet != boundScene && sceneSet != VK_NULL_HANDLE) {
            ::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline3DEffectLayout, 3, 1, &sceneSet, 0, nullptr);
            boundScene = sceneSet;
        }

        const float srcIsOne = (b.srcBlend == K2_BLEND_ONE) ? 1.0f : 0.0f;
        const float fMode = static_cast<float>(mode);
        if (!pushedOnce ||
            pushData.fShaderMode != fMode ||
            pushData.fBorderSharpness != b.borderSharpness ||
            pushData.fSrcBlendIsOne != srcIsOne ||
            pushData.vUVScroll[0] != b.uvScroll[0] ||
            pushData.vUVScroll[1] != b.uvScroll[1] ||
            pushData.vUVScale[0] != b.uvScale[0] ||
            pushData.vUVScale[1] != b.uvScale[1]) {
            pushData.fBorderSharpness = b.borderSharpness;
            pushData.fShaderMode = fMode;
            pushData.fSrcBlendIsOne = srcIsOne;
            pushData.vUVScroll[0] = b.uvScroll[0];
            pushData.vUVScroll[1] = b.uvScroll[1];
            pushData.vUVScale[0] = b.uvScale[0];
            pushData.vUVScale[1] = b.uvScale[1];
            ::vkCmdPushConstants(cmd, m_pipeline3DEffectLayout,
                                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                 0, sizeof(pushData), &pushData);
            pushedOnce = true;
        }

        ::vkCmdDraw(cmd, b.vertexCount, 1, b.firstVertex, 0);
    }
}

void VkContext::RenderScene(CCamera& camera) {
    pCamera = &camera;
    if (!m_frameActive) return;

    BeginMainPassIfNeeded();
    VkCommandBuffer cmd = m_cmdBuffers[m_frameIndex];

    Flush2D(cmd);

    const auto* cam = reinterpret_cast<const CCameraAbiView*>(&camera);
    VkRect2D sceneSc{{0, 0}, m_swapExtent};
    if (cam && cam->fWidth > 0.0f && cam->fHeight > 0.0f) {
        const int32_t rx = static_cast<int32_t>(std::lroundf(cam->fX));
        const int32_t ry = static_cast<int32_t>(std::lroundf(cam->fY));
        const int32_t rw = static_cast<int32_t>(std::lroundf(cam->fWidth));
        const int32_t rh = static_cast<int32_t>(std::lroundf(cam->fHeight));
        const float maxZ = (cam->iFlags & K2_CAM_DEPTH_COMPRESS) ? 0.1f : 1.0f;
        if (rw > 0 && rh > 0) {
            VkViewport vp{
                static_cast<float>(rx),
                static_cast<float>(ry),
                static_cast<float>(rw),
                static_cast<float>(rh),
                0.0f,
                maxZ
            };
            const int32_t maxW = static_cast<int32_t>(m_swapExtent.width);
            const int32_t maxH = static_cast<int32_t>(m_swapExtent.height);
            const int32_t sx0 = std::clamp(rx, 0, maxW);
            const int32_t sy0 = std::clamp(ry, 0, maxH);
            const int32_t sx1 = std::clamp(rx + rw, sx0, maxW);
            const int32_t sy1 = std::clamp(ry + rh, sy0, maxH);
            sceneSc = {
                {sx0, sy0},
                {static_cast<uint32_t>(sx1 - sx0), static_cast<uint32_t>(sy1 - sy0)}
            };
            ::vkCmdSetViewport(cmd, 0, 1, &vp);
            ::vkCmdSetScissor(cmd, 0, 1, &sceneSc);
        }
    }

    if (!(cam && (cam->iFlags & K2_CAM_NO_DEPTH_CLEAR)) && sceneSc.extent.width > 0 && sceneSc.extent.height > 0) {
        VkClearAttachment depthClear{};
        depthClear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        depthClear.clearValue.depthStencil = {1.0f, 0};
        VkClearRect depthRect{sceneSc, 0, 1};
        ::vkCmdClearAttachments(cmd, 1, &depthClear, 1, &depthRect);
    }

    auto processSceneEntity = [&](const CSceneEntityAbiView& ent) {
        if (ent.objtype == K2_OBJTYPE_MODEL) {
            if ((ent.flags & K2_SCENEENT_SOLID_COLOR) && ent.color.w <= 0.0f) return;
            CModelAbiView* mdl = g_k2.ResolveModel(ent.hRes);
            const int32_t slotId = ResolveModelSlot(mdl);
            if (slotId < 0) return;

            const float s = (ent.scale > 0.0f) ? ent.scale : 1.0f;
            float worldMat[16]{};
            const float lenR2 = ent.axis[0] * ent.axis[0] + ent.axis[1] * ent.axis[1] + ent.axis[2] * ent.axis[2];
            const float lenU2 = ent.axis[6] * ent.axis[6] + ent.axis[7] * ent.axis[7] + ent.axis[8] * ent.axis[8];
            if ((ent.flags & K2_SCENEENT_USE_AXIS) || (lenR2 > 1e-4f && lenU2 > 1e-4f)) {
                worldMat[0] = ent.axis[0] * s; worldMat[1] = ent.axis[1] * s; worldMat[2]  = ent.axis[2] * s;
                worldMat[4] = ent.axis[3] * s; worldMat[5] = ent.axis[4] * s; worldMat[6]  = ent.axis[5] * s;
                worldMat[8] = ent.axis[6] * s; worldMat[9] = ent.axis[7] * s; worldMat[10] = ent.axis[8] * s;
            } else {
                worldMat[0] = s; worldMat[5] = s; worldMat[10] = s;
            }
            worldMat[12] = ent.position.x;
            worldMat[13] = ent.position.y;
            worldMat[14] = ent.position.z;
            worldMat[15] = 1.0f;
            const CVec4f col = (ent.flags & K2_SCENEENT_SOLID_COLOR) ? ent.color : CVec4f{1.0f, 1.0f, 1.0f, 1.0f};
            Draw3DMeshCmd dcmd{};
            dcmd.modelIndex = slotId;
            std::memcpy(dcmd.world, worldMat, sizeof(worldMat));
            dcmd.color = col;
            dcmd.teamcolor = ent.teamcolor;
            dcmd.texIndex = -1;
            dcmd.hRes = ent.hRes;
            dcmd.hSkin = ent.hSkin;
            dcmd.entFlags = ent.flags;
            dcmd.scale = ent.scale;
            dcmd.angle = ent.angle;
            dcmd.singleMaterial = (ent.flags & K2_SCENEENT_SINGLE_MATERIAL) != 0;
            dcmd.alwaysBlend = (ent.flags & K2_SCENEENT_ALWAYS_BLEND) != 0;
            dcmd.modelData = mdl ? mdl->pModelData : nullptr;
            dcmd.skeleton = ent.skeleton;
            dcmd.customMapping = ent.custom_mapping;
            state.queuedMeshes3d.push_back(dcmd);
        } else if (ent.objtype == K2_OBJTYPE_BILLBOARD) {
            SBillboardAbiView bb{};
            bb.v3Pos = ent.position;
            const float s = (ent.scale > 0.0f) ? ent.scale : 1.0f;
            bb.width = ent.dims[0] * s;
            bb.height = ent.dims[1] * s;
            bb.angle = ent.angle.y;
            bb.fPitch = ent.angle.x;
            bb.fYaw = ent.angle.z;
            bb.s1 = ent.uv[0];
            bb.t1 = ent.uv[1];
            bb.s2 = ent.uv[2];
            bb.t2 = ent.uv[3];
            bb.frame = ent.frame;
            bb.param = ent.param;
            bb.color = ent.color;
            bb.hMaterial = ent.hRes;
            bb.hTexture = ent.hEffectRes;
            bb.uiFlags = ent.hSkin;
            std::memcpy(bb.aAxis, ent.axis, sizeof(bb.aAxis));
            AddBillboard3D(bb, cam);
        } else if (ent.objtype == K2_OBJTYPE_BEAM) {
            SBeamAbiView beam{};
            beam.v3Start = ent.position;
            beam.v3End = ent.angle;
            beam.fStartSize = ent.scale;
            beam.fEndSize = ent.scale;
            beam.fTile = ent.dims[1];
            beam.fTaper = ent.uv[0];
            beam.v4StartColor = ent.color;
            beam.v4EndColor = ent.color;
            beam.hMaterial = ent.hRes;
            beam.iEffectLayer = ent.effectlayer;
            AddBeam3D(beam, cam);
        }
    };

    uint32_t psCount = 0;
    if (void* sceneMgr = g_k2.GetSceneManager()) {
        const auto* entities = reinterpret_cast<const K2Vector<const SSceneEntityEntryAbiView*>*>(
            static_cast<const uint8_t*>(sceneMgr) + 0x328);
        if (entities->first && entities->last >= entities->first) {
            for (auto it = entities->first; it != entities->last; ++it) {
                const SSceneEntityEntryAbiView* entry = *it;
                if (!entry || entry->bCull) continue;
                processSceneEntity(entry->cEntity);
            }
        }

        const auto* particleSystems = reinterpret_cast<const K2Vector<const SSceneParticleSystemEntryAbiView*>*>(
            static_cast<const uint8_t*>(sceneMgr) + 0x358);
        if (particleSystems->first && particleSystems->last >= particleSystems->first) {
            auto traverseEmitter = [&](auto& self, void* emitter, int depth) -> void {
                if (!emitter || depth > 16) return;
                void** vtbl = *reinterpret_cast<void***>(emitter);
                if (!vtbl) return;

                using FnGetCount = uint32_t (*)(void*);
                using FnGetBillboard = bool (*)(void*, uint32_t, void*);
                using FnGetBeam = bool (*)(void*, uint32_t, void*);
                using FnGetEntity = bool (*)(void*, uint32_t, CSceneEntityAbiView*);
                using FnGetChildEmitter = void* (*)(void*, uint32_t);

                const auto getNumChild = reinterpret_cast<FnGetCount>(vtbl[0x68 / 8]);
                const auto getChild = reinterpret_cast<FnGetChildEmitter>(vtbl[0x70 / 8]);
                if (getNumChild && getChild) {
                    const uint32_t nChild = getNumChild(emitter);
                    for (uint32_t i = 0; i < nChild; ++i) {
                        void* ch = getChild(emitter, i);
                        while (ch) {
                            self(self, ch, depth + 1);
                            ch = *reinterpret_cast<void**>(static_cast<uint8_t*>(ch) + 0x88);
                        }
                    }
                }

                const auto getNumEntities = reinterpret_cast<FnGetCount>(vtbl[0x58 / 8]);
                const auto getEntity = reinterpret_cast<FnGetEntity>(vtbl[0x60 / 8]);
                if (getNumEntities && getEntity) {
                    const uint32_t nEnt = getNumEntities(emitter);
                    for (uint32_t i = 0; i < nEnt; ++i) {
                        CSceneEntityAbiView ent{};
                        ent.scale = 1.0f;
                        ent.color = {1.0f, 1.0f, 1.0f, 1.0f};
                        if (getEntity(emitter, i, &ent)) {
                            processSceneEntity(ent);
                        }
                    }
                }

                const auto getNumBillboards = reinterpret_cast<FnGetCount>(vtbl[0x18 / 8]);
                const auto getBillboard = reinterpret_cast<FnGetBillboard>(vtbl[0x20 / 8]);
                if (getNumBillboards && getBillboard) {
                    const uint32_t nBb = getNumBillboards(emitter);
                    for (uint32_t i = 0; i < nBb; ++i) {
                        struct {
                            SBillboardAbiView bb;
                            uint8_t tailGuard[64];
                        } buf{};
                        if (getBillboard(emitter, i, &buf.bb)) {
                            AddBillboard3D(buf.bb, cam);
                        }
                    }
                }

                const auto getNumBeams = reinterpret_cast<FnGetCount>(vtbl[0x28 / 8]);
                const auto getBeam = reinterpret_cast<FnGetBeam>(vtbl[0x30 / 8]);
                if (getNumBeams && getBeam) {
                    const uint32_t nBm = getNumBeams(emitter);
                    for (uint32_t i = 0; i < nBm; ++i) {
                        struct {
                            SBeamAbiView beam;
                            uint8_t tailGuard[32];
                        } buf{};
                        if (getBeam(emitter, i, &buf.beam)) {
                            AddBeam3D(buf.beam, cam);
                        }
                    }
                }

                using FnGetTriangle = bool (*)(void*, uint32_t, void*);
                const auto getNumTris = reinterpret_cast<FnGetCount>(vtbl[0x48 / 8]);
                const auto getTri = reinterpret_cast<FnGetTriangle>(vtbl[0x50 / 8]);
                if (getNumTris && getTri) {
                    const uint32_t nTri = std::min(getNumTris(emitter), 4096u);
                    const float pTime = cam ? cam->fTime : 0.0f;
                    for (uint32_t i = 0; i < nTri; ++i) {
                        struct {
                            STriangleAbiView tri;
                            uint8_t tailGuard[32];
                        } buf{};
                        if (getTri(emitter, i, &buf.tri) &&
                            buf.tri.hMaterial != 0 && buf.tri.hMaterial != 0xffffffffu) {
                            VertexEffect3D tv[3]{};
                            for (int k = 0; k < 3; ++k) {
                                const auto& sv = buf.tri.vert[k];
                                const uint32_t c = sv.color;
                                tv[k] = {
                                    sv.v.x, sv.v.y, sv.v.z,
                                    static_cast<float>((c >> 16) & 0xFFu) / 255.0f,
                                    static_cast<float>((c >> 8) & 0xFFu) / 255.0f,
                                    static_cast<float>(c & 0xFFu) / 255.0f,
                                    static_cast<float>((c >> 24) & 0xFFu) / 255.0f,
                                    sv.t[0], sv.t[1], sv.t[2], sv.t[3]
                                };
                            }
                            QueueEffectTri3D(tv, buf.tri.hMaterial, pTime);
                        }
                    }
                }
            };

            for (auto it = particleSystems->first; it != particleSystems->last; ++it) {
                const SSceneParticleSystemEntryAbiView* entry = *it;
                if (!entry || entry->bCull || !entry->pParticleSystem) continue;
                ++psCount;
                const auto* emitterList = reinterpret_cast<const K2Vector<void*>*>(
                    static_cast<const uint8_t*>(entry->pParticleSystem) + 0x10);
                if (emitterList->first && emitterList->last >= emitterList->first) {
                    for (auto eit = emitterList->first; eit != emitterList->last; ++eit) {
                        traverseEmitter(traverseEmitter, *eit, 0);
                    }
                }
            }
        }
    }

    static uint32_t s_renderCalls = 0;
    static uint32_t s_loggedSizesMask = 0;
    ++s_renderCalls;
    const uint32_t camW = cam ? static_cast<uint32_t>(std::max(0.0f, cam->fWidth)) : 0u;
    const uint32_t camH = cam ? static_cast<uint32_t>(std::max(0.0f, cam->fHeight)) : 0u;
    const uint32_t sigHash = ((camW * 73856093u) ^ (camH * 19349663u)) & 31u;
    const bool newSize = (camW > 0 && camH > 0 && ((s_loggedSizesMask & (1u << sigHash)) == 0));
    if (s_renderCalls <= 5 || newSize) {
        if (newSize) s_loggedSizesMask |= (1u << sigHash);
        wchar_t msg[360]{};
        ::swprintf_s(msg, L"RenderScene #%u: cam=(%.0f,%.0f %.0fx%.0f fov=%.1f,%.1f asp=%.2f flags=0x%x orig=%.1f,%.1f,%.1f fwd=%.2f,%.2f,%.2f) meshes=%zu ps=%u effB=%zu effV=%zu",
                     s_renderCalls,
                     cam ? cam->fX : 0.0f, cam ? cam->fY : 0.0f,
                     cam ? cam->fWidth : 0.0f, cam ? cam->fHeight : 0.0f,
                     cam ? cam->fFovX : 0.0f, cam ? cam->fFovY : 0.0f,
                     cam ? cam->fAspect : 0.0f,
                     cam ? cam->iFlags : 0,
                     cam ? cam->v3Origin[0] : 0.0f, cam ? cam->v3Origin[1] : 0.0f, cam ? cam->v3Origin[2] : 0.0f,
                     cam ? cam->vAxisForward[0] : 0.0f, cam ? cam->vAxisForward[1] : 0.0f, cam ? cam->vAxisForward[2] : 0.0f,
                     state.queuedMeshes3d.size(), psCount, state.effectBatches3d.size(), state.effectVerts3d.size());
        g_k2.LogInfo(msg);
        for (size_t mi = 0; mi < state.queuedMeshes3d.size() && mi < 6; ++mi) {
            const auto& dm = state.queuedMeshes3d[mi];
            wchar_t mmsg[192]{};
            ::swprintf_s(mmsg, L"  mesh[%zu]: idx=%d pos=(%.1f,%.1f,%.1f) hSkin=%u",
                         mi, dm.modelIndex, dm.world[12], dm.world[13], dm.world[14], dm.hSkin);
            g_k2.LogInfo(mmsg);
        }
    }

    RenderScene3D(cmd, cam);
    RenderEffects3D(cmd, cam);

    for (const auto& ln : state.lines3d) {
        const CVec2f s1 = ProjectWorldToScreen(cam, ln.p1);
        const CVec2f s2 = ProjectWorldToScreen(cam, ln.p2);
        if ((s1.x != 0.0f || s1.y != 0.0f) && (s2.x != 0.0f || s2.y != 0.0f)) {
            Queue2dLine(s1, s2, ln.col, ln.col);
        }
    }
    for (const auto& pt : state.points3d) {
        const CVec2f s = ProjectWorldToScreen(cam, pt.pt);
        if (s.x != 0.0f || s.y != 0.0f) {
            Queue2dLine({s.x - 2.0f, s.y}, {s.x + 2.0f, s.y}, pt.col, pt.col);
            Queue2dLine({s.x, s.y - 2.0f}, {s.x, s.y + 2.0f}, pt.col, pt.col);
        }
    }
    state.queuedMeshes3d.clear();
    state.effectVerts3d.clear();
    state.effectBatches3d.clear();

    VkViewport fullVp{0.0f, 0.0f, static_cast<float>(m_swapExtent.width), static_cast<float>(m_swapExtent.height), 0.0f, 1.0f};
    VkRect2D fullSc{{0, 0}, m_swapExtent};
    ::vkCmdSetViewport(cmd, 0, 1, &fullVp);
    ::vkCmdSetScissor(cmd, 0, 1, &fullSc);

    Flush2D(cmd);
}

void VkContext::EndFrame() {
    if (!m_frameActive) return;

    BeginMainPassIfNeeded();
    Flush2D(m_cmdBuffers[m_frameIndex]);
    EndMainPassIfNeeded();
    m_frameActive = false;

    VkCommandBuffer cmd = m_cmdBuffers[m_frameIndex];

    // Opt-in swapchain readback when HON_VK_DUMP_REQ file exists (works even if Windows session is locked).
    std::wstring dumpTargetPath;
    wchar_t reqPathEnv[MAX_PATH]{};
    const DWORD reqEnvLen = ::GetEnvironmentVariableW(L"HON_VK_DUMP_REQ", reqPathEnv, MAX_PATH);
    if (reqEnvLen > 0 && reqEnvLen < MAX_PATH && m_swapImages.size() > m_currentImageIndex) {
        std::FILE* rf = nullptr;
        if (::_wfopen_s(&rf, reqPathEnv, L"rb") == 0 && rf) {
            char lineBuf[512]{};
            const size_t n = std::fread(lineBuf, 1, sizeof(lineBuf) - 1, rf);
            std::fclose(rf);
            std::string trimmed(lineBuf, n);
            while (!trimmed.empty() && (trimmed.back() == '\r' || trimmed.back() == '\n' || trimmed.back() == ' ')) {
                trimmed.pop_back();
            }
            if (!trimmed.empty()) {
                const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, trimmed.c_str(), -1, nullptr, 0);
                if (wlen > 1) {
                    dumpTargetPath.resize(static_cast<size_t>(wlen - 1));
                    ::MultiByteToWideChar(CP_UTF8, 0, trimmed.c_str(), -1, dumpTargetPath.data(), wlen);
                }
            }
        }
    }

    VkBuffer dumpBuf = VK_NULL_HANDLE;
    VkDeviceMemory dumpMem = VK_NULL_HANDLE;
    const VkDeviceSize dumpBytes = static_cast<VkDeviceSize>(m_swapExtent.width) * m_swapExtent.height * 4u;
    if (!dumpTargetPath.empty() && dumpBytes > 0 &&
        CreateBuffer(dumpBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     dumpBuf, dumpMem)) {
        VkImage img = m_swapImages[m_currentImageIndex];
        VkImageMemoryBarrier toSrc{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        toSrc.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        toSrc.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toSrc.image = img;
        toSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &toSrc);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {m_swapExtent.width, m_swapExtent.height, 1};
        ::vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dumpBuf, 1, &region);

        VkImageMemoryBarrier toPres = toSrc;
        toPres.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        toPres.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        toPres.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toPres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        ::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &toPres);
    }

    ::vkEndCommandBuffer(cmd);

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &m_imageAvailable[m_frameIndex];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &m_renderFinished[m_frameIndex];
    ::vkQueueSubmit(m_graphicsQueue, 1, &si, m_inFlight[m_frameIndex]);

    if (dumpBuf != VK_NULL_HANDLE) {
        ::vkWaitForFences(m_device, 1, &m_inFlight[m_frameIndex], VK_TRUE, UINT64_MAX);
        void* mapped = nullptr;
        if (::vkMapMemory(m_device, dumpMem, 0, dumpBytes, 0, &mapped) == VK_SUCCESS && mapped) {
            std::FILE* out = nullptr;
            if (::_wfopen_s(&out, dumpTargetPath.c_str(), L"wb") == 0 && out) {
                const uint32_t w = m_swapExtent.width;
                const uint32_t h = m_swapExtent.height;
#pragma pack(push, 1)
                struct BmpHdr {
                    uint16_t bfType = 0x4D42;
                    uint32_t bfSize = 0;
                    uint16_t bfRes1 = 0, bfRes2 = 0;
                    uint32_t bfOffBits = 54;
                    uint32_t biSize = 40;
                    int32_t  biWidth = 0;
                    int32_t  biHeight = 0;
                    uint16_t biPlanes = 1;
                    uint16_t biBitCount = 32;
                    uint32_t biCompression = 0;
                    uint32_t biSizeImage = 0;
                    int32_t  biXPels = 0, biYPels = 0;
                    uint32_t biClrUsed = 0, biClrImp = 0;
                } hdr{};
#pragma pack(pop)
                hdr.bfSize = static_cast<uint32_t>(54 + dumpBytes);
                hdr.biWidth = static_cast<int32_t>(w);
                hdr.biHeight = -static_cast<int32_t>(h); // top-down
                hdr.biSizeImage = static_cast<uint32_t>(dumpBytes);
                std::fwrite(&hdr, sizeof(hdr), 1, out);
                std::fwrite(mapped, 1, static_cast<size_t>(dumpBytes), out);
                std::fclose(out);
            }
            ::vkUnmapMemory(m_device, dumpMem);
        }
        ::vkDestroyBuffer(m_device, dumpBuf, nullptr);
        ::vkFreeMemory(m_device, dumpMem, nullptr);
        ::DeleteFileW(reqPathEnv);
    }

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &m_renderFinished[m_frameIndex];
    pi.swapchainCount = 1;
    pi.pSwapchains = &m_swapchain;
    pi.pImageIndices = &m_currentImageIndex;
    const VkResult pres = ::vkQueuePresentKHR(m_presentQueue, &pi);
    m_frameIndex = (m_frameIndex + 1) % kMaxFramesInFlight;
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
        RecreateSwapchain();
    }
}

CVec2f VkContext::ProjectWorldToScreen(const CCameraAbiView* cam, const CVec3f& pt) {
    if (!cam) return CVec2f{0.0f, 0.0f};
    float view[16]{}, viewOffset[16]{}, proj[16]{}, viewProj[16]{};
    BuildCameraViewMatrices(cam, VkExtent2D{0, 0}, view, viewOffset, proj);
    MulMat4(view, proj, viewProj);

    const float cx = pt.x * viewProj[0] + pt.y * viewProj[4] + pt.z * viewProj[8]  + viewProj[12];
    const float cy = pt.x * viewProj[1] + pt.y * viewProj[5] + pt.z * viewProj[9]  + viewProj[13];
    const float cw = pt.x * viewProj[3] + pt.y * viewProj[7] + pt.z * viewProj[11] + viewProj[15];
    if (!(cam->iFlags & K2_CAM_ORTHO) && cw < 0.001f) return CVec2f{0.0f, 0.0f};
    if (std::fabsf(cw) < 1e-6f) return CVec2f{0.0f, 0.0f};

    const float ndcX = cx / cw;
    const float ndcY = cy / cw;
    const float vx = static_cast<float>(std::lroundf(cam->fX));
    const float vy = static_cast<float>(std::lroundf(cam->fY));
    const float vw = static_cast<float>(std::lroundf(cam->fWidth));
    const float vh = static_cast<float>(std::lroundf(cam->fHeight));
    return CVec2f{vx + (ndcX + 1.0f) * 0.5f * vw + 0.5f, vy + (ndcY + 1.0f) * 0.5f * vh + 0.5f};
}

void VkContext::Append2dBatch(uint32_t vertCount, int32_t texIndex, int32_t maskTexIndex, int32_t flags, bool isLine) {
    const uint32_t firstVertex = static_cast<uint32_t>(state.verts2d.size()) - vertCount;
    const CVec4f& ch = state.colorChannels;
    if (!state.batches2d.empty() && state.batches2d.size() > m_flushedBatchIdx) {
        auto& prev = state.batches2d.back();
        if (prev.isLine == isLine && prev.texIndex == texIndex &&
            prev.maskTexIndex == maskTexIndex && prev.flags == flags &&
            prev.colorChannels.x == ch.x && prev.colorChannels.y == ch.y &&
            prev.colorChannels.z == ch.z && prev.colorChannels.w == ch.w &&
            (prev.firstVertex + prev.vertexCount) == firstVertex) {
            prev.vertexCount += vertCount;
            return;
        }
    }
    state.batches2d.push_back({firstVertex, vertCount, texIndex, maskTexIndex, flags, ch, isLine});
}

void VkContext::Queue2dRect(float x, float y, float w, float h,
                            float s1, float t1, float s2, float t2,
                            ResHandle hTexture, int32_t iFlags, uint32_t uiExtra) {
    Queue2dQuad({x, y}, {x + w, y}, {x + w, y + h}, {x, y + h},
                {s1, t2}, {s2, t2}, {s2, t1}, {s1, t1}, hTexture, iFlags, uiExtra);
}

void VkContext::Queue2dQuad(const CVec2f& v1, const CVec2f& v2, const CVec2f& v3, const CVec2f& v4,
                            const CVec2f& t1, const CVec2f& t2, const CVec2f& t3, const CVec2f& t4,
                            ResHandle hTexture, int32_t iFlags, uint32_t uiExtra) {
    if (state.verts2d.size() + 6u > kMax2DVertsPerFrame) return;
    const int32_t texIdx = g_k2.ResolveTextureIndex(hTexture);
    const int32_t maskTexIdx = ((iFlags & 0x200) != 0)
        ? g_k2.ResolveTextureIndex(static_cast<ResHandle>(uiExtra))
        : -1;
    const CVec4f& c = state.color;
    if (texIdx >= 0 && texIdx < static_cast<int32_t>(m_textures.size())) {
        const auto& slot = m_textures[texIdx];
        if (slot.isFallback) {
            static std::vector<int32_t> s_loggedSlots;
            if (std::find(s_loggedSlots.begin(), s_loggedSlots.end(), texIdx) == s_loggedSlots.end() &&
                s_loggedSlots.size() < 16) {
                s_loggedSlots.push_back(texIdx);
                wchar_t msg[320]{};
                ::swprintf_s(msg, L"2D draw using fallback tex slot=%d flags=0x%X path='%s'",
                             texIdx, iFlags, slot.debugPath.c_str());
                g_k2.LogWarning(msg);
            }
        }
    }
    if ((iFlags & 0x200) != 0) {
        static std::vector<int32_t> s_loggedMasks;
        if (std::find(s_loggedMasks.begin(), s_loggedMasks.end(), maskTexIdx) == s_loggedMasks.end() &&
            s_loggedMasks.size() < 12) {
            s_loggedMasks.push_back(maskTexIdx);
            const wchar_t* imgPath = (texIdx >= 0 && texIdx < static_cast<int32_t>(m_textures.size()))
                ? m_textures[texIdx].debugPath.c_str() : L"<none>";
            const wchar_t* mskPath = (maskTexIdx >= 0 && maskTexIdx < static_cast<int32_t>(m_textures.size()))
                ? m_textures[maskTexIdx].debugPath.c_str() : L"<none>";
            wchar_t msg[360]{};
            ::swprintf_s(msg, L"2D masked draw: flags=0x%X tex=%d('%ls') mask=%d('%ls')",
                         iFlags, texIdx, imgPath, maskTexIdx, mskPath);
            g_k2.LogInfo(msg);
        }
    }
    state.verts2d.push_back({v1.x, v1.y, t1.x, t1.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v2.x, v2.y, t2.x, t2.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v3.x, v3.y, t3.x, t3.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v1.x, v1.y, t1.x, t1.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v3.x, v3.y, t3.x, t3.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v4.x, v4.y, t4.x, t4.y, c.x, c.y, c.z, c.w});
    Append2dBatch(6u, texIdx, maskTexIdx, iFlags, false);
}

void VkContext::Queue2dTri(const CVec2f& v1, const CVec2f& v2, const CVec2f& v3,
                           const CVec2f& t1, const CVec2f& t2, const CVec2f& t3,
                           ResHandle hTexture, int32_t iFlags, uint32_t uiExtra) {
    if (state.verts2d.size() + 3u > kMax2DVertsPerFrame) return;
    const int32_t texIdx = g_k2.ResolveTextureIndex(hTexture);
    const int32_t maskTexIdx = ((iFlags & 0x200) != 0)
        ? g_k2.ResolveTextureIndex(static_cast<ResHandle>(uiExtra))
        : -1;
    const CVec4f& c = state.color;
    state.verts2d.push_back({v1.x, v1.y, t1.x, t1.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v2.x, v2.y, t2.x, t2.y, c.x, c.y, c.z, c.w});
    state.verts2d.push_back({v3.x, v3.y, t3.x, t3.y, c.x, c.y, c.z, c.w});
    Append2dBatch(3u, texIdx, maskTexIdx, iFlags, false);
}

void VkContext::Queue2dLine(const CVec2f& v1, const CVec2f& v2,
                            const CVec4f& c1, const CVec4f& c2) {
    if (state.verts2d.size() + 2u > kMax2DVertsPerFrame) return;
    state.verts2d.push_back({v1.x, v1.y, 0.0f, 0.0f, c1.x, c1.y, c1.z, c1.w});
    state.verts2d.push_back({v2.x, v2.y, 1.0f, 1.0f, c2.x, c2.y, c2.z, c2.w});
    Append2dBatch(2u, -1, -1, 0, true);
}

int VkContext::RegisterModel(CModelAbiView* model) {
    if (!model || !model->pModelData) return -1;
    CIModelAbiView* mdlData = model->pModelData;
    if (mdlData->iType != 0) return -1;

    if (const auto it = m_modelMap.find(mdlData); it != m_modelMap.end()) {
        return it->second;
    }

    const uint32_t numMeshes = g_k2.GetK2ModelMeshCount(mdlData);
    if (numMeshes == 0) return -1;

    int32_t slotId = -1;
    if (!m_freeModelSlots.empty()) {
        slotId = m_freeModelSlots.back();
        m_freeModelSlots.pop_back();
    } else {
        slotId = static_cast<int32_t>(m_models.size());
        m_models.emplace_back();
        m_models.back().id = slotId;
    }

    auto& mdlSlot = m_models[slotId];
    mdlSlot.inUse = true;
    mdlSlot.meshes.clear();
    mdlSlot.meshes.reserve(numMeshes);
    if (model->sPath.size > 0 && model->sPath.size < 1024) {
        const wchar_t* sp = model->sPath.c_str();
        mdlSlot.modelPath = sp ? sp : L"";
    } else {
        mdlSlot.modelPath.clear();
    }

    auto encodeNormalByte = [](float n) -> float {
        return std::clamp((n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f);
    };

    for (uint32_t mi = 0; mi < numMeshes; ++mi) {
        CMeshAbiView* mesh = g_k2.GetK2ModelMesh(mdlData, mi);
        VkMeshGpu gpu{};
        if (!mesh || (mesh->flags & 2u) || mesh->numVerts <= 0 || mesh->numFaces <= 0 ||
            !mesh->verts || !mesh->faceList) {
            mdlSlot.meshes.push_back(gpu);
            continue;
        }

        gpu.bonelink = mesh->bonelink;
        gpu.meshMode = mesh->mode;
        gpu.meshFlags = mesh->flags;
        std::unordered_map<int32_t, int32_t> modelToLocalBone;
        bool vertOverflow72 = false;
        auto remapBone = [&](uint32_t modelBone) -> int32_t {
            const int32_t mb = static_cast<int32_t>(modelBone);
            if (auto it = modelToLocalBone.find(mb); it != modelToLocalBone.end()) {
                return it->second;
            }
            if (gpu.boneRemap.size() >= kMaxGpuBones) {
                vertOverflow72 = true;
                return static_cast<int32_t>(gpu.boneRemap.size() - 1u);
            }
            const int32_t localIdx = static_cast<int32_t>(gpu.boneRemap.size());
            gpu.boneRemap.push_back(mb);
            modelToLocalBone[mb] = localIdx;
            return localIdx;
        };

        const auto* blendedLinks = (gpu.bonelink == -1 && mesh->blendedLinks)
            ? reinterpret_cast<const SBlendedLinkAbiView*>(mesh->blendedLinks)
            : nullptr;
        const auto* singleLinks = (gpu.bonelink == -1 && !blendedLinks && mesh->singleLinks)
            ? reinterpret_cast<const int32_t*>(mesh->singleLinks)
            : nullptr;

        const uint32_t vCount = static_cast<uint32_t>(mesh->numVerts);
        const uint32_t iCount = static_cast<uint32_t>(mesh->numFaces) * 3u;
        std::vector<Vertex3D> verts(vCount);
        for (uint32_t v = 0; v < vCount; ++v) {
            verts[v].px = mesh->verts[v].x;
            verts[v].py = mesh->verts[v].y;
            verts[v].pz = mesh->verts[v].z;
            if (mesh->normals) {
                verts[v].nx = encodeNormalByte(mesh->normals[v].x);
                verts[v].ny = encodeNormalByte(mesh->normals[v].y);
                verts[v].nz = encodeNormalByte(mesh->normals[v].z);
            } else {
                verts[v].nx = 127.5f; verts[v].ny = 127.5f; verts[v].nz = 255.0f;
            }
            if (mesh->tverts[0]) {
                verts[v].u = mesh->tverts[0][v].x;
                verts[v].v = mesh->tverts[0][v].y;
            }
            if (mesh->colors[0]) {
                const uint32_t c = mesh->colors[0][v];
                verts[v].cr = static_cast<float>(c & 0xffu) / 255.0f;
                verts[v].cg = static_cast<float>((c >> 8) & 0xffu) / 255.0f;
                verts[v].cb = static_cast<float>((c >> 16) & 0xffu) / 255.0f;
                verts[v].ca = static_cast<float>((c >> 24) & 0xffu) / 255.0f;
            } else {
                verts[v].cr = 1.0f;
                verts[v].cg = 1.0f;
                verts[v].cb = 1.0f;
                verts[v].ca = 1.0f;
            }
            if (mesh->tangents[0]) {
                verts[v].tx = encodeNormalByte(mesh->tangents[0][v].x);
                verts[v].ty = encodeNormalByte(mesh->tangents[0][v].y);
                verts[v].tz = encodeNormalByte(mesh->tangents[0][v].z);
                verts[v].tw = mesh->signs[0] ? static_cast<float>(mesh->signs[0][v]) : 255.0f;
            } else {
                verts[v].tx = 255.0f; verts[v].ty = 127.5f; verts[v].tz = 127.5f; verts[v].tw = 255.0f;
            }

            vertOverflow72 = false;
            if (blendedLinks) {
                const auto& link = blendedLinks[v];
                if (link.numWeights > 0 && link.indexes && link.weights) {
                    int32_t pickIdx[4]{};
                    float pickWgt[4]{};
                    int32_t used = 0;
                    if (link.numWeights <= 4) {
                        used = link.numWeights;
                        for (int32_t b = 0; b < used; ++b) {
                            pickIdx[b] = static_cast<int32_t>(link.indexes[b]);
                            pickWgt[b] = std::max(0.0f, link.weights[b]);
                        }
                    } else {
                        for (int32_t k = 0; k < link.numWeights; ++k) {
                            const float w = std::max(0.0f, link.weights[k]);
                            if (used < 4) {
                                pickIdx[used] = static_cast<int32_t>(link.indexes[k]);
                                pickWgt[used] = w;
                                ++used;
                            } else {
                                int32_t minPos = 0;
                                for (int32_t j = 1; j < 4; ++j) {
                                    if (pickWgt[j] < pickWgt[minPos]) minPos = j;
                                }
                                if (w > pickWgt[minPos]) {
                                    pickIdx[minPos] = static_cast<int32_t>(link.indexes[k]);
                                    pickWgt[minPos] = w;
                                }
                            }
                        }
                    }
                    float wsum = 0.0f;
                    for (int32_t b = 0; b < used; ++b) wsum += pickWgt[b];
                    if (wsum > 1e-6f && used > 0) {
                        const float invScale = (link.numWeights > 4 || std::fabs(wsum - 1.0f) > 1e-3f) ? (255.0f / wsum) : 255.0f;
                        for (int32_t b = 0; b < used; ++b) {
                            verts[v].bidx[b] = remapBone(static_cast<uint32_t>(pickIdx[b]));
                            verts[v].bwgt[b] = std::clamp(pickWgt[b] * invScale, 0.0f, 255.0f);
                        }
                        for (int32_t b = used; b < 4; ++b) {
                            verts[v].bidx[b] = verts[v].bidx[used - 1];
                            verts[v].bwgt[b] = 0.0f;
                        }
                    } else {
                        ++gpu.zeroWeightVerts;
                        verts[v].bidx[0] = verts[v].bidx[1] = verts[v].bidx[2] = verts[v].bidx[3] = 0;
                        verts[v].bwgt[0] = 255.0f;
                        verts[v].bwgt[1] = verts[v].bwgt[2] = verts[v].bwgt[3] = 0.0f;
                    }
                } else {
                    ++gpu.zeroWeightVerts;
                    verts[v].bidx[0] = verts[v].bidx[1] = verts[v].bidx[2] = verts[v].bidx[3] = 0;
                    verts[v].bwgt[0] = 255.0f;
                    verts[v].bwgt[1] = verts[v].bwgt[2] = verts[v].bwgt[3] = 0.0f;
                }
            } else if (singleLinks) {
                const int32_t sb = singleLinks[v];
                const int32_t r = (sb >= 0) ? remapBone(static_cast<uint32_t>(sb)) : 0;
                verts[v].bidx[0] = verts[v].bidx[1] = verts[v].bidx[2] = verts[v].bidx[3] = r;
                verts[v].bwgt[0] = 255.0f;
                verts[v].bwgt[1] = verts[v].bwgt[2] = verts[v].bwgt[3] = 0.0f;
            } else {
                verts[v].bidx[0] = verts[v].bidx[1] = verts[v].bidx[2] = verts[v].bidx[3] = 0;
                verts[v].bwgt[0] = 255.0f;
                verts[v].bwgt[1] = verts[v].bwgt[2] = verts[v].bwgt[3] = 0.0f;
            }
            if (vertOverflow72) ++gpu.over72Verts;
        }

        const size_t vbBytes = verts.size() * sizeof(Vertex3D);
        const size_t ibBytes = static_cast<size_t>(iCount) * sizeof(uint32_t);
        if (m_device != VK_NULL_HANDLE) {
            VkBuffer stgVb = VK_NULL_HANDLE, stgIb = VK_NULL_HANDLE;
            VkDeviceMemory stgVbMem = VK_NULL_HANDLE, stgIbMem = VK_NULL_HANDLE;
            const bool okVb = CreateBuffer(vbBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                           stgVb, stgVbMem) &&
                              CreateBuffer(vbBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                           gpu.vb, gpu.vbMem);
            const bool okIb = CreateBuffer(ibBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                           stgIb, stgIbMem) &&
                              CreateBuffer(ibBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                           gpu.ib, gpu.ibMem);
            if (okVb && okIb) {
                void* p = nullptr;
                ::vkMapMemory(m_device, stgVbMem, 0, vbBytes, 0, &p);
                std::memcpy(p, verts.data(), vbBytes);
                ::vkUnmapMemory(m_device, stgVbMem);

                ::vkMapMemory(m_device, stgIbMem, 0, ibBytes, 0, &p);
                std::memcpy(p, mesh->faceList, ibBytes);
                ::vkUnmapMemory(m_device, stgIbMem);

                SubmitImmediate([&](VkCommandBuffer cmd) {
                    VkBufferCopy cv{0, 0, vbBytes};
                    VkBufferCopy ci{0, 0, ibBytes};
                    ::vkCmdCopyBuffer(cmd, stgVb, gpu.vb, 1, &cv);
                    ::vkCmdCopyBuffer(cmd, stgIb, gpu.ib, 1, &ci);
                });
                gpu.vertexCount = vCount;
                gpu.indexCount = iCount;
                gpu.valid = true;
                mesh->sbuffer = slotId;
                mesh->ibuffer = slotId;
            } else {
                DestroyMeshResources(gpu);
            }
            if (stgVb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_device, stgVb, nullptr);
            if (stgVbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_device, stgVbMem, nullptr);
            if (stgIb != VK_NULL_HANDLE) ::vkDestroyBuffer(m_device, stgIb, nullptr);
            if (stgIbMem != VK_NULL_HANDLE) ::vkFreeMemory(m_device, stgIbMem, nullptr);
        }
        static uint32_t s_loggedMeshSkins = 0;
        if ((blendedLinks || singleLinks) && s_loggedMeshSkins < 4) {
            ++s_loggedMeshSkins;
            wchar_t lmsg[320]{};
            ::swprintf_s(lmsg, L"RegisterModel skinned#%u: verts=%u bonelink=%d remap=%zu blended=%p single=%p v0pos=(%.1f,%.1f,%.1f) bidx=(%d,%d,%d,%d) bwgt=(%.1f,%.1f,%.1f,%.1f)",
                         s_loggedMeshSkins, vCount, gpu.bonelink, gpu.boneRemap.size(),
                         mesh->blendedLinks, mesh->singleLinks,
                         verts[0].px, verts[0].py, verts[0].pz,
                         verts[0].bidx[0], verts[0].bidx[1], verts[0].bidx[2], verts[0].bidx[3],
                         verts[0].bwgt[0], verts[0].bwgt[1], verts[0].bwgt[2], verts[0].bwgt[3]);
            g_k2.LogInfo(lmsg);
        }
        mdlSlot.meshes.push_back(gpu);
    }

    m_modelMap[mdlData] = slotId;
    return slotId;
}

int32_t VkContext::ResolveModelSlot(const CModelAbiView* model) const {
    if (!model || !model->pModelData) return -1;
    const auto it = m_modelMap.find(model->pModelData);
    return (it != m_modelMap.end()) ? it->second : -1;
}

void VkContext::UnregisterModel(CModelAbiView* model) {
    if (!model || !model->pModelData) return;
    const auto it = m_modelMap.find(model->pModelData);
    if (it == m_modelMap.end()) return;
    const int32_t slotId = it->second;
    m_modelMap.erase(it);
    if (slotId < 0 || slotId >= static_cast<int32_t>(m_models.size())) return;

    auto& mdl = m_models[slotId];
    if (!mdl.inUse) return;
    for (auto& m : mdl.meshes) DestroyMeshResources(m);
    mdl.meshes.clear();
    mdl.inUse = false;
    m_freeModelSlots.push_back(slotId);

    if (model->pModelData->iType == 0) {
        const uint32_t numMeshes = g_k2.GetK2ModelMeshCount(model->pModelData);
        for (uint32_t mi = 0; mi < numMeshes; ++mi) {
            if (CMeshAbiView* mesh = g_k2.GetK2ModelMesh(model->pModelData, mi)) {
                mesh->sbuffer = -1;
                mesh->ibuffer = -1;
            }
        }
    }
}

void VkContext::QueueDrawModel(int32_t modelIdx, const float worldMat4[16], const CVec4f& color, int32_t texIdx) {
    if (modelIdx < 0) return;
    Draw3DMeshCmd cmd{};
    cmd.modelIndex = modelIdx;
    cmd.color = color;
    cmd.texIndex = texIdx;
    if (worldMat4) {
        std::memcpy(cmd.world, worldMat4, sizeof(cmd.world));
    } else {
        cmd.world[0] = cmd.world[5] = cmd.world[10] = cmd.world[15] = 1.0f;
    }
    state.queuedMeshes3d.push_back(cmd);
}

bool VkContext::GetMode(int idx, SVidMode* out) const {
    if (!out || idx < 0 || idx >= static_cast<int>(m_modes.size())) return false;
    const auto& m = m_modes[idx];
    g_k2.AssignWString(&out->sName, m.name.c_str());
    out->iWidth = m.w;
    out->iHeight = m.h;
    out->iBpp = m.bpp;
    out->iRefreshRate = m.hz;
    return true;
}

bool VkContext::GetCurrentMode(SVidMode* out) const {
    if (!out) return false;
    g_k2.AssignWString(&out->sName, m_curMode.name.c_str());
    out->iWidth = m_curMode.w;
    out->iHeight = m_curMode.h;
    out->iBpp = m_curMode.bpp;
    out->iRefreshRate = m_curMode.hz;
    return true;
}

bool VkContext::GetAAMode(int idx, SAAMode* out) const {
    if (!out || idx < 0 || idx >= static_cast<int>(m_aaModes.size())) return false;
    const auto& a = m_aaModes[idx];
    g_k2.AssignWString(&out->sName, a.name.c_str());
    out->iSamples = a.samples;
    out->iQuality = a.quality;
    return true;
}

bool VkContext::GetCurrentAAMode(SAAMode* out) const {
    if (!out) return false;
    g_k2.AssignWString(&out->sName, m_curAA.name.c_str());
    out->iSamples = m_curAA.samples;
    out->iQuality = m_curAA.quality;
    return true;
}

bool VkContext::TextureFilteringAvailable(ETextureFilteringModes mode) const {
    if (mode <= TEXTUREFILTERING_TRILINEAR) return true;
    const float maxAniso = m_physProps.limits.maxSamplerAnisotropy;
    switch (mode) {
        case TEXTUREFILTERING_ANISOTROPIC2:  return maxAniso >= 2.0f;
        case TEXTUREFILTERING_ANISOTROPIC4:  return maxAniso >= 4.0f;
        case TEXTUREFILTERING_ANISOTROPIC6:  return maxAniso >= 6.0f;
        case TEXTUREFILTERING_ANISOTROPIC8:  return maxAniso >= 8.0f;
        case TEXTUREFILTERING_ANISOTROPIC12: return maxAniso >= 12.0f;
        case TEXTUREFILTERING_ANISOTROPIC16: return maxAniso >= 16.0f;
        default: return false;
    }
}

VkFormat VkContext::ToVkFormat(ETextureFormat fmt) {
    switch (fmt) {
        case TEXFMT_A8R8G8B8:       return VK_FORMAT_B8G8R8A8_UNORM;
        case TEXFMT_A8:             return VK_FORMAT_R8_UNORM;
        case TEXFMT_A8L8:           return VK_FORMAT_R8G8_UNORM;
        case TEXFMT_R16G16:         return VK_FORMAT_R16G16_UNORM;
        case TEXFMT_R16F:           return VK_FORMAT_R16_SFLOAT;
        case TEXFMT_R16G16F:        return VK_FORMAT_R16G16_SFLOAT;
        case TEXFMT_A16R16G16B16F: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case TEXFMT_R32F:           return VK_FORMAT_R32_SFLOAT;
        case TEXFMT_R32G32F:        return VK_FORMAT_R32G32_SFLOAT;
        case TEXFMT_A32R32G32B32F: return VK_FORMAT_R32G32B32A32_SFLOAT;
        default:                    return VK_FORMAT_B8G8R8A8_UNORM;
    }
}

bool VkContext::IsTextureFormatSupported(ETextureFormat fmt) const {
    if (m_physDevice == VK_NULL_HANDLE) return fmt == TEXFMT_A8R8G8B8;
    VkFormatProperties fp{};
    ::vkGetPhysicalDeviceFormatProperties(m_physDevice, ToVkFormat(fmt), &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
}

void VkContext::GetTextureMaxDimensions(uint32_t& outW, uint32_t& outH) const {
    const uint32_t maxDim = m_physProps.limits.maxImageDimension2D ? m_physProps.limits.maxImageDimension2D : 16384u;
    outW = maxDim;
    outH = maxDim;
}

uint32_t VkContext::FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp{};
    ::vkGetPhysicalDeviceMemoryProperties(m_physDevice, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) {
            return i;
        }
    }
    return 0;
}

bool VkContext::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                             VkBuffer& outBuf, VkDeviceMemory& outMem) const {
    if (m_device == VK_NULL_HANDLE || size == 0) return false;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (::vkCreateBuffer(m_device, &bci, nullptr, &outBuf) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    ::vkGetBufferMemoryRequirements(m_device, outBuf, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, props);
    if (::vkAllocateMemory(m_device, &mai, nullptr, &outMem) != VK_SUCCESS) {
        ::vkDestroyBuffer(m_device, outBuf, nullptr);
        outBuf = VK_NULL_HANDLE;
        return false;
    }
    ::vkBindBufferMemory(m_device, outBuf, outMem, 0);
    return true;
}

bool VkContext::SubmitImmediate(const std::function<void(VkCommandBuffer)>& record) const {
    if (m_device == VK_NULL_HANDLE || m_cmdPool == VK_NULL_HANDLE || m_graphicsQueue == VK_NULL_HANDLE) {
        return false;
    }
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = m_cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (::vkAllocateCommandBuffers(m_device, &cbai, &cmd) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ::vkBeginCommandBuffer(cmd, &cbi);
    record(cmd);
    ::vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    ::vkCreateFence(m_device, &fci, nullptr, &fence);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    ::vkQueueSubmit(m_graphicsQueue, 1, &si, fence);
    ::vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX);
    ::vkDestroyFence(m_device, fence, nullptr);
    ::vkFreeCommandBuffers(m_device, m_cmdPool, 1, &cmd);
    return true;
}

void VkContext::TransitionImageLayout(VkCommandBuffer cmd, VkImage image,
                                      VkImageLayout oldLayout, VkImageLayout newLayout,
                                      uint32_t layers, uint32_t mips) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};

    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else {
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        srcStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        dstStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }
    ::vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

int32_t VkContext::AcquireFreeTextureSlot(ETextureType type, ETextureFormat fmt) {
    if (!m_freeTexSlots.empty()) {
        const int32_t id = m_freeTexSlots.back();
        m_freeTexSlots.pop_back();
        auto& s = m_textures[id];
        s.type = type;
        s.format = fmt;
        s.pairedSlotId = -1;
        s.ownsPairedSlot = false;
        s.isFallback = false;
        s.debugPath.clear();
        s.inUse = true;
        s.refCount = 1;
        return id;
    }
    VkTextureSlot s{};
    s.id = static_cast<int32_t>(m_textures.size());
    s.type = type;
    s.format = fmt;
    s.inUse = true;
    s.refCount = 1;
    m_textures.push_back(s);
    return s.id;
}

void VkContext::UpdateSlotDescriptor(VkTextureSlot& slot) {
    if (m_device == VK_NULL_HANDLE || m_texDescPool == VK_NULL_HANDLE || m_texSetLayout == VK_NULL_HANDLE) return;
    if (slot.type == TEXTURE_CUBE) return;
    if (slot.descSet == VK_NULL_HANDLE) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = m_texDescPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &m_texSetLayout;
        if (::vkAllocateDescriptorSets(m_device, &dsai, &slot.descSet) != VK_SUCCESS) {
            slot.descSet = VK_NULL_HANDLE;
            return;
        }
    }
    VkSampler smp = (slot.type == TEXTURE_VOLUME && m_volumeSampler != VK_NULL_HANDLE) ? m_volumeSampler : m_linearSampler;
    VkDescriptorImageInfo dii{smp,
                              (slot.view != VK_NULL_HANDLE) ? slot.view : m_defaultWhiteView,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wds.dstSet = slot.descSet;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &dii;
    ::vkUpdateDescriptorSets(m_device, 1, &wds, 0, nullptr);
}

bool VkContext::UploadRawPixelsWithMips(int32_t slotId, uint32_t w, uint32_t h, uint32_t layers, uint32_t mipLevels,
                                        bool isCube, VkFormat vkFmt, const void* data, size_t byteSize,
                                        const VkBufferImageCopy* regions, uint32_t regionCount, const CVec4f& avg,
                                        uint32_t depth) {
    if (slotId < 0 || slotId >= static_cast<int32_t>(m_textures.size())) return false;
    auto& s = m_textures[slotId];
    const uint32_t effMips = std::max(1u, mipLevels);
    const uint32_t d = std::max(1u, depth);
    const bool isVolume = (d > 1u && !isCube && layers == 1u);
    if (m_device == VK_NULL_HANDLE || !data || byteSize == 0 || !regions || regionCount == 0) return false;

    const bool canReuse = (s.image != VK_NULL_HANDLE && !s.isRenderTarget && s.layers == layers &&
                           s.mipLevels == effMips && s.width == w && s.height == h &&
                           s.depth == d && s.vkFormat == vkFmt);
    s.width = w;
    s.height = h;
    s.depth = d;
    s.layers = layers;
    s.mipLevels = effMips;
    s.vkFormat = vkFmt;
    s.sizeBytes = static_cast<uint32_t>(byteSize);
    s.avgColor = avg;
    if (isVolume) s.type = TEXTURE_VOLUME;

    if (!canReuse) {
        if (s.image != VK_NULL_HANDLE && m_graphicsQueue != VK_NULL_HANDLE) {
            ::vkQueueWaitIdle(m_graphicsQueue);
        }
        DestroyTextureSlotResources(s);
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = isCube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        ici.imageType = isVolume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ici.format = vkFmt;
        ici.extent = {w, h, isVolume ? d : 1u};
        ici.mipLevels = s.mipLevels;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (::vkCreateImage(m_device, &ici, nullptr, &s.image) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        ::vkGetImageMemoryRequirements(m_device, s.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (::vkAllocateMemory(m_device, &mai, nullptr, &s.memory) != VK_SUCCESS) {
            DestroyTextureSlotResources(s);
            return false;
        }
        ::vkBindImageMemory(m_device, s.image, s.memory, 0);

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = s.image;
        ivci.viewType = isVolume ? VK_IMAGE_VIEW_TYPE_3D : (isCube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D);
        ivci.format = vkFmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, s.mipLevels, 0, layers};
        if (::vkCreateImageView(m_device, &ivci, nullptr, &s.view) != VK_SUCCESS) {
            DestroyTextureSlotResources(s);
            return false;
        }
        ++s.viewGen;
        s.width = w;
        s.height = h;
        s.depth = d;
        s.layers = layers;
        s.mipLevels = effMips;
        s.vkFormat = vkFmt;
        s.sizeBytes = static_cast<uint32_t>(byteSize);
        s.avgColor = avg;
    }

    VkBuffer stgBuf = VK_NULL_HANDLE;
    VkDeviceMemory stgMem = VK_NULL_HANDLE;
    if (!CreateBuffer(byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      stgBuf, stgMem)) {
        return false;
    }

    void* mapped = nullptr;
    ::vkMapMemory(m_device, stgMem, 0, byteSize, 0, &mapped);
    std::memcpy(mapped, data, byteSize);
    ::vkUnmapMemory(m_device, stgMem);

    const VkImageLayout oldLayout = canReuse ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    SubmitImmediate([&](VkCommandBuffer cmd) {
        TransitionImageLayout(cmd, s.image, oldLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, layers, s.mipLevels);
        ::vkCmdCopyBufferToImage(cmd, stgBuf, s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regionCount, regions);
        TransitionImageLayout(cmd, s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, layers, s.mipLevels);
    });

    ::vkDestroyBuffer(m_device, stgBuf, nullptr);
    ::vkFreeMemory(m_device, stgMem, nullptr);
    UpdateSlotDescriptor(s);
    return true;
}

bool VkContext::UploadRawPixels(int32_t slotId, uint32_t w, uint32_t h, uint32_t layers, bool isCube,
                                VkFormat vkFmt, const void* data, size_t byteSize, const CVec4f& avg) {
    const size_t layerStride = byteSize / std::max(1u, layers);
    std::vector<VkBufferImageCopy> regions(std::max(1u, layers));
    for (uint32_t l = 0; l < layers; ++l) {
        regions[l].bufferOffset = static_cast<VkDeviceSize>(l) * layerStride;
        regions[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
        regions[l].imageExtent = {w, h, 1};
    }
    return UploadRawPixelsWithMips(slotId, w, h, layers, 1, isCube, vkFmt, data, byteSize,
                                   regions.data(), static_cast<uint32_t>(regions.size()), avg);
}

bool VkContext::UploadBitmapFaces(int32_t slotId, const CBitmapAbiView* faces, uint32_t faceCount, bool isCube) {
    if (!faces || faceCount == 0 || !faces[0].pData || faces[0].iWidth <= 0 || faces[0].iHeight <= 0) {
        return false;
    }
    const uint32_t w = static_cast<uint32_t>(faces[0].iWidth);
    const uint32_t h = static_cast<uint32_t>(faces[0].iHeight);
    const int32_t bmpType = faces[0].iBMPType;

    for (uint32_t f = 0; f < faceCount; ++f) {
        if (!faces[f].pData || static_cast<uint32_t>(faces[f].iWidth) != w ||
            static_cast<uint32_t>(faces[f].iHeight) != h || faces[f].iBMPType != bmpType) {
            return false;
        }
    }

    VkFormat vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
    size_t faceBytes = 0;
    if (bmpType == BITMAP_DXT1 && m_supportsBC) {
        vkFmt = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        faceBytes = CalcBlockCompressedSize(w, h, 8);
    } else if (bmpType == BITMAP_DXT3 && m_supportsBC) {
        vkFmt = VK_FORMAT_BC2_UNORM_BLOCK;
        faceBytes = CalcBlockCompressedSize(w, h, 16);
    } else if (bmpType == BITMAP_DXT5 && m_supportsBC) {
        vkFmt = VK_FORMAT_BC3_UNORM_BLOCK;
        faceBytes = CalcBlockCompressedSize(w, h, 16);
    } else if (bmpType == BITMAP_RGBA16F) {
        vkFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        faceBytes = static_cast<size_t>(w) * h * 8u;
    } else if (bmpType == BITMAP_RGBA32F) {
        vkFmt = VK_FORMAT_R32G32B32A32_SFLOAT;
        faceBytes = static_cast<size_t>(w) * h * 16u;
    }

    if (faceBytes > 0) {
        std::vector<uint8_t> combined(faceBytes * faceCount);
        for (uint32_t f = 0; f < faceCount; ++f) {
            if (static_cast<size_t>(faces[f].iSize) < faceBytes) return false;
            std::memcpy(combined.data() + f * faceBytes, faces[f].pData, faceBytes);
        }
        return UploadRawPixels(slotId, w, h, faceCount, isCube, vkFmt, combined.data(), combined.size(), {1.0f, 1.0f, 1.0f, 1.0f});
    }

    if (bmpType >= BITMAP_DXT1 && bmpType <= BITMAP_DXT5) {
        return false;
    }

    const size_t rgbaStride = static_cast<size_t>(w) * h * 4u;
    std::vector<uint8_t> rgbaAll(rgbaStride * faceCount);
    CVec4f avg{1.0f, 1.0f, 1.0f, 1.0f};
    for (uint32_t f = 0; f < faceCount; ++f) {
        std::vector<uint8_t> faceRgba;
        CVec4f fAvg{};
        if (!DecodeBitmapToRGBA8(faces[f], faceRgba, fAvg)) return false;
        if (f == 0) avg = fAvg;
        std::memcpy(rgbaAll.data() + f * rgbaStride, faceRgba.data(), rgbaStride);
    }
    return UploadRawPixels(slotId, w, h, faceCount, isCube, VK_FORMAT_R8G8B8A8_UNORM, rgbaAll.data(), rgbaAll.size(), avg);
}

void VkContext::OpenTextureArchive(bool noReload) {
    m_textureArchiveOpen = true;
    m_texArchive.OpenArchives();
    if (!noReload) {
        m_texPathCache.clear();
    }
}

void VkContext::CloseTextureArchive() {
    m_textureArchiveOpen = false;
    m_texPathCache.clear();
    m_texArchive.CloseArchives();
}

void VkContext::GetTextureList(const K2WString& sPath, const K2WString& sSearch,
                               K2Vector<K2WString>& vResult) const {
    const std::wstring wPath = g_k2.ReadWString(sPath);
    const std::wstring wSearch = g_k2.ReadWString(sSearch);
    const auto entries = m_texArchive.GetTextureList(wPath, wSearch);
    for (const auto& entry : entries) {
        g_k2.AppendWStringToK2Vector(vResult, entry.c_str());
    }
    static int s_listLogs = 0;
    if (s_listLogs < 20) {
        ++s_listLogs;
        wchar_t msg[320]{};
        ::swprintf_s(msg, L"GetTextureList(path='%s', search='%s') -> %zu matches",
                     wPath.c_str(), wSearch.c_str(), entries.size());
        g_k2.LogInfo(msg);
    }
}

bool VkContext::TextureExists(const K2WString& filename, uint32_t flags) const {
    const std::wstring path = g_k2.ReadWString(filename);
    if (m_texArchive.ContainsTexture(path) || m_texArchive.ContainsTexture(path, "_rxgb")) return true;
    return g_k2.TextureAssetExists(filename, static_cast<int>(flags));
}

int32_t VkContext::EnsureSolidHelperTexture(int32_t& cachedId, ETextureFormat fmt, uint32_t rgba,
                                            const CVec4f& avg, const wchar_t* debugPath) {
    if (cachedId >= 0 && cachedId < static_cast<int32_t>(m_textures.size()) &&
        m_textures[cachedId].inUse && m_textures[cachedId].view != VK_NULL_HANDLE) {
        return cachedId;
    }
    const int32_t id = AcquireFreeTextureSlot(TEXTURE_2D, fmt);
    if (id >= 0) {
        if (UploadRawPixels(id, 1, 1, 1, false, VK_FORMAT_R8G8B8A8_UNORM, &rgba, sizeof(rgba), avg)) {
            m_textures[id].debugPath = debugPath ? debugPath : L"";
            m_textures[id].isFallback = false;
            cachedId = id;
            return id;
        }
        FreeTextureSlot(id);
    }
    return -1;
}

bool VkContext::RegisterNormalMapRxgb(int32_t slotId, CTextureAbiView* tex, const std::wstring& path) {
    if (!tex || slotId < 0 || slotId >= static_cast<int32_t>(m_textures.size())) return false;

    bool primaryUploaded = false;
    bool secondaryUploaded = false;
    int32_t specSlotId = -1;
    std::vector<uint8_t> specRgba;
    uint32_t specW = 0, specH = 0;

    DdsUploadData ddsRxgb{};
    if (m_texArchive.LoadTextureDds(path, tex->iTextureFlags, false, ddsRxgb, "_rxgb")) {
        primaryUploaded = UploadRawPixelsWithMips(
            slotId, ddsRxgb.width, ddsRxgb.height, ddsRxgb.layers, ddsRxgb.mipLevels, ddsRxgb.isCube,
            ddsRxgb.vkFormat, ddsRxgb.pixels.data(), ddsRxgb.pixels.size(),
            ddsRxgb.regions.data(), static_cast<uint32_t>(ddsRxgb.regions.size()), ddsRxgb.avgColor);
    }

    DdsUploadData ddsSpec{};
    if (m_texArchive.LoadTextureDds(path, tex->iTextureFlags, false, ddsSpec, "_s")) {
        specSlotId = AcquireFreeTextureSlot(TEXTURE_2D, TEXFMT_NORMALMAP_S);
        if (specSlotId >= 0) {
            m_textures[specSlotId].isFallback = false;
            m_textures[specSlotId].debugPath = path + L"#_s";
            if (UploadRawPixelsWithMips(
                    specSlotId, ddsSpec.width, ddsSpec.height, ddsSpec.layers, ddsSpec.mipLevels, ddsSpec.isCube,
                    ddsSpec.vkFormat, ddsSpec.pixels.data(), ddsSpec.pixels.size(),
                    ddsSpec.regions.data(), static_cast<uint32_t>(ddsSpec.regions.size()), ddsSpec.avgColor)) {
                secondaryUploaded = true;
            } else {
                FreeTextureSlot(specSlotId);
                specSlotId = -1;
            }
        }
    }

    if (!primaryUploaded || !secondaryUploaded) {
        CBitmapAbiView loaded{};
        if (g_k2.LoadBitmapFromK2(tex->sPath, &loaded, false)) {
            std::vector<uint8_t> rgba;
            CVec4f avg{};
            if (DecodeBitmapToRGBA8(loaded, rgba, avg)) {
                const uint32_t w = static_cast<uint32_t>(loaded.iWidth);
                const uint32_t h = static_cast<uint32_t>(loaded.iHeight);
                const size_t pxCount = static_cast<size_t>(w) * h;
                if (!primaryUploaded) {
                    std::vector<uint8_t> rxgb(pxCount * 4u);
                    for (size_t i = 0; i < pxCount; ++i) {
                        const uint8_t r = rgba[i * 4u + 0];
                        const uint8_t g = rgba[i * 4u + 1];
                        const uint8_t b = rgba[i * 4u + 2];
                        rxgb[i * 4u + 0] = 255u;
                        rxgb[i * 4u + 1] = g;
                        rxgb[i * 4u + 2] = b;
                        rxgb[i * 4u + 3] = r; // .agb => (R, G, B)
                    }
                    primaryUploaded = UploadRawPixels(
                        slotId, w, h, 1, false, VK_FORMAT_R8G8B8A8_UNORM,
                        rxgb.data(), rxgb.size(), {avg.x, avg.y, avg.z, 1.0f});
                }
                if (!secondaryUploaded && loaded.iBMPType == BITMAP_RGBA) {
                    specW = w;
                    specH = h;
                    specRgba.resize(pxCount * 4u);
                    for (size_t i = 0; i < pxCount; ++i) {
                        const uint8_t a = rgba[i * 4u + 3];
                        specRgba[i * 4u + 0] = 255u;
                        specRgba[i * 4u + 1] = a; // .g
                        specRgba[i * 4u + 2] = 255u;
                        specRgba[i * 4u + 3] = 255u;
                    }
                }
            }
            g_k2.FreeBitmapFromK2(&loaded);
        }
    }

    if (!secondaryUploaded && !specRgba.empty()) {
        specSlotId = AcquireFreeTextureSlot(TEXTURE_2D, TEXFMT_NORMALMAP_S);
        if (specSlotId >= 0) {
            m_textures[specSlotId].isFallback = false;
            m_textures[specSlotId].debugPath = path + L"#_s";
            if (UploadRawPixels(specSlotId, specW, specH, 1, false, VK_FORMAT_R8G8B8A8_UNORM,
                                specRgba.data(), specRgba.size(), {1.0f, 0.5f, 1.0f, 1.0f})) {
                secondaryUploaded = true;
            } else {
                FreeTextureSlot(specSlotId);
                specSlotId = -1;
            }
        }
    }

    if (secondaryUploaded && specSlotId >= 0) {
        m_textures[slotId].pairedSlotId = specSlotId;
        m_textures[slotId].ownsPairedSlot = true;
    } else {
        m_textures[slotId].pairedSlotId = EnsureSolidHelperTexture(
            m_flatBlackTexId, TEXFMT_NORMALMAP_S, 0xFF000000u, {0.0f, 0.0f, 0.0f, 1.0f}, L"$rxgb_s_black");
        m_textures[slotId].ownsPairedSlot = false;
    }
    tex->iIndex2 = m_textures[slotId].pairedSlotId;
    return primaryUploaded;
}

bool VkContext::TryUploadProceduralTexture(int32_t slotId, const std::wstring& path, bool isCube, bool isNormalMap) {
    if (isCube || path.empty() || path[0] != L'$') return false;

    std::wstring low = path;
    for (wchar_t& ch : low) {
        if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch + 32);
    }

    auto uploadSolid = [&](uint32_t rgba, const CVec4f& avg) {
        return UploadRawPixels(slotId, 1, 1, 1, false, VK_FORMAT_R8G8B8A8_UNORM, &rgba, sizeof(rgba), avg);
    };

    if (low == L"$white") return uploadSolid(0xFFFFFFFFu, {1.0f, 1.0f, 1.0f, 1.0f});
    if (low == L"$black") return uploadSolid(0xFF000000u, {0.0f, 0.0f, 0.0f, 1.0f});
    if (low == L"$invis") return uploadSolid(0x00000000u, {0.0f, 0.0f, 0.0f, 0.0f});
    if (low == L"$green") return uploadSolid(0xFF00FF00u, {0.0f, 1.0f, 0.0f, 1.0f});
    if (low == L"$flat" || low == L"$flat_matte" || low == L"$invis_n") {
        (void)isNormalMap;
        return uploadSolid(0x80FF80FFu, {0.5f, 0.5f, 1.0f, 1.0f});
    }

    if (low == L"$alphagrad") {
        std::vector<uint8_t> px(256u * 4u);
        for (uint32_t x = 0; x < 256u; ++x) {
            px[x * 4u + 0] = 255u;
            px[x * 4u + 1] = 255u;
            px[x * 4u + 2] = 255u;
            px[x * 4u + 3] = static_cast<uint8_t>(x);
        }
        return UploadRawPixels(slotId, 256u, 1u, 1u, false, VK_FORMAT_R8G8B8A8_UNORM,
                               px.data(), px.size(), {1.0f, 1.0f, 1.0f, 0.5f});
    }

    if (low == L"$glow") {
        constexpr uint32_t kSize = 16u;
        std::vector<uint8_t> px(kSize * kSize * 4u);
        for (uint32_t y = 0; y < kSize; ++y) {
            const float v = static_cast<float>(y) / static_cast<float>(kSize - 1u);
            const float dy = std::abs(v - 0.5f) * 2.0f;
            for (uint32_t x = 0; x < kSize; ++x) {
                const float u = static_cast<float>(x) / static_cast<float>(kSize - 1u);
                const float dx = std::abs(u - 0.5f) * 2.0f;
                const float dist = std::sqrt(dx * dx + dy * dy);
                const float t = std::clamp((1.0f - dist) * 0.75f, 0.0f, 1.0f);
                const uint8_t a = static_cast<uint8_t>(std::clamp(t * t * 255.0f + 0.5f, 0.0f, 255.0f));
                const size_t idx = (static_cast<size_t>(y) * kSize + x) * 4u;
                px[idx + 0] = 255u;
                px[idx + 1] = 255u;
                px[idx + 2] = 255u;
                px[idx + 3] = a;
            }
        }
        return UploadRawPixels(slotId, kSize, kSize, 1u, false, VK_FORMAT_R8G8B8A8_UNORM,
                               px.data(), px.size(), {1.0f, 1.0f, 1.0f, 0.25f});
    }

    if (low.find(L"checker") != std::wstring::npos) {
        constexpr uint32_t kSize = 16u;
        std::vector<uint8_t> px(kSize * kSize * 4u);
        uint8_t cr = 255u, cg = 255u, cb = 255u;
        if (low.find(L"red") != std::wstring::npos) { cg = 64u; cb = 64u; }
        else if (low.find(L"yellow") != std::wstring::npos) { cb = 64u; }
        else if (low.find(L"green") != std::wstring::npos) { cr = 64u; cb = 64u; }
        for (uint32_t y = 0; y < kSize; ++y) {
            for (uint32_t x = 0; x < kSize; ++x) {
                const bool odd = (((x >> 2) ^ (y >> 2)) & 1u) != 0;
                const size_t idx = (static_cast<size_t>(y) * kSize + x) * 4u;
                px[idx + 0] = odd ? cr : static_cast<uint8_t>(cr / 3u);
                px[idx + 1] = odd ? cg : static_cast<uint8_t>(cg / 3u);
                px[idx + 2] = odd ? cb : static_cast<uint8_t>(cb / 3u);
                px[idx + 3] = 255u;
            }
        }
        return UploadRawPixels(slotId, kSize, kSize, 1u, false, VK_FORMAT_R8G8B8A8_UNORM,
                               px.data(), px.size(), {0.75f, 0.75f, 0.75f, 1.0f});
    }

    return false;
}

int VkContext::RegisterTexture(CTextureAbiView* tex) {
    if (!tex) return -1;

    const std::wstring path = g_k2.ReadWString(tex->sPath);
    if (!tex->pBitmap && !path.empty() && path[0] != L'$') {
        auto it = m_texPathCache.find(path);
        if (it != m_texPathCache.end() && it->second >= 0 &&
            it->second < static_cast<int32_t>(m_textures.size()) && m_textures[it->second].inUse) {
            ++m_textures[it->second].refCount;
            tex->iIndex = it->second;
            tex->iIndex2 = m_textures[it->second].pairedSlotId;
            return it->second;
        }
    }

    const int32_t id = AcquireFreeTextureSlot(tex->eType, tex->eFormat);
    m_textures[id].isFallback = false;
    m_textures[id].debugPath = path;
    tex->iIndex2 = -1;
    bool uploaded = false;

    if (tex->pBitmap) {
        const auto* bmp = reinterpret_cast<const CBitmapAbiView*>(tex->pBitmap);
        uploaded = UploadBitmapFaces(id, bmp, 1, false);
    } else if (!path.empty() && path[0] == L'$') {
        const bool isNormal = (tex->eFormat == TEXFMT_NORMALMAP);
        uploaded = TryUploadProceduralTexture(id, path, tex->eType == TEXTURE_CUBE, isNormal);
        if (uploaded && isNormal) {
            m_textures[id].pairedSlotId = EnsureSolidHelperTexture(
                m_flatBlackTexId, TEXFMT_NORMALMAP_S, 0xFF000000u, {0.0f, 0.0f, 0.0f, 1.0f}, L"$rxgb_s_black");
            m_textures[id].ownsPairedSlot = false;
            tex->iIndex2 = m_textures[id].pairedSlotId;
        }
    } else if (!path.empty()) {
        if (tex->eFormat == TEXFMT_NORMALMAP && tex->eType == TEXTURE_2D) {
            uploaded = RegisterNormalMapRxgb(id, tex, path);
        } else {
            const bool monoAsAlpha = (tex->eFormat == TEXFMT_A8 || (tex->iTextureFlags & 0x20) != 0);
            DdsUploadData dds{};
            if (m_texArchive.LoadTextureDds(path, tex->iTextureFlags, monoAsAlpha, dds)) {
                uploaded = UploadRawPixelsWithMips(
                    id, dds.width, dds.height, dds.layers, dds.mipLevels, dds.isCube,
                    dds.vkFormat, dds.pixels.data(), dds.pixels.size(),
                    dds.regions.data(), static_cast<uint32_t>(dds.regions.size()), dds.avgColor, dds.depth);
            }
            if (!uploaded && tex->eType == TEXTURE_CUBE) {
                static constexpr const wchar_t* kCubeSuffixes[6] = {L"_posx", L"_negx", L"_posy", L"_negy", L"_posz", L"_negz"};
                CBitmapAbiView faces[6]{};
                bool allLoaded = true;
                for (int i = 0; i < 6; ++i) {
                    const std::wstring facePath = BuildCubeFacePath(path, kCubeSuffixes[i]);
                    K2WString k2Face{};
                    k2Face.capacity = 7;
                    g_k2.AssignWString(&k2Face, facePath.c_str());
                    if (!g_k2.LoadBitmapFromK2(k2Face, &faces[i], false)) {
                        allLoaded = false;
                    }
                    g_k2.FreeWString(&k2Face);
                    if (!allLoaded) break;
                }
                if (allLoaded) {
                    uploaded = UploadBitmapFaces(id, faces, 6, true);
                }
                for (int i = 0; i < 6; ++i) {
                    if (faces[i].pData) g_k2.FreeBitmapFromK2(&faces[i]);
                }
            } else if (!uploaded) {
                CBitmapAbiView loaded{};
                if (g_k2.LoadBitmapFromK2(tex->sPath, &loaded, monoAsAlpha)) {
                    uploaded = UploadBitmapFaces(id, &loaded, 1, false);
                    if (!uploaded) {
                        wchar_t buf[256]{};
                        ::swprintf_s(buf, L"UploadBitmapFaces failed (type=%d %dx%d size=%d): ",
                                     loaded.iBMPType, loaded.iWidth, loaded.iHeight, loaded.iSize);
                        std::wstring msg = buf;
                        msg += path;
                        g_k2.LogWarning(msg.c_str());
                    }
                    g_k2.FreeBitmapFromK2(&loaded);
                }
            }
        }
    }

    if (!uploaded) {
        m_textures[id].isFallback = true;
        static int s_fallbackWarnCount = 0;
        if (s_fallbackWarnCount < 150 && !path.empty() && path[0] != L'$') {
            ++s_fallbackWarnCount;
            std::wstring msg = L"RegisterTexture fallback solid: ";
            msg += path;
            g_k2.LogWarning(msg.c_str());
        }
        uint32_t solid = 0xffffffffu;
        CVec4f avg{1.0f, 1.0f, 1.0f, 1.0f};
        if (tex->eFormat == TEXFMT_NORMALMAP) {
            solid = 0x80FF80FFu;
            avg = {0.5f, 0.5f, 1.0f, 1.0f};
            if (m_textures[id].pairedSlotId < 0) {
                m_textures[id].pairedSlotId = EnsureSolidHelperTexture(
                    m_flatBlackTexId, TEXFMT_NORMALMAP_S, 0xFF000000u, {0.0f, 0.0f, 0.0f, 1.0f}, L"$rxgb_s_black");
                m_textures[id].ownsPairedSlot = false;
                tex->iIndex2 = m_textures[id].pairedSlotId;
            }
        } else if (path.find(L"invis") != std::wstring::npos || path.find(L"black") != std::wstring::npos) {
            solid = (path.find(L"invis") != std::wstring::npos) ? 0x00000000u : 0xff000000u;
            avg = (solid == 0u) ? CVec4f{0.0f, 0.0f, 0.0f, 0.0f} : CVec4f{0.0f, 0.0f, 0.0f, 1.0f};
        } else if (path == L"$flat" || path == L"$invis_n") {
            solid = 0x80FF80FFu;
            avg = {0.5f, 0.5f, 1.0f, 1.0f};
        }
        if (tex->eType == TEXTURE_CUBE) {
            uint32_t cubeData[6] = {solid, solid, solid, solid, solid, solid};
            UploadRawPixels(id, 1, 1, 6, true, VK_FORMAT_R8G8B8A8_UNORM, cubeData, sizeof(cubeData), avg);
        } else {
            UploadRawPixels(id, 1, 1, 1, false, VK_FORMAT_R8G8B8A8_UNORM, &solid, sizeof(solid), avg);
        }
    }

    if (!tex->pBitmap && !path.empty() && path[0] != L'$') {
        m_texPathCache[path] = id;
    }
    if (path.find(L"anims/") != std::wstring::npos && path.find(L"0000") != std::wstring::npos) {
        wchar_t msg[256]{};
        ::swprintf_s(msg, L"RegisterTexture anim frame0: id=%d uploaded=%d path='%ls'", id, uploaded ? 1 : 0, path.c_str());
        g_k2.LogInfo(msg);
    }
    tex->iIndex = id;
    return id;
}

void VkContext::Update2DTexture(CTextureAbiView* tex) {
    if (!tex || !tex->pBitmap || tex->iIndex < 0 || tex->iIndex >= static_cast<int32_t>(m_textures.size())) {
        return;
    }
    const auto* bmp = reinterpret_cast<const CBitmapAbiView*>(tex->pBitmap);
    UploadBitmapFaces(tex->iIndex, bmp, 1, false);
}

bool VkContext::IsFogOfWarShaderActive(const CCameraAbiView* cam) const noexcept {
    if (cam && (cam->iFlags & K2_CAM_NO_WORLD) != 0) return false;
    return (pWorld != nullptr) && (m_fowActive || m_fowClear < 0.999f);
}

void VkContext::UpdateFogofWar(const CBitmapAbiView* bmp) {
    if (!bmp || !bmp->pData || bmp->iWidth <= 0 || bmp->iHeight <= 0) return;
    const uint32_t w = static_cast<uint32_t>(bmp->iWidth);
    const uint32_t h = static_cast<uint32_t>(bmp->iHeight);
    const size_t pxCount = static_cast<size_t>(w) * h;
    if (bmp->iSize < static_cast<int32_t>(pxCount)) return;

    const uint32_t bpp = std::clamp(static_cast<uint32_t>(bmp->iSize) / static_cast<uint32_t>(pxCount), 1u, 4u);
    std::vector<uint8_t> nextAlpha(pxCount);
    if (bpp == 1u) {
        std::memcpy(nextAlpha.data(), bmp->pData, pxCount);
    } else {
        std::vector<uint8_t> rgba;
        CVec4f avg{1.0f, 1.0f, 1.0f, 1.0f};
        if (!DecodeBitmapToRGBA8(*bmp, rgba, avg) || rgba.size() < pxCount * 4u) return;
        const size_t chOff = (bmp->iBMPType == BITMAP_GRAYSCALE) ? 0u : 3u;
        for (size_t i = 0; i < pxCount; ++i) {
            nextAlpha[i] = rgba[i * 4u + chOff];
        }
    }

    uint8_t minA = 255u, maxA = 0u;
    for (uint8_t a : nextAlpha) {
        if (a < minA) minA = a;
        if (a > maxA) maxA = a;
    }

    if (m_fowMapW == w && m_fowMapH == h && m_fowCurrAlpha.size() == pxCount) {
        m_fowPrevAlpha = std::move(m_fowCurrAlpha);
    } else {
        m_fowPrevAlpha = nextAlpha;
    }
    m_fowCurrAlpha = std::move(nextAlpha);
    m_fowMapW = w;
    m_fowMapH = h;
    m_fowHasMap = true;
    ++m_fowGeneration;

    static int s_updateLogCount = 0;
    if (s_updateLogCount < 4) {
        ++s_updateLogCount;
        wchar_t msg[256]{};
        ::swprintf_s(msg, L"UpdateFogofWar #%d: %ux%u type=%d bpp=%u size=%d alpha=[%u..%u] gen=%llu frameActive=%d",
                     s_updateLogCount, w, h, bmp->iBMPType, bpp, bmp->iSize, minA, maxA,
                     static_cast<unsigned long long>(m_fowGeneration), m_frameActive ? 1 : 0);
        g_k2.LogInfo(msg);
    }

    if (m_fowTexIndex < 0) {
        const bool blurFow = g_k2.GetNamedCvarBool(L"vid_fogofwarmapBlur", true);
        UploadFogofWarMap(blurFow, 1.0f);
    }
}

void VkContext::UploadFogofWarMap(bool blurFow, float clampedLerp) {
    if (!m_fowHasMap || m_fowMapW == 0 || m_fowMapH == 0) return;
    if (m_fowTexIndex < 0) {
        m_fowTexIndex = AcquireFreeTextureSlot(TEXTURE_2D, TEXFMT_A8R8G8B8);
    }
    const size_t rawCount = static_cast<size_t>(m_fowMapW) * m_fowMapH;
    if (m_fowCurrAlpha.size() != rawCount) return;

    std::vector<uint8_t> base(rawCount);
    const bool hasPrev = (m_fowPrevAlpha.size() == rawCount);
    const int32_t tFixed = static_cast<int32_t>(std::lround(clampedLerp * 256.0f));
    for (size_t i = 0; i < rawCount; ++i) {
        const int32_t c = static_cast<int32_t>(m_fowCurrAlpha[i]);
        const int32_t p = hasPrev ? static_cast<int32_t>(m_fowPrevAlpha[i]) : c;
        const int32_t a = p + (((c - p) * tFixed + 128) >> 8);
        base[i] = static_cast<uint8_t>(std::clamp(a, 0, 255));
    }

    uint32_t outW = m_fowMapW;
    uint32_t outH = m_fowMapH;
    const std::vector<uint8_t>* finalAlpha = &base;
    std::vector<uint8_t> smoothA;
    std::vector<uint8_t> smoothB;

    if (blurFow && m_fowMapW > 1u && m_fowMapH > 1u && m_fowMapW <= 1024u && m_fowMapH <= 1024u) {
        outW = m_fowMapW * 2u;
        outH = m_fowMapH * 2u;
        const int32_t rw = static_cast<int32_t>(m_fowMapW);
        const int32_t rh = static_cast<int32_t>(m_fowMapH);
        const int32_t ow = static_cast<int32_t>(outW);
        const int32_t oh = static_cast<int32_t>(outH);
        smoothA.resize(static_cast<size_t>(ow) * static_cast<size_t>(oh));
        smoothB.resize(smoothA.size());

        // Separable center-aligned 2x bilinear upsample (sx = x*0.5 - 0.25) -> zero spatial shift.
        for (int32_t y = 0; y < rh; ++y) {
            const uint8_t* srcRow = base.data() + static_cast<size_t>(y) * m_fowMapW;
            uint8_t* dstRow = smoothB.data() + static_cast<size_t>(y) * outW;
            for (int32_t x = 0; x < ow; ++x) {
                const int32_t x0 = std::clamp((x - 1) >> 1, 0, rw - 1);
                const int32_t x1 = std::clamp((x + 1) >> 1, 0, rw - 1);
                const int32_t w0 = (x & 1) ? 3 : 1;
                const int32_t w1 = 4 - w0;
                dstRow[x] = static_cast<uint8_t>((srcRow[x0] * w0 + srcRow[x1] * w1 + 2) >> 2);
            }
        }
        for (int32_t y = 0; y < oh; ++y) {
            const int32_t y0 = std::clamp((y - 1) >> 1, 0, rh - 1);
            const int32_t y1 = std::clamp((y + 1) >> 1, 0, rh - 1);
            const int32_t w0 = (y & 1) ? 3 : 1;
            const int32_t w1 = 4 - w0;
            const uint8_t* r0 = smoothB.data() + static_cast<size_t>(y0) * outW;
            const uint8_t* r1 = smoothB.data() + static_cast<size_t>(y1) * outW;
            uint8_t* dstRow = smoothA.data() + static_cast<size_t>(y) * outW;
            for (int32_t x = 0; x < ow; ++x) {
                dstRow[x] = static_cast<uint8_t>((r0[x] * w0 + r1[x] * w1 + 2) >> 2);
            }
        }

        // Four separable [1, 2, 1]/4 binomial passes to match D3D9 smooth fog edge falloff.
        for (int pass = 0; pass < 4; ++pass) {
            for (int32_t y = 0; y < oh; ++y) {
                const uint8_t* srcRow = smoothA.data() + static_cast<size_t>(y) * outW;
                uint8_t* dstRow = smoothB.data() + static_cast<size_t>(y) * outW;
                dstRow[0] = static_cast<uint8_t>((srcRow[0] * 3 + srcRow[1] + 2) >> 2);
                for (int32_t x = 1; x + 1 < ow; ++x) {
                    dstRow[x] = static_cast<uint8_t>((srcRow[x - 1] + srcRow[x] * 2 + srcRow[x + 1] + 2) >> 2);
                }
                dstRow[ow - 1] = static_cast<uint8_t>((srcRow[ow - 2] + srcRow[ow - 1] * 3 + 2) >> 2);
            }
            for (int32_t y = 0; y < oh; ++y) {
                const uint8_t* rUp = smoothB.data() + static_cast<size_t>(std::max(0, y - 1)) * outW;
                const uint8_t* rMd = smoothB.data() + static_cast<size_t>(y) * outW;
                const uint8_t* rDn = smoothB.data() + static_cast<size_t>(std::min(oh - 1, y + 1)) * outW;
                uint8_t* dstRow = smoothA.data() + static_cast<size_t>(y) * outW;
                for (int32_t x = 0; x < ow; ++x) {
                    dstRow[x] = static_cast<uint8_t>((rUp[x] + rMd[x] * 2 + rDn[x] + 2) >> 2);
                }
            }
        }
        finalAlpha = &smoothA;
    }

    const size_t outCount = static_cast<size_t>(outW) * outH;
    std::vector<uint8_t> rgba(outCount * 4u, 255u);
    uint8_t outMin = 255u, outMax = 0u;
    for (size_t i = 0; i < outCount; ++i) {
        const uint8_t a = (*finalAlpha)[i];
        if (a < outMin) outMin = a;
        if (a > outMax) outMax = a;
        rgba[i * 4u + 3u] = a;
    }
    const bool ok = UploadRawPixels(m_fowTexIndex, outW, outH, 1u, false, VK_FORMAT_R8G8B8A8_UNORM,
                                    rgba.data(), rgba.size(), {1.0f, 1.0f, 1.0f, 1.0f});
    m_fowUploadedTex = ok;
    m_fowUploadedBlur = blurFow;
    m_fowUploadedGen = m_fowGeneration;
    m_fowUploadedLerp = clampedLerp;

    static int s_uploadLogCount = 0;
    if (s_uploadLogCount < 6) {
        ++s_uploadLogCount;
        const uint64_t vg = (m_fowTexIndex >= 0 && m_fowTexIndex < static_cast<int32_t>(m_textures.size()))
            ? m_textures[m_fowTexIndex].viewGen : 0u;
        wchar_t msg[256]{};
        ::swprintf_s(msg, L"UploadFogofWarMap #%d: ok=%d slot=%d vgen=%llu raw=%ux%u out=%ux%u blur=%d lerp=%.3f outA=[%u..%u] frameActive=%d",
                     s_uploadLogCount, ok ? 1 : 0, m_fowTexIndex, static_cast<unsigned long long>(vg),
                     m_fowMapW, m_fowMapH, outW, outH, blurFow ? 1 : 0, clampedLerp, outMin, outMax, m_frameActive ? 1 : 0);
        g_k2.LogInfo(msg);
    }
}

void VkContext::RenderFogofWar(float fClear, bool bTexture, float fLerp) {
    m_fowClear = std::clamp(fClear, 0.0f, 1.0f);
    const float clampedLerp = std::clamp(fLerp, 0.0f, 1.0f);
    const bool blurFow = g_k2.GetNamedCvarBool(L"vid_fogofwarmapBlur", true);
    m_fowActive = bTexture && m_fowHasMap && m_fowMapW > 0 && m_fowMapH > 0;

    if (!m_fowActive) {
        const bool dirtyClear = (m_fowTexIndex < 0) || m_fowUploadedTex ||
                                (std::fabs(m_fowClear - m_fowUploadedClear) > 1e-3f);
        if (!dirtyClear) return;

        if (m_fowTexIndex < 0) {
            m_fowTexIndex = AcquireFreeTextureSlot(TEXTURE_2D, TEXFMT_A8R8G8B8);
        }
        const uint32_t scale = blurFow ? 2u : 1u;
        const uint32_t w = m_fowHasMap ? (m_fowMapW * scale) : 1u;
        const uint32_t h = m_fowHasMap ? (m_fowMapH * scale) : 1u;
        const uint8_t aByte = static_cast<uint8_t>(std::clamp(std::lround(m_fowClear * 255.0f), 0l, 255l));
        const size_t pxCount = static_cast<size_t>(w) * h;
        std::vector<uint8_t> rgba(pxCount * 4u, 255u);
        for (size_t i = 0; i < pxCount; ++i) {
            rgba[i * 4u + 3u] = aByte;
        }
        UploadRawPixels(m_fowTexIndex, w, h, 1u, false, VK_FORMAT_R8G8B8A8_UNORM,
                        rgba.data(), rgba.size(), {1.0f, 1.0f, 1.0f, m_fowClear});
        m_fowUploadedTex = false;
        m_fowUploadedBlur = blurFow;
        m_fowUploadedClear = m_fowClear;

        static int s_clearLogCount = 0;
        if (s_clearLogCount < 4) {
            ++s_clearLogCount;
            const uint64_t vg = (m_fowTexIndex >= 0 && m_fowTexIndex < static_cast<int32_t>(m_textures.size()))
                ? m_textures[m_fowTexIndex].viewGen : 0u;
            wchar_t msg[256]{};
            ::swprintf_s(msg, L"RenderFogofWar clear #%d: fClear=%.3f bTex=%d hasMap=%d %ux%u slot=%d vgen=%llu frameActive=%d",
                         s_clearLogCount, m_fowClear, bTexture ? 1 : 0, m_fowHasMap ? 1 : 0,
                         w, h, m_fowTexIndex, static_cast<unsigned long long>(vg), m_frameActive ? 1 : 0);
            g_k2.LogInfo(msg);
        }
        return;
    }

    const bool dirtyMap = (m_fowTexIndex < 0) || !m_fowUploadedTex ||
                          (m_fowUploadedBlur != blurFow) ||
                          (m_fowUploadedGen != m_fowGeneration) ||
                          (std::fabs(clampedLerp - m_fowUploadedLerp) > (1.0f / 255.0f));
    if (!dirtyMap) return;

    UploadFogofWarMap(blurFow, clampedLerp);
}

CVec4f VkContext::GetTextureColor(const CTextureAbiView* tex) const {
    if (!tex) return CVec4f{1.0f, 1.0f, 1.0f, 1.0f};
    if (tex->iIndex >= 0 && tex->iIndex < static_cast<int32_t>(m_textures.size())) {
        return m_textures[tex->iIndex].avgColor;
    }
    if (tex->pBitmap) {
        std::vector<uint8_t> tmp;
        CVec4f avg{1.0f, 1.0f, 1.0f, 1.0f};
        if (DecodeBitmapToRGBA8(*reinterpret_cast<const CBitmapAbiView*>(tex->pBitmap), tmp, avg)) {
            return avg;
        }
    }
    return CVec4f{1.0f, 1.0f, 1.0f, 1.0f};
}

void VkContext::FreeTextureSlot(int32_t idx) {
    if (idx < 0 || idx >= static_cast<int32_t>(m_textures.size())) return;
    auto& s = m_textures[idx];
    if (!s.inUse) return;
    if (s.refCount > 1) {
        --s.refCount;
        return;
    }
    if (!s.debugPath.empty()) {
        auto it = m_texPathCache.find(s.debugPath);
        if (it != m_texPathCache.end() && it->second == idx) {
            m_texPathCache.erase(it);
        }
    }
    if (m_graphicsQueue != VK_NULL_HANDLE) {
        ::vkQueueWaitIdle(m_graphicsQueue);
    }
    const int32_t pairedToFree = s.ownsPairedSlot ? s.pairedSlotId : -1;
    s.pairedSlotId = -1;
    s.ownsPairedSlot = false;
    DestroyTextureSlotResources(s);
    s.inUse = false;
    s.isFallback = false;
    s.refCount = 0;
    s.width = 0;
    s.height = 0;
    s.sizeBytes = 0;
    s.isRenderTarget = false;
    s.debugPath.clear();
    UpdateSlotDescriptor(s);
    m_freeTexSlots.push_back(idx);
    if (pairedToFree >= 0) {
        FreeTextureSlot(pairedToFree);
    }
}

bool VkContext::CreateRenderTarget(CDynamicTexture* rt, uint32_t w, uint32_t h) {
    auto* view = reinterpret_cast<CTextureAbiView*>(rt);
    if (!view || view->eType != TEXTURE_DYNAMIC_RT || view->iIndex != -1) return false;

    const int32_t id = AcquireFreeTextureSlot(view->eType, view->eFormat);
    auto& s = m_textures[id];
    s.width = std::max(2u, w);
    s.height = std::max(2u, h);
    s.depth = 1;
    s.layers = 1;
    s.isRenderTarget = true;

    if (m_device != VK_NULL_HANDLE) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = ToVkFormat(view->eFormat);
        ici.extent = {s.width, s.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (::vkCreateImage(m_device, &ici, nullptr, &s.image) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            ::vkGetImageMemoryRequirements(m_device, s.image, &req);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (::vkAllocateMemory(m_device, &mai, nullptr, &s.memory) == VK_SUCCESS) {
                ::vkBindImageMemory(m_device, s.image, s.memory, 0);
                VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                ivci.image = s.image;
                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivci.format = ici.format;
                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ::vkCreateImageView(m_device, &ivci, nullptr, &s.view);
                if (s.view != VK_NULL_HANDLE) ++s.viewGen;
                SubmitImmediate([&](VkCommandBuffer cmd) {
                    TransitionImageLayout(cmd, s.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                });
            }
        }
        UpdateSlotDescriptor(s);
    }

    view->iIndex = id;
    view->pRenderTarget = reinterpret_cast<void*>(s.view);
    return true;
}

bool VkContext::ResizeRenderTarget(CDynamicTexture* rt, uint32_t w, uint32_t h) {
    auto* view = reinterpret_cast<CTextureAbiView*>(rt);
    if (!view || view->eType != TEXTURE_DYNAMIC_RT || view->iIndex < 0) return false;
    FreeTextureSlot(view->iIndex);
    view->iIndex = -1;
    view->pRenderTarget = nullptr;
    return CreateRenderTarget(rt, w, h);
}

bool VkContext::SetRenderTarget(const CDynamicTexture* rt) {
    m_boundRT = rt;
    return rt != nullptr;
}

bool VkContext::RestoreRenderTarget() {
    m_boundRT = nullptr;
    return true;
}

void VkContext::GetTextureInfo(const CTextureAbiView* tex, STextureInfo* info) const {
    if (!info) return;
    *info = {};
    if (!tex || tex->iIndex < 0 || tex->iIndex >= static_cast<int32_t>(m_textures.size())) return;
    const auto& s = m_textures[tex->iIndex];
    info->uiWidth = s.width;
    info->uiHeight = s.height;
    info->uiDepth = s.depth;
    info->uiSizeBytes = s.sizeBytes;
}

bool VkContext::CreateStaticBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                                   VkBuffer& outBuf, VkDeviceMemory& outMem) const {
    outBuf = VK_NULL_HANDLE;
    outMem = VK_NULL_HANDLE;
    if (m_device == VK_NULL_HANDLE || !data || size == 0) return false;

    VkBuffer stg = VK_NULL_HANDLE;
    VkDeviceMemory stgMem = VK_NULL_HANDLE;
    const bool ok = CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 stg, stgMem) &&
                    CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 outBuf, outMem);
    if (ok) {
        void* p = nullptr;
        ::vkMapMemory(m_device, stgMem, 0, size, 0, &p);
        std::memcpy(p, data, static_cast<size_t>(size));
        ::vkUnmapMemory(m_device, stgMem);
        SubmitImmediate([&](VkCommandBuffer cmd) {
            VkBufferCopy copy{0, 0, size};
            ::vkCmdCopyBuffer(cmd, stg, outBuf, 1, &copy);
        });
    } else {
        if (outBuf != VK_NULL_HANDLE) { ::vkDestroyBuffer(m_device, outBuf, nullptr); outBuf = VK_NULL_HANDLE; }
        if (outMem != VK_NULL_HANDLE) { ::vkFreeMemory(m_device, outMem, nullptr); outMem = VK_NULL_HANDLE; }
    }
    if (stg != VK_NULL_HANDLE) ::vkDestroyBuffer(m_device, stg, nullptr);
    if (stgMem != VK_NULL_HANDLE) ::vkFreeMemory(m_device, stgMem, nullptr);
    return ok;
}

bool VkContext::CreateOrUpdateRawTexture2D(int32_t& slotId, uint32_t w, uint32_t h,
                                           ETextureFormat fmt, VkFormat vkFmt,
                                           const void* data, size_t byteSize,
                                           const CVec4f& avg, const wchar_t* debugPath) {
    if (slotId >= 0) {
        if (m_device != VK_NULL_HANDLE) ::vkDeviceWaitIdle(m_device);
        FreeTextureSlot(slotId);
        slotId = -1;
    }
    slotId = AcquireFreeTextureSlot(TEXTURE_2D, fmt);
    if (!UploadRawPixels(slotId, w, h, 1u, false, vkFmt, data, byteSize, avg)) {
        FreeTextureSlot(slotId);
        slotId = -1;
        return false;
    }
    if (debugPath) m_textures[slotId].debugPath = debugPath;
    return true;
}

void VkContext::OnWorldNotify(int msg, int p1, int p2, int p3, void* pData) {
    switch (msg) {
    case 1: // VID_NOTIFY_NEW_WORLD
        m_terrain.RebuildWorld(static_cast<CWorld*>(pData));
        break;
    case 2: // vertex color
        if (p3) m_terrain.FlagTerrainAllDirty(TERRAIN_DIRTY_COLOR | TERRAIN_DIRTY_NORMAL);
        else m_terrain.FlagTerrainDirty(p1, p2, TERRAIN_DIRTY_COLOR);
        break;
    case 3: // heightmap
        if (p3) m_terrain.FlagTerrainAllDirty(TERRAIN_DIRTY_HEIGHT);
        else m_terrain.FlagTerrainDirty(p1, p2, TERRAIN_DIRTY_HEIGHT);
        break;
    case 4: // tile split / vis
        if (p3) m_terrain.FlagTerrainAllDirty(TERRAIN_DIRTY_TILES);
        else m_terrain.FlagTerrainTileSplitDirty(p1, p2);
        break;
    case 5: // normals / tangents
        if (p3) m_terrain.FlagTerrainAllDirty(TERRAIN_DIRTY_NORMAL);
        else m_terrain.FlagTerrainDirty(p1, p2, TERRAIN_DIRTY_NORMAL);
        break;
    case 6: // material / textures
        if (p3) m_terrain.FlagTerrainAllDirty(TERRAIN_DIRTY_TEX | TERRAIN_DIRTY_TILES);
        else m_terrain.FlagTerrainDirty(p1, p2, TERRAIN_DIRTY_TEX);
        break;
    case 7: // alphamap
        if (p3) m_terrain.FlagTerrainAllDirty(TERRAIN_DIRTY_ALPHA);
        else m_terrain.FlagTerrainAlphaDirty(p1, p2);
        break;
    case 8: // VID_NOTIFY_WORLD_DESTROYED
        m_terrain.DestroyWorld();
        break;
    case 9:
    case 10:
    case 11:
        if (p3) m_terrain.FlagFoliageAllDirty();
        else m_terrain.FlagFoliageDirty(p1, p2);
        break;
    case 18: // cliffs
        if (p3) m_terrain.RebuildCliffs();
        else m_terrain.FlagTerrainDirty(p1, p2, TERRAIN_DIRTY_CLIFFS);
        break;
    case 20: // water tiles/heights
        if (p3) m_terrain.FlagWaterAllDirty();
        else m_terrain.FlagWaterDirty(p1, p2);
        break;
    case 21: // water flowmap
        m_terrain.UpdateWaterFlowmap(0, 0, 0, 0);
        break;
    case 22: // destroy cliffs
        m_terrain.DestroyCliffs();
        break;
    default:
        break;
    }
}

} // namespace hon_vk
