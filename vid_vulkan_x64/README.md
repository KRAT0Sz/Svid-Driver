# vid_vulkan_x64

Vulkan x64 `SVidDriver` implementation for Heroes of Newerth (`k2_x64.dll`).

## Requirements

- Windows x64
- Visual Studio 2022 (MSVC x64 toolset)
- CMake >= 3.22 and Ninja
- Vulkan SDK (`Vulkan::Vulkan` at build time; `dxcompiler.dll` at runtime for HLSL-to-SPIR-V compilation)

## Build

From an x64 Native Tools Command Prompt for VS 2022:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This builds `build/vid_vulkan_x64.dll` and generates `build/k2_x64.lib` from `k2_x64.def`.

## Usage

Copy `vid_vulkan_x64.dll` next to `hon_x64.exe` and launch with:

```text
hon_x64.exe -vid vid_vulkan
```

Or set `host_vidDriver "vid_vulkan"` in `startup.cfg`.

## Layout

- `include/sviddriver_x64.h`: `SVidDriver` vtable (`0x200` bytes, 60 function slots) and K2 ABI structs (`K2WString`, `K2Vector`, `SVidMode`, `SAAMode`, `STextureInfo`)
- `include/k2_bridge.h`, `src/k2_bridge.cpp`: runtime imports from `k2_x64.dll` (allocator, logging, cvars, models, materials, cameras)
- `src/vk_driver.cpp`, `vid_vulkan_x64.def`: `InitAPIs` export and `SVidDriver` entrypoints
- `src/vk_context.h`, `src/vk_context.cpp`: Vulkan device/swapchain, display mode switching, 2D UI, and 3D scene/mesh/effect rendering
- `src/vk_shader_compiler.h`, `src/vk_shader_compiler.cpp`, `src/vk_builtin_shaders.h`: `.shader`/`.node` loader, HLSL-to-SPIR-V compiler (`dxcompiler.dll`), and embedded shaders
- `src/vk_texture_archive.h`, `src/vk_texture_archive.cpp`: texture archive reader and DDS parser (2D, cubemap, and 3D volume textures)
- `k2_x64.def`: `k2_x64.dll` export definitions
