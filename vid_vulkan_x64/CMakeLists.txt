cmake_minimum_required(VERSION 3.22)
project(vid_vulkan_x64 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)

add_library(vid_vulkan_x64 SHARED
    src/dllmain.cpp
    src/k2_bridge.cpp
    src/vk_context.cpp
    src/vk_terrain.cpp
    src/vk_shader_compiler.cpp
    src/vk_texture_archive.cpp
    src/vk_driver.cpp
    vid_vulkan_x64.def
)

target_include_directories(vid_vulkan_x64 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(vid_vulkan_x64 PRIVATE
    UNICODE
    _UNICODE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
)

if(MSVC)
    target_compile_options(vid_vulkan_x64 PRIVATE /W4 /EHsc /permissive-)
endif()

target_link_libraries(vid_vulkan_x64 PRIVATE
    Vulkan::Vulkan
    user32
    gdi32
)

if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/k2_x64.def")
    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/k2_x64.lib"
        COMMAND lib.exe /NOLOGO /MACHINE:X64 "/DEF:${CMAKE_CURRENT_SOURCE_DIR}/k2_x64.def" "/OUT:${CMAKE_CURRENT_BINARY_DIR}/k2_x64.lib"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/k2_x64.def"
        COMMENT "Generating k2_x64.lib import library from k2_x64.dll exports"
    )
    add_custom_target(k2_x64_implib ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/k2_x64.lib")
endif()
