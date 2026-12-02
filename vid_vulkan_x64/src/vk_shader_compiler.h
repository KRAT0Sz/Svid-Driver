#pragma once

#include <vulkan/vulkan.h>
#include "sviddriver_x64.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hon_vk {

enum class ShaderUniformKind : uint8_t {
    Unknown = 0,
    WorldViewProj,
    WorldViewOffset,
    WorldView,
    ViewProj,
    World,
    View,
    Proj,
    FowProj,
    SceneProj,
    SceneVec,
    WorldRotate,
    WorldInverseRotate,
    WorldViewRotate,
    Time,
    ViewUp,
    SunPositionWorld,
    SunPositionView,
    Ambient,
    SunColor,
    DiffuseColor,
    ObjectColor,
    Color,
    Spec,
    SpecularLevel,
    TeamColor,
    Reflect,
    ReflectScale,
    ReflectColor,
    ReflectFresnel,
    GlowBrightness,
    Speed,
    Delay,
    TexRotate,
    RimAlpha,
    CameraPosition,
    CameraPositionWorld,
    CameraForward,
    CameraRight,
    CameraUp,
    Bones,
};

struct ShaderUniformField {
    std::string       name;
    uint32_t          offset = 0;
    uint32_t          size = 0;
    ShaderUniformKind kind = ShaderUniformKind::Unknown;
    bool              skipMaterialQuery = false;
};

struct ShaderSamplerBinding {
    std::string name;
    uint32_t    set = 1;
    uint32_t    binding = 0;
    uint8_t     dim = 1; // 1=2D, 2=3D, 3=Cube
};

struct ShaderInputAttr {
    uint32_t    location = 0;
    std::string semantic;
};

struct VkCompiledShader {
    int32_t       id = -1;
    bool          isPixel = false;
    std::wstring  path;
    int32_t       flags = 0;
    VkShaderModule module = VK_NULL_HANDLE;
    std::vector<uint32_t> spirv;
    uint32_t      globalsSize = 0;
    uint32_t      clearBytes = 0;
    uint32_t      bonesOffset = 0;
    bool          hasBones = false;
    uint32_t      globalsBinding = 0;
    std::vector<ShaderUniformField>   uniforms;
    std::vector<ShaderSamplerBinding> samplers;
    std::vector<ShaderInputAttr>      inputs;
};

struct CompiledShaderPair {
    int32_t vsIndex = -1;
    int32_t psIndex = -1;
};

class VkShaderCompiler {
public:
    bool Init(VkDevice device, const std::wstring& primaryShaderRoot);
    void Shutdown();

    bool CompileHoNShaderToSpirv(const std::wstring& shaderPath, bool isPixel,
                                 std::vector<uint32_t>& outSpirv,
                                 const std::vector<std::wstring>& extraDefines = {},
                                 bool quiet = false) const;
    bool CompileHlslToSpirv(const std::string& hlslSource, const wchar_t* targetProfile,
                            const wchar_t* entryPoint, bool shiftPSGlobals,
                            std::vector<uint32_t>& outSpirv,
                            const std::vector<std::wstring>& extraDefines = {},
                            bool quiet = false) const;

    int32_t RegisterShader(const CShaderAbiView* shader, bool isPixel);
    int32_t CompileBuiltinOrFile(const std::wstring& relPath, bool isPixel);
    int32_t CompileBuiltinOrFileWithDefines(const std::wstring& relPath, bool isPixel,
                                            const std::wstring& cacheSuffix,
                                            const std::vector<std::wstring>& extraDefines,
                                            bool quiet = false);
    void    UnregisterShader(int32_t idx, bool isPixel);
    void    LinkPair(int32_t vsIdx, int32_t psIdx);

    const VkCompiledShader* GetShaderSlot(int32_t idx, bool isPixel) const;
    static void ReflectSpirv(const std::vector<uint32_t>& spirv, VkCompiledShader& outMeta);

private:
    bool FindShaderFile(const std::wstring& shaderRelPath, bool isPixel, std::wstring& outFullPath, std::wstring& outRoot) const;
    bool ExpandIncludes(const std::wstring& filePath, const std::wstring& rootDir, std::string& outSource, int depth) const;
    static std::string NormalizeSm3ToSpirvHlsl(const std::string& expandedSrc, bool isPixel);

    VkDevice     m_device = VK_NULL_HANDLE;
    HMODULE      m_hDxc = nullptr;
    std::vector<std::wstring> m_searchRoots;

    std::vector<VkCompiledShader>              m_vsShaders;
    std::vector<VkCompiledShader>              m_psShaders;
    std::unordered_map<std::wstring, int32_t>  m_vsCache;
    std::unordered_map<std::wstring, int32_t>  m_psCache;
    std::vector<CompiledShaderPair>            m_pairs;
};

} // namespace hon_vk
