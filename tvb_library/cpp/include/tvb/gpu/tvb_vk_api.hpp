#pragma once
/// @file tvb_vk_api.hpp
/// @brief Self-contained Vulkan 1.1 compute ABI and dynamic loader (`VK_NO_PROTOTYPES`).
///
/// Zero compile-time or link-time dependency on `vulkan-headers` or `libvulkan`.
/// All Vulkan typedefs, handles, enums, structs, constants, and `PFN_vk*` types
/// live exclusively inside `namespace tvb::sweep_vk` to preserve ODR/LTO safety.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(__EMSCRIPTEN__)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
// Defend against Windows SDK macros colliding with TVB IR enum identifiers.
#ifdef ABSOLUTE
#undef ABSOLUTE
#endif
#ifdef DIFFERENCE
#undef DIFFERENCE
#endif
#ifdef RELATIVE
#undef RELATIVE
#endif
#ifdef MemoryBarrier
#undef MemoryBarrier
#endif
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#else
#include <dlfcn.h>
#endif
#endif

#if defined(_WIN32) && !defined(_WIN64)
#define TVB_SWEEP_VK_PTR __stdcall
#else
#define TVB_SWEEP_VK_PTR
#endif

namespace tvb::sweep_vk {

// ---------------------------------------------------------------------------
// Vulkan 1.1 fundamental types & handles (strict ABI match)
// ---------------------------------------------------------------------------

using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkFlags = uint32_t;
using VkSampleMask = uint32_t;

using VkInstanceCreateFlags = VkFlags;
using VkDeviceCreateFlags = VkFlags;
using VkDeviceQueueCreateFlags = VkFlags;
using VkQueueFlags = VkFlags;
using VkMemoryPropertyFlags = VkFlags;
using VkMemoryHeapFlags = VkFlags;
using VkBufferCreateFlags = VkFlags;
using VkBufferUsageFlags = VkFlags;
using VkShaderModuleCreateFlags = VkFlags;
using VkShaderStageFlags = VkFlags;
using VkDescriptorSetLayoutCreateFlags = VkFlags;
using VkPipelineLayoutCreateFlags = VkFlags;
using VkPipelineShaderStageCreateFlags = VkFlags;
using VkPipelineCreateFlags = VkFlags;
using VkDescriptorPoolCreateFlags = VkFlags;
using VkCommandPoolCreateFlags = VkFlags;
using VkCommandBufferUsageFlags = VkFlags;
using VkCommandBufferResetFlags = VkFlags;
using VkAccessFlags = VkFlags;
using VkPipelineStageFlags = VkFlags;
using VkDependencyFlags = VkFlags;
using VkFenceCreateFlags = VkFlags;
using VkMemoryMapFlags = VkFlags;
using VkSubgroupFeatureFlags = VkFlags;
using VkQueryControlFlags = VkFlags;
using VkQueryPipelineStatisticFlags = VkFlags;

using VkInstance = struct VkInstance_T *;
using VkPhysicalDevice = struct VkPhysicalDevice_T *;
using VkDevice = struct VkDevice_T *;
using VkQueue = struct VkQueue_T *;
using VkCommandBuffer = struct VkCommandBuffer_T *;

#if defined(__LP64__) || defined(_WIN64) || \
    (defined(__x86_64__) && !defined(__ILP32__)) || defined(__aarch64__)
using VkDeviceMemory = struct VkDeviceMemory_T *;
using VkBuffer = struct VkBuffer_T *;
using VkBufferView = struct VkBufferView_T *;
using VkShaderModule = struct VkShaderModule_T *;
using VkDescriptorSetLayout = struct VkDescriptorSetLayout_T *;
using VkPipelineLayout = struct VkPipelineLayout_T *;
using VkPipeline = struct VkPipeline_T *;
using VkPipelineCache = struct VkPipelineCache_T *;
using VkDescriptorPool = struct VkDescriptorPool_T *;
using VkDescriptorSet = struct VkDescriptorSet_T *;
using VkCommandPool = struct VkCommandPool_T *;
using VkFence = struct VkFence_T *;
using VkSemaphore = struct VkSemaphore_T *;
using VkSampler = struct VkSampler_T *;
#else
using VkDeviceMemory = uint64_t;
using VkBuffer = uint64_t;
using VkBufferView = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkPipelineCache = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using VkSemaphore = uint64_t;
using VkSampler = uint64_t;
#endif

#if defined(__LP64__) || defined(_WIN64) || \
    (defined(__x86_64__) && !defined(__ILP32__)) || defined(__aarch64__)
constexpr std::nullptr_t kNullHandle = nullptr;
#else
constexpr uint64_t kNullHandle = 0ull;
#endif

constexpr uint32_t make_api_version(uint32_t variant, uint32_t major,
                                    uint32_t minor, uint32_t patch) {
  return (variant << 29u) | (major << 22u) | (minor << 12u) | patch;
}

constexpr uint32_t kApiVersion10 = make_api_version(0u, 1u, 0u, 0u);
constexpr uint32_t kApiVersion11 = make_api_version(0u, 1u, 1u, 0u);
constexpr uint64_t kWholeSize = ~uint64_t{0};
constexpr uint32_t kMaxPhysicalDeviceNameSize = 256u;
constexpr uint32_t kUuidSize = 16u;
constexpr uint32_t kMaxMemoryTypes = 32u;
constexpr uint32_t kMaxMemoryHeaps = 16u;
constexpr VkBool32 kFalse = 0u;
constexpr VkBool32 kTrue = 1u;

using PFN_vkVoidFunction = void(TVB_SWEEP_VK_PTR *)(void);

enum VkResult : int32_t {
  VK_SUCCESS = 0,
  VK_NOT_READY = 1,
  VK_TIMEOUT = 2,
  VK_INCOMPLETE = 5,
  VK_ERROR_OUT_OF_HOST_MEMORY = -1,
  VK_ERROR_OUT_OF_DEVICE_MEMORY = -2,
  VK_ERROR_INITIALIZATION_FAILED = -3,
  VK_ERROR_DEVICE_LOST = -4,
  VK_ERROR_MEMORY_MAP_FAILED = -5,
  VK_ERROR_LAYER_NOT_PRESENT = -6,
  VK_ERROR_EXTENSION_NOT_PRESENT = -7,
  VK_ERROR_FEATURE_NOT_PRESENT = -8,
  VK_ERROR_INCOMPATIBLE_DRIVER = -9,
  VK_ERROR_TOO_MANY_OBJECTS = -10,
  VK_ERROR_OUT_OF_POOL_MEMORY = -1000069000,
  VK_RESULT_MAX_ENUM = 0x7FFFFFFF
};

enum VkStructureType : int32_t {
  VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
  VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
  VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
  VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
  VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
  VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6,
  VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
  VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
  VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
  VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
  VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
  VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
  VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
  VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
  VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
  VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES = 1000168000,
  VK_STRUCTURE_TYPE_MAX_ENUM = 0x7FFFFFFF
};

enum VkPhysicalDeviceType : int32_t {
  VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
  VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
  VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
  VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
  VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
  VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM = 0x7FFFFFFF
};

enum VkQueueFlagBits : uint32_t {
  VK_QUEUE_GRAPHICS_BIT = 0x00000001u,
  VK_QUEUE_COMPUTE_BIT = 0x00000002u,
  VK_QUEUE_TRANSFER_BIT = 0x00000004u
};

enum VkMemoryPropertyFlagBits : uint32_t {
  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001u,
  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u,
  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u,
  VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008u
};

enum VkMemoryHeapFlagBits : uint32_t {
  VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001u
};

enum VkBufferUsageFlagBits : uint32_t {
  VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001u,
  VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002u,
  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x00000010u,
  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020u
};

enum VkInstanceCreateFlagBits : uint32_t {
  VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR = 0x00000001u
};

enum VkCommandPoolCreateFlagBits : uint32_t {
  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u
};

enum VkCommandBufferUsageFlagBits : uint32_t {
  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u
};

enum VkDescriptorPoolCreateFlagBits : uint32_t {
  VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT = 0x00000001u
};

enum VkAccessFlagBits : uint32_t {
  VK_ACCESS_UNIFORM_READ_BIT = 0x00000008u,
  VK_ACCESS_SHADER_READ_BIT = 0x00000020u,
  VK_ACCESS_SHADER_WRITE_BIT = 0x00000040u,
  VK_ACCESS_TRANSFER_READ_BIT = 0x00000800u,
  VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000u,
  VK_ACCESS_HOST_READ_BIT = 0x00002000u,
  VK_ACCESS_HOST_WRITE_BIT = 0x00004000u
};

enum VkPipelineStageFlagBits : uint32_t {
  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u,
  VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000u,
  VK_PIPELINE_STAGE_HOST_BIT = 0x00004000u
};

enum VkSharingMode : int32_t { VK_SHARING_MODE_EXCLUSIVE = 0 };

enum VkShaderStageFlagBits : uint32_t { VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u };

enum VkDescriptorType : int32_t {
  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
};

enum VkPipelineBindPoint : int32_t { VK_PIPELINE_BIND_POINT_COMPUTE = 1 };

enum VkCommandBufferLevel : int32_t { VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0 };

struct VkExtent3D {
  uint32_t width;
  uint32_t height;
  uint32_t depth;
};

struct VkPhysicalDeviceFeatures {
  VkBool32 robustBufferAccess;
  VkBool32 fullDrawIndexUint32;
  VkBool32 imageCubeArray;
  VkBool32 independentBlend;
  VkBool32 geometryShader;
  VkBool32 tessellationShader;
  VkBool32 sampleRateShading;
  VkBool32 dualSrcBlend;
  VkBool32 logicOp;
  VkBool32 multiDrawIndirect;
  VkBool32 drawIndirectFirstInstance;
  VkBool32 depthClamp;
  VkBool32 depthBiasClamp;
  VkBool32 fillModeNonSolid;
  VkBool32 depthBounds;
  VkBool32 wideLines;
  VkBool32 largePoints;
  VkBool32 alphaToOne;
  VkBool32 multiViewport;
  VkBool32 samplerAnisotropy;
  VkBool32 textureCompressionETC2;
  VkBool32 textureCompressionASTC_LDR;
  VkBool32 textureCompressionBC;
  VkBool32 occlusionQueryPrecise;
  VkBool32 pipelineStatisticsQuery;
  VkBool32 vertexPipelineStoresAndAtomics;
  VkBool32 fragmentStoresAndAtomics;
  VkBool32 shaderTessellationAndGeometryPointSize;
  VkBool32 shaderImageGatherExtended;
  VkBool32 shaderStorageImageExtendedFormats;
  VkBool32 shaderStorageImageMultisample;
  VkBool32 shaderStorageImageReadWithoutFormat;
  VkBool32 shaderStorageImageWriteWithoutFormat;
  VkBool32 shaderUniformBufferArrayDynamicIndexing;
  VkBool32 shaderSampledImageArrayDynamicIndexing;
  VkBool32 shaderStorageBufferArrayDynamicIndexing;
  VkBool32 shaderStorageImageArrayDynamicIndexing;
  VkBool32 shaderClipDistance;
  VkBool32 shaderCullDistance;
  VkBool32 shaderFloat64;
  VkBool32 shaderInt64;
  VkBool32 shaderInt16;
  VkBool32 shaderResourceResidency;
  VkBool32 shaderResourceMinLod;
  VkBool32 sparseBinding;
  VkBool32 sparseResidencyBuffer;
  VkBool32 sparseResidencyImage2D;
  VkBool32 sparseResidencyImage3D;
  VkBool32 sparseResidency2Samples;
  VkBool32 sparseResidency4Samples;
  VkBool32 sparseResidency8Samples;
  VkBool32 sparseResidency16Samples;
  VkBool32 sparseResidencyAliased;
  VkBool32 variableMultisampleRate;
  VkBool32 inheritedQueries;
};

static_assert(sizeof(VkPhysicalDeviceFeatures) == 55u * sizeof(uint32_t),
              "VkPhysicalDeviceFeatures size mismatch");
static_assert(offsetof(VkPhysicalDeviceFeatures, shaderFloat64) ==
                  39u * sizeof(uint32_t),
              "VkPhysicalDeviceFeatures::shaderFloat64 offset mismatch");

struct VkDescriptorImageInfo {
  VkSampler sampler;
  uint64_t imageView;
  int32_t imageLayout;
};

struct VkAllocationCallbacks;

struct VkSpecializationMapEntry {
  uint32_t constantID;
  uint32_t offset;
  size_t size;
};

struct VkSpecializationInfo {
  uint32_t mapEntryCount;
  const VkSpecializationMapEntry *pMapEntries;
  size_t dataSize;
  const void *pData;
};

struct VkCommandBufferInheritanceInfo {
  VkStructureType sType;
  const void *pNext;
  uint64_t renderPass;
  uint32_t subpass;
  uint64_t framebuffer;
  VkBool32 occlusionQueryEnable;
  VkQueryControlFlags queryFlags;
  VkQueryPipelineStatisticFlags pipelineStatistics;
};

struct VkApplicationInfo {
  VkStructureType sType;
  const void *pNext;
  const char *pApplicationName;
  uint32_t applicationVersion;
  const char *pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkInstanceCreateFlags flags;
  const VkApplicationInfo *pApplicationInfo;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
};

struct VkPhysicalDeviceLimits {
  uint32_t maxImageDimension1D;
  uint32_t maxImageDimension2D;
  uint32_t maxImageDimension3D;
  uint32_t maxImageDimensionCube;
  uint32_t maxImageArrayLayers;
  uint32_t maxTexelBufferElements;
  uint32_t maxUniformBufferRange;
  uint32_t maxStorageBufferRange;
  uint32_t maxPushConstantsSize;
  uint32_t maxMemoryAllocationCount;
  uint32_t maxSamplerAllocationCount;
  VkDeviceSize bufferImageGranularity;
  VkDeviceSize sparseAddressSpaceSize;
  uint32_t maxBoundDescriptorSets;
  uint32_t maxPerStageDescriptorSamplers;
  uint32_t maxPerStageDescriptorUniformBuffers;
  uint32_t maxPerStageDescriptorStorageBuffers;
  uint32_t maxPerStageDescriptorSampledImages;
  uint32_t maxPerStageDescriptorStorageImages;
  uint32_t maxPerStageDescriptorInputAttachments;
  uint32_t maxPerStageResources;
  uint32_t maxDescriptorSetSamplers;
  uint32_t maxDescriptorSetUniformBuffers;
  uint32_t maxDescriptorSetUniformBuffersDynamic;
  uint32_t maxDescriptorSetStorageBuffers;
  uint32_t maxDescriptorSetStorageBuffersDynamic;
  uint32_t maxDescriptorSetSampledImages;
  uint32_t maxDescriptorSetStorageImages;
  uint32_t maxDescriptorSetInputAttachments;
  uint32_t maxVertexInputAttributes;
  uint32_t maxVertexInputBindings;
  uint32_t maxVertexInputAttributeOffset;
  uint32_t maxVertexInputBindingStride;
  uint32_t maxVertexOutputComponents;
  uint32_t maxTessellationGenerationLevel;
  uint32_t maxTessellationPatchSize;
  uint32_t maxTessellationControlPerVertexInputComponents;
  uint32_t maxTessellationControlPerVertexOutputComponents;
  uint32_t maxTessellationControlPerPatchOutputComponents;
  uint32_t maxTessellationControlTotalOutputComponents;
  uint32_t maxTessellationEvaluationInputComponents;
  uint32_t maxTessellationEvaluationOutputComponents;
  uint32_t maxGeometryShaderInvocations;
  uint32_t maxGeometryInputComponents;
  uint32_t maxGeometryOutputComponents;
  uint32_t maxGeometryOutputVertices;
  uint32_t maxGeometryTotalOutputComponents;
  uint32_t maxFragmentInputComponents;
  uint32_t maxFragmentOutputAttachments;
  uint32_t maxFragmentDualSrcAttachments;
  uint32_t maxFragmentCombinedOutputResources;
  uint32_t maxComputeSharedMemorySize;
  uint32_t maxComputeWorkGroupCount[3];
  uint32_t maxComputeWorkGroupInvocations;
  uint32_t maxComputeWorkGroupSize[3];
  uint32_t subPixelPrecisionBits;
  uint32_t subTexelPrecisionBits;
  uint32_t mipmapPrecisionBits;
  uint32_t maxDrawIndexedIndexValue;
  uint32_t maxDrawIndirectCount;
  float maxSamplerLodBias;
  float maxSamplerAnisotropy;
  uint32_t maxViewports;
  uint32_t maxViewportDimensions[2];
  float viewportBoundsRange[2];
  uint32_t viewportSubPixelBits;
  size_t minMemoryMapAlignment;
  VkDeviceSize minTexelBufferOffsetAlignment;
  VkDeviceSize minUniformBufferOffsetAlignment;
  VkDeviceSize minStorageBufferOffsetAlignment;
  int32_t minTexelOffset;
  uint32_t maxTexelOffset;
  int32_t minTexelGatherOffset;
  uint32_t maxTexelGatherOffset;
  float minInterpolationOffset;
  float maxInterpolationOffset;
  uint32_t subPixelInterpolationOffsetBits;
  uint32_t maxFramebufferWidth;
  uint32_t maxFramebufferHeight;
  uint32_t maxFramebufferLayers;
  uint32_t framebufferColorSampleCounts;
  uint32_t framebufferDepthSampleCounts;
  uint32_t framebufferStencilSampleCounts;
  uint32_t framebufferNoAttachmentsSampleCounts;
  uint32_t maxColorAttachments;
  uint32_t sampledImageColorSampleCounts;
  uint32_t sampledImageIntegerSampleCounts;
  uint32_t sampledImageDepthSampleCounts;
  uint32_t sampledImageStencilSampleCounts;
  uint32_t storageImageSampleCounts;
  uint32_t maxSampleMaskWords;
  VkBool32 timestampComputeAndGraphics;
  float timestampPeriod;
  uint32_t maxClipDistances;
  uint32_t maxCullDistances;
  uint32_t maxCombinedClipAndCullDistances;
  uint32_t discreteQueuePriorities;
  float pointSizeRange[2];
  float lineWidthRange[2];
  float pointSizeGranularity;
  float lineWidthGranularity;
  VkBool32 strictLines;
  VkBool32 standardSampleLocations;
  VkDeviceSize optimalBufferCopyOffsetAlignment;
  VkDeviceSize optimalBufferCopyRowPitchAlignment;
  VkDeviceSize nonCoherentAtomSize;
};

struct VkPhysicalDeviceSparseProperties {
  VkBool32 residencyStandard2DBlockShape;
  VkBool32 residencyStandard2DMultisampleBlockShape;
  VkBool32 residencyStandard3DBlockShape;
  VkBool32 residencyAlignedMipSize;
  VkBool32 residencyNonResidentStrict;
};

struct VkPhysicalDeviceProperties {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  VkPhysicalDeviceType deviceType;
  char deviceName[kMaxPhysicalDeviceNameSize];
  uint8_t pipelineCacheUUID[kUuidSize];
  VkPhysicalDeviceLimits limits;
  VkPhysicalDeviceSparseProperties sparseProperties;
};

struct VkPhysicalDeviceProperties2 {
  VkStructureType sType;
  void *pNext;
  VkPhysicalDeviceProperties properties;
};

struct VkPhysicalDeviceSubgroupProperties {
  VkStructureType sType;
  void *pNext;
  uint32_t subgroupSize;
  VkShaderStageFlags supportedStages;
  VkSubgroupFeatureFlags supportedOperations;
  VkBool32 quadOperationsInAllStages;
};

struct VkPhysicalDeviceMaintenance3Properties {
  VkStructureType sType;
  void *pNext;
  uint32_t maxPerSetDescriptors;
  VkDeviceSize maxMemoryAllocationSize;
};

struct VkQueueFamilyProperties {
  VkQueueFlags queueFlags;
  uint32_t queueCount;
  uint32_t timestampValidBits;
  VkExtent3D minImageTransferGranularity;
};

struct VkDeviceQueueCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDeviceQueueCreateFlags flags;
  uint32_t queueFamilyIndex;
  uint32_t queueCount;
  const float *pQueuePriorities;
};

struct VkDeviceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDeviceCreateFlags flags;
  uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures *pEnabledFeatures;
};

struct VkMemoryType {
  VkMemoryPropertyFlags propertyFlags;
  uint32_t heapIndex;
};

struct VkMemoryHeap {
  VkDeviceSize size;
  VkMemoryHeapFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
  uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[kMaxMemoryTypes];
  uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[kMaxMemoryHeaps];
};

struct VkMemoryRequirements {
  VkDeviceSize size;
  VkDeviceSize alignment;
  uint32_t memoryTypeBits;
};

struct VkMappedMemoryRange {
  VkStructureType sType;
  const void *pNext;
  VkDeviceMemory memory;
  VkDeviceSize offset;
  VkDeviceSize size;
};

struct VkBufferCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkBufferCreateFlags flags;
  VkDeviceSize size;
  VkBufferUsageFlags usage;
  VkSharingMode sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
};

struct VkMemoryAllocateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkShaderModuleCreateFlags flags;
  size_t codeSize;
  const uint32_t *pCode;
};

struct VkPushConstantRange {
  VkShaderStageFlags stageFlags;
  uint32_t offset;
  uint32_t size;
};

struct VkDescriptorSetLayoutBinding {
  uint32_t binding;
  VkDescriptorType descriptorType;
  uint32_t descriptorCount;
  VkShaderStageFlags stageFlags;
  const VkSampler *pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorSetLayoutCreateFlags flags;
  uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding *pBindings;
};

struct VkPipelineLayoutCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkPipelineLayoutCreateFlags flags;
  uint32_t setLayoutCount;
  const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount;
  const VkPushConstantRange *pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkPipelineShaderStageCreateFlags flags;
  VkShaderStageFlagBits stage;
  VkShaderModule module;
  const char *pName;
  const VkSpecializationInfo *pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkPipelineCreateFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
  VkDescriptorType type;
  uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorPoolCreateFlags flags;
  uint32_t maxSets;
  uint32_t poolSizeCount;
  const VkDescriptorPoolSize *pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount;
  const VkDescriptorSetLayout *pSetLayouts;
};

struct VkDescriptorBufferInfo {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
};

struct VkWriteDescriptorSet {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorSet dstSet;
  uint32_t dstBinding;
  uint32_t dstArrayElement;
  uint32_t descriptorCount;
  VkDescriptorType descriptorType;
  const VkDescriptorImageInfo *pImageInfo;
  const VkDescriptorBufferInfo *pBufferInfo;
  const VkBufferView *pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkCommandPoolCreateFlags flags;
  uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
  VkStructureType sType;
  const void *pNext;
  VkCommandPool commandPool;
  VkCommandBufferLevel level;
  uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
  VkStructureType sType;
  const void *pNext;
  VkCommandBufferUsageFlags flags;
  const VkCommandBufferInheritanceInfo *pInheritanceInfo;
};

struct VkMemoryBarrier {
  VkStructureType sType;
  const void *pNext;
  VkAccessFlags srcAccessMask;
  VkAccessFlags dstAccessMask;
};

struct VkBufferCopy {
  VkDeviceSize srcOffset;
  VkDeviceSize dstOffset;
  VkDeviceSize size;
};

struct VkSubmitInfo {
  VkStructureType sType;
  const void *pNext;
  uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores;
  const VkPipelineStageFlags *pWaitDstStageMask;
  uint32_t commandBufferCount;
  const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const VkSemaphore *pSignalSemaphores;
};

struct VkFenceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkFenceCreateFlags flags;
};

// ---------------------------------------------------------------------------
// Function pointer typedefs
// ---------------------------------------------------------------------------

using PFN_vkGetInstanceProcAddr =
    PFN_vkVoidFunction(TVB_SWEEP_VK_PTR *)(VkInstance, const char *);
using PFN_vkEnumerateInstanceVersion =
    VkResult(TVB_SWEEP_VK_PTR *)(uint32_t *);
using PFN_vkCreateInstance = VkResult(TVB_SWEEP_VK_PTR *)(
    const VkInstanceCreateInfo *, const VkAllocationCallbacks *, VkInstance *);
using PFN_vkDestroyInstance =
    void(TVB_SWEEP_VK_PTR *)(VkInstance, const VkAllocationCallbacks *);
using PFN_vkEnumeratePhysicalDevices =
    VkResult(TVB_SWEEP_VK_PTR *)(VkInstance, uint32_t *, VkPhysicalDevice *);
using PFN_vkGetPhysicalDeviceProperties =
    void(TVB_SWEEP_VK_PTR *)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
using PFN_vkGetPhysicalDeviceProperties2 =
    void(TVB_SWEEP_VK_PTR *)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
using PFN_vkGetPhysicalDeviceFeatures =
    void(TVB_SWEEP_VK_PTR *)(VkPhysicalDevice, VkPhysicalDeviceFeatures *);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties =
    void(TVB_SWEEP_VK_PTR *)(VkPhysicalDevice, uint32_t *,
                             VkQueueFamilyProperties *);
using PFN_vkGetPhysicalDeviceMemoryProperties =
    void(TVB_SWEEP_VK_PTR *)(VkPhysicalDevice,
                             VkPhysicalDeviceMemoryProperties *);
using PFN_vkCreateDevice = VkResult(TVB_SWEEP_VK_PTR *)(
    VkPhysicalDevice, const VkDeviceCreateInfo *, const VkAllocationCallbacks *,
    VkDevice *);
using PFN_vkDestroyDevice =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, const VkAllocationCallbacks *);
using PFN_vkGetDeviceQueue =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, uint32_t, uint32_t, VkQueue *);
using PFN_vkGetDeviceProcAddr =
    PFN_vkVoidFunction(TVB_SWEEP_VK_PTR *)(VkDevice, const char *);
using PFN_vkCreateBuffer = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkBufferCreateInfo *, const VkAllocationCallbacks *,
    VkBuffer *);
using PFN_vkDestroyBuffer =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkBuffer, const VkAllocationCallbacks *);
using PFN_vkGetBufferMemoryRequirements =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkBuffer, VkMemoryRequirements *);
using PFN_vkAllocateMemory = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkMemoryAllocateInfo *, const VkAllocationCallbacks *,
    VkDeviceMemory *);
using PFN_vkFreeMemory =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkDeviceMemory,
                             const VkAllocationCallbacks *);
using PFN_vkBindBufferMemory =
    VkResult(TVB_SWEEP_VK_PTR *)(VkDevice, VkBuffer, VkDeviceMemory,
                                 VkDeviceSize);
using PFN_vkMapMemory = VkResult(TVB_SWEEP_VK_PTR *)(VkDevice, VkDeviceMemory,
                                                     VkDeviceSize, VkDeviceSize,
                                                     VkMemoryMapFlags, void **);
using PFN_vkUnmapMemory = void(TVB_SWEEP_VK_PTR *)(VkDevice, VkDeviceMemory);
using PFN_vkFlushMappedMemoryRanges = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, uint32_t, const VkMappedMemoryRange *);
using PFN_vkInvalidateMappedMemoryRanges = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, uint32_t, const VkMappedMemoryRange *);
using PFN_vkCreateShaderModule = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *,
    VkShaderModule *);
using PFN_vkDestroyShaderModule =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkShaderModule,
                             const VkAllocationCallbacks *);
using PFN_vkCreateDescriptorSetLayout = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkDescriptorSetLayoutCreateInfo *,
    const VkAllocationCallbacks *, VkDescriptorSetLayout *);
using PFN_vkDestroyDescriptorSetLayout =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkDescriptorSetLayout,
                             const VkAllocationCallbacks *);
using PFN_vkCreatePipelineLayout = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkPipelineLayoutCreateInfo *, const VkAllocationCallbacks *,
    VkPipelineLayout *);
using PFN_vkDestroyPipelineLayout =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkPipelineLayout,
                             const VkAllocationCallbacks *);
using PFN_vkCreateComputePipelines = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *,
    const VkAllocationCallbacks *, VkPipeline *);
using PFN_vkDestroyPipeline =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkPipeline,
                             const VkAllocationCallbacks *);
using PFN_vkCreateDescriptorPool = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkDescriptorPoolCreateInfo *, const VkAllocationCallbacks *,
    VkDescriptorPool *);
using PFN_vkDestroyDescriptorPool =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkDescriptorPool,
                             const VkAllocationCallbacks *);
using PFN_vkAllocateDescriptorSets = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
using PFN_vkUpdateDescriptorSets = void(TVB_SWEEP_VK_PTR *)(
    VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
using PFN_vkCreateCommandPool = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *,
    VkCommandPool *);
using PFN_vkDestroyCommandPool =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkCommandPool,
                             const VkAllocationCallbacks *);
using PFN_vkAllocateCommandBuffers = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
using PFN_vkBeginCommandBuffer =
    VkResult(TVB_SWEEP_VK_PTR *)(VkCommandBuffer,
                                 const VkCommandBufferBeginInfo *);
using PFN_vkEndCommandBuffer = VkResult(TVB_SWEEP_VK_PTR *)(VkCommandBuffer);
using PFN_vkResetCommandBuffer =
    VkResult(TVB_SWEEP_VK_PTR *)(VkCommandBuffer, VkCommandBufferResetFlags);
using PFN_vkCmdBindPipeline =
    void(TVB_SWEEP_VK_PTR *)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void(TVB_SWEEP_VK_PTR *)(
    VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
    const VkDescriptorSet *, uint32_t, const uint32_t *);
using PFN_vkCmdPushConstants = void(TVB_SWEEP_VK_PTR *)(
    VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t,
    const void *);
using PFN_vkCmdDispatch =
    void(TVB_SWEEP_VK_PTR *)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCmdPipelineBarrier = void(TVB_SWEEP_VK_PTR *)(
    VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
    VkDependencyFlags, uint32_t, const VkMemoryBarrier *, uint32_t,
    const void *, uint32_t, const void *);
using PFN_vkCmdCopyBuffer = void(TVB_SWEEP_VK_PTR *)(
    VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
using PFN_vkCmdFillBuffer = void(TVB_SWEEP_VK_PTR *)(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
using PFN_vkCreateFence = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, const VkFenceCreateInfo *, const VkAllocationCallbacks *,
    VkFence *);
using PFN_vkDestroyFence =
    void(TVB_SWEEP_VK_PTR *)(VkDevice, VkFence, const VkAllocationCallbacks *);
using PFN_vkResetFences =
    VkResult(TVB_SWEEP_VK_PTR *)(VkDevice, uint32_t, const VkFence *);
using PFN_vkWaitForFences = VkResult(TVB_SWEEP_VK_PTR *)(
    VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
using PFN_vkQueueSubmit = VkResult(TVB_SWEEP_VK_PTR *)(VkQueue, uint32_t,
                                                       const VkSubmitInfo *,
                                                       VkFence);
using PFN_vkDeviceWaitIdle = VkResult(TVB_SWEEP_VK_PTR *)(VkDevice);

// ---------------------------------------------------------------------------
// Dynamic loader & error helpers
// ---------------------------------------------------------------------------

inline void check_vk(VkResult r, const char *what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string("Vulkan error in ") + what +
                             ": VkResult(" + std::to_string(static_cast<int>(r)) +
                             ")");
  }
}

struct VkLibrary {
  std::mutex mtx;
  void *handle = nullptr;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;

  VkLibrary() = default;
  ~VkLibrary() {
#if !defined(__EMSCRIPTEN__)
    if (handle != nullptr) {
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(handle));
#else
      dlclose(handle);
#endif
      handle = nullptr;
    }
#endif
  }
  VkLibrary(const VkLibrary &) = delete;
  VkLibrary &operator=(const VkLibrary &) = delete;

  /// @brief Load `libvulkan` / `vulkan-1.dll` / `libMoltenVK` dynamically and resolve `vkGetInstanceProcAddr`.
  /// @return `true` if `vkGetInstanceProcAddr` was resolved; `false` otherwise.
  bool load() {
#if defined(__EMSCRIPTEN__)
    return false;
#else
    std::lock_guard<std::mutex> lk(mtx);
    if (vkGetInstanceProcAddr != nullptr) return true;
#if defined(_WIN32)
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
    handle = static_cast<void *>(
        LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (handle != nullptr) {
      vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          GetProcAddress(static_cast<HMODULE>(handle), "vkGetInstanceProcAddr"));
    }
#elif defined(__APPLE__)
    const char *cands[] = {
        "libvulkan.1.dylib",
        "libvulkan.dylib",
        "libMoltenVK.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "/usr/local/lib/libMoltenVK.dylib",
    };
    for (const char *c : cands) {
      handle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) break;
    }
    if (handle != nullptr) {
      vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(handle, "vkGetInstanceProcAddr"));
    }
#else
    const char *cands[] = {"libvulkan.so.1", "libvulkan.so"};
    for (const char *c : cands) {
      handle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) break;
    }
    if (handle != nullptr) {
      vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(handle, "vkGetInstanceProcAddr"));
    }
#endif
    if (vkGetInstanceProcAddr == nullptr && handle != nullptr) {
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(handle));
#else
      dlclose(handle);
#endif
      handle = nullptr;
    }
    return vkGetInstanceProcAddr != nullptr;
#endif
  }
};

/// @brief Return process-lifetime Vulkan dynamic library loader singleton.
inline VkLibrary &global_vk_lib() {
  // Intentionally heap-allocated process-lifetime singleton: never dlclose()
  // libvulkan during __cxa_finalize, as vendor ICDs (e.g. NVIDIA EGL/GLX) run
  // TLS/static teardown handlers before C++ static destructors complete.
  static VkLibrary *lib = new VkLibrary();
  return *lib;
}

/// @brief Create a Vulkan 1.1 (or fallback 1.0) compute `VkInstance` via @p gipa.
/// @param gipa Resolved `vkGetInstanceProcAddr` function pointer.
/// @return Created `VkInstance` handle, or `nullptr` on failure.
inline VkInstance create_vk_instance(PFN_vkGetInstanceProcAddr gipa) {
  if (gipa == nullptr) return nullptr;
  auto enum_inst_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      gipa(nullptr, "vkEnumerateInstanceVersion"));
  uint32_t inst_ver = kApiVersion10;
  if (enum_inst_ver != nullptr) {
    uint32_t probed = kApiVersion10;
    if (enum_inst_ver(&probed) == VK_SUCCESS) {
      inst_ver = (probed >= kApiVersion11) ? kApiVersion11 : kApiVersion10;
    }
  }
  auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(
      gipa(nullptr, "vkCreateInstance"));
  if (create_inst == nullptr) return nullptr;

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "tvb_ir_sweep";
  app.applicationVersion = 1u;
  app.pEngineName = "tvb_sweep_vk";
  app.engineVersion = 1u;
  app.apiVersion = inst_ver;

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst = nullptr;
#if defined(__APPLE__)
  const char *port_ext = "VK_KHR_portability_enumeration";
  ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  ici.enabledExtensionCount = 1u;
  ici.ppEnabledExtensionNames = &port_ext;
  if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
    ici.flags = 0u;
    ici.enabledExtensionCount = 0u;
    ici.ppEnabledExtensionNames = nullptr;
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return nullptr;
  }
#else
  if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
    // Retry with API 1.0 if loader rejected 1.1
    if (inst_ver != kApiVersion10) {
      app.apiVersion = kApiVersion10;
      if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return nullptr;
    } else {
      return nullptr;
    }
  }
#endif
  return inst;
}

}  // namespace tvb::sweep_vk
