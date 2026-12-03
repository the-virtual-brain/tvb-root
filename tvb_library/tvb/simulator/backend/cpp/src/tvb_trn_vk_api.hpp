#pragma once
// Self-contained Vulkan 1.1 compute ABI & dynamic loader (VK_NO_PROTOTYPES).
// Avoids compile-time or link-time dependency on vulkan-headers / libvulkan.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef TVB_VK_NO_PROTOTYPES
extern "C" {

#define TVB_VK_DEFINE_HANDLE(obj) typedef struct obj##_T *obj;
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || defined(__aarch64__)
#define TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(obj) typedef struct obj##_T *obj;
#else
#define TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(obj) typedef uint64_t obj;
#endif

#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
  ((((uint32_t)(variant)) << 29U) | (((uint32_t)(major)) << 22U) | (((uint32_t)(minor)) << 12U) | ((uint32_t)(patch)))
#define TVB_VK_API_VERSION_1_1 VK_MAKE_API_VERSION(0, 1, 1, 0)
#define TVB_VK_WHOLE_SIZE (~0ULL)
#define TVB_VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256U
#define TVB_VK_UUID_SIZE 16U
#define TVB_VK_MAX_MEMORY_TYPES 32U
#define TVB_VK_MAX_MEMORY_HEAPS 16U

typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef uint32_t VkFlags;
typedef VkFlags VkInstanceCreateFlags;
typedef VkFlags VkDeviceCreateFlags;
typedef VkFlags VkDeviceQueueCreateFlags;
typedef VkFlags VkQueueFlags;
typedef VkFlags VkMemoryPropertyFlags;
typedef VkFlags VkMemoryHeapFlags;
typedef VkFlags VkBufferCreateFlags;
typedef VkFlags VkBufferUsageFlags;
typedef VkFlags VkShaderModuleCreateFlags;
typedef VkFlags VkShaderStageFlags;
typedef VkFlags VkDescriptorSetLayoutCreateFlags;
typedef VkFlags VkPipelineLayoutCreateFlags;
typedef VkFlags VkPipelineShaderStageCreateFlags;
typedef VkFlags VkPipelineCreateFlags;
typedef VkFlags VkDescriptorPoolCreateFlags;
typedef VkFlags VkCommandPoolCreateFlags;
typedef VkFlags VkCommandBufferUsageFlags;
typedef VkFlags VkAccessFlags;
typedef VkFlags VkPipelineStageFlags;
typedef VkFlags VkDependencyFlags;
typedef VkFlags VkFenceCreateFlags;
typedef VkFlags VkMemoryMapFlags;

TVB_VK_DEFINE_HANDLE(VkInstance)
TVB_VK_DEFINE_HANDLE(VkPhysicalDevice)
TVB_VK_DEFINE_HANDLE(VkDevice)
TVB_VK_DEFINE_HANDLE(VkQueue)
TVB_VK_DEFINE_HANDLE(VkCommandBuffer)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDeviceMemory)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkBuffer)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkBufferView)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkShaderModule)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSetLayout)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipelineLayout)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipeline)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipelineCache)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorPool)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSet)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkCommandPool)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkFence)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSemaphore)
TVB_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSampler)

typedef void (*PFN_vkVoidFunction)(void);

typedef enum VkResult {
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
} VkResult;

typedef enum VkStructureType {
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
  VK_STRUCTURE_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkStructureType;

typedef enum VkPhysicalDeviceType {
  VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
  VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
  VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
  VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
  VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
  VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkPhysicalDeviceType;

enum {
  VK_QUEUE_GRAPHICS_BIT = 0x00000001,
  VK_QUEUE_COMPUTE_BIT = 0x00000002,
  VK_QUEUE_TRANSFER_BIT = 0x00000004,
  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001,
  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002,
  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004,
  VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008,
  VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001,
  VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002,
  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x00000010,
  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020,
  VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR = 0x00000001,
  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002,
  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001,
  VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT = 0x00000001,
  VK_ACCESS_SHADER_READ_BIT = 0x00000020,
  VK_ACCESS_SHADER_WRITE_BIT = 0x00000040,
  VK_ACCESS_TRANSFER_READ_BIT = 0x00000800,
  VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000,
  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800,
  VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000,
};

typedef enum VkSharingMode { VK_SHARING_MODE_EXCLUSIVE = 0 } VkSharingMode;
typedef enum VkShaderStageFlagBits { VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020 } VkShaderStageFlagBits;
typedef enum VkDescriptorType {
  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
} VkDescriptorType;
typedef enum VkPipelineBindPoint { VK_PIPELINE_BIND_POINT_COMPUTE = 1 } VkPipelineBindPoint;
typedef enum VkCommandBufferLevel { VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0 } VkCommandBufferLevel;

typedef struct VkExtent3D { uint32_t width, height, depth; } VkExtent3D;
typedef struct VkSampleCountFlagsDummy { uint32_t x; } VkSampleCountFlagsDummy;
typedef struct VkPhysicalDeviceFeatures { VkBool32 dummy[55]; } VkPhysicalDeviceFeatures;
typedef struct VkDescriptorImageInfo { uint64_t a, b; uint32_t c; } VkDescriptorImageInfo;
typedef struct VkAllocationCallbacks VkAllocationCallbacks;
typedef struct VkSpecializationInfo VkSpecializationInfo;
typedef struct VkCommandBufferInheritanceInfo VkCommandBufferInheritanceInfo;

typedef struct VkApplicationInfo {
  VkStructureType sType;
  const void *pNext;
  const char *pApplicationName;
  uint32_t applicationVersion;
  const char *pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkInstanceCreateFlags flags;
  const VkApplicationInfo *pApplicationInfo;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkPhysicalDeviceLimits {
  uint32_t maxImageDimension1D, maxImageDimension2D, maxImageDimension3D, maxImageDimensionCube, maxImageArrayLayers;
  uint32_t maxTexelBufferElements, maxUniformBufferRange, maxStorageBufferRange, maxPushConstantsSize;
  uint32_t maxMemoryAllocationCount, maxSamplerAllocationCount;
  VkDeviceSize bufferImageGranularity, sparseAddressSpaceSize;
  uint32_t maxBoundDescriptorSets, maxPerStageDescriptorSamplers, maxPerStageDescriptorUniformBuffers;
  uint32_t maxPerStageDescriptorStorageBuffers, maxPerStageDescriptorSampledImages, maxPerStageDescriptorStorageImages;
  uint32_t maxPerStageDescriptorInputAttachments, maxPerStageResources, maxDescriptorSetSamplers;
  uint32_t maxDescriptorSetUniformBuffers, maxDescriptorSetUniformBuffersDynamic;
  uint32_t maxDescriptorSetStorageBuffers, maxDescriptorSetStorageBuffersDynamic;
  uint32_t maxDescriptorSetSampledImages, maxDescriptorSetStorageImages, maxDescriptorSetInputAttachments;
  uint32_t maxVertexInputAttributes, maxVertexInputBindings, maxVertexInputAttributeOffset, maxVertexInputBindingStride;
  uint32_t maxVertexOutputComponents, maxTessellationGenerationLevel, maxTessellationPatchSize;
  uint32_t maxTessellationControlPerVertexInputComponents, maxTessellationControlPerVertexOutputComponents;
  uint32_t maxTessellationControlPerPatchOutputComponents, maxTessellationControlTotalOutputComponents;
  uint32_t maxTessellationEvaluationInputComponents, maxTessellationEvaluationOutputComponents;
  uint32_t maxGeometryShaderInvocations, maxGeometryInputComponents, maxGeometryOutputComponents;
  uint32_t maxGeometryOutputVertices, maxGeometryTotalOutputComponents;
  uint32_t maxFragmentInputComponents, maxFragmentOutputAttachments, maxFragmentDualSrcAttachments, maxFragmentCombinedOutputResources;
  uint32_t maxComputeSharedMemorySize, maxComputeWorkGroupCount[3], maxComputeWorkGroupInvocations, maxComputeWorkGroupSize[3];
  uint32_t subPixelPrecisionBits, subTexelPrecisionBits, mipmapPrecisionBits, maxDrawIndexedIndexValue, maxDrawIndirectCount;
  float maxSamplerLodBias, maxSamplerAnisotropy;
  uint32_t maxViewports, maxViewportDimensions[2];
  float viewportBoundsRange[2];
  uint32_t viewportSubPixelBits;
  size_t minMemoryMapAlignment;
  VkDeviceSize minTexelBufferOffsetAlignment, minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment;
  int32_t minTexelOffset;
  uint32_t maxTexelOffset;
  int32_t minTexelGatherOffset;
  uint32_t maxTexelGatherOffset;
  float minInterpolationOffset, maxInterpolationOffset;
  uint32_t subPixelInterpolationOffsetBits, maxFramebufferWidth, maxFramebufferHeight, maxFramebufferLayers;
  uint32_t framebufferColorSampleCounts, framebufferDepthSampleCounts, framebufferStencilSampleCounts, framebufferNoAttachmentsSampleCounts;
  uint32_t maxColorAttachments, sampledImageColorSampleCounts, sampledImageIntegerSampleCounts, sampledImageDepthSampleCounts;
  uint32_t sampledImageStencilSampleCounts, storageImageSampleCounts, maxSampleMaskWords;
  VkBool32 timestampComputeAndGraphics;
  float timestampPeriod;
  uint32_t maxClipDistances, maxCullDistances, maxCombinedClipAndCullDistances, discreteQueuePriorities;
  float pointSizeRange[2], lineWidthRange[2], pointSizeGranularity, lineWidthGranularity;
  VkBool32 strictLines, standardSampleLocations;
  VkDeviceSize optimalBufferCopyOffsetAlignment, optimalBufferCopyRowPitchAlignment, nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceSparseProperties {
  VkBool32 residencyStandard2DBlockShape, residencyStandard2DMultisampleBlockShape, residencyStandard3DBlockShape;
  VkBool32 residencyAlignedMipSize, residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct VkPhysicalDeviceProperties {
  uint32_t apiVersion, driverVersion, vendorID, deviceID;
  VkPhysicalDeviceType deviceType;
  char deviceName[TVB_VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  uint8_t pipelineCacheUUID[TVB_VK_UUID_SIZE];
  VkPhysicalDeviceLimits limits;
  VkPhysicalDeviceSparseProperties sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct VkQueueFamilyProperties {
  VkQueueFlags queueFlags;
  uint32_t queueCount, timestampValidBits;
  VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkDeviceQueueCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDeviceQueueCreateFlags flags;
  uint32_t queueFamilyIndex, queueCount;
  const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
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
} VkDeviceCreateInfo;

typedef struct VkMemoryType { VkMemoryPropertyFlags propertyFlags; uint32_t heapIndex; } VkMemoryType;
typedef struct VkMemoryHeap { VkDeviceSize size; VkMemoryHeapFlags flags; } VkMemoryHeap;
typedef struct VkPhysicalDeviceMemoryProperties {
  uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[TVB_VK_MAX_MEMORY_TYPES];
  uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[TVB_VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkMemoryRequirements { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;

typedef struct VkBufferCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkBufferCreateFlags flags;
  VkDeviceSize size;
  VkBufferUsageFlags usage;
  VkSharingMode sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkMemoryAllocateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkShaderModuleCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkShaderModuleCreateFlags flags;
  size_t codeSize;
  const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct VkPushConstantRange { VkShaderStageFlags stageFlags; uint32_t offset, size; } VkPushConstantRange;

typedef struct VkDescriptorSetLayoutBinding {
  uint32_t binding;
  VkDescriptorType descriptorType;
  uint32_t descriptorCount;
  VkShaderStageFlags stageFlags;
  const VkSampler *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorSetLayoutCreateFlags flags;
  uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkPipelineLayoutCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkPipelineLayoutCreateFlags flags;
  uint32_t setLayoutCount;
  const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount;
  const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct VkPipelineShaderStageCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkPipelineShaderStageCreateFlags flags;
  VkShaderStageFlagBits stage;
  VkShaderModule module;
  const char *pName;
  const VkSpecializationInfo *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct VkComputePipelineCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkPipelineCreateFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct VkDescriptorPoolSize { VkDescriptorType type; uint32_t descriptorCount; } VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorPoolCreateFlags flags;
  uint32_t maxSets, poolSizeCount;
  const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount;
  const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;

typedef struct VkWriteDescriptorSet {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorSet dstSet;
  uint32_t dstBinding, dstArrayElement, descriptorCount;
  VkDescriptorType descriptorType;
  const VkDescriptorImageInfo *pImageInfo;
  const VkDescriptorBufferInfo *pBufferInfo;
  const VkBufferView *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct VkCommandPoolCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkCommandPoolCreateFlags flags;
  uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
  VkStructureType sType;
  const void *pNext;
  VkCommandPool commandPool;
  VkCommandBufferLevel level;
  uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
  VkStructureType sType;
  const void *pNext;
  VkCommandBufferUsageFlags flags;
  const VkCommandBufferInheritanceInfo *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkMemoryBarrier {
  VkStructureType sType;
  const void *pNext;
  VkAccessFlags srcAccessMask, dstAccessMask;
} VkMemoryBarrier;

typedef struct VkBufferCopy { VkDeviceSize srcOffset, dstOffset, size; } VkBufferCopy;

typedef struct VkSubmitInfo {
  VkStructureType sType;
  const void *pNext;
  uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores;
  const VkPipelineStageFlags *pWaitDstStageMask;
  uint32_t commandBufferCount;
  const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

typedef struct VkFenceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkFenceCreateFlags flags;
} VkFenceCreateInfo;

typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const VkAllocationCallbacks *, VkInstance *);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const VkAllocationCallbacks *, VkDevice *);
typedef void (*PFN_vkDestroyDevice)(VkDevice, const VkAllocationCallbacks *);
typedef void (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char *);
typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const VkAllocationCallbacks *, VkBuffer *);
typedef void (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const VkAllocationCallbacks *);
typedef void (*PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const VkAllocationCallbacks *, VkDeviceMemory *);
typedef void (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void **);
typedef void (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (*PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *, VkShaderModule *);
typedef void (*PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const VkAllocationCallbacks *, VkDescriptorSetLayout *);
typedef void (*PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const VkAllocationCallbacks *, VkPipelineLayout *);
typedef void (*PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const VkAllocationCallbacks *, VkPipeline *);
typedef void (*PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const VkAllocationCallbacks *, VkDescriptorPool *);
typedef void (*PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef void (*PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
typedef VkResult (*PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *, VkCommandPool *);
typedef void (*PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (*PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef VkResult (*PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef void (*PFN_vkCmdBindPipeline)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
typedef void (*PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void (*PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void *);
typedef void (*PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void (*PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
typedef void (*PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
typedef void (*PFN_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
typedef VkResult (*PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const VkAllocationCallbacks *, VkFence *);
typedef void (*PFN_vkDestroyFence)(VkDevice, VkFence, const VkAllocationCallbacks *);
typedef VkResult (*PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);
typedef VkResult (*PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (*PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (*PFN_vkDeviceWaitIdle)(VkDevice);

}  // extern "C"
#endif

namespace tvb::trn::vk {

inline std::string lower_ascii(std::string s) {
  for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

inline bool is_software_vk_name(const std::string &name, VkPhysicalDeviceType ptype) {
  if (ptype == VK_PHYSICAL_DEVICE_TYPE_CPU) return true;
  const std::string dl = lower_ascii(name);
  return dl.find("llvmpipe") != std::string::npos ||
         dl.find("lavapipe") != std::string::npos ||
         dl.find("swiftshader") != std::string::npos;
}

inline void check_vk(VkResult r, const char *what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string("Vulkan error in ") + what + ": code " +
                             std::to_string(static_cast<int>(r)));
  }
}

struct VkLibrary {
  void *handle = nullptr;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;

  VkLibrary() = default;
  ~VkLibrary() {
    if (handle) {
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(handle));
#else
      dlclose(handle);
#endif
    }
  }
  VkLibrary(const VkLibrary &) = delete;
  VkLibrary &operator=(const VkLibrary &) = delete;

  bool load() {
    if (vkGetInstanceProcAddr) return true;
#if defined(_WIN32)
    handle = static_cast<void *>(LoadLibraryA("vulkan-1.dll"));
    if (handle) {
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
    };
    for (const char *c : cands) {
      handle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
      if (handle) break;
    }
    if (handle) {
      vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(handle, "vkGetInstanceProcAddr"));
    }
#else
    const char *cands[] = {"libvulkan.so.1", "libvulkan.so"};
    for (const char *c : cands) {
      handle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
      if (handle) break;
    }
    if (handle) {
      vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(handle, "vkGetInstanceProcAddr"));
    }
#endif
    return vkGetInstanceProcAddr != nullptr;
  }
};

inline VkLibrary &global_vk_lib() {
  static VkLibrary lib;
  return lib;
}

struct VkProbeDevice {
  int ordinal = 0;
  std::string name;
  std::string kind;
  size_t mem_free = 0;
  size_t mem_total = 0;
  bool is_software = false;
};

struct VkCtx {
  PFN_vkGetInstanceProcAddr get_inst_proc = nullptr;
  PFN_vkDestroyInstance destroy_instance = nullptr;
  PFN_vkEnumeratePhysicalDevices enum_phys = nullptr;
  PFN_vkGetPhysicalDeviceProperties get_phys_props = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qfam_props = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
  PFN_vkCreateDevice create_device = nullptr;

  PFN_vkGetDeviceProcAddr get_dev_proc = nullptr;
  PFN_vkDestroyDevice destroy_device = nullptr;
  PFN_vkGetDeviceQueue get_queue = nullptr;
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements get_buf_reqs = nullptr;
  PFN_vkAllocateMemory alloc_mem = nullptr;
  PFN_vkFreeMemory free_mem = nullptr;
  PFN_vkBindBufferMemory bind_buf = nullptr;
  PFN_vkMapMemory map_mem = nullptr;
  PFN_vkUnmapMemory unmap_mem = nullptr;
  PFN_vkCreateShaderModule create_shader = nullptr;
  PFN_vkDestroyShaderModule destroy_shader = nullptr;
  PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
  PFN_vkCreatePipelineLayout create_pl = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
  PFN_vkCreateComputePipelines create_pipes = nullptr;
  PFN_vkDestroyPipeline destroy_pipe = nullptr;
  PFN_vkCreateDescriptorPool create_dpool = nullptr;
  PFN_vkDestroyDescriptorPool destroy_dpool = nullptr;
  PFN_vkAllocateDescriptorSets alloc_dsets = nullptr;
  PFN_vkUpdateDescriptorSets upd_dsets = nullptr;
  PFN_vkCreateCommandPool create_cpool = nullptr;
  PFN_vkDestroyCommandPool destroy_cpool = nullptr;
  PFN_vkAllocateCommandBuffers alloc_cbufs = nullptr;
  PFN_vkBeginCommandBuffer begin_cbuf = nullptr;
  PFN_vkEndCommandBuffer end_cbuf = nullptr;
  PFN_vkResetCommandBuffer reset_cbuf = nullptr;
  PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_dsets = nullptr;
  PFN_vkCmdPushConstants cmd_push = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
  PFN_vkCmdCopyBuffer cmd_copy = nullptr;
  PFN_vkCmdFillBuffer cmd_fill = nullptr;
  PFN_vkCreateFence create_fence = nullptr;
  PFN_vkDestroyFence destroy_fence = nullptr;
  PFN_vkResetFences reset_fences = nullptr;
  PFN_vkWaitForFences wait_fences = nullptr;
  PFN_vkQueueSubmit queue_submit = nullptr;
  PFN_vkDeviceWaitIdle dev_wait_idle = nullptr;

  VkInstance instance = nullptr;
  VkPhysicalDevice phys_dev = nullptr;
  VkDevice device = nullptr;
  VkQueue queue = nullptr;
  uint32_t queue_family = 0;
  VkCommandPool cmd_pool = nullptr;
  VkCommandBuffer cmd_buf = nullptr;
  VkFence fence = nullptr;
  VkDescriptorPool desc_pool = nullptr;

  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties mem_props{};
  std::string dev_name;
  bool is_software = false;
  int dev_ordinal = 0;

  VkCtx() = default;
  ~VkCtx() { shutdown(); }
  VkCtx(const VkCtx &) = delete;
  VkCtx &operator=(const VkCtx &) = delete;

  template <typename Fn>
  void load_inst_fn(Fn &out, const char *name) {
    out = reinterpret_cast<Fn>(get_inst_proc(instance, name));
  }
  template <typename Fn>
  void load_dev_fn(Fn &out, const char *name) {
    out = reinterpret_cast<Fn>(get_dev_proc(device, name));
  }

  static VkInstance make_instance(PFN_vkGetInstanceProcAddr gipa) {
    auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    if (!create_inst) return nullptr;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "tvb_cpp_train";
    app.applicationVersion = 1;
    app.pEngineName = "tvb_trn";
    app.engineVersion = 1;
    app.apiVersion = TVB_VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = nullptr;
#if defined(__APPLE__)
    const char *port_ext = "VK_KHR_portability_enumeration";
    ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    ici.enabledExtensionCount = 1;
    ici.ppEnabledExtensionNames = &port_ext;
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
      ici.flags = 0;
      ici.enabledExtensionCount = 0;
      ici.ppEnabledExtensionNames = nullptr;
      if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return nullptr;
    }
#else
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return nullptr;
#endif
    return inst;
  }

  static std::vector<VkProbeDevice> enumerate() {
    std::vector<VkProbeDevice> out;
    VkLibrary &lib = global_vk_lib();
    if (!lib.load()) return out;
    VkInstance inst = make_instance(lib.vkGetInstanceProcAddr);
    if (!inst) return out;

    auto destroy_i = reinterpret_cast<PFN_vkDestroyInstance>(lib.vkGetInstanceProcAddr(inst, "vkDestroyInstance"));
    auto enum_p = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(lib.vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices"));
    auto get_p = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(lib.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties"));
    auto get_m = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(lib.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties"));

    uint32_t count = 0;
    if (enum_p && enum_p(inst, &count, nullptr) == VK_SUCCESS && count > 0) {
      std::vector<VkPhysicalDevice> pds(count);
      enum_p(inst, &count, pds.data());
      for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p{};
        VkPhysicalDeviceMemoryProperties mp{};
        get_p(pds[i], &p);
        get_m(pds[i], &mp);
        size_t dl_bytes = 0;
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
          if (mp.memoryHeaps[h].flags & 1u) dl_bytes += static_cast<size_t>(mp.memoryHeaps[h].size);
        }
        if (dl_bytes == 0 && mp.memoryHeapCount > 0) dl_bytes = static_cast<size_t>(mp.memoryHeaps[0].size);
        VkProbeDevice d;
        d.ordinal = static_cast<int>(i);
        d.name = p.deviceName;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) d.kind = "gpu";
        else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) d.kind = "igpu";
        else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) d.kind = "cpu";
        else d.kind = "gpu";
        d.mem_free = dl_bytes;
        d.mem_total = dl_bytes;
        d.is_software = is_software_vk_name(d.name, p.deviceType);
        out.push_back(std::move(d));
      }
    }
    if (destroy_i) destroy_i(inst, nullptr);
    return out;
  }

  void init(int req_ordinal = -1) {
    shutdown();
    VkLibrary &lib = global_vk_lib();
    if (!lib.load()) {
      throw std::runtime_error("vulkan: libvulkan shared library not found on system");
    }
    get_inst_proc = lib.vkGetInstanceProcAddr;
    instance = make_instance(get_inst_proc);
    if (!instance) {
      throw std::runtime_error("vulkan: vkCreateInstance failed (check VK_ICD_FILENAMES / Vulkan drivers)");
    }
    load_inst_fn(destroy_instance, "vkDestroyInstance");
    load_inst_fn(enum_phys, "vkEnumeratePhysicalDevices");
    load_inst_fn(get_phys_props, "vkGetPhysicalDeviceProperties");
    load_inst_fn(get_qfam_props, "vkGetPhysicalDeviceQueueFamilyProperties");
    load_inst_fn(get_mem_props, "vkGetPhysicalDeviceMemoryProperties");
    load_inst_fn(create_device, "vkCreateDevice");
    load_inst_fn(get_dev_proc, "vkGetDeviceProcAddr");

    uint32_t count = 0;
    check_vk(enum_phys(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (count == 0) {
      throw std::runtime_error("vulkan: no Vulkan physical devices available");
    }
    std::vector<VkPhysicalDevice> pds(count);
    check_vk(enum_phys(instance, &count, pds.data()), "vkEnumeratePhysicalDevices(fill)");

    int chosen = -1;
    if (req_ordinal >= 0 && static_cast<uint32_t>(req_ordinal) < count) {
      chosen = req_ordinal;
    } else if (req_ordinal >= 0) {
      throw std::runtime_error("vulkan: requested device ordinal out of range");
    } else {
      // Prefer discrete/integrated hardware GPU first, then any device
      for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p{};
        get_phys_props(pds[i], &p);
        if (!is_software_vk_name(p.deviceName, p.deviceType)) {
          chosen = static_cast<int>(i);
          break;
        }
      }
      if (chosen < 0) chosen = 0;
    }

    phys_dev = pds[static_cast<size_t>(chosen)];
    get_phys_props(phys_dev, &props);
    get_mem_props(phys_dev, &mem_props);
    dev_name = props.deviceName;
    is_software = is_software_vk_name(dev_name, props.deviceType);
    dev_ordinal = chosen;

    uint32_t qcount = 0;
    get_qfam_props(phys_dev, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qfams(qcount);
    get_qfam_props(phys_dev, &qcount, qfams.data());
    uint32_t best_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; ++i) {
      if ((qfams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfams[i].queueCount > 0) {
        best_qf = i;
        if (!(qfams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;  // prefer dedicated compute queue
      }
    }
    if (best_qf == UINT32_MAX) {
      throw std::runtime_error("vulkan: no compute-capable queue family found on device");
    }
    queue_family = best_qf;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dq{};
    dq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dq.queueFamilyIndex = queue_family;
    dq.queueCount = 1;
    dq.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dq;
    check_vk(create_device(phys_dev, &dci, nullptr, &device), "vkCreateDevice");

    load_dev_fn(destroy_device, "vkDestroyDevice");
    load_dev_fn(get_queue, "vkGetDeviceQueue");
    load_dev_fn(create_buffer, "vkCreateBuffer");
    load_dev_fn(destroy_buffer, "vkDestroyBuffer");
    load_dev_fn(get_buf_reqs, "vkGetBufferMemoryRequirements");
    load_dev_fn(alloc_mem, "vkAllocateMemory");
    load_dev_fn(free_mem, "vkFreeMemory");
    load_dev_fn(bind_buf, "vkBindBufferMemory");
    load_dev_fn(map_mem, "vkMapMemory");
    load_dev_fn(unmap_mem, "vkUnmapMemory");
    load_dev_fn(create_shader, "vkCreateShaderModule");
    load_dev_fn(destroy_shader, "vkDestroyShaderModule");
    load_dev_fn(create_dsl, "vkCreateDescriptorSetLayout");
    load_dev_fn(destroy_dsl, "vkDestroyDescriptorSetLayout");
    load_dev_fn(create_pl, "vkCreatePipelineLayout");
    load_dev_fn(destroy_pl, "vkDestroyPipelineLayout");
    load_dev_fn(create_pipes, "vkCreateComputePipelines");
    load_dev_fn(destroy_pipe, "vkDestroyPipeline");
    load_dev_fn(create_dpool, "vkCreateDescriptorPool");
    load_dev_fn(destroy_dpool, "vkDestroyDescriptorPool");
    load_dev_fn(alloc_dsets, "vkAllocateDescriptorSets");
    load_dev_fn(upd_dsets, "vkUpdateDescriptorSets");
    load_dev_fn(create_cpool, "vkCreateCommandPool");
    load_dev_fn(destroy_cpool, "vkDestroyCommandPool");
    load_dev_fn(alloc_cbufs, "vkAllocateCommandBuffers");
    load_dev_fn(begin_cbuf, "vkBeginCommandBuffer");
    load_dev_fn(end_cbuf, "vkEndCommandBuffer");
    load_dev_fn(reset_cbuf, "vkResetCommandBuffer");
    load_dev_fn(cmd_bind_pipe, "vkCmdBindPipeline");
    load_dev_fn(cmd_bind_dsets, "vkCmdBindDescriptorSets");
    load_dev_fn(cmd_push, "vkCmdPushConstants");
    load_dev_fn(cmd_dispatch, "vkCmdDispatch");
    load_dev_fn(cmd_barrier, "vkCmdPipelineBarrier");
    load_dev_fn(cmd_copy, "vkCmdCopyBuffer");
    load_dev_fn(cmd_fill, "vkCmdFillBuffer");
    load_dev_fn(create_fence, "vkCreateFence");
    load_dev_fn(destroy_fence, "vkDestroyFence");
    load_dev_fn(reset_fences, "vkResetFences");
    load_dev_fn(wait_fences, "vkWaitForFences");
    load_dev_fn(queue_submit, "vkQueueSubmit");
    load_dev_fn(dev_wait_idle, "vkDeviceWaitIdle");

    get_queue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family;
    check_vk(create_cpool(device, &cpci, nullptr, &cmd_pool), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    check_vk(alloc_cbufs(device, &cbai, &cmd_buf), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check_vk(create_fence(device, &fci, nullptr, &fence), "vkCreateFence");

    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 256u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &psz;
    check_vk(create_dpool(device, &dpci, nullptr, &desc_pool), "vkCreateDescriptorPool");
  }

  void shutdown() {
    if (device) {
      if (dev_wait_idle) dev_wait_idle(device);
      if (desc_pool && destroy_dpool) destroy_dpool(device, desc_pool, nullptr);
      if (fence && destroy_fence) destroy_fence(device, fence, nullptr);
      if (cmd_pool && destroy_cpool) destroy_cpool(device, cmd_pool, nullptr);
      if (destroy_device) destroy_device(device, nullptr);
    }
    if (instance && destroy_instance) destroy_instance(instance, nullptr);
    desc_pool = nullptr;
    fence = nullptr;
    cmd_buf = nullptr;
    cmd_pool = nullptr;
    queue = nullptr;
    device = nullptr;
    phys_dev = nullptr;
    instance = nullptr;
  }

  uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req_flags,
                         VkMemoryPropertyFlags fallback_flags) const {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) &&
          (mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
        return i;
      }
    }
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) &&
          (mem_props.memoryTypes[i].propertyFlags & fallback_flags) == fallback_flags) {
        return i;
      }
    }
    throw std::runtime_error("vulkan: no compatible memory type found");
  }
};

struct VkBuf {
  VkCtx *ctx = nullptr;
  VkBuffer buf = nullptr;
  VkDeviceMemory mem = nullptr;
  VkDeviceSize bytes = 0;
  void *mapped = nullptr;

  VkBuf() = default;
  ~VkBuf() { release(); }
  VkBuf(const VkBuf &) = delete;
  VkBuf &operator=(const VkBuf &) = delete;
  VkBuf(VkBuf &&o) noexcept
      : ctx(o.ctx), buf(o.buf), mem(o.mem), bytes(o.bytes), mapped(o.mapped) {
    o.ctx = nullptr;
    o.buf = nullptr;
    o.mem = nullptr;
    o.bytes = 0;
    o.mapped = nullptr;
  }
  VkBuf &operator=(VkBuf &&o) noexcept {
    if (this != &o) {
      release();
      ctx = o.ctx;
      buf = o.buf;
      mem = o.mem;
      bytes = o.bytes;
      mapped = o.mapped;
      o.ctx = nullptr;
      o.buf = nullptr;
      o.mem = nullptr;
      o.bytes = 0;
      o.mapped = nullptr;
    }
    return *this;
  }

  void release() {
    if (ctx && ctx->device) {
      if (mapped && ctx->unmap_mem) {
        ctx->unmap_mem(ctx->device, mem);
        mapped = nullptr;
      }
      if (buf && ctx->destroy_buffer) ctx->destroy_buffer(ctx->device, buf, nullptr);
      if (mem && ctx->free_mem) ctx->free_mem(ctx->device, mem, nullptr);
    }
    ctx = nullptr;
    buf = nullptr;
    mem = nullptr;
    bytes = 0;
    mapped = nullptr;
  }

  void create(VkCtx *c, VkDeviceSize nbytes, VkBufferUsageFlags usage,
              bool host_visible) {
    release();
    ctx = c;
    bytes = std::max<VkDeviceSize>(nbytes, 16u);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = usage | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check_vk(ctx->create_buffer(ctx->device, &bci, nullptr, &buf), "vkCreateBuffer");

    VkMemoryRequirements req{};
    ctx->get_buf_reqs(ctx->device, buf, &req);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    if (host_visible) {
      mai.memoryTypeIndex = ctx->find_mem_type(
          req.memoryTypeBits,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    } else {
      mai.memoryTypeIndex = ctx->find_mem_type(
          req.memoryTypeBits,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    check_vk(ctx->alloc_mem(ctx->device, &mai, nullptr, &mem), "vkAllocateMemory");
    check_vk(ctx->bind_buf(ctx->device, buf, mem, 0), "vkBindBufferMemory");
    if (host_visible) {
      check_vk(ctx->map_mem(ctx->device, mem, 0, bytes, 0, &mapped), "vkMapMemory");
    }
  }
};

struct VkPipe {
  VkCtx *ctx = nullptr;
  VkShaderModule shader = nullptr;
  VkDescriptorSetLayout dsl = nullptr;
  VkPipelineLayout layout = nullptr;
  VkPipeline pipe = nullptr;
  uint32_t n_bindings = 0;

  VkPipe() = default;
  ~VkPipe() { release(); }
  VkPipe(const VkPipe &) = delete;
  VkPipe &operator=(const VkPipe &) = delete;

  void release() {
    if (ctx && ctx->device) {
      if (pipe && ctx->destroy_pipe) ctx->destroy_pipe(ctx->device, pipe, nullptr);
      if (layout && ctx->destroy_pl) ctx->destroy_pl(ctx->device, layout, nullptr);
      if (dsl && ctx->destroy_dsl) ctx->destroy_dsl(ctx->device, dsl, nullptr);
      if (shader && ctx->destroy_shader) ctx->destroy_shader(ctx->device, shader, nullptr);
    }
    ctx = nullptr;
    pipe = nullptr;
    layout = nullptr;
    dsl = nullptr;
    shader = nullptr;
  }

  void create(VkCtx *c, const uint32_t *words, size_t n_words, uint32_t num_ssbos,
              uint32_t push_bytes) {
    release();
    ctx = c;
    n_bindings = num_ssbos;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = n_words * sizeof(uint32_t);
    smci.pCode = words;
    check_vk(ctx->create_shader(ctx->device, &smci, nullptr, &shader), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> binds(num_ssbos);
    for (uint32_t i = 0; i < num_ssbos; ++i) {
      binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_ssbos;
    dslci.pBindings = binds.data();
    check_vk(ctx->create_dsl(ctx->device, &dslci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, push_bytes};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = push_bytes > 0 ? 1u : 0u;
    plci.pPushConstantRanges = push_bytes > 0 ? &pcr : nullptr;
    check_vk(ctx->create_pl(ctx->device, &plci, nullptr, &layout), "vkCreatePipelineLayout");

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    check_vk(ctx->create_pipes(ctx->device, nullptr, 1u, &cpci, nullptr, &pipe),
             "vkCreateComputePipelines");
  }

  VkDescriptorSet alloc_and_bind(const std::vector<const VkBuf *> &bufs) const {
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->desc_pool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = nullptr;
    check_vk(ctx->alloc_dsets(ctx->device, &dsai, &dset), "vkAllocateDescriptorSets");
    update(dset, bufs);
    return dset;
  }

  void update(VkDescriptorSet dset, const std::vector<const VkBuf *> &bufs) const {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      infos[i] = {bufs[i]->buf, 0u, TVB_VK_WHOLE_SIZE};
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset,
                   static_cast<uint32_t>(i), 0u, 1u,
                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
    }
    ctx->upd_dsets(ctx->device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
  }
};

}  // namespace tvb::trn::vk
