/*
 * Copyright (C) 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <bluevk/BlueVK.h> // must be included before vk_mem_alloc

#if defined(__clang__)
#pragma clang diagnostic push

// Needed because not all clang versions have the warning -Wdeprecated-copy.
#pragma clang diagnostic ignored "-Wunknown-warning-option"

#pragma clang diagnostic ignored "-Wdeprecated-copy"
#pragma clang diagnostic ignored "-Wimplicit-fallthrough"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wundef"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wweak-vtables"
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wextra-semi"
#pragma clang diagnostic ignored "-Wc++98-compat-extra-semi"
#pragma clang diagnostic ignored "-Wthread-safety-analysis"
#endif

static const PFN_vkGetInstanceProcAddr& vkGetInstanceProcAddr = bluevk::vkGetInstanceProcAddr;
static const PFN_vkGetDeviceProcAddr& vkGetDeviceProcAddr = bluevk::vkGetDeviceProcAddr;

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_IMPLEMENTATION
#include "VulkanMemory.h"
#include "VulkanConstants.h"

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace filament::backend {

VmaAllocator createVmaAllocator(VkInstance instance, VkPhysicalDevice physicalDevice,
        VkDevice device) {
    VmaAllocator allocator;
    VmaVulkanFunctions const funcs {
#if VMA_DYNAMIC_VULKAN_FUNCTIONS
        .vkGetInstanceProcAddr = bluevk::vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = bluevk::vkGetDeviceProcAddr,
#else
        .vkGetPhysicalDeviceProperties = bluevk::vkGetPhysicalDeviceProperties,
        .vkGetPhysicalDeviceMemoryProperties = bluevk::vkGetPhysicalDeviceMemoryProperties,
        .vkAllocateMemory = bluevk::vkAllocateMemory,
        .vkFreeMemory = bluevk::vkFreeMemory,
        .vkMapMemory = bluevk::vkMapMemory,
        .vkUnmapMemory = bluevk::vkUnmapMemory,
        .vkFlushMappedMemoryRanges = bluevk::vkFlushMappedMemoryRanges,
        .vkInvalidateMappedMemoryRanges = bluevk::vkInvalidateMappedMemoryRanges,
        .vkBindBufferMemory = bluevk::vkBindBufferMemory,
        .vkBindImageMemory = bluevk::vkBindImageMemory,
        .vkGetBufferMemoryRequirements = bluevk::vkGetBufferMemoryRequirements,
        .vkGetImageMemoryRequirements = bluevk::vkGetImageMemoryRequirements,
        .vkCreateBuffer = bluevk::vkCreateBuffer,
        .vkDestroyBuffer = bluevk::vkDestroyBuffer,
        .vkCreateImage = bluevk::vkCreateImage,
        .vkDestroyImage = bluevk::vkDestroyImage,
        .vkCmdCopyBuffer = bluevk::vkCmdCopyBuffer,
        // With vulkanApiVersion 1.1, VMA reads the core 1.1 functions from these *KHR slots.
        .vkGetBufferMemoryRequirements2KHR = bluevk::vkGetBufferMemoryRequirements2,
        .vkGetImageMemoryRequirements2KHR = bluevk::vkGetImageMemoryRequirements2,
        .vkBindBufferMemory2KHR = bluevk::vkBindBufferMemory2,
        .vkBindImageMemory2KHR = bluevk::vkBindImageMemory2,
        .vkGetPhysicalDeviceMemoryProperties2KHR = bluevk::vkGetPhysicalDeviceMemoryProperties2,
        .vkGetPhysicalDeviceProperties2KHR = bluevk::vkGetPhysicalDeviceProperties2,
#endif
    };

    // Target Vulkan 1.1, Filament's minimum, so VMA honors the driver's dedicated allocation hints.
    // Disabled on ARM for now: Mali only flags transient attachments, which are already dedicated,
    // and on a Pixel 6 Pro the hints left 90-280 MB of unused VMA block space versus about 23 MB
    // without them.
    VkPhysicalDeviceProperties physicalDeviceProperties;
    bluevk::vkGetPhysicalDeviceProperties(physicalDevice, &physicalDeviceProperties);
    bool const isARM = physicalDeviceProperties.vendorID == 0x13B5;
    uint32_t const vmaApiVersion = isARM ? VK_API_VERSION_1_0
                                         : VK_MAKE_API_VERSION(0, FVK_REQUIRED_VERSION_MAJOR,
                                                   FVK_REQUIRED_VERSION_MINOR, 0);

    VmaAllocatorCreateInfo const allocatorInfo{
        // Disable internal VMA synchronization because each allocator is used from a single thread
        // (the main backend thread for VulkanDriver, or the async worker thread for
        // VulkanAsyncWorker). This improves CPU performance by avoiding VMA's internal mutexes.
        .flags = VMA_ALLOCATOR_CREATE_EXTERNALLY_SYNCHRONIZED_BIT,
        .physicalDevice = physicalDevice,
        .device = device,
        .pVulkanFunctions = &funcs,
        .instance = instance,
        .vulkanApiVersion = vmaApiVersion,
    };
    vmaCreateAllocator(&allocatorInfo, &allocator);
    return allocator;
}

} // namespace filament::backend
