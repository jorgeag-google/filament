/*
 * Copyright (C) 2026 The Android Open Source Project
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

#ifndef TNT_FILAMENT_BACKEND_VULKAN_VULKANASYNCWORKER_H
#define TNT_FILAMENT_BACKEND_VULKAN_VULKANASYNCWORKER_H

#include "DriverBase.h"
#include "JobQueue.h"
#include "VulkanCommands.h"
#include "VulkanMemory.h"
#include "VulkanSemaphoreManager.h"
#include "VulkanStagePool.h"

#include "vulkan/memory/Resource.h"
#include "vulkan/memory/ResourceManager.h"
#include "vulkan/memory/ResourcePointer.h"
#include "vulkan/utils/TaskHandler.h"

#include <backend/DriverEnums.h>
#include <backend/platforms/VulkanPlatform.h>

#include <utils/Invocable.h>
#include <utils/Mutex.h>

#include <memory>
#include <vector>

namespace test {
struct VulkanAsyncWorkerTestPeer;
} // namespace test

namespace filament::backend {

// Executes asynchronous buffer uploads on a dedicated worker thread using its own Vulkan queue,
// command pool, semaphore pool, stage pool, VMA allocator, and ResourceManager.
//
// Because all staging segments and semaphores are allocated from and destroyed by the worker's
// private ResourceManager on the worker thread, VulkanStagePool, VulkanStage, VulkanSemaphore,
// and VmaAllocator require no cross-thread synchronization. Target resources owned by
// VulkanDriver's ResourceManager are retained strictly on the backend thread until the worker
// retires the corresponding job id, so target buffers do not need ThreadSafeResource either.
class VulkanAsyncWorker {
public:
    VulkanAsyncWorker(VulkanPlatform const* platform, VulkanContext const& context,
            backend::AsynchronousMode asynchronousMode,
            bool disableHandleUseAfterFreeCheck, bool disableHeapHandleTags);

    VulkanAsyncWorker(VulkanPlatform const* platform, VulkanContext const& context,
            VkQueue asyncQueue, uint32_t asyncQueueFamilyIndex,
            backend::AsynchronousMode asynchronousMode,
            bool disableHandleUseAfterFreeCheck, bool disableHeapHandleTags);

    // Must be called from the backend thread.
    // `target` is kept alive on the backend thread until `job` completes (or is canceled/abandoned)
    // and its GPU work has finished.
    void postUpdateJob(fvkmemory::resource_ptr<fvkmemory::Resource> target,
            utils::Invocable<void(VulkanCommandBuffer&, VulkanStagePool&)>&& job,
            AsyncCallId jobId, DriverBase::AsyncCompletion&& completion, JobQueue* queue);

    // Releases target resource_ptrs for jobs retired by the worker thread. Cheap when idle.
    // Must be called from the backend thread.
    void reclaimRetiredTargets();

    // Must be called from the backend thread.
    void gc();

    // Immediately destroys idle staging buffers on the worker thread.
    // Must be called from the backend thread.
    void evictAll();

    // Blocks until all posted jobs have completed and releases their target resource_ptrs.
    // Must be called from the backend thread.
    void runUntilComplete();

    // Stops the worker thread and destroys all worker-owned Vulkan/VMA/handle resources.
    // Must be called from the backend thread before VulkanDriver::mResourceManager.terminate().
    void terminate() noexcept;

    bool isAvailable() const noexcept { return mAsyncCommands != nullptr; }

private:
    friend struct ::test::VulkanAsyncWorkerTestPeer;

    struct InFlightTarget {
        AsyncCallId id;
        fvkmemory::resource_ptr<fvkmemory::Resource> resource;
    };

    void startTaskHandler();
    void retireTarget(AsyncCallId jobId);

    VmaAllocator mAllocator = VK_NULL_HANDLE;
    std::unique_ptr<fvkmemory::ResourceManager> mResourceManager;
    std::unique_ptr<VulkanSemaphoreManager> mSemaphoreManager;
    std::unique_ptr<VulkanCommands> mAsyncCommands;
    std::unique_ptr<VulkanStagePool> mStagePool;

    // Target resources held on behalf of in-flight worker jobs. Backend thread only.
    std::vector<InFlightTarget> mInFlightTargets;

    utils::Mutex mRetiredTargetsMutex;
    std::vector<AsyncCallId> mRetiredTargets UTILS_GUARDED_BY(mRetiredTargetsMutex);

    // Must be declared last: if terminate() was never called, ~TaskHandler() flushes pending
    // tasks which touch the members above, and members are destroyed in reverse declaration order.
    std::unique_ptr<fvkutils::TaskHandler> mTaskHandler;
};

} // namespace filament::backend

#endif // TNT_FILAMENT_BACKEND_VULKAN_VULKANASYNCWORKER_H
