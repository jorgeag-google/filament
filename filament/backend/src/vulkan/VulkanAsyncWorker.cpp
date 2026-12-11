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

#include "VulkanAsyncWorker.h"

#include "VulkanConstants.h"

#include <utils/compiler.h>
#include <utils/debug.h>

#include <algorithm>
#include <utility>

namespace filament::backend {

namespace {

// The worker's private ResourceManager only allocates short-lived VulkanSemaphore and
// VulkanStage::Segment handles. HandleAllocator touches pages lazily, so a modest arena suffices.
constexpr size_t ASYNC_HANDLE_ARENA_SIZE = 256u * 1024u;

} // anonymous namespace

VulkanAsyncWorker::VulkanAsyncWorker(VulkanPlatform const* platform, VulkanContext const& context,
        backend::AsynchronousMode asynchronousMode,
        bool disableHandleUseAfterFreeCheck, bool disableHeapHandleTags)
    : VulkanAsyncWorker(platform, context, platform->getAsyncQueue(),
              platform->getAsyncQueueFamilyIndex(), asynchronousMode,
              disableHandleUseAfterFreeCheck, disableHeapHandleTags) {}

VulkanAsyncWorker::VulkanAsyncWorker(VulkanPlatform const* platform, VulkanContext const& context,
        VkQueue asyncQueue, uint32_t asyncQueueFamilyIndex,
        backend::AsynchronousMode asynchronousMode,
        bool disableHandleUseAfterFreeCheck, bool disableHeapHandleTags) {
    bool const asyncWorkerAvailable = ASYNC_VER_2 && UTILS_HAS_THREADING &&
            asynchronousMode == AsynchronousMode::THREAD_PREFERRED &&
            asyncQueue != VK_NULL_HANDLE;
    if (asyncWorkerAvailable) {
        mAllocator = createVmaAllocator(platform->getInstance(), platform->getPhysicalDevice(),
                platform->getDevice());
        mResourceManager = std::make_unique<fvkmemory::ResourceManager>(ASYNC_HANDLE_ARENA_SIZE,
                disableHandleUseAfterFreeCheck, disableHeapHandleTags);
        mSemaphoreManager = std::make_unique<VulkanSemaphoreManager>(platform->getDevice(),
                mResourceManager.get());
        mAsyncCommands = std::make_unique<VulkanCommands>(
                platform->getDevice(),
                asyncQueue,
                asyncQueueFamilyIndex,
                platform->getProtectedGraphicsQueue(),
                platform->getProtectedGraphicsQueueFamilyIndex(),
                context,
                mSemaphoreManager.get());
        mStagePool = std::make_unique<VulkanStagePool>(
                mAllocator,
                mResourceManager.get(),
                mAsyncCommands.get(),
                platform->getPhysicalDevice(),
                &context.getPhysicalDeviceLimits());
    }
}

void VulkanAsyncWorker::terminate() noexcept {
    if (mTaskHandler) {
        mTaskHandler->shutdown();
        mTaskHandler.reset();
    }
    reclaimRetiredTargets();
    assert_invariant(mInFlightTargets.empty());

    if (mAsyncCommands) {
        mAsyncCommands->terminate();
        mAsyncCommands.reset();
    }
    if (mResourceManager) {
        // Destroy all worker-owned VulkanSemaphore and VulkanStage::Segment handles so their
        // destructors recycle into mSemaphoreManager and mStagePool before those pools terminate.
        mResourceManager->terminate();
    }
    if (mStagePool) {
        mStagePool->terminate();
        mStagePool.reset();
    }
    if (mSemaphoreManager) {
        mSemaphoreManager->terminate();
        mSemaphoreManager.reset();
    }
    mResourceManager.reset();
    if (mAllocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(mAllocator);
        mAllocator = VK_NULL_HANDLE;
    }
}

void VulkanAsyncWorker::reclaimRetiredTargets() {
    if (UTILS_LIKELY(mInFlightTargets.empty())) {
        return;
    }
    std::vector<AsyncCallId> retired;
    {
        utils::LockGuard const lock(mRetiredTargetsMutex);
        if (mRetiredTargets.empty()) {
            return;
        }
        std::swap(retired, mRetiredTargets);
    }
    for (AsyncCallId const jobId : retired) {
        auto const pos = std::find_if(mInFlightTargets.begin(), mInFlightTargets.end(),
                [jobId](InFlightTarget const& entry) { return entry.id == jobId; });
        assert_invariant(pos != mInFlightTargets.end());
        if (UTILS_LIKELY(pos != mInFlightTargets.end())) {
            if (pos != mInFlightTargets.end() - 1) {
                *pos = std::move(mInFlightTargets.back());
            }
            mInFlightTargets.pop_back();
        }
    }
}

void VulkanAsyncWorker::retireTarget(AsyncCallId const jobId) {
    utils::LockGuard const lock(mRetiredTargetsMutex);
    mRetiredTargets.push_back(jobId);
}

void VulkanAsyncWorker::gc() {
    reclaimRetiredTargets();
    if (mTaskHandler) {
        mTaskHandler->post([this](bool const executed) {
            if (!executed) {
                return;
            }
            mAsyncCommands->gc();
            mResourceManager->gc();
            mStagePool->gc();
        });
    }
}

void VulkanAsyncWorker::evictAll() {
    reclaimRetiredTargets();
    if (mTaskHandler) {
        mTaskHandler->post([this](bool const executed) {
            if (!executed) {
                return;
            }
            mAsyncCommands->gc();
            mResourceManager->gc();
            mStagePool->evictAll();
        });
    }
}

void VulkanAsyncWorker::runUntilComplete() {
    if (mTaskHandler) {
        mTaskHandler->drain();
    }
    reclaimRetiredTargets();
}

void VulkanAsyncWorker::postUpdateJob(fvkmemory::resource_ptr<fvkmemory::Resource> target,
        utils::Invocable<void(VulkanCommandBuffer&, VulkanStagePool&)>&& job,
        AsyncCallId const jobId, DriverBase::AsyncCompletion&& completion, JobQueue* queue) {
    assert_invariant(isAvailable());
    reclaimRetiredTargets();

    // Record the target before posting so retireTarget() can never outrace insertion.
    mInFlightTargets.push_back({ jobId, std::move(target) });

    startTaskHandler();
    mTaskHandler->post([this, job = std::move(job), jobId, queue,
                completion = std::move(completion)](bool const executed) mutable {
            // Always remove the pre-issued placeholder from JobQueue (even when !executed during
            // shutdown), otherwise ~JobQueue() asserts on the dangling empty entry.
            // If cancel() returns false, the user already called cancelAsyncJob(jobId).
            bool const claimed = queue->cancel(jobId);
            if (executed && claimed) {
                VulkanCommandBuffer& commands = mAsyncCommands->get();
                job(commands, *mStagePool);
                mAsyncCommands->flush();
                mAsyncCommands->wait();
                // Reclaim completed command buffers and worker-owned segments immediately so
                // back-to-back async uploads within the same frame reuse staging memory.
                mAsyncCommands->gc();
                mResourceManager->gc();
                mStagePool->reclaimCompleted();
                queue->push([completion = std::move(completion)]() mutable {
                    completion.schedule(AsyncCallStatus::COMPLETED);
                });
            }
            retireTarget(jobId);
        });
}

void VulkanAsyncWorker::startTaskHandler() {
    // We don't create a task handler (start a thread) unless an async method is called.
    if (!mTaskHandler) {
        mTaskHandler = std::make_unique<fvkutils::TaskHandler>();
    }
}

} // namespace filament::backend
