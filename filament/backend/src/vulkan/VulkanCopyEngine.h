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

#ifndef TNT_FILAMENT_BACKEND_VULKANCOPYENGINE_H
#define TNT_FILAMENT_BACKEND_VULKANCOPYENGINE_H

#include "DriverBase.h"
#include "JobQueue.h"
#include "VulkanBuffer.h"
#include "VulkanCommands.h"
#include "VulkanMemory.h"
#include "VulkanStagePool.h"

#include "vulkan/memory/Resource.h"
#include "vulkan/memory/ResourcePointer.h"

#include <backend/BufferDescriptor.h>
#include <backend/CallbackHandler.h>
#include <backend/DriverEnums.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>

namespace filament::backend {

class VulkanBufferProxy;

// Coordinates staged asynchronous CPU-to-GPU uploads on the Vulkan backend thread without
// introducing locks on existing backend subsystems (VMA, StagePool, VulkanCommands, or resource
// refcounts). The backend thread preallocates a mapped staging segment, dispatches CPU copy +
// cache flush work onto `JobQueue`/`JobWorker` (supporting both THREAD_PREFERRED and AMORTIZATION
// through the exact same flow), and records GPU copy commands and barriers during `flushPending()`.
class VulkanCopyEngine {
public:
    VulkanCopyEngine(DriverBase& driver, VmaAllocator allocator,
            VulkanStagePool& stagePool, VulkanCommands& commands,
            JobQueue* jobQueue, JobWorker* jobWorker) noexcept;
    ~VulkanCopyEngine() noexcept;

    VulkanCopyEngine(VulkanCopyEngine const&) = delete;
    VulkanCopyEngine& operator=(VulkanCopyEngine const&) = delete;

    // Enqueues an asynchronous buffer upload. Must be called on the backend thread.
    // `rawJobId` must be an untagged JobQueue ID previously issued via `jobQueue->issueJobId()`.
    void uploadBufferAsync(AsyncCallId rawJobId,
            fvkmemory::resource_ptr<fvkmemory::Resource> owner,
            VulkanBufferProxy* proxy, BufferDescriptor&& data, uint32_t byteOffset,
            CallbackHandler* handler, AsyncCallback callback, void* user);

    // Drains front COMPLETED/CANCELED requests in FIFO order, recording GPU copy commands and
    // barriers when outside a render pass. Stops at the first PENDING entry (or at the first
    // COMPLETED entry while inside a render pass). Must be called on the backend thread.
    void flushPending(bool inRenderPass);

    // Stops and joins/drains the worker, records any completed copies, and releases all staged
    // request resources. Must be called on the backend thread before driver teardown.
    void terminate() noexcept;

private:
    struct BufferCopyTarget {
        BufferCopyTarget(fvkmemory::resource_ptr<fvkmemory::Resource> owner,
                fvkmemory::resource_ptr<VulkanBuffer> dstBuffer,
                VulkanBufferProxy* proxy, uint32_t byteOffset) noexcept
                : owner(std::move(owner)),
                  dstBuffer(std::move(dstBuffer)),
                  proxy(proxy),
                  byteOffset(byteOffset) {
            if (this->dstBuffer) {
                this->dstBuffer->beginPendingAsyncUpload();
            }
        }

        ~BufferCopyTarget() noexcept {
            if (dstBuffer) {
                dstBuffer->endPendingAsyncUpload();
            }
        }

        BufferCopyTarget(BufferCopyTarget const&) = delete;
        BufferCopyTarget& operator=(BufferCopyTarget const&) = delete;
        BufferCopyTarget(BufferCopyTarget&&) = delete;
        BufferCopyTarget& operator=(BufferCopyTarget&&) = delete;

        fvkmemory::resource_ptr<fvkmemory::Resource> owner;
        fvkmemory::resource_ptr<VulkanBuffer> dstBuffer;
        VulkanBufferProxy* proxy = nullptr;
        uint32_t byteOffset = 0;
    };

    struct AsyncUpdateRequest {
        enum class State : uint8_t { PENDING, COMPLETED, CANCELED };

        AsyncUpdateRequest(fvkmemory::resource_ptr<fvkmemory::Resource> owner,
                fvkmemory::resource_ptr<VulkanBuffer> dstBuffer,
                VulkanBufferProxy* proxy, uint32_t byteOffset,
                fvkmemory::resource_ptr<VulkanStage::Segment> stage,
                size_t writeSize,
                DriverBase* driver, CallbackHandler* handler,
                AsyncCallback callback, void* user) noexcept
                : target(std::move(owner), std::move(dstBuffer), proxy, byteOffset),
                  stage(std::move(stage)),
                  writeSize(writeSize),
                  completion(std::in_place, driver, handler, callback, user) {}

        AsyncUpdateRequest(AsyncUpdateRequest const&) = delete;
        AsyncUpdateRequest& operator=(AsyncUpdateRequest const&) = delete;
        AsyncUpdateRequest(AsyncUpdateRequest&&) = delete;
        AsyncUpdateRequest& operator=(AsyncUpdateRequest&&) = delete;

        BufferCopyTarget target;
        fvkmemory::resource_ptr<VulkanStage::Segment> stage;
        size_t writeSize = 0;
        std::optional<DriverBase::AsyncCompletion> completion;
        std::atomic<State> state{ State::PENDING };
    };

    void recordBufferCopy(AsyncUpdateRequest& request);

    DriverBase& mDriver;
    VmaAllocator mAllocator;
    VulkanStagePool& mStagePool;
    VulkanCommands& mCommands;
    JobQueue* mJobQueue;
    JobWorker* mJobWorker;

    // Deque guarantees stable element addresses across emplace_back/pop_front/pop_back so worker
    // lambdas can safely publish `AsyncUpdateRequest::state` without locks.
    std::deque<AsyncUpdateRequest> mPendingRequests;
};

} // namespace filament::backend

#endif // TNT_FILAMENT_BACKEND_VULKANCOPYENGINE_H
