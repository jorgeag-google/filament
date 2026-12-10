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

#include "VulkanCopyEngine.h"

#include "VulkanBufferProxy.h"

#include <utils/compiler.h>
#include <utils/debug.h>

#include <cstring>
#include <utility>

namespace filament::backend {

namespace {

// Tracks the lifecycle of an in-flight worker job associated with a queued AsyncUpdateRequest.
// If the job runs to completion, `markCompleted()` publishes State::COMPLETED with release
// semantics. If the job is destroyed before running (canceled via cancelAsyncJob() or dropped
// during shutdown), the destructor schedules AsyncCallStatus::CANCELED and publishes
// State::CANCELED with release semantics so the backend thread can safely retire the request.
template<typename Request>
class RequestGuard {
public:
    explicit RequestGuard(Request* request) noexcept : mRequest(request) {}

    RequestGuard(RequestGuard&& rhs) noexcept
            : mRequest(std::exchange(rhs.mRequest, nullptr)) {}

    RequestGuard(RequestGuard const&) = delete;
    RequestGuard& operator=(RequestGuard const&) = delete;
    RequestGuard& operator=(RequestGuard&&) = delete;

    void markCompleted() noexcept {
        Request* const request = std::exchange(mRequest, nullptr);
        assert_invariant(request);
        request->state.store(Request::State::COMPLETED, std::memory_order_release);
    }

    ~RequestGuard() {
        if (mRequest) {
            // Schedule CANCELED before publishing State::CANCELED; once the state store is
            // visible, the backend thread may immediately pop and destroy `*mRequest`.
            if (mRequest->completion) {
                mRequest->completion->schedule(AsyncCallStatus::CANCELED);
            }
            mRequest->state.store(Request::State::CANCELED, std::memory_order_release);
        }
    }

private:
    Request* mRequest;
};

} // anonymous namespace

VulkanCopyEngine::VulkanCopyEngine(DriverBase& driver, VmaAllocator allocator,
        VulkanStagePool& stagePool, VulkanCommands& commands,
        JobQueue* jobQueue, JobWorker* jobWorker) noexcept
        : mDriver(driver),
          mAllocator(allocator),
          mStagePool(stagePool),
          mCommands(commands),
          mJobQueue(jobQueue),
          mJobWorker(jobWorker) {}

VulkanCopyEngine::~VulkanCopyEngine() noexcept {
    assert_invariant(mPendingRequests.empty());
}

void VulkanCopyEngine::uploadBufferAsync(AsyncCallId const rawJobId,
        fvkmemory::resource_ptr<fvkmemory::Resource> owner,
        VulkanBufferProxy* proxy, BufferDescriptor&& data, uint32_t const byteOffset,
        CallbackHandler* handler, AsyncCallback const callback, void* user) {
    assert_invariant(mJobQueue);
    assert_invariant(proxy);

    fvkmemory::resource_ptr<VulkanBuffer> dstBuffer = proxy->getBuffer();
    assert_invariant(dstBuffer);

    UTILS_UNUSED_IN_RELEASE uint32_t const capacity = dstBuffer->getGpuBuffer()->numBytes;
    assert_invariant(data.size <= capacity && byteOffset <= capacity - data.size);

    // Zero-byte updates complete immediately without allocating staging memory or recording empty
    // GPU copies. Claiming `rawJobId` via cancel() both cleans up the pre-issued JobQueue slot and
    // detects if the caller already canceled the job before *AsyncR ran.
    if (UTILS_UNLIKELY(data.size == 0)) {
        DriverBase::AsyncBufferRelease<BufferDescriptor> bufferRelease(&mDriver, std::move(data));
        DriverBase::AsyncCompletion completion(&mDriver, handler, callback, user);
        if (mJobQueue->cancel(rawJobId)) {
            completion.schedule(AsyncCallStatus::COMPLETED);
        }
        return;
    }

    size_t const writeSize = data.size;
    fvkmemory::resource_ptr<VulkanStage::Segment> stage = mStagePool.acquireStage(writeSize);
    assert_invariant(stage && stage->memory() && stage->mapping());

    void* const stageMapping = stage->mapping();
    VmaAllocation const stageMemory = stage->memory();
    uint32_t const stageOffset = stage->offset();

    AsyncUpdateRequest& request = mPendingRequests.emplace_back(
            std::move(owner), std::move(dstBuffer), proxy, byteOffset,
            std::move(stage), writeSize, &mDriver, handler, callback, user);

    // Note on capture order: on cancellation, captures destroy in reverse order so `bufferRelease`
    // frees the host BufferDescriptor before `guard` schedules CANCELED and releases the request.
    AsyncCallId const pushedId = mJobQueue->push(
            [driver = &mDriver,
             allocator = mAllocator,
             stageMapping,
             stageMemory,
             stageOffset,
             writeSize,
             guard = RequestGuard<AsyncUpdateRequest>(&request),
             bufferRelease = DriverBase::AsyncBufferRelease<BufferDescriptor>(
                     &mDriver, std::move(data))]() mutable {
                BufferDescriptor hostData = bufferRelease.detach();
                assert_invariant(hostData.buffer != nullptr);
                memcpy(stageMapping, hostData.buffer, writeSize);
                vmaFlushAllocation(allocator, stageMemory, stageOffset, writeSize);
                // Free the host buffer immediately on the worker before publishing COMPLETED.
                {
                    DriverBase::AsyncBufferRelease<BufferDescriptor> releaseNow(
                            driver, std::move(hostData));
                }
                guard.markCompleted();
            },
            rawJobId);

    if (pushedId == JobQueue::InvalidJobId) {
        // The job was canceled between *AsyncS and *AsyncR (or the queue is stopping). Destroying
        // the unpushed lambda already released the host buffer and scheduled CANCELED.
        mPendingRequests.pop_back();
    }
}

void VulkanCopyEngine::flushPending(bool const inRenderPass) {
    while (!mPendingRequests.empty()) {
        AsyncUpdateRequest& request = mPendingRequests.front();
        AsyncUpdateRequest::State const state = request.state.load(std::memory_order_acquire);
        if (state == AsyncUpdateRequest::State::PENDING) {
            break;
        }
        if (state == AsyncUpdateRequest::State::COMPLETED) {
            if (inRenderPass) {
                break;
            }
            recordBufferCopy(request);
            if (request.completion) {
                request.completion->schedule(AsyncCallStatus::COMPLETED);
            }
        }
        mPendingRequests.pop_front();
    }
}

void VulkanCopyEngine::terminate() noexcept {
    if (mJobWorker) {
        mJobWorker->terminate();
    }
    flushPending(/* inRenderPass = */ false);
    assert_invariant(mPendingRequests.empty());
}

void VulkanCopyEngine::recordBufferCopy(AsyncUpdateRequest& request) {
    BufferCopyTarget& target = request.target;
    VulkanCommandBuffer& cmdbuf = VulkanBufferProxy::recordCopyFromStage(mCommands,
            target.dstBuffer, request.stage, target.byteOffset,
            static_cast<uint32_t>(request.writeSize));
    if (target.owner) {
        cmdbuf.acquire(target.owner);
    }
}

} // namespace filament::backend
