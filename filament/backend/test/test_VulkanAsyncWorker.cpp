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

#include "BackendTest.h"
#include "Lifetimes.h"
#include "ShaderGenerator.h"
#include "Skip.h"
#include "Workarounds.h"

#include "JobQueue.h"
#include "vulkan/VulkanAsyncWorker.h"
#include "vulkan/VulkanConstants.h"
#include "vulkan/VulkanDriver.h"
#include "vulkan/VulkanHandles.h"
#include "vulkan/VulkanStagePool.h"

#include <backend/BufferDescriptor.h>
#include <backend/DriverEnums.h>
#include <backend/Handle.h>
#include <backend/PipelineState.h>
#include <backend/PixelBufferDescriptor.h>
#include <backend/Program.h>

#include <math/vec2.h>
#include <math/vec4.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace test {

using namespace filament;
using namespace filament::backend;
using namespace filament::math;

struct VulkanAsyncWorkerTestPeer {
    static VulkanPlatform const* platform(VulkanDriver const& driver) noexcept {
        return driver.mPlatform;
    }
    static VulkanContext const& context(VulkanDriver const& driver) noexcept {
        return driver.mContext;
    }
    static fvkmemory::ResourceManager* resourceManager(VulkanDriver& driver) noexcept {
        return &driver.mResourceManager;
    }
    static size_t driverStageCount(VulkanDriver const& driver) noexcept {
        return driver.mStagePool.mStages.size();
    }
    static size_t workerStageCount(VulkanAsyncWorker const& worker) noexcept {
        return worker.mStagePool ? worker.mStagePool->mStages.size() : 0;
    }
    static size_t workerFreeLargeStageCount(VulkanAsyncWorker const& worker) noexcept {
        return worker.mStagePool ? worker.mStagePool->mFreeLargeStages.size() : 0;
    }
    static size_t workerInFlightTargetCount(VulkanAsyncWorker const& worker) noexcept {
        return worker.mInFlightTargets.size();
    }
    static void updateIndexBufferWithStaging(VulkanDriver& driver, VulkanIndexBuffer* ib,
            BufferDescriptor&& p, uint32_t byteOffset, VulkanCommandBuffer& commands,
            VulkanStagePool& stagePool) {
        driver.updateIndexBufferWithStaging(ib, std::move(p), byteOffset, commands, stagePool);
    }
    static void updateBufferObjectWithStaging(VulkanDriver& driver, VulkanBufferObject* bo,
            BufferDescriptor&& bd, uint32_t byteOffset, VulkanCommandBuffer& commands,
            VulkanStagePool& stagePool) {
        driver.updateBufferObjectWithStaging(bo, std::move(bd), byteOffset, commands, stagePool);
    }
};

namespace {

class VulkanAsyncWorkerTest : public BackendTest {
protected:
    void SetUp() override {
        SKIP_IF_NOT(Backend::VULKAN, "VulkanAsyncWorker is a Vulkan backend component");
        BackendTest::SetUp();
    }

    VulkanDriver& vkDriver() {
        return static_cast<VulkanDriver&>(getDriver());
    }

    // Creates a VulkanAsyncWorker bound to the platform's graphics queue so these tests exercise
    // the full worker pipeline even on single-queue devices (such as llvmpipe). The test ensures
    // the driver's graphics queue is idle before posting and calls runUntilComplete() before
    // submitting any main-driver work.
    VulkanAsyncWorker makeTestWorker() {
        auto const& drv = vkDriver();
        VulkanPlatform const* platform = VulkanAsyncWorkerTestPeer::platform(drv);
        return VulkanAsyncWorker(platform, VulkanAsyncWorkerTestPeer::context(drv),
                platform->getGraphicsQueue(), platform->getGraphicsQueueFamilyIndex(),
                AsynchronousMode::THREAD_PREFERRED, false, false);
    }

    static BufferDescriptor makeBufferDescriptor(void const* src, size_t numBytes,
            std::atomic<int>* releaseCount = nullptr) {
        void* copy = std::malloc(numBytes);
        std::memcpy(copy, src, numBytes);
        return BufferDescriptor(copy, numBytes,
                [](void* buffer, size_t, void* user) {
                    std::free(buffer);
                    if (user) {
                        static_cast<std::atomic<int>*>(user)->fetch_add(1,
                                std::memory_order_relaxed);
                    }
                },
                releaseCount);
    }

    static void drainJobQueue(JobQueue& queue) {
        while (auto job = queue.pop(/* shouldBlock = */ false)) {
            job();
        }
    }
};

} // namespace

TEST_F(VulkanAsyncWorkerTest, UnavailableWithoutQueueOrThreadPreferredMode) {
    auto const& drv = vkDriver();
    VulkanPlatform const* platform = VulkanAsyncWorkerTestPeer::platform(drv);
    VulkanContext const& context = VulkanAsyncWorkerTestPeer::context(drv);

    {
        VulkanAsyncWorker noQueue(platform, context, VK_NULL_HANDLE, 0,
                AsynchronousMode::THREAD_PREFERRED, false, false);
        EXPECT_FALSE(noQueue.isAvailable());
        noQueue.gc();
        noQueue.evictAll();
        noQueue.runUntilComplete();
        noQueue.terminate();
    }

    {
        VulkanAsyncWorker amortized(platform, context, platform->getGraphicsQueue(),
                platform->getGraphicsQueueFamilyIndex(), AsynchronousMode::AMORTIZATION,
                false, false);
        EXPECT_FALSE(amortized.isAvailable());
        amortized.gc();
        amortized.evictAll();
        amortized.runUntilComplete();
        amortized.terminate();
    }
}

TEST_F(VulkanAsyncWorkerTest, UploadVertexAndIndexBuffersAndRender) {
    if (!ASYNC_VER_2) {
        GTEST_SKIP() << "ASYNC_VER_2 is disabled";
    }

    constexpr uint32_t kSize = 8;
    auto& api = getDriverApi();
    auto swapChain = addCleanup(createSwapChain());
    api.makeCurrent(swapChain, swapChain);

    TextureHandle colorTex = addCleanup(api.createTexture(SamplerType::SAMPLER_2D, 1,
            TextureFormat::RGBA8, 1, kSize, kSize, 1,
            TextureUsage::COLOR_ATTACHMENT TEXTURE_USAGE_READ_PIXELS));
    RenderTargetHandle rt = addCleanup(api.createRenderTarget(TargetBufferFlags::COLOR0,
            kSize, kSize, 1, 1, { { colorTex } }, {}, {}));

    // Create vertex and index buffers on the backend thread, then flush so the graphics queue is
    // completely idle before the test worker submits to it.
    static constexpr float2 kVertices[3] = {
        { -1.0f, -1.0f },
        {  3.0f, -1.0f },
        { -1.0f,  3.0f },
    };
    static constexpr uint32_t kIndices[3] = { 0, 1, 2 };

    BufferObjectHandle vbo = addCleanup(api.createBufferObject(sizeof(kVertices),
            BufferObjectBinding::VERTEX, BufferUsage::STATIC));
    IndexBufferHandle ibo = addCleanup(api.createIndexBuffer(ElementType::UINT, 3,
            BufferUsage::STATIC));

    AttributeArray attributes = {};
    attributes[0] = Attribute{
        .offset = 0,
        .stride = sizeof(float2),
        .buffer = 0,
        .type = ElementType::FLOAT2,
        .flags = 0,
    };
    VertexBufferInfoHandle vbi = addCleanup(api.createVertexBufferInfo(1, 1, attributes));
    VertexBufferHandle vb = addCleanup(api.createVertexBuffer(3, vbi));
    api.setVertexBufferObject(vb, 0, vbo);
    RenderPrimitiveHandle rp = addCleanup(api.createRenderPrimitive(vb, ibo,
            PrimitiveType::TRIANGLES));

    flushAndWait();

    auto& drv = vkDriver();
    size_t const driverStagesBefore = VulkanAsyncWorkerTestPeer::driverStageCount(drv);

    VulkanAsyncWorker worker = makeTestWorker();
    ASSERT_TRUE(worker.isAvailable());
    JobQueue::Ptr jobQueue = JobQueue::create();

    std::atomic<int> completedCount{ 0 };
    std::atomic<int> releasedCount{ 0 };

    auto* resMgr = VulkanAsyncWorkerTestPeer::resourceManager(drv);
    auto boPtr = fvkmemory::resource_ptr<VulkanBufferObject>::cast(resMgr, vbo);
    auto ibPtr = fvkmemory::resource_ptr<VulkanIndexBuffer>::cast(resMgr, ibo);

    AsyncCallId const vboJobId = jobQueue->issueJobId();
    VulkanBufferObject* const rawBo = boPtr.get();
    worker.postUpdateJob(
            boPtr,
            [&drv, rawBo,
                    bufferRelease = DriverBase::AsyncBufferRelease(
                            &drv, makeBufferDescriptor(kVertices, sizeof(kVertices), &releasedCount))](
                    VulkanCommandBuffer& cmdbuf, VulkanStagePool& stagePool) mutable {
                VulkanAsyncWorkerTestPeer::updateBufferObjectWithStaging(drv, rawBo,
                        bufferRelease.detach(), 0, cmdbuf, stagePool);
            },
            vboJobId,
            DriverBase::AsyncCompletion(&drv, nullptr,
                    [](void* user, AsyncCallStatus status) {
                        EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
                        static_cast<std::atomic<int>*>(user)->fetch_add(1);
                    },
                    &completedCount),
            jobQueue.get());

    AsyncCallId const iboJobId = jobQueue->issueJobId();
    VulkanIndexBuffer* const rawIb = ibPtr.get();
    worker.postUpdateJob(
            ibPtr,
            [&drv, rawIb,
                    bufferRelease = DriverBase::AsyncBufferRelease(
                            &drv, makeBufferDescriptor(kIndices, sizeof(kIndices), &releasedCount))](
                    VulkanCommandBuffer& cmdbuf, VulkanStagePool& stagePool) mutable {
                VulkanAsyncWorkerTestPeer::updateIndexBufferWithStaging(drv, rawIb,
                        bufferRelease.detach(), 0, cmdbuf, stagePool);
            },
            iboJobId,
            DriverBase::AsyncCompletion(&drv, nullptr,
                    [](void* user, AsyncCallStatus status) {
                        EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
                        static_cast<std::atomic<int>*>(user)->fetch_add(1);
                    },
                    &completedCount),
            jobQueue.get());

    worker.runUntilComplete();
    drainJobQueue(*jobQueue);
    drv.purge();

    EXPECT_EQ(completedCount.load(), 2);
    EXPECT_EQ(releasedCount.load(), 2);
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerInFlightTargetCount(worker), 0u);
    // Main driver's stage pool must not have been touched by the worker.
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::driverStageCount(drv), driverStagesBefore);
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerStageCount(worker), 1u);

    worker.terminate();
    jobQueue->stop();

    // Render using the asynchronously uploaded vertex and index buffers and verify pixels!
    static constexpr const char* kVertexShader = R"(#version 450 core
layout(location = 0) in vec4 mesh_position;
void main() {
    gl_Position = vec4(mesh_position.xy, 0.0, 1.0);
#if defined(TARGET_VULKAN_ENVIRONMENT)
    gl_Position.y = -gl_Position.y;
#endif
}
)";
    static constexpr const char* kFragmentShader = R"(#version 450 core
layout(location = 0) out vec4 fragColor;
void main() {
    fragColor = vec4(0.0, 1.0, 0.0, 1.0);
}
)";
    ShaderGenerator shaderGen(kVertexShader, kFragmentShader, sBackend, sIsMobilePlatform);
    Program program = shaderGen.getProgram(api);
    ProgramHandle progHandle = addCleanup(api.createProgram(std::move(program)));

    PipelineState ps = getColorWritePipelineState();
    ps.program = progHandle;
    ps.primitiveType = PrimitiveType::TRIANGLES;
    ps.vertexBufferInfo = vbi;

    RenderPassParams params = getClearColorDepthRenderPass(double4(1.0, 0.0, 0.0, 1.0));
    params.flags.clear = TargetBufferFlags::COLOR0;
    params.viewport = { 0, 0, kSize, kSize };

    api.beginFrame(0, 0, 0);
    api.beginRenderPass(rt, params);
    api.bindPipeline(ps);
    api.bindRenderPrimitive(rp);
    api.draw2(0, 3, 1);
    api.endRenderPass();

    std::vector<uint8_t> pixels(kSize * kSize * 4, 0);
    PixelBufferDescriptor pbd(pixels.data(), pixels.size(), PixelDataFormat::RGBA,
            PixelDataType::UBYTE);
    api.readPixels(rt, 0, 0, kSize, kSize, std::move(pbd));
    api.endFrame(0);
    flushAndWait();

    // Every pixel should be green (0, 255, 0, 255), proving both vertex and index buffers
    // uploaded correctly via the async worker's isolated stage pool.
    EXPECT_EQ(pixels[0], 0);
    EXPECT_EQ(pixels[1], 255);
    EXPECT_EQ(pixels[2], 0);
    EXPECT_EQ(pixels[3], 255);
}

TEST_F(VulkanAsyncWorkerTest, BurstAndLargeStageUploadsReuseAndEvictStages) {
    if (!ASYNC_VER_2) {
        GTEST_SKIP() << "ASYNC_VER_2 is disabled";
    }

    auto& api = getDriverApi();
    constexpr uint32_t kSmallBytes = 4096;
    // Larger than VulkanStagePool's 1 MiB STAGE_SIZE to exercise acquireLargeStage() & eviction.
    constexpr uint32_t kLargeBytes = 2u * 1024u * 1024u;

    BufferObjectHandle smallBo = addCleanup(api.createBufferObject(kSmallBytes,
            BufferObjectBinding::VERTEX, BufferUsage::STATIC));
    BufferObjectHandle largeBo = addCleanup(api.createBufferObject(kLargeBytes,
            BufferObjectBinding::VERTEX, BufferUsage::STATIC));
    flushAndWait();

    auto& drv = vkDriver();
    auto* resMgr = VulkanAsyncWorkerTestPeer::resourceManager(drv);
    auto smallPtr = fvkmemory::resource_ptr<VulkanBufferObject>::cast(resMgr, smallBo);
    auto largePtr = fvkmemory::resource_ptr<VulkanBufferObject>::cast(resMgr, largeBo);

    VulkanAsyncWorker worker = makeTestWorker();
    ASSERT_TRUE(worker.isAvailable());
    JobQueue::Ptr jobQueue = JobQueue::create();

    std::atomic<int> completedCount{ 0 };
    std::atomic<int> releasedCount{ 0 };

    // Post more jobs than FVK_MAX_COMMAND_BUFFERS (45) to verify command buffer, semaphore, and
    // staging buffer reuse on the worker thread.
    constexpr int kBurstCount = FVK_MAX_COMMAND_BUFFERS + 15;
    std::vector<uint8_t> smallPayload(kSmallBytes, 0x5Au);
    for (int i = 0; i < kBurstCount; ++i) {
        AsyncCallId const jobId = jobQueue->issueJobId();
        VulkanBufferObject* const rawBo = smallPtr.get();
        worker.postUpdateJob(
                smallPtr,
                [&drv, rawBo,
                        bufferRelease = DriverBase::AsyncBufferRelease(&drv,
                                makeBufferDescriptor(smallPayload.data(), smallPayload.size(),
                                        &releasedCount))](
                        VulkanCommandBuffer& cmdbuf, VulkanStagePool& stagePool) mutable {
                    VulkanAsyncWorkerTestPeer::updateBufferObjectWithStaging(drv, rawBo,
                            bufferRelease.detach(), 0, cmdbuf, stagePool);
                },
                jobId,
                DriverBase::AsyncCompletion(&drv, nullptr,
                        [](void* user, AsyncCallStatus status) {
                            EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
                            static_cast<std::atomic<int>*>(user)->fetch_add(1);
                        },
                        &completedCount),
                jobQueue.get());
    }

    // Also upload a large (> 1 MiB) buffer to test large-stage allocation & recycling.
    std::vector<uint8_t> largePayload(kLargeBytes, 0xA5u);
    {
        AsyncCallId const jobId = jobQueue->issueJobId();
        VulkanBufferObject* const rawBo = largePtr.get();
        worker.postUpdateJob(
                largePtr,
                [&drv, rawBo,
                        bufferRelease = DriverBase::AsyncBufferRelease(&drv,
                                makeBufferDescriptor(largePayload.data(), largePayload.size(),
                                        &releasedCount))](
                        VulkanCommandBuffer& cmdbuf, VulkanStagePool& stagePool) mutable {
                    VulkanAsyncWorkerTestPeer::updateBufferObjectWithStaging(drv, rawBo,
                            bufferRelease.detach(), 0, cmdbuf, stagePool);
                },
                jobId,
                DriverBase::AsyncCompletion(&drv, nullptr,
                        [](void* user, AsyncCallStatus status) {
                            EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
                            static_cast<std::atomic<int>*>(user)->fetch_add(1);
                        },
                        &completedCount),
                jobQueue.get());
    }

    worker.runUntilComplete();
    drainJobQueue(*jobQueue);
    drv.purge();

    EXPECT_EQ(completedCount.load(), kBurstCount + 1);
    EXPECT_EQ(releasedCount.load(), kBurstCount + 1);
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerInFlightTargetCount(worker), 0u);
    // All 60 small uploads should have reused a single 1 MiB stage via reclaimCompleted().
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerStageCount(worker), 1u);
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerFreeLargeStageCount(worker), 1u);

    // Advance worker GC past TIME_BEFORE_EVICTION (3) frames so the large stage is evicted.
    for (int i = 0; i < 6; ++i) {
        worker.gc();
    }
    worker.runUntilComplete();
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerFreeLargeStageCount(worker), 0u);

    // evictAll() should destroy the remaining idle standard stage.
    worker.evictAll();
    worker.runUntilComplete();
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerStageCount(worker), 0u);

    worker.terminate();
    jobQueue->stop();
}

TEST_F(VulkanAsyncWorkerTest, CanceledJobReclaimsTargetAndBufferDescriptor) {
    if (!ASYNC_VER_2) {
        GTEST_SKIP() << "ASYNC_VER_2 is disabled";
    }

    auto& api = getDriverApi();
    constexpr uint32_t kBytes = 256;
    BufferObjectHandle bo = addCleanup(api.createBufferObject(kBytes,
            BufferObjectBinding::UNIFORM, BufferUsage::STATIC));
    flushAndWait();

    auto& drv = vkDriver();
    auto* resMgr = VulkanAsyncWorkerTestPeer::resourceManager(drv);
    auto boPtr = fvkmemory::resource_ptr<VulkanBufferObject>::cast(resMgr, bo);

    VulkanAsyncWorker worker = makeTestWorker();
    ASSERT_TRUE(worker.isAvailable());
    JobQueue::Ptr jobQueue = JobQueue::create();

    std::atomic<int> releasedCount{ 0 };
    std::atomic<int> canceledCount{ 0 };
    std::atomic<bool> jobExecuted{ false };

    // Cancel the jobId before posting so the worker sees claimed == false.
    AsyncCallId const jobId = jobQueue->issueJobId();
    ASSERT_TRUE(jobQueue->cancel(jobId));

    std::vector<uint8_t> payload(kBytes, 0xCCu);
    VulkanBufferObject* const rawBo = boPtr.get();
    worker.postUpdateJob(
            boPtr,
            [&drv, rawBo, &jobExecuted,
                    bufferRelease = DriverBase::AsyncBufferRelease(&drv,
                            makeBufferDescriptor(payload.data(), payload.size(), &releasedCount))](
                    VulkanCommandBuffer& cmdbuf, VulkanStagePool& stagePool) mutable {
                jobExecuted.store(true);
                VulkanAsyncWorkerTestPeer::updateBufferObjectWithStaging(drv, rawBo,
                        bufferRelease.detach(), 0, cmdbuf, stagePool);
            },
            jobId,
            DriverBase::AsyncCompletion(&drv, nullptr,
                    [](void* user, AsyncCallStatus status) {
                        EXPECT_EQ(status, AsyncCallStatus::CANCELED);
                        static_cast<std::atomic<int>*>(user)->fetch_add(1);
                    },
                    &canceledCount),
            jobQueue.get());

    worker.runUntilComplete();
    drainJobQueue(*jobQueue);
    drv.purge();

    EXPECT_FALSE(jobExecuted.load());
    EXPECT_EQ(canceledCount.load(), 1);
    EXPECT_EQ(releasedCount.load(), 1);
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerInFlightTargetCount(worker), 0u);
    // No stage should have been allocated for a canceled job.
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerStageCount(worker), 0u);

    worker.terminate();
    jobQueue->stop();
}

TEST_F(VulkanAsyncWorkerTest, TargetRemainsAliveUntilWorkerFinishesAfterBackendDestroy) {
    if (!ASYNC_VER_2) {
        GTEST_SKIP() << "ASYNC_VER_2 is disabled";
    }

    auto& api = getDriverApi();
    constexpr uint32_t kBytes = 1024;
    // Do not register with addCleanup: this test destroys the buffer explicitly while in flight.
    BufferObjectHandle bo = api.createBufferObject(kBytes,
            BufferObjectBinding::VERTEX, BufferUsage::STATIC);
    flushAndWait();

    auto& drv = vkDriver();
    auto* resMgr = VulkanAsyncWorkerTestPeer::resourceManager(drv);
    auto boPtr = fvkmemory::resource_ptr<VulkanBufferObject>::cast(resMgr, bo);

    VulkanAsyncWorker worker = makeTestWorker();
    ASSERT_TRUE(worker.isAvailable());
    JobQueue::Ptr jobQueue = JobQueue::create();

    std::atomic<int> completedCount{ 0 };
    std::atomic<int> releasedCount{ 0 };
    std::vector<uint8_t> payload(kBytes, 0x77u);

    AsyncCallId const jobId = jobQueue->issueJobId();
    VulkanBufferObject* const rawBo = boPtr.get();
    worker.postUpdateJob(
            boPtr,
            [&drv, rawBo,
                    bufferRelease = DriverBase::AsyncBufferRelease(&drv,
                            makeBufferDescriptor(payload.data(), payload.size(), &releasedCount))](
                    VulkanCommandBuffer& cmdbuf, VulkanStagePool& stagePool) mutable {
                VulkanAsyncWorkerTestPeer::updateBufferObjectWithStaging(drv, rawBo,
                        bufferRelease.detach(), 0, cmdbuf, stagePool);
            },
            jobId,
            DriverBase::AsyncCompletion(&drv, nullptr,
                    [](void* user, AsyncCallStatus status) {
                        EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
                        static_cast<std::atomic<int>*>(user)->fetch_add(1);
                    },
                    &completedCount),
            jobQueue.get());

    // Drop our local reference and destroy the handle on the backend thread immediately; the
    // worker's backend-thread mInFlightTargets entry must keep the VulkanBufferObject alive until
    // the upload completes and is reclaimed.
    boPtr = {};
    api.destroyBufferObject(bo);
    executeCommands();

    worker.runUntilComplete();
    drainJobQueue(*jobQueue);
    drv.purge();

    EXPECT_EQ(completedCount.load(), 1);
    EXPECT_EQ(releasedCount.load(), 1);
    EXPECT_EQ(VulkanAsyncWorkerTestPeer::workerInFlightTargetCount(worker), 0u);

    worker.terminate();
    jobQueue->stop();
}

} // namespace test
