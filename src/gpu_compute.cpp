#include "gpu_compute.hpp"
#include "gpu_kernels.hpp"
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace panorama {
struct GpuCompute::Impl {
    NS::SharedPtr<NS::AutoreleasePool> pool;
    NS::SharedPtr<MTL::Device> device;
    NS::SharedPtr<MTL::CommandQueue> queue;
    NS::SharedPtr<MTL::Library> library;
    std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    Impl()
        : pool(NS::TransferPtr(NS::AutoreleasePool::alloc()->init())),
          device(NS::TransferPtr(MTL::CreateSystemDefaultDevice())) {
        if (!device)
            throw MetalDeviceUnavailable(
                "No Metal device available; native GPU access is required for own training backend");
        queue = NS::TransferPtr(device->newCommandQueue());
        NS::Error *error = nullptr;
        auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setFastMathEnabled(false);
        library = NS::TransferPtr(device->newLibrary(NS::String::string(own_training_kernels, NS::UTF8StringEncoding),
                                                     options.get(), &error));
        if (!queue || !library)
            throw std::runtime_error(error ? error->localizedDescription()->utf8String()
                                           : "Cannot compile own GPU training kernels");
    }
    MTL::ComputePipelineState *pipeline(std::string_view name) {
        const auto key = std::string(name);
        if (const auto it = pipelines.find(key); it != pipelines.end())
            return it->second.get();
        auto function = NS::TransferPtr(library->newFunction(NS::String::string(key.c_str(), NS::UTF8StringEncoding)));
        if (!function)
            throw std::invalid_argument("Unknown own GPU kernel");
        NS::Error *error = nullptr;
        auto state = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
        if (!state)
            throw std::runtime_error(error ? error->localizedDescription()->utf8String()
                                           : "Cannot create own GPU pipeline");
        auto *result = state.get();
        pipelines.emplace(key, std::move(state));
        return result;
    }
};
GpuCompute::GpuCompute() : impl_(std::make_unique<Impl>()) {}
GpuCompute::~GpuCompute() = default;
std::string GpuCompute::device_name() const { return impl_->device->name()->utf8String(); }
GpuArray GpuCompute::array(std::size_t count) {
    if (!count || count > 256'000'000)
        throw std::invalid_argument("Own GPU allocation budget exceeded");
    auto *buffer = impl_->device->newBuffer(count * sizeof(float), MTL::ResourceStorageModeShared);
    if (!buffer)
        throw std::runtime_error("Cannot allocate own GPU tensor");
    GpuArray out;
    out.handle_ = std::shared_ptr<void>(buffer, [](void *p) { static_cast<MTL::Buffer *>(p)->release(); });
    out.data_ = static_cast<float *>(buffer->contents());
    out.size_ = count;
    std::fill_n(out.data_, count, 0);
    return out;
}
void GpuCompute::run(std::span<const GpuDispatch> operations) {
    if (operations.empty() || operations.size() > 1000)
        throw std::invalid_argument("Invalid own GPU operation batch");
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto *command = impl_->queue->commandBuffer();
    for (const auto &op : operations) {
        if (op.buffers.empty() || op.buffers.size() > 16 || op.constants.size() > 4096 || !op.x || !op.y ||
            op.x > 1'000'000'000 / op.y)
            throw std::invalid_argument("Invalid own GPU dispatch budget");
        auto *pipeline = impl_->pipeline(op.kernel);
        auto *encoder = command->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline);
        for (std::size_t i = 0; i < op.buffers.size(); ++i) {
            if (!op.buffers[i] || !op.buffers[i]->handle_)
                throw std::invalid_argument("Null own GPU tensor");
            encoder->setBuffer(static_cast<MTL::Buffer *>(op.buffers[i]->handle_.get()), 0, i);
        }
        if (!op.constants.empty())
            encoder->setBytes(op.constants.data(), op.constants.size(), op.buffers.size());
        if (op.layout == GpuDispatch::Layout::TiledMatrix)
            encoder->dispatchThreadgroups(MTL::Size((op.x + 15) / 16, (op.y + 15) / 16, 1), MTL::Size(16, 16, 1));
        else if (op.layout == GpuDispatch::Layout::Reduction256)
            encoder->dispatchThreadgroups(MTL::Size(op.x, 1, 1), MTL::Size(256, 1, 1));
        else
            encoder->dispatchThreads(
                MTL::Size(op.x, 1, 1),
                MTL::Size(std::min(NS::UInteger(256), pipeline->maxTotalThreadsPerThreadgroup()), 1, 1));
        encoder->endEncoding();
    }
    command->commit();
    command->waitUntilCompleted();
    if (command->status() == MTL::CommandBufferStatusError)
        throw std::runtime_error(command->error() ? command->error()->localizedDescription()->utf8String()
                                                  : "Own GPU dispatch failed");
}
} // namespace panorama
