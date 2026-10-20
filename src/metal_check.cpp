#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <array>
#include <iostream>
#include <stdexcept>

int main() {
    try {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        if (!device) {
            std::cerr << "No Metal GPU is available to this process\n";
            return 3;
        }
        std::cout << "Device: " << device->name()->utf8String() << ", unified memory: " << device->hasUnifiedMemory()
                  << '\n';
        constexpr const char *source = R"METAL(
        #include <metal_stdlib>
        using namespace metal;
        kernel void own_square(device const float *a [[buffer(0)]], device float *b [[buffer(1)]],uint i [[thread_position_in_grid]]) { if(i<4)b[i]=a[i]*a[i]; }
    )METAL";
        NS::Error *error = nullptr;
        auto library =
            NS::TransferPtr(device->newLibrary(NS::String::string(source, NS::UTF8StringEncoding), nullptr, &error));
        if (!library)
            throw std::runtime_error(error ? error->localizedDescription()->utf8String()
                                           : "Cannot compile own Metal kernel");
        auto function = NS::TransferPtr(library->newFunction(NS::String::string("own_square", NS::UTF8StringEncoding)));
        auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
        if (!pipeline)
            throw std::runtime_error(error ? error->localizedDescription()->utf8String()
                                           : "Cannot create own compute pipeline");
        const std::array<float, 4> input{1, 2, 3, 4};
        auto a = NS::TransferPtr(device->newBuffer(input.data(), sizeof(input), MTL::ResourceStorageModeShared));
        auto b = NS::TransferPtr(device->newBuffer(sizeof(input), MTL::ResourceStorageModeShared));
        auto queue = NS::TransferPtr(device->newCommandQueue());
        if (!a || !b || !queue)
            throw std::runtime_error("Cannot allocate own Metal check");
        auto command = queue->commandBuffer();
        auto encoder = command->computeCommandEncoder();
        encoder->setComputePipelineState(pipeline.get());
        encoder->setBuffer(a.get(), 0, 0);
        encoder->setBuffer(b.get(), 0, 1);
        encoder->dispatchThreads(MTL::Size(4, 1, 1), MTL::Size(4, 1, 1));
        encoder->endEncoding();
        command->commit();
        command->waitUntilCompleted();
        if (command->status() == MTL::CommandBufferStatusError)
            throw std::runtime_error(command->error() ? command->error()->localizedDescription()->utf8String()
                                                      : "Own GPU check failed");
        const auto *result = static_cast<const float *>(b->contents());
        for (std::size_t i = 0; i < 4; ++i)
            if (result[i] != input[i] * input[i])
                throw std::runtime_error("Own GPU kernel returned wrong samples");
        std::cout << "Own C++/Metal kernel compiled and verified. No ML framework or model loaded.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
