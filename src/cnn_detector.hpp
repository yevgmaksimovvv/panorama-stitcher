#pragma once
#include "gpu_compute.hpp"
#include <array>
#include <filesystem>
#include <memory>
#include <vector>
namespace panorama {
struct CnnLayerConfig {
    std::uint32_t in_channels, out_channels, kernel, stride, pad, groups;
};
struct CnnWeights {
    std::uint32_t input_size = 320, classes = 20;
    std::vector<std::array<float, 2>> anchors{{16, 24}, {40, 56}, {80, 72}, {144, 128}, {240, 200}};
    std::vector<CnnLayerConfig> layers;
    std::vector<std::vector<float>> weights, gamma, beta, bias;
};
CnnWeights initialize_cnn(std::uint32_t input_size = 320, std::uint64_t seed = 0x636e6e6f776eULL);
void write_cnn(const std::filesystem::path &path, const CnnWeights &weights);
CnnWeights read_cnn(const std::filesystem::path &path);
class CnnDetector {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    CnnDetector(GpuCompute &gpu, const CnnWeights &weights, std::uint32_t batch);
    ~CnnDetector();
    CnnDetector(const CnnDetector &) = delete;
    CnnDetector &operator=(const CnnDetector &) = delete;
    const GpuArray &forward(const GpuArray &images);
    const GpuArray &backward(const GpuArray &output_gradient);
    void step(float learning_rate, float momentum = .9f, float weight_decay = .0005f);
    CnnWeights snapshot() const;
    std::span<float> layer_weights(std::size_t layer);
    std::span<const float> layer_gradient(std::size_t layer) const;
    std::uint32_t grid() const;
};
} // namespace panorama
