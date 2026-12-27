#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace panorama {
struct MetalDeviceUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};
class GpuArray {
    std::shared_ptr<void> handle_;
    float *data_ = nullptr;
    std::size_t size_ = 0;
    friend class GpuCompute;

  public:
    GpuArray() = default;
    std::size_t size() const noexcept { return size_; }
    std::span<float> values() noexcept { return {data_, size_}; }
    std::span<const float> values() const noexcept { return {data_, size_}; }
};
struct GpuDispatch {
    std::string_view kernel;
    std::vector<const GpuArray *> buffers;
    std::vector<std::byte> constants;
    std::size_t x = 1, y = 1;
    enum class Layout { Linear, TiledMatrix, Reduction256 } layout = Layout::Linear;
};
template <class T> std::vector<std::byte> gpu_parameters(const T &value) {
    const auto bytes = std::as_bytes(std::span{&value, 1});
    return {bytes.begin(), bytes.end()};
}
class GpuCompute {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    GpuCompute();
    ~GpuCompute();
    GpuCompute(const GpuCompute &) = delete;
    GpuCompute &operator=(const GpuCompute &) = delete;
    std::string device_name() const;
    GpuArray array(std::size_t count);
    void run(std::span<const GpuDispatch> operations);
};
struct MatrixShape {
    std::uint32_t m, n, k, transpose_a = 0, transpose_b = 0;
    float scale = 1;
};
struct ConvShape {
    std::uint32_t batch, in_h, in_w, in_c, out_c, kernel, stride, pad, out_h, out_w;
};
struct NormShape {
    std::uint32_t batch, spatial, channels, groups;
};
} // namespace panorama
