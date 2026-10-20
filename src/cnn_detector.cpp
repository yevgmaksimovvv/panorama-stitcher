#include "cnn_detector.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

namespace panorama {
namespace {
struct PointShape {
    std::uint32_t count, channels;
    float slope;
};
struct UpdateShape {
    std::uint32_t count;
    float rate, momentum, decay, gradient_scale;
};
void validate(const CnnWeights &m) {
    if (m.input_size < 64 || m.input_size > 640 || m.input_size % 16 || m.classes != 20 || m.anchors.size() != 5 ||
        m.layers.size() != 7 || m.weights.size() != 7 || m.gamma.size() != 7 || m.beta.size() != 7 ||
        m.bias.size() != 7)
        throw std::invalid_argument("Invalid own CNN architecture");
    for (const auto &a : m.anchors)
        for (auto v : a)
            if (!std::isfinite(v) || v <= 0 || v > 640)
                throw std::invalid_argument("Invalid own CNN anchor");
    std::uint32_t channels = 3;
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        const auto &l = m.layers[i];
        const bool last = i + 1 == m.layers.size();
        if (l.in_channels != channels || !l.out_channels || l.out_channels > 512 || l.kernel != (last ? 1u : 3u) ||
            l.stride != (i < 4 ? 2u : 1u) || l.pad != (last ? 0u : 1u) ||
            (!last && (!l.groups || l.out_channels % l.groups)) || (last && l.groups) ||
            m.weights[i].size() != std::size_t(l.in_channels) * l.out_channels * l.kernel * l.kernel ||
            m.gamma[i].size() != (last ? 0 : l.out_channels) || m.beta[i].size() != (last ? 0 : l.out_channels) ||
            m.bias[i].size() != (last ? l.out_channels : 0))
            throw std::invalid_argument("Invalid own CNN layer dimensions");
        for (const auto *v : {&m.weights[i], &m.gamma[i], &m.beta[i], &m.bias[i]})
            for (auto x : *v)
                if (!std::isfinite(x) || std::abs(x) > 10000)
                    throw std::invalid_argument("Invalid own CNN parameter");
        channels = l.out_channels;
    }
    if (channels != m.anchors.size() * (m.classes + 5))
        throw std::invalid_argument("Invalid own CNN detection head");
}
void put(std::ostream &s, std::uint32_t v) {
    for (int k = 0; k < 4; ++k)
        s.put(static_cast<char>((v >> (8 * k)) & 255));
}
std::uint32_t get(std::istream &s) {
    std::uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        const auto c = s.get();
        if (c < 0)
            throw std::runtime_error("Truncated own CNN model");
        v |= std::uint32_t(static_cast<unsigned char>(c)) << (8 * k);
    }
    return v;
}
} // namespace
CnnWeights initialize_cnn(std::uint32_t input_size, std::uint64_t seed) {
    CnnWeights m;
    m.input_size = input_size;
    std::uint32_t input = 3;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0, 1);
    const std::array<std::uint32_t, 7> outputs{16, 32, 64, 96, 128, 128, 125};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const bool last = i + 1 == outputs.size();
        CnnLayerConfig l{input,           outputs[i],     last ? 1u : 3u,
                         i < 4 ? 2u : 1u, last ? 0u : 1u, last ? 0u : std::min(8u, outputs[i])};
        m.layers.push_back(l);
        m.weights.emplace_back(std::size_t(l.in_channels) * l.out_channels * l.kernel * l.kernel);
        for (auto &w : m.weights.back())
            w = normal(rng) * std::sqrt((last ? .2f : 2.f) / (l.in_channels * l.kernel * l.kernel));
        m.gamma.emplace_back(last ? 0 : l.out_channels, 1);
        m.beta.emplace_back(last ? 0 : l.out_channels, 0);
        m.bias.emplace_back(last ? l.out_channels : 0, 0);
        if (last)
            for (std::size_t a = 0; a < m.anchors.size(); ++a)
                m.bias.back()[a * (m.classes + 5) + 4] = -4;
        input = l.out_channels;
    }
    validate(m);
    return m;
}
void write_cnn(const std::filesystem::path &path, const CnnWeights &m) {
    validate(m);
    auto temporary = path;
    temporary += ".pending";
    if (std::filesystem::exists(temporary))
        throw std::runtime_error("Pending own CNN write already exists");
    std::ofstream out(temporary, std::ios::binary);
    out.write("PNCNN001", 8);
    put(out, m.input_size);
    put(out, m.classes);
    for (const auto &a : m.anchors)
        for (float v : a)
            put(out, std::bit_cast<std::uint32_t>(v));
    for (std::size_t i = 0; i < 7; ++i) {
        const auto &l = m.layers[i];
        for (auto v : {l.in_channels, l.out_channels, l.kernel, l.stride, l.pad, l.groups})
            put(out, v);
        for (const auto *v : {&m.weights[i], &m.gamma[i], &m.beta[i], &m.bias[i]})
            for (float x : *v)
                put(out, std::bit_cast<std::uint32_t>(x));
    }
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save own CNN model");
    out.close();
    if (!out)
        throw std::runtime_error("Cannot close own CNN model");
    std::filesystem::rename(temporary, path);
}
CnnWeights read_cnn(const std::filesystem::path &path) {
    if (std::filesystem::file_size(path) > 50'000'000)
        throw std::invalid_argument("Own CNN file budget exceeded");
    std::ifstream in(path, std::ios::binary);
    std::array<char, 8> magic{};
    in.read(magic.data(), 8);
    if (std::string_view(magic.data(), 8) != "PNCNN001")
        throw std::invalid_argument("Not an own CNN model");
    const auto size = get(in), classes = get(in);
    if (classes != 20)
        throw std::invalid_argument("Unsupported own CNN classes");
    auto m = initialize_cnn(size);
    for (auto &a : m.anchors)
        for (auto &v : a)
            v = std::bit_cast<float>(get(in));
    for (std::size_t i = 0; i < 7; ++i) {
        const auto ic = get(in), oc = get(in), k = get(in), s = get(in), p = get(in), g = get(in);
        const auto &expected = m.layers[i];
        if (ic != expected.in_channels || oc != expected.out_channels || k != expected.kernel || s != expected.stride ||
            p != expected.pad || g != expected.groups)
            throw std::invalid_argument("Own CNN architecture mismatch");
        for (auto *v : {&m.weights[i], &m.gamma[i], &m.beta[i], &m.bias[i]})
            for (auto &x : *v)
                x = std::bit_cast<float>(get(in));
    }
    if (in.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("Trailing own CNN bytes");
    validate(m);
    return m;
}
struct CnnDetector::Impl {
    struct Parameter {
        GpuArray value, gradient, velocity;
    };
    struct Layer {
        ConvShape shape;
        std::uint32_t groups = 0;
        Parameter weights, gamma, beta, bias;
        GpuArray input, columns, raw, stats, normalized, output, activation_gradient, raw_gradient, stats_gradient,
            input_gradient;
    };
    GpuCompute &gpu;
    CnnWeights config;
    std::uint32_t batch, grid;
    std::vector<Layer> layers;
    GpuArray column_gradient;
    bool has_forward = false, has_backward = false;
    Parameter parameter(std::span<const float> source) {
        if (source.empty())
            return {};
        Parameter p{gpu.array(source.size()), gpu.array(source.size()), gpu.array(source.size())};
        std::copy(source.begin(), source.end(), p.value.values().begin());
        return p;
    }
    Impl(GpuCompute &device, const CnnWeights &m, std::uint32_t b)
        : gpu(device), config(m), batch(b), grid(m.input_size / 16) {
        validate(m);
        if (!batch || batch > 16 || std::uint64_t(batch) * m.input_size * m.input_size > 2'000'000)
            throw std::invalid_argument("Own CNN batch memory budget exceeded");
        layers.reserve(7);
        std::uint32_t size = m.input_size;
        std::size_t maximum_columns = 0;
        for (std::size_t i = 0; i < 7; ++i) {
            const auto &c = m.layers[i];
            const auto next = (size + 2 * c.pad - c.kernel) / c.stride + 1;
            Layer l;
            l.shape = {batch, size, size, c.in_channels, c.out_channels, c.kernel, c.stride, c.pad, next, next};
            l.groups = c.groups;
            l.weights = parameter(m.weights[i]);
            l.gamma = parameter(m.gamma[i]);
            l.beta = parameter(m.beta[i]);
            l.bias = parameter(m.bias[i]);
            const auto n = std::size_t(batch) * next * next * c.out_channels,
                       k = std::size_t(c.kernel) * c.kernel * c.in_channels,
                       positions = std::size_t(batch) * next * next;
            if (c.kernel != 1) {
                l.columns = gpu.array(positions * k);
                maximum_columns = std::max(maximum_columns, positions * k);
            }
            l.raw = gpu.array(n);
            l.output = gpu.array(n);
            l.raw_gradient = gpu.array(n);
            l.input_gradient = gpu.array(std::size_t(batch) * size * size * c.in_channels);
            if (c.groups) {
                l.stats = gpu.array(2 * batch * c.groups);
                l.normalized = gpu.array(n);
                l.activation_gradient = gpu.array(n);
                l.stats_gradient = gpu.array(2 * batch * c.groups);
            }
            layers.push_back(std::move(l));
            size = next;
        }
        column_gradient = gpu.array(maximum_columns);
    }
};
CnnDetector::CnnDetector(GpuCompute &gpu, const CnnWeights &weights, std::uint32_t batch)
    : impl_(std::make_unique<Impl>(gpu, weights, batch)) {}
CnnDetector::~CnnDetector() = default;
const GpuArray &CnnDetector::forward(const GpuArray &images) {
    auto &m = *impl_;
    if (images.size() != std::size_t(m.batch) * m.config.input_size * m.config.input_size * 3)
        throw std::invalid_argument("Own CNN input tensor dimensions differ");
    std::vector<GpuDispatch> ops;
    const GpuArray *input = &images;
    for (auto &l : m.layers) {
        l.input = *input;
        const auto &p = l.shape;
        const auto positions = p.batch * p.out_h * p.out_w, k = p.in_c * p.kernel * p.kernel;
        if (p.kernel == 1)
            l.columns = l.input;
        else
            ops.push_back({"image_to_columns", {&l.input, &l.columns}, gpu_parameters(p), l.columns.size()});
        ops.push_back({"matrix_multiply",
                       {&l.columns, &l.weights.value, &l.raw},
                       gpu_parameters(MatrixShape{positions, p.out_c, k, 0, 1}),
                       p.out_c,
                       positions,
                       GpuDispatch::Layout::TiledMatrix});
        if (l.groups) {
            const NormShape n{p.batch, p.out_h * p.out_w, p.out_c, l.groups};
            ops.push_back({"group_statistics",
                           {&l.raw, &l.stats},
                           gpu_parameters(n),
                           p.batch * l.groups,
                           1,
                           GpuDispatch::Layout::Reduction256});
            ops.push_back({"group_normalize",
                           {&l.raw, &l.stats, &l.gamma.value, &l.beta.value, &l.normalized},
                           gpu_parameters(n),
                           l.raw.size()});
            ops.push_back({"activate",
                           {&l.normalized, &l.output},
                           gpu_parameters(PointShape{static_cast<std::uint32_t>(l.raw.size()), p.out_c, .1f}),
                           l.raw.size()});
        } else
            ops.push_back({"bias_activate",
                           {&l.raw, &l.bias.value, &l.output},
                           gpu_parameters(PointShape{static_cast<std::uint32_t>(l.raw.size()), p.out_c, 1}),
                           l.raw.size()});
        input = &l.output;
    }
    m.gpu.run(ops);
    m.has_forward = true;
    m.has_backward = false;
    return m.layers.back().output;
}
const GpuArray &CnnDetector::backward(const GpuArray &output_gradient) {
    auto &m = *impl_;
    if (!m.has_forward || output_gradient.size() != m.layers.back().output.size())
        throw std::invalid_argument("Own CNN backward requires matching forward pass");
    std::vector<GpuDispatch> ops;
    const GpuArray *dy = &output_gradient;
    for (std::size_t index = m.layers.size(); index > 0; --index) {
        auto &l = m.layers[index - 1];
        const auto &p = l.shape;
        const auto positions = p.batch * p.out_h * p.out_w, k = p.in_c * p.kernel * p.kernel;
        if (l.groups) {
            const NormShape n{p.batch, p.out_h * p.out_w, p.out_c, l.groups};
            ops.push_back({"activate_backward",
                           {&l.output, dy, &l.activation_gradient},
                           gpu_parameters(PointShape{static_cast<std::uint32_t>(l.raw.size()), p.out_c, .1f}),
                           l.raw.size()});
            ops.push_back({"group_gradient_statistics",
                           {&l.raw, &l.stats, &l.gamma.value, &l.activation_gradient, &l.stats_gradient},
                           gpu_parameters(n),
                           p.batch * l.groups,
                           1,
                           GpuDispatch::Layout::Reduction256});
            ops.push_back(
                {"group_backward",
                 {&l.raw, &l.stats, &l.gamma.value, &l.activation_gradient, &l.stats_gradient, &l.raw_gradient},
                 gpu_parameters(n),
                 l.raw.size()});
            ops.push_back({"group_affine_gradient",
                           {&l.raw, &l.stats, &l.activation_gradient, &l.gamma.gradient, &l.beta.gradient},
                           gpu_parameters(n),
                           p.out_c,
                           1,
                           GpuDispatch::Layout::Reduction256});
        } else {
            l.raw_gradient = *dy;
            ops.push_back({"bias_gradient",
                           {&l.raw_gradient, &l.bias.gradient},
                           gpu_parameters(PointShape{static_cast<std::uint32_t>(l.raw.size()), p.out_c, 1}),
                           p.out_c,
                           1,
                           GpuDispatch::Layout::Reduction256});
        }
        ops.push_back({"matrix_multiply",
                       {&l.raw_gradient, &l.columns, &l.weights.gradient},
                       gpu_parameters(MatrixShape{p.out_c, k, positions, 1, 0}),
                       k,
                       p.out_c,
                       GpuDispatch::Layout::TiledMatrix});
        GpuArray *columns = p.kernel == 1 ? &l.input_gradient : &m.column_gradient;
        ops.push_back({"matrix_multiply",
                       {&l.raw_gradient, &l.weights.value, columns},
                       gpu_parameters(MatrixShape{positions, k, p.out_c}),
                       k,
                       positions,
                       GpuDispatch::Layout::TiledMatrix});
        if (p.kernel != 1)
            ops.push_back(
                {"columns_to_image", {columns, &l.input_gradient}, gpu_parameters(p), l.input_gradient.size()});
        dy = &l.input_gradient;
    }
    m.gpu.run(ops);
    m.has_backward = true;
    return m.layers.front().input_gradient;
}
void CnnDetector::step(float rate, float momentum, float decay) {
    auto &m = *impl_;
    if (!m.has_backward || !std::isfinite(rate) || rate <= 0 || rate > 1 || momentum < 0 || momentum >= 1 ||
        decay < 0 || decay > .1 || !std::isfinite(momentum) || !std::isfinite(decay))
        throw std::invalid_argument("Invalid own CNN update");
    std::vector<GpuDispatch> ops;
    for (auto &l : m.layers)
        for (auto *p : {&l.weights, &l.gamma, &l.beta, &l.bias})
            if (p->value.size())
                ops.push_back({"momentum_update",
                               {&p->value, &p->gradient, &p->velocity},
                               gpu_parameters(UpdateShape{static_cast<std::uint32_t>(p->value.size()), rate, momentum,
                                                          p == &l.weights ? decay : 0, 1}),
                               p->value.size()});
    m.gpu.run(ops);
    m.has_forward = m.has_backward = false;
}
CnnWeights CnnDetector::snapshot() const {
    auto m = impl_->config;
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        const auto &l = impl_->layers[i];
        const auto copy = [](const auto &p) {
            const auto values = p.value.values();
            if (values.empty())
                return std::vector<float>{};
            return std::vector<float>(values.begin(), values.end());
        };
        m.weights[i] = copy(l.weights);
        m.gamma[i] = copy(l.gamma);
        m.beta[i] = copy(l.beta);
        m.bias[i] = copy(l.bias);
    }
    validate(m);
    return m;
}
std::span<float> CnnDetector::layer_weights(std::size_t layer) {
    return impl_->layers.at(layer).weights.value.values();
}
std::span<const float> CnnDetector::layer_gradient(std::size_t layer) const {
    return impl_->layers.at(layer).weights.gradient.values();
}
std::uint32_t CnnDetector::grid() const { return impl_->grid; }
} // namespace panorama
