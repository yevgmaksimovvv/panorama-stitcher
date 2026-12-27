#include "cnn_detector.hpp"
#include "gpu_compute.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(std::span<const float> a, std::span<const float> b, double tolerance, const char *message) {
    require(a.size() == b.size(), "GPU reference dimensions differ");
    double maximum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]), "Nonfinite own GPU result");
        maximum = std::max(maximum, std::abs(double(a[i]) - b[i]));
    }
    if (maximum > tolerance) {
        std::cerr << message << ": max error " << maximum << '\n';
        throw std::runtime_error(message);
    }
}
void fill(GpuArray &a, double phase) {
    for (std::size_t i = 0; i < a.size(); ++i)
        a.values()[i] = static_cast<float>(.7 * std::sin(i * .317 + phase));
}
void matrix_test(GpuCompute &gpu) {
    for (std::uint32_t ta : {0u, 1u})
        for (std::uint32_t tb : {0u, 1u}) {
            MatrixShape p{19, 23, 13, ta, tb, .37f};
            auto a = gpu.array(p.m * p.k), b = gpu.array(p.k * p.n), c = gpu.array(p.m * p.n);
            fill(a, .2);
            fill(b, .7);
            const std::array ops{GpuDispatch{
                "matrix_multiply", {&a, &b, &c}, gpu_parameters(p), p.n, p.m, GpuDispatch::Layout::TiledMatrix}};
            gpu.run(ops);
            std::vector<float> ref(c.size());
            for (std::size_t y = 0; y < p.m; ++y)
                for (std::size_t x = 0; x < p.n; ++x) {
                    double sum = 0;
                    for (std::size_t k = 0; k < p.k; ++k)
                        sum += double(a.values()[ta ? k * p.m + y : y * p.k + k]) *
                               b.values()[tb ? x * p.k + k : k * p.n + x];
                    ref[y * p.n + x] = static_cast<float>(sum * p.scale);
                }
            near(c.values(), ref, 2e-6, "Own tiled GPU matrix multiplication");
        }
}
void convolution_test(GpuCompute &gpu) {
    ConvShape p{2, 5, 4, 2, 3, 3, 2, 1, 3, 2};
    const std::uint32_t positions = p.batch * p.out_h * p.out_w, kdim = p.in_c * p.kernel * p.kernel;
    auto x = gpu.array(p.batch * p.in_h * p.in_w * p.in_c), w = gpu.array(p.out_c * kdim),
         cols = gpu.array(positions * kdim), y = gpu.array(positions * p.out_c), dy = gpu.array(y.size()),
         dw = gpu.array(w.size()), dc = gpu.array(cols.size()), dx = gpu.array(x.size());
    fill(x, .3);
    fill(w, .9);
    fill(dy, 1.2);
    const std::array operations{GpuDispatch{"image_to_columns", {&x, &cols}, gpu_parameters(p), cols.size()},
                                GpuDispatch{"matrix_multiply",
                                            {&cols, &w, &y},
                                            gpu_parameters(MatrixShape{positions, p.out_c, kdim, 0, 1}),
                                            p.out_c,
                                            positions,
                                            GpuDispatch::Layout::TiledMatrix},
                                GpuDispatch{"matrix_multiply",
                                            {&dy, &cols, &dw},
                                            gpu_parameters(MatrixShape{p.out_c, kdim, positions, 1, 0}),
                                            kdim,
                                            p.out_c,
                                            GpuDispatch::Layout::TiledMatrix},
                                GpuDispatch{"matrix_multiply",
                                            {&dy, &w, &dc},
                                            gpu_parameters(MatrixShape{positions, kdim, p.out_c, 0, 0}),
                                            kdim,
                                            positions,
                                            GpuDispatch::Layout::TiledMatrix},
                                GpuDispatch{"columns_to_image", {&dc, &dx}, gpu_parameters(p), dx.size()}};
    gpu.run(operations);
    std::vector<float> ry(y.size()), rwx(w.size()), rxx(x.size());
    // Independent direct spatial convolution, no im2col or production matrix code.
    for (std::size_t n = 0; n < p.batch; ++n)
        for (std::size_t oy = 0; oy < p.out_h; ++oy)
            for (std::size_t ox = 0; ox < p.out_w; ++ox)
                for (std::size_t oc = 0; oc < p.out_c; ++oc) {
                    const auto yi = ((n * p.out_h + oy) * p.out_w + ox) * p.out_c + oc;
                    for (std::size_t ky = 0; ky < p.kernel; ++ky)
                        for (std::size_t kx = 0; kx < p.kernel; ++kx) {
                            const auto iy = static_cast<long long>(oy * p.stride + ky) - p.pad,
                                       ix = static_cast<long long>(ox * p.stride + kx) - p.pad;
                            if (ix < 0 || iy < 0 || ix >= p.in_w || iy >= p.in_h)
                                continue;
                            for (std::size_t ic = 0; ic < p.in_c; ++ic) {
                                const auto xi = ((n * p.in_h + static_cast<std::size_t>(iy)) * p.in_w +
                                                 static_cast<std::size_t>(ix)) *
                                                    p.in_c +
                                                ic,
                                           wi = oc * kdim + (ky * p.kernel + kx) * p.in_c + ic;
                                ry[yi] += x.values()[xi] * w.values()[wi];
                                rwx[wi] += dy.values()[yi] * x.values()[xi];
                                rxx[xi] += dy.values()[yi] * w.values()[wi];
                            }
                        }
                }
    near(y.values(), ry, 3e-6, "Own GPU convolution forward");
    near(dw.values(), rwx, 3e-6, "Own GPU convolution weight gradient");
    near(dx.values(), rxx, 3e-6, "Own GPU convolution input gradient");
}
std::vector<float> norm_reference(std::span<const float> x, std::span<const float> gamma, std::span<const float> beta,
                                  NormShape p) {
    std::vector<float> y(x.size());
    for (std::size_t n = 0; n < p.batch; ++n)
        for (std::size_t group = 0; group < p.groups; ++group) {
            const auto cpg = p.channels / p.groups;
            double sum = 0, square = 0;
            const double count = p.spatial * cpg;
            for (std::size_t s = 0; s < p.spatial; ++s)
                for (std::size_t c = 0; c < cpg; ++c) {
                    const auto i = (n * p.spatial + s) * p.channels + group * cpg + c;
                    sum += x[i];
                    square += double(x[i]) * x[i];
                }
            const double mean = sum / count, inverse = 1 / std::sqrt(std::max(0., square / count - mean * mean) + 1e-5);
            for (std::size_t s = 0; s < p.spatial; ++s)
                for (std::size_t c = 0; c < cpg; ++c) {
                    const auto cc = group * cpg + c, i = (n * p.spatial + s) * p.channels + cc;
                    y[i] = static_cast<float>((x[i] - mean) * inverse * gamma[cc] + beta[cc]);
                }
        }
    return y;
}
void normalization_test(GpuCompute &gpu) {
    NormShape p{2, 5, 4, 2};
    auto x = gpu.array(40), gamma = gpu.array(4), beta = gpu.array(4), stats = gpu.array(8), y = gpu.array(40),
         dy = gpu.array(40), gs = gpu.array(8), dx = gpu.array(40), dg = gpu.array(4), db = gpu.array(4);
    fill(x, .3);
    fill(gamma, .8);
    fill(beta, 1.3);
    fill(dy, 1.7);
    const std::array ops{
        GpuDispatch{"group_statistics",
                    {&x, &stats},
                    gpu_parameters(p),
                    p.batch * p.groups,
                    1,
                    GpuDispatch::Layout::Reduction256},
        GpuDispatch{"group_normalize", {&x, &stats, &gamma, &beta, &y}, gpu_parameters(p), x.size()},
        GpuDispatch{"group_gradient_statistics",
                    {&x, &stats, &gamma, &dy, &gs},
                    gpu_parameters(p),
                    p.batch * p.groups,
                    1,
                    GpuDispatch::Layout::Reduction256},
        GpuDispatch{"group_backward", {&x, &stats, &gamma, &dy, &gs, &dx}, gpu_parameters(p), x.size()},
        GpuDispatch{"group_affine_gradient",
                    {&x, &stats, &dy, &dg, &db},
                    gpu_parameters(p),
                    p.channels,
                    1,
                    GpuDispatch::Layout::Reduction256}};
    gpu.run(ops);
    const auto expected = norm_reference(x.values(), gamma.values(), beta.values(), p);
    near(y.values(), expected, 3e-6, "Own GPU group normalization");
    const auto loss = [&] {
        const auto yy = norm_reference(x.values(), gamma.values(), beta.values(), p);
        double sum = 0;
        for (std::size_t i = 0; i < yy.size(); ++i)
            sum += double(yy[i]) * dy.values()[i];
        return sum;
    };
    const auto check = [&](GpuArray &values, const GpuArray &gradient) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto old = values.values()[i];
            values.values()[i] = old + .001f;
            const double a = loss();
            values.values()[i] = old - .001f;
            const double b = loss();
            values.values()[i] = old;
            require(std::abs((a - b) / .002 - gradient.values()[i]) < .001,
                    "Own GPU group-normalization gradient differs from central finite difference");
        }
    };
    check(x, dx);
    check(gamma, dg);
    check(beta, db);
}
void cnn_test(GpuCompute &gpu) {
    auto weights = initialize_cnn(64, 473);
    CnnDetector network(gpu, weights, 1);
    auto image = gpu.array(64 * 64 * 3);
    fill(image, .3);
    const auto &initial = network.forward(image);
    auto gradient = gpu.array(initial.size());
    fill(gradient, 2.1);
    for (auto &v : gradient.values())
        v *= .01f;
    network.backward(gradient);
    const auto loss = [&] {
        const auto &y = network.forward(image);
        double sum = 0;
        for (std::size_t i = 0; i < y.size(); ++i)
            sum += double(y.values()[i]) * gradient.values()[i];
        return sum;
    };
    for (auto layer : {std::size_t(0), std::size_t(3), std::size_t(6)}) {
        auto w = network.layer_weights(layer);
        const auto g = network.layer_gradient(layer);
        for (auto i : {std::size_t(1), w.size() / 3, w.size() - 2}) {
            const float old = w[i], epsilon = .005f;
            const double analytical = g[i];
            w[i] = old + epsilon;
            const auto a = loss();
            w[i] = old - epsilon;
            const auto b = loss();
            w[i] = old;
            const auto numerical = (a - b) / (2 * epsilon);
            if (std::abs(numerical - analytical) > .003 + .03 * std::abs(numerical)) {
                std::cerr << "CNN gradient layer " << layer << " index " << i << " analytic " << analytical
                          << " numeric " << numerical << '\n';
                throw std::runtime_error("Own complete CNN gradient check failed");
            }
        }
    }
    const auto before = loss();
    network.backward(gradient);
    network.step(.0001f);
    const auto after = loss();
    require(after < before, "Own full CNN update did not decrease test objective");
    const auto root = std::filesystem::temp_directory_path() /
                      ("own-cnn-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(std::filesystem::create_directory(root), "Cannot create a unique CNN test directory");
    const auto snapshot = network.snapshot();
    write_cnn(root / "model.bin", snapshot);
    const auto restored = read_cnn(root / "model.bin");
    require(restored.weights == snapshot.weights && restored.gamma == snapshot.gamma &&
                restored.beta == snapshot.beta && restored.bias == snapshot.bias,
            "Own CNN save/read differs");
    std::filesystem::remove(root / "model.bin");
    std::filesystem::remove(root);
}
} // namespace
int main(int argc, char **argv) {
    try {
        panorama::GpuCompute gpu;
        std::cout << gpu.device_name() << '\n';
        matrix_test(gpu);
        convolution_test(gpu);
        normalization_test(gpu);
        cnn_test(gpu);
        std::cout << "Own GPU math: matrix transpose/remainder cases, direct convolution forward/backward, "
                     "normalization and complete CNN finite-difference gradients PASSED\n";
        if (argc == 2 && std::string_view(argv[1]) == "--benchmark") {
            panorama::CnnDetector network(gpu, panorama::initialize_cnn(320), 8);
            auto x = gpu.array(8 * 320 * 320 * 3);
            fill(x, .4);
            const auto &y = network.forward(x);
            auto dy = gpu.array(y.size());
            fill(dy, .1);
            for (auto &v : dy.values())
                v *= .001f;
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) {
                network.forward(x);
                network.backward(dy);
                network.step(.0001f);
            }
            std::cout << "Own 320px CNN forward/backward/update, batch 8: "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() / 5
                      << " seconds per batch\n";
        }
        return 0;
    } catch (const panorama::MetalDeviceUnavailable &e) {
        std::cerr << "SKIP: " << e.what() << '\n';
        return 77;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
