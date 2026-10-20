#include "reference.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

namespace reference {
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void validate(const Plane &p) {
    require(p.width > 0 && p.height > 0 && p.width <= 32'000'000 / p.height, "Oracle image dimensions invalid");
    require(p.pixels.size() == p.width * p.height, "Oracle buffer size mismatch");
    for (float v : p.pixels)
        require(std::isfinite(v), "Oracle encountered non-finite pixels");
}
// Repeated reflection, unlike the modulo-based production implementation.
std::size_t edge(long long coordinate, std::size_t extent, Border border) {
    if (extent == 1)
        return 0;
    const auto end = static_cast<long long>(extent) - 1;
    if (border == Border::Replicate)
        return static_cast<std::size_t>(std::clamp(coordinate, 0LL, end));
    while (coordinate < 0 || coordinate > end) {
        if (coordinate < 0)
            coordinate = -coordinate;
        if (coordinate > end)
            coordinate = 2 * end - coordinate;
    }
    return static_cast<std::size_t>(coordinate);
}
long double decode(std::uint8_t value) {
    const long double c = static_cast<long double>(value) / 255.0L;
    return c <= 0.04045L ? c / 12.92L : std::pow((c + 0.055L) / 1.055L, 2.4L);
}
void near(double value, double expected, double tolerance = 1e-7) {
    require(std::isfinite(value) && std::abs(value - expected) <= tolerance, "Oracle analytic self-test failed");
}
} // namespace

Plane correlate(const Plane &input, std::span<const long double> kernel, std::size_t kw, std::size_t kh,
                Border border) {
    validate(input);
    require(kw > 0 && kh > 0 && kw <= 8193 && kh <= 8193 && kw % 2 && kh % 2 && kernel.size() == kw * kh,
            "Oracle kernel dimensions invalid");
    require(border == Border::Reflect101 || border == Border::Replicate, "Oracle border mode invalid");
    for (auto v : kernel)
        require(std::isfinite(v), "Oracle kernel non-finite");
    // Materialize padding independently, then perform a dense KxK accumulation.
    const auto pw = input.width + kw - 1;
    const auto ph = input.height + kh - 1;
    require(pw <= 64'000'000 / ph, "Oracle padding exceeds test budget");
    std::vector<float> padded(pw * ph);
    for (std::size_t y = 0; y < ph; ++y) {
        const auto sy = edge(static_cast<long long>(y) - static_cast<long long>(kh / 2), input.height, border);
        for (std::size_t x = 0; x < pw; ++x) {
            const auto sx = edge(static_cast<long long>(x) - static_cast<long long>(kw / 2), input.width, border);
            padded[y * pw + x] = input.pixels[sy * input.width + sx];
        }
    }
    Plane output{input.width, input.height, std::vector<float>(input.pixels.size())};
    for (std::size_t y = 0; y < input.height; ++y) {
        for (std::size_t x = 0; x < input.width; ++x) {
            long double sum = 0;
            for (std::size_t ky = 0; ky < kh; ++ky)
                for (std::size_t kx = 0; kx < kw; ++kx)
                    sum += static_cast<long double>(padded[(y + ky) * pw + x + kx]) * kernel[ky * kw + kx];
            output.pixels[y * input.width + x] = static_cast<float>(sum);
        }
    }
    validate(output);
    return output;
}

Fields calculate(std::span<const std::uint8_t> rgb, std::size_t width, std::size_t height, double sigma,
                 std::size_t radius, Border border) {
    require(width > 0 && height > 0 && width <= 32'000'000 / height && rgb.size() == width * height * 3,
            "Oracle RGB dimensions invalid");
    require(std::isfinite(sigma) && sigma > 0 && sigma <= 1024 && radius <= 4096, "Oracle Gaussian invalid");
    if (radius == 0)
        radius = static_cast<std::size_t>(std::ceil(3 * sigma));
    Fields result;
    result[0] = {width, height, std::vector<float>(width * height)};
    for (std::size_t i = 0; i < width * height; ++i)
        result[0].pixels[i] = static_cast<float>(0.2126L * decode(rgb[3 * i]) + 0.7152L * decode(rgb[3 * i + 1]) +
                                                 0.0722L * decode(rgb[3 * i + 2]));
    const auto side = 2 * radius + 1;
    std::vector<long double> gaussian(side * side);
    long double total = 0;
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const long double dx = static_cast<long double>(x) - radius;
            const long double dy = static_cast<long double>(y) - radius;
            auto &v = gaussian[y * side + x];
            v = std::exp(-(dx * dx + dy * dy) / (2.0L * sigma * sigma));
            total += v;
        }
    for (auto &v : gaussian)
        v /= total;
    result[1] = correlate(result[0], gaussian, side, side, border);
    constexpr std::array<long double, 9> kx{-1, 0, 1, -2, 0, 2, -1, 0, 1};
    constexpr std::array<long double, 9> ky{-1, -2, -1, 0, 0, 0, 1, 2, 1};
    constexpr std::array<long double, 9> lap{0, 1, 0, 1, -4, 1, 0, 1, 0};
    auto scaled_x = kx, scaled_y = ky;
    for (auto &v : scaled_x)
        v /= 8;
    for (auto &v : scaled_y)
        v /= 8;
    result[2] = correlate(result[0], scaled_x, 3, 3, border);
    result[3] = correlate(result[0], scaled_y, 3, 3, border);
    result[4] = {width, height, std::vector<float>(width * height)};
    result[5] = result[4];
    for (std::size_t i = 0; i < width * height; ++i) {
        const long double dx = result[2].pixels[i], dy = result[3].pixels[i];
        result[4].pixels[i] = static_cast<float>(std::sqrt(dx * dx + dy * dy));
        result[5].pixels[i] = static_cast<float>(std::atan2(dy, dx));
    }
    result[6] = correlate(result[0], lap, 3, 3, border);
    return result;
}

Plane read_pfm(const std::filesystem::path &path) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::ifstream in(path, std::ios::binary);
    std::string magic, dimensions, scale_line;
    require(static_cast<bool>(std::getline(in, magic)) && magic == "Pf", "Invalid scalar PFM magic");
    require(static_cast<bool>(std::getline(in, dimensions)) && static_cast<bool>(std::getline(in, scale_line)),
            "Truncated PFM header");
    Plane result;
    std::istringstream dims(dimensions), scale_stream(scale_line);
    double scale = 0;
    require(static_cast<bool>(dims >> result.width >> result.height) && (dims >> std::ws).eof(),
            "Invalid PFM dimensions");
    require(static_cast<bool>(scale_stream >> scale) && (scale_stream >> std::ws).eof() && std::abs(scale) == 1,
            "Unsupported PFM scale");
    require(result.width > 0 && result.height > 0 && result.width <= 32'000'000 / result.height,
            "PFM exceeds test pixel budget");
    result.pixels.resize(result.width * result.height);
    const bool swap = (scale < 0) != (std::endian::native == std::endian::little);
    for (std::size_t row = 0; row < result.height; ++row) {
        for (std::size_t x = 0; x < result.width; ++x) {
            std::array<unsigned char, 4> bytes{};
            in.read(reinterpret_cast<char *>(bytes.data()), 4);
            require(static_cast<bool>(in), "Truncated PFM pixels");
            if (swap)
                std::reverse(bytes.begin(), bytes.end());
            result.pixels[(result.height - 1 - row) * result.width + x] = std::bit_cast<float>(bytes);
        }
    }
    require(in.peek() == std::char_traits<char>::eof(), "Unexpected trailing PFM bytes");
    validate(result);
    return result;
}

double maximum_error(const Plane &actual, const Plane &expected, const Plane *magnitude) {
    validate(actual);
    validate(expected);
    require(actual.width == expected.width && actual.height == expected.height, "Compared dimensions differ");
    if (magnitude) {
        validate(*magnitude);
        require(magnitude->width == expected.width && magnitude->height == expected.height,
                "Magnitude dimensions differ");
    }
    double error = 0;
    for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
        if (magnitude && magnitude->pixels[i] <= 1e-8F)
            continue;
        double delta = static_cast<double>(actual.pixels[i]) - expected.pixels[i];
        if (magnitude)
            delta = std::remainder(delta, 2 * std::numbers::pi);
        error = std::max(error, std::abs(delta));
    }
    return error;
}

void self_test() {
    const std::array<long double, 3> derivative{-1, 0, 1};
    const Plane ramp{4, 1, {0, 1, 2, 3}};
    near(correlate(ramp, derivative, 3, 1, Border::Reflect101).pixels[0], 0, 0);
    near(correlate(ramp, derivative, 3, 1, Border::Replicate).pixels[0], 1, 0);
    near(correlate(ramp, derivative, 3, 1, Border::Reflect101).pixels[2], 2, 0);
    const std::array<long double, 9> ones{1, 1, 1, 1, 1, 1, 1, 1, 1};
    near(correlate(Plane{1, 1, {2}}, ones, 3, 3, Border::Reflect101).pixels[0], 18, 0);
    const std::array<long double, 7> wide{1, 1, 1, 1, 1, 1, 1};
    const Plane pair{2, 1, {1, 2}};
    near(correlate(pair, wide, 7, 1, Border::Reflect101).pixels[0], 11, 0);
    Plane quadratic{7, 7, std::vector<float>(49)};
    for (std::size_t y = 0; y < 7; ++y)
        for (std::size_t x = 0; x < 7; ++x)
            quadratic.pixels[y * 7 + x] = static_cast<float>(x * x + y * y);
    const std::array<long double, 9> lap{0, 1, 0, 1, -4, 1, 0, 1, 0};
    near(correlate(quadratic, lap, 3, 3, Border::Reflect101).pixels[24], 4, 0);
    const std::array<std::uint8_t, 18> colours{0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128};
    const auto fields = calculate(colours, 6, 1, 1.6, 5, Border::Reflect101);
    const std::array<double, 6> expected{0, 1, 0.2126, 0.7152, 0.0722, 0.21586050011389926};
    for (std::size_t i = 0; i < expected.size(); ++i)
        near(fields[0].pixels[i], expected[i]);
    const std::array<std::uint8_t, 3> constant{128, 128, 128};
    const auto tiny = calculate(constant, 1, 1, 1.6, 5, Border::Reflect101);
    near(tiny[1].pixels[0], tiny[0].pixels[0], 1e-7);
    for (std::size_t i = 2; i < tiny.size(); ++i)
        near(tiny[i].pixels[0], 0, 0);
    Plane changed = ramp;
    changed.pixels[2] += 0.01F;
    require(maximum_error(changed, ramp) > field_tolerance, "Comparator failed to detect an injected error");
    const Plane angles_a{1, 1, {3.1415925F}}, angles_b{1, 1, {-3.1415925F}}, magnitude{1, 1, {1}};
    require(maximum_error(angles_a, angles_b, &magnitude) < angle_tolerance, "Circular angle comparison failed");
    require(maximum_error(angles_a, angles_b) > 6, "Ordinary comparison unexpectedly wrapped angles");
}
} // namespace reference
