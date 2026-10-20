#include "reference_quality.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace reference {
namespace {
// Independent two-pass sliding windows, NOT the production summed-area table.
template <class Sample> std::vector<double> average(std::size_t w, std::size_t h, std::size_t r, Sample sample) {
    std::vector<double> horizontal(w * h), result(w * h);
    for (std::size_t y = 0; y < h; ++y) {
        double sum = 0;
        for (std::size_t x = 0; x <= std::min(r, w - 1); ++x)
            sum += sample(y * w + x);
        for (std::size_t x = 0; x < w; ++x) {
            horizontal[y * w + x] = sum;
            if (x >= r)
                sum -= sample(y * w + x - r);
            if (x + r + 1 < w)
                sum += sample(y * w + x + r + 1);
        }
    }
    for (std::size_t x = 0; x < w; ++x) {
        double sum = 0;
        for (std::size_t y = 0; y <= std::min(r, h - 1); ++y)
            sum += horizontal[y * w + x];
        for (std::size_t y = 0; y < h; ++y) {
            const auto count =
                (1 + std::min(r, x) + std::min(r, w - 1 - x)) * (1 + std::min(r, y) + std::min(r, h - 1 - y));
            result[y * w + x] = sum / static_cast<double>(count);
            if (y >= r)
                sum -= horizontal[(y - r) * w + x];
            if (y + r + 1 < h)
                sum += horizontal[(y + r + 1) * w + x];
        }
    }
    return result;
}
Plane plane(std::size_t w, std::size_t h, const std::vector<double> &values) {
    Plane p{w, h, std::vector<float>(w * h)};
    for (std::size_t i = 0; i < values.size(); ++i)
        p.pixels[i] = static_cast<float>(values[i]);
    return p;
}
long double minimum_covariance_eigenvalue(const std::vector<std::array<long double, 9>> &patches) {
    std::array<long double, 9> mean{};
    for (const auto &p : patches)
        for (std::size_t k = 0; k < 9; ++k)
            mean[k] += p[k] / patches.size();
    std::array<std::array<long double, 9>, 9> a{};
    for (const auto &p : patches)
        for (std::size_t j = 0; j < 9; ++j)
            for (std::size_t k = 0; k < 9; ++k)
                a[j][k] += (p[j] - mean[j]) * (p[k] - mean[k]) / patches.size();
    long double bound = 0;
    for (const auto &row : a) {
        long double sum = 0;
        for (auto v : row)
            sum += std::abs(v);
        bound = std::max(bound, sum);
    }
    if (bound == 0)
        return 0;
    // Independent LDL-inertia bisection, not production Jacobi rotations.
    long double low = -bound, high = bound;
    for (int iteration = 0; iteration < 90; ++iteration) {
        const auto shift = (low + high) / 2;
        std::array<std::array<long double, 9>, 9> l{};
        std::array<long double, 9> d{};
        int negative = 0;
        for (std::size_t k = 0; k < 9; ++k) {
            d[k] = a[k][k] - shift;
            for (std::size_t j = 0; j < k; ++j)
                d[k] -= l[k][j] * l[k][j] * d[j];
            if (std::abs(d[k]) < 1e-25L)
                d[k] = d[k] < 0 ? -1e-25L : 1e-25L;
            negative += d[k] < 0;
            for (std::size_t i = k + 1; i < 9; ++i) {
                long double value = a[i][k];
                for (std::size_t j = 0; j < k; ++j)
                    value -= l[i][j] * l[k][j] * d[j];
                l[i][k] = value / d[k];
            }
        }
        if (negative)
            high = shift;
        else
            low = shift;
    }
    return std::max(0.L, (low + high) / 2);
}
} // namespace
SourceQualityFields source_quality(const Plane &gray, std::span<const std::uint8_t> observed,
                                   std::span<const std::uint8_t> clipped, std::size_t r, std::size_t block,
                                   double sigma, double minimum_structure) {
    const auto w = gray.width, h = gray.height, gr = static_cast<std::size_t>(std::ceil(3 * sigma)), side = 2 * gr + 1;
    std::vector<long double> gaussian(side * side);
    long double sum = 0;
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const auto dx = static_cast<long double>(x) - gr, dy = static_cast<long double>(y) - gr;
            gaussian[y * side + x] = std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
            sum += gaussian[y * side + x];
        }
    for (auto &v : gaussian)
        v /= sum;
    const auto smooth = correlate(gray, gaussian, side, side, Border::Reflect101);
    constexpr std::array<long double, 9> sx{-.125L, 0, .125L, -.25L, 0, .25L, -.125L, 0, .125L},
        sy{-.125L, -.25L, -.125L, 0, 0, 0, .125L, .25L, .125L};
    const auto gx = correlate(smooth, sx, 3, 3, Border::Reflect101),
               gy = correlate(smooth, sy, 3, 3, Border::Reflect101);
    // Independently convolve dense coefficient arrays, not a production impulse image.
    long double noise_gain = 0;
    for (std::size_t y = 0; y < side + 2; ++y)
        for (std::size_t x = 0; x < side + 2; ++x) {
            long double ax = 0, ay = 0;
            for (std::size_t v = 0; v < 3; ++v)
                for (std::size_t u = 0; u < 3; ++u)
                    if (x >= u && y >= v && x - u < side && y - v < side) {
                        ax += gaussian[(y - v) * side + x - u] * sx[v * 3 + u];
                        ay += gaussian[(y - v) * side + x - u] * sy[v * 3 + u];
                    }
            noise_gain += ax * ax + ay * ay;
        }
    SourceQualityFields out;
    for (auto &f : out)
        f = Plane{w, h, std::vector<float>(w * h)};
    std::fill(out[2].pixels.begin(), out[2].pixels.end(), -1.F);
    // Oracle uses explicit clipped-window sums instead of either integral or sliding tables.
    const auto avg = [&](std::size_t x, std::size_t y, std::size_t radius, auto sample) {
        long double total = 0;
        std::size_t n = 0;
        for (std::size_t yy = y > radius ? y - radius : 0; yy <= std::min(h - 1, y + radius); ++yy)
            for (std::size_t xx = x > radius ? x - radius : 0; xx <= std::min(w - 1, x + radius); ++xx) {
                total += sample(yy * w + xx);
                ++n;
            }
        return double(total / n);
    };
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            out[4].pixels[y * w + x] = static_cast<float>(avg(x, y, r, [&](auto i) { return clipped[i]; }));
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const auto margin = r + gr + 1;
    for (std::size_t by = 0; by < h; by += block)
        for (std::size_t bx = 0; bx < w; bx += block) {
            std::vector<double> coefficients;
            const auto ex = std::min(w, bx + block), ey = std::min(h, by + block);
            for (std::size_t y = by; y + 1 < ey; y += 2)
                for (std::size_t x = bx; x + 1 < ex; x += 2) {
                    const auto i = y * w + x;
                    if (observed[i] && observed[i + 1] && observed[i + w] && observed[i + w + 1] && !clipped[i] &&
                        !clipped[i + 1] && !clipped[i + w] && !clipped[i + w + 1])
                        coefficients.push_back((double(gray.pixels[i]) + gray.pixels[i + w + 1] - gray.pixels[i + 1] -
                                                gray.pixels[i + w]) /
                                               2);
                }
            if (coefficients.size() < 8)
                continue;
            const auto m = median(coefficients);
            for (auto &v : coefficients)
                v = std::abs(v - m);
            const double hh_noise = median(coefficients) / .6744897501960817;
            std::vector<std::array<long double, 9>> patches;
            for (std::size_t y = by + 1; y + 1 < ey; ++y)
                for (std::size_t x = bx + 1; x + 1 < ex; ++x) {
                    std::array<long double, 9> p{};
                    bool available = true;
                    for (std::size_t v = 0; v < 3; ++v)
                        for (std::size_t u = 0; u < 3; ++u) {
                            const auto i = (y + v - 1) * w + x + u - 1;
                            available = available && observed[i] && !clipped[i];
                            p[3 * v + u] = gray.pixels[i];
                        }
                    if (available)
                        patches.push_back(p);
                }
            if (patches.size() < 32)
                continue;
            const double noise = std::min(hh_noise, double(2 * std::sqrt(minimum_covariance_eigenvalue(patches))));
            for (std::size_t y = by; y < ey; ++y)
                for (std::size_t x = bx; x < ex; ++x) {
                    const auto i = y * w + x;
                    out[2].pixels[i] = static_cast<float>(noise);
                    if (x < margin || y < margin || x + margin >= w || y + margin >= h)
                        continue;
                    bool covered = true;
                    for (std::size_t yy = y - margin; yy <= y + margin; ++yy)
                        for (std::size_t xx = x - margin; xx <= x + margin; ++xx)
                            covered = covered && observed[yy * w + xx];
                    if (!covered)
                        continue;
                    const double energy = avg(x, y, r, [&](auto j) {
                        return double(gx.pixels[j]) * gx.pixels[j] + double(gy.pixels[j]) * gy.pixels[j];
                    });
                    const double structure = std::sqrt(std::max(0., energy - double(noise_gain) * noise * noise));
                    out[1].pixels[i] = static_cast<float>(structure);
                    if (out[4].pixels[i] >= .5)
                        continue;
                    out[3].pixels[i] = 1;
                    if (structure < minimum_structure)
                        continue;
                    const double mu = avg(x, y, r, [&](auto j) { return smooth.pixels[j]; }),
                                 mu2 =
                                     avg(x, y, r, [&](auto j) { return double(smooth.pixels[j]) * smooth.pixels[j]; });
                    const float variance = static_cast<float>(std::max(0., mu2 - mu * mu));
                    const double contrast = std::sqrt(variance);
                    out[0].pixels[i] =
                        static_cast<float>(structure * (1 - out[4].pixels[i]) / (contrast + .005 + noise));
                }
        }
    return out;
}
SourcePairFields source_pair_quality(const Plane &a, const Plane &b, std::span<const std::uint8_t> observed,
                                     const Plane &noise_a, const Plane &noise_b, std::size_t r, double sigma) {
    const auto w = a.width, h = a.height, gr = static_cast<std::size_t>(std::ceil(6 * sigma)), side = 2 * gr + 1,
               margin = r + gr;
    std::vector<long double> kernel(side * side);
    long double sum = 0;
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const auto xx = static_cast<long double>(x) - gr, yy = static_cast<long double>(y) - gr;
            kernel[y * side + x] = std::exp(-(xx * xx + yy * yy) / (8 * sigma * sigma));
            sum += kernel[y * side + x];
        }
    for (auto &v : kernel)
        v /= sum;
    const auto sa = correlate(a, kernel, side, side, Border::Reflect101),
               sb = correlate(b, kernel, side, side, Border::Reflect101);
    for (auto &v : kernel)
        v *= v; // unnormalized squared 2D coefficients, independent of production's Gaussian identity
    Plane va{w, h, std::vector<float>(w * h)}, vb = va;
    for (std::size_t i = 0; i < w * h; ++i) {
        va.pixels[i] = noise_a.pixels[i] < 0 ? 0 : noise_a.pixels[i] * noise_a.pixels[i];
        vb.pixels[i] = noise_b.pixels[i] < 0 ? 0 : noise_b.pixels[i] * noise_b.pixels[i];
    }
    const auto filtered_va = correlate(va, kernel, side, side, Border::Reflect101),
               filtered_vb = correlate(vb, kernel, side, side, Border::Reflect101);
    SourcePairFields out{Plane{w, h, std::vector<float>(w * h, -2)}, Plane{w, h, std::vector<float>(w * h, -2)},
                         Plane{w, h, std::vector<float>(w * h, -1)}, Plane{w, h, std::vector<float>(w * h, -1)}};
    for (std::size_t y = margin; y + margin < h; ++y)
        for (std::size_t x = margin; x + margin < w; ++x) {
            bool covered = true, noise_known = true;
            for (std::size_t yy = y - margin; yy <= y + margin; ++yy)
                for (std::size_t xx = x - margin; xx <= x + margin; ++xx) {
                    const auto i = yy * w + xx;
                    covered = covered && observed[i];
                    noise_known = noise_known && noise_a.pixels[i] >= 0 && noise_b.pixels[i] >= 0;
                }
            if (!covered)
                continue;
            long double ma = 0, mb = 0, aa = 0, bb = 0, ab = 0, da = 0, db = 0;
            std::size_t n = 0;
            for (std::size_t yy = y - r; yy <= y + r; ++yy)
                for (std::size_t xx = x - r; xx <= x + r; ++xx) {
                    const auto i = yy * w + xx;
                    const long double u = sa.pixels[i], v = sb.pixels[i];
                    ma += u;
                    mb += v;
                    aa += u * u;
                    bb += v * v;
                    ab += u * v;
                    const auto a_error = u - b.pixels[i], b_error = a.pixels[i] - v;
                    da += a_error * a_error - filtered_va.pixels[i] - vb.pixels[i];
                    db += b_error * b_error - filtered_vb.pixels[i] - va.pixels[i];
                    ++n;
                }
            ma /= n;
            mb /= n;
            const auto av = std::max(0.L, aa / n - ma * ma), bv = std::max(0.L, bb / n - mb * mb);
            const auto i = y * w + x;
            if (av >= 1e-5L && bv >= 1e-5L)
                out[0].pixels[i] = static_cast<float>(std::clamp((ab / n - ma * mb) / std::sqrt(av * bv), -1.L, 1.L));
            if (noise_known) {
                da = std::max(0.L, da / n);
                db = std::max(0.L, db / n);
                out[1].pixels[i] = static_cast<float>((db - da) / (db + da + 1e-6L));
                out[2].pixels[i] = float(da);
                out[3].pixels[i] = float(db);
            }
        }
    return out;
}
QualityFields quality(std::span<const std::uint8_t> rgb, std::size_t w, std::size_t h, std::size_t r,
                      double contrast_floor) {
    if (r == 0 || r > 64 || !std::isfinite(contrast_floor) || contrast_floor <= 0 || contrast_floor > 0.5)
        throw std::invalid_argument("Invalid quality oracle settings");
    const auto base = calculate(rgb, w, h, 1.0, 3, Border::Reflect101);
    const auto mean = [&](auto sample) { return average(w, h, r, sample); };
    const auto y = base[0].pixels;
    const auto m = mean([&](std::size_t i) { return static_cast<double>(y[i]); });
    const auto m2 = mean([&](std::size_t i) {
        const double v = y[i];
        return v * v;
    });
    const auto lm = mean([&](std::size_t i) { return static_cast<double>(base[6].pixels[i]); });
    const auto lm2 = mean([&](std::size_t i) {
        const double v = base[6].pixels[i];
        return v * v;
    });
    QualityFields fields;
    fields[0] = plane(w, h, m);
    fields[1] = Plane{w, h, std::vector<float>(w * h)};
    fields[2] = plane(w, h, mean([&](std::size_t i) {
                          const double x = base[2].pixels[i], dy = base[3].pixels[i];
                          return x * x + dy * dy;
                      }));
    fields[3] = fields[1];
    fields[4] = fields[1];
    fields[5] = fields[1];
    fields[6] = plane(w, h, mean([&](std::size_t i) {
                          return rgb[3 * i] <= 8 && rgb[3 * i + 1] <= 8 && rgb[3 * i + 2] <= 8 ? 1.0 : 0.0;
                      }));
    fields[7] = plane(w, h, mean([&](std::size_t i) {
                          return rgb[3 * i] >= 247 && rgb[3 * i + 1] >= 247 && rgb[3 * i + 2] >= 247 ? 1.0 : 0.0;
                      }));
    fields[8] = plane(w, h, mean([&](std::size_t i) {
                          return rgb[3 * i] >= 250 || rgb[3 * i + 1] >= 250 || rgb[3 * i + 2] >= 250 ? 1.0 : 0.0;
                      }));
    fields[9] = plane(w, h, mean([&](std::size_t i) {
                          const double v = static_cast<double>(y[i]) - base[1].pixels[i];
                          return v * v;
                      }));
    for (std::size_t i = 0; i < w * h; ++i) {
        const float variance = static_cast<float>(std::max(0.0, m2[i] - m[i] * m[i]));
        fields[1].pixels[i] = std::sqrt(variance);
        fields[3].pixels[i] = static_cast<float>(std::max(0.0, lm2[i] - lm[i] * lm[i]));
        const bool valid = fields[1].pixels[i] >= contrast_floor && fields[6].pixels[i] + fields[7].pixels[i] <= 0.5F;
        fields[5].pixels[i] = valid ? 1.0F : 0.0F;
        if (valid)
            fields[4].pixels[i] = static_cast<float>(fields[3].pixels[i] / (static_cast<double>(variance) + 1e-6));
        fields[9].pixels[i] = static_cast<float>(std::sqrt(std::max(0.0, static_cast<double>(fields[9].pixels[i]))));
    }
    return fields;
}
void quality_self_test() {
    // Compare the oracle's window algorithm against a third, direct O(K^2) loop.
    for (const auto [w, h] : {std::pair{1U, 1U}, {2U, 3U}, {9U, 7U}})
        for (std::size_t r : {1U, 7U, 64U}) {
            const auto sample = [](std::size_t i) { return std::sin(static_cast<double>(i) * 0.73); };
            const auto actual = average(w, h, r, sample);
            for (std::size_t y = 0; y < h; ++y)
                for (std::size_t x = 0; x < w; ++x) {
                    double sum = 0;
                    std::size_t n = 0;
                    for (std::size_t yy = 0; yy < h; ++yy)
                        for (std::size_t xx = 0; xx < w; ++xx)
                            if (std::abs(static_cast<long long>(xx) - static_cast<long long>(x)) <=
                                    static_cast<long long>(r) &&
                                std::abs(static_cast<long long>(yy) - static_cast<long long>(y)) <=
                                    static_cast<long long>(r)) {
                                sum += sample(yy * w + xx);
                                ++n;
                            }
                    if (std::abs(actual[y * w + x] - sum / static_cast<double>(n)) > 1e-12)
                        throw std::runtime_error("Quality oracle window self-test failed");
                }
        }
}
} // namespace reference
