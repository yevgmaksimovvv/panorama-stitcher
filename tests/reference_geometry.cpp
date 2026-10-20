#include "reference_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace reference {
namespace {
using Real = long double;
struct Normalize {
    Real x = 0, y = 0, s = 1;
};
Normalize coordinates(std::span<const PlanarPair> points, bool right) {
    Normalize n;
    for (const auto &p : points) {
        n.x += right ? p.bx : p.ax;
        n.y += right ? p.by : p.ay;
    }
    n.x /= points.size();
    n.y /= points.size();
    Real square = 0;
    for (const auto &p : points) {
        const Real x = (right ? p.bx : p.ax) - n.x, y = (right ? p.by : p.ay) - n.y;
        square += x * x + y * y;
    }
    n.s = std::sqrt(2 * points.size() / square);
    return n;
}
std::array<Real, 9> multiply(const std::array<Real, 9> &a, const std::array<Real, 9> &b) {
    std::array<Real, 9> c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                c[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return c;
}
std::optional<std::pair<Real, Real>> warp(const Matrix3 &h, Real x, Real y) {
    const Real w = h[6] * x + h[7] * y + h[8];
    if (w == 0)
        return std::nullopt;
    return std::pair{(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w};
}
Real bilinear(std::span<const float> data, std::size_t w, std::size_t height, Real x, Real y) {
    const auto x0 = static_cast<std::size_t>(std::floor(x)), y0 = static_cast<std::size_t>(std::floor(y));
    const auto x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, height - 1);
    const Real u = x - x0, v = y - y0;
    return (1 - u) * (1 - v) * data[y0 * w + x0] + u * (1 - v) * data[y0 * w + x1] + (1 - u) * v * data[y1 * w + x0] +
           u * v * data[y1 * w + x1];
}
Matrix3 inverse(const Matrix3 &h) {
    std::array<std::array<Real, 6>, 3> a{};
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x)
            a[y][x] = h[3 * y + x];
        a[y][3 + y] = 1;
    }
    for (int p = 0; p < 3; ++p) {
        int best = p;
        for (int k = p + 1; k < 3; ++k)
            if (std::abs(a[k][p]) > std::abs(a[best][p]))
                best = k;
        if (a[best][p] == 0)
            throw std::invalid_argument("Singular registration oracle matrix");
        std::swap(a[p], a[best]);
        const auto scale = a[p][p];
        for (auto &value : a[p])
            value /= scale;
        for (int row = 0; row < 3; ++row)
            if (row != p) {
                const auto factor = a[row][p];
                for (int col = 0; col < 6; ++col)
                    a[row][col] -= factor * a[p][col];
            }
    }
    Matrix3 result{};
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            result[3 * y + x] = static_cast<double>(a[y][x + 3]);
    return result;
}
Real linear(std::uint8_t v) {
    const Real s = Real(v) / 255;
    return s <= .04045L ? s / 12.92L : std::pow((s + .055L) / 1.055L, 2.4L);
}
std::uint8_t encode(Real v) {
    const Real s = v <= .0031308L ? 12.92L * v : 1.055L * std::pow(v, 1 / 2.4L) - .055L;
    return static_cast<std::uint8_t>(std::lround(255 * std::clamp(s, 0.0L, 1.0L)));
}
} // namespace
std::optional<Matrix3> qr_homography(std::span<const PlanarPair> points) {
    if (points.size() < 4 || points.size() > 1000)
        return std::nullopt;
    const auto a = coordinates(points, false), b = coordinates(points, true);
    if (!std::isfinite(a.s) || !std::isfinite(b.s))
        return std::nullopt;
    std::vector<std::array<Real, 8>> design(2 * points.size());
    std::vector<Real> rhs(2 * points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Real x = (points[i].ax - a.x) * a.s, y = (points[i].ay - a.y) * a.s, u = (points[i].bx - b.x) * b.s,
                   v = (points[i].by - b.y) * b.s;
        design[2 * i] = {x, y, 1, 0, 0, 0, -u * x, -u * y};
        rhs[2 * i] = u;
        design[2 * i + 1] = {0, 0, 0, x, y, 1, -v * x, -v * y};
        rhs[2 * i + 1] = v;
    }
    for (std::size_t col = 0; col < 8; ++col) {
        std::vector<Real> v(design.size() - col);
        Real norm = 0;
        for (std::size_t i = col; i < design.size(); ++i) {
            v[i - col] = design[i][col];
            norm += v[i - col] * v[i - col];
        }
        norm = std::sqrt(norm);
        if (norm < 1e-12L)
            return std::nullopt;
        v[0] += std::copysign(norm, v[0]);
        Real square = 0;
        for (auto value : v)
            square += value * value;
        for (std::size_t j = col; j < 8; ++j) {
            Real dot = 0;
            for (std::size_t i = col; i < design.size(); ++i)
                dot += v[i - col] * design[i][j];
            for (std::size_t i = col; i < design.size(); ++i)
                design[i][j] -= 2 * dot * v[i - col] / square;
        }
        Real dot = 0;
        for (std::size_t i = col; i < design.size(); ++i)
            dot += v[i - col] * rhs[i];
        for (std::size_t i = col; i < design.size(); ++i)
            rhs[i] -= 2 * dot * v[i - col] / square;
    }
    std::array<Real, 9> h{};
    h[8] = 1;
    for (int i = 7; i >= 0; --i) {
        Real value = rhs[i];
        for (int j = i + 1; j < 8; ++j)
            value -= design[i][j] * h[j];
        h[i] = value / design[i][i];
    }
    const std::array<Real, 9> ta{a.s, 0, -a.s * a.x, 0, a.s, -a.s * a.y, 0, 0, 1},
        bi{1 / b.s, 0, b.x, 0, 1 / b.s, b.y, 0, 0, 1};
    const auto raw = multiply(multiply(bi, h), ta);
    Matrix3 result{};
    if (std::abs(raw[8]) < 1e-15L)
        return std::nullopt;
    for (std::size_t i = 0; i < 9; ++i)
        result[i] = static_cast<double>(raw[i] / raw[8]);
    return result;
}
std::optional<std::array<float, 81>> projective_patch_oracle(const Plane &image, const Matrix3 &h, double ax, double ay,
                                                             double bx, double by, std::size_t radius, double floor) {
    const auto centre = warp(h, ax, ay);
    if (!centre)
        return std::nullopt;
    std::array<Real, 81> values{};
    Real sum = 0;
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
            const auto p = warp(h, ax + Real(x - 4) * radius / 4, ay + Real(y - 4) * radius / 4);
            if (!p)
                return std::nullopt;
            const Real u = p->first + bx - centre->first, v = p->second + by - centre->second;
            if (u < 0 || v < 0 || u > image.width - 1 || v > image.height - 1)
                return std::nullopt;
            const auto sample = bilinear(image.pixels, image.width, image.height, u, v);
            values[9 * y + x] = sample;
            sum += sample;
        }
    const Real mean = sum / 81;
    Real variance = 0;
    for (auto v : values)
        variance += (v - mean) * (v - mean);
    variance /= 81;
    if (std::sqrt(variance) < floor)
        return std::nullopt;
    std::array<float, 81> result{};
    for (std::size_t i = 0; i < 81; ++i)
        result[i] = static_cast<float>((values[i] - mean) / (9 * std::sqrt(variance)));
    return result;
}
RegisteredOracle registration_oracle(std::span<const std::uint8_t> a, std::size_t aw, std::size_t ah,
                                     std::span<const std::uint8_t> b, std::size_t bw, std::size_t bh,
                                     const Matrix3 &h) {
    RegisteredOracle r;
    const auto area = bw * bh;
    r.checkerboard.resize(3 * area);
    r.overlay.resize(3 * area);
    r.difference.resize(3 * area);
    r.coverage.resize(3 * area);
    r.luminance_error = {bw, bh, std::vector<float>(area)};
    const auto back = inverse(h);
    std::array<std::vector<float>, 3> channels;
    for (std::size_t c = 0; c < 3; ++c) {
        channels[c].resize(aw * ah);
        for (std::size_t i = 0; i < aw * ah; ++i)
            channels[c][i] = static_cast<float>(linear(a[3 * i + c]));
    }
    for (std::size_t y = 0; y < bh; ++y)
        for (std::size_t x = 0; x < bw; ++x) {
            const auto i = y * bw + x;
            const auto p = warp(back, x, y);
            const bool covered = p && p->first >= 0 && p->second >= 0 && p->first <= aw - 1 && p->second <= ah - 1;
            if (!covered) {
                for (std::size_t c = 0; c < 3; ++c)
                    r.checkerboard[3 * i + c] = r.overlay[3 * i + c] = b[3 * i + c];
                continue;
            }
            ++r.overlap;
            Real luminance = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto from = bilinear(channels[c], aw, ah, p->first, p->second), to = linear(b[3 * i + c]);
                r.checkerboard[3 * i + c] = (x / 32 + y / 32) % 2 ? encode(from) : b[3 * i + c];
                r.overlay[3 * i + c] = encode((from + to) / 2);
                r.coverage[3 * i + c] = 255;
                constexpr std::array<Real, 3> weights{.2126L, .7152L, .0722L};
                luminance += weights[c] * (from - to);
            }
            const auto error = std::abs(luminance);
            r.luminance_error.pixels[i] = static_cast<float>(error);
            const auto byte = static_cast<std::uint8_t>(std::lround(255 * std::clamp(4 * error, 0.0L, 1.0L)));
            for (std::size_t c = 0; c < 3; ++c)
                r.difference[3 * i + c] = byte;
        }
    return r;
}
AlignmentAuditOracle alignment_audit_oracle(std::span<const PlanarPair> points, const std::optional<Matrix3> &model,
                                            std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                            double threshold) {
    AlignmentAuditOracle out;
    out.errors.resize(points.size(), std::numeric_limits<double>::infinity());
    if (!model)
        return out;
    Matrix3 back;
    try {
        back = inverse(*model);
    } catch (const std::invalid_argument &) {
        return out;
    }
    out.available = true;
    const auto quantile = [](std::vector<double> v, double q) {
        if (v.empty())
            return -1.;
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(std::floor(q * (v.size() - 1)))];
    };
    std::vector<double> errors;
    std::vector<std::pair<Real, Real>> left, right;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i];
        const auto a = warp(*model, p.ax, p.ay), b = warp(back, p.bx, p.by);
        if (!a || !b)
            continue;
        out.errors[i] = double(
            std::max(std::hypot(a->first - p.bx, a->second - p.by), std::hypot(b->first - p.ax, b->second - p.ay)));
        if (out.errors[i] <= threshold) {
            ++out.inliers;
            errors.push_back(out.errors[i]);
            left.emplace_back(p.ax, p.ay);
            right.emplace_back(p.bx, p.by);
        }
    }
    const auto hull_area = [](std::vector<std::pair<Real, Real>> p) {
        std::sort(p.begin(), p.end());
        p.erase(std::unique(p.begin(), p.end()), p.end());
        if (p.size() < 3)
            return Real(0);
        const auto cross = [](auto a, auto b, auto c) {
            return (b.first - a.first) * (c.second - a.second) - (b.second - a.second) * (c.first - a.first);
        };
        std::vector<std::pair<Real, Real>> hull;
        std::size_t i = 0;
        do {
            hull.push_back(p[i]);
            std::size_t next = (i + 1) % p.size();
            for (std::size_t j = 0; j < p.size(); ++j) {
                const auto turn = cross(p[i], p[next], p[j]);
                if (turn < 0 || (turn == 0 && std::hypot(p[j].first - p[i].first, p[j].second - p[i].second) >
                                                  std::hypot(p[next].first - p[i].first, p[next].second - p[i].second)))
                    next = j;
            }
            i = next;
        } while (i != 0 && hull.size() <= p.size());
        Real area = 0;
        for (std::size_t j = 0; j < hull.size(); ++j)
            area +=
                hull[j].first * hull[(j + 1) % hull.size()].second - hull[(j + 1) % hull.size()].first * hull[j].second;
        return std::abs(area) / 2;
    };
    out.ratio = points.empty() ? 0 : double(out.inliers) / points.size();
    out.hull_left = double(hull_area(left) / (Real(aw) * ah));
    out.hull_right = double(hull_area(right) / (Real(bw) * bh));
    out.median_error = quantile(errors, .5);
    out.p95_error = quantile(errors, .95);
    const Real radius = std::max(24.L, .1L * std::sqrt(Real(bw) * bh)), maximum = .1L * std::hypot(Real(bw), Real(bh));
    for (std::size_t y = 0; y < bh; y += 32)
        for (std::size_t x = 0; x < bw; x += 32) {
            const Real cx = (x + std::min(x + 31, bw - 1)) / 2.L, cy = (y + std::min(y + 31, bh - 1)) / 2.L;
            std::size_t support = 0, n = 0;
            std::complex<Real> sum{};
            Real sum_square = 0;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto &p = points[i];
                if (std::hypot(p.bx - cx, p.by - cy) > radius)
                    continue;
                if (out.errors[i] <= threshold)
                    ++support;
                else if (out.errors[i] < maximum) {
                    if (const auto predicted = warp(*model, p.ax, p.ay)) {
                        const std::complex<Real> residual{p.bx - predicted->first, p.by - predicted->second};
                        sum += residual;
                        sum_square += std::norm(residual);
                        ++n;
                    }
                }
            }
            if (n < 3 || n <= support)
                continue;
            const auto mean = sum / Real(n);
            const Real variance = std::max(0.L, sum_square / n - std::norm(mean));
            if (std::abs(mean) > threshold && std::sqrt(variance) <= std::max(1.L, .35L * std::abs(mean)))
                out.conflicts.push_back({double(cx), double(cy)});
        }
    return out;
}
CompositeOracle composite_oracle(std::span<const std::uint8_t> source, std::size_t sw, std::size_t sh,
                                 std::span<const std::uint8_t> target, std::size_t tw, std::size_t th, const Matrix3 &h,
                                 const std::array<double, 3> &gain, const std::array<double, 3> &bias,
                                 const Plane &alpha, const std::array<double, 3> &highlight,
                                 const std::array<std::size_t, 3> &highlight_samples,
                                 const std::array<double, 3> &target_gain, const std::array<double, 3> &target_bias) {
    Real left = 0, top = 0, right = tw - 1, bottom = th - 1;
    for (const auto point : {std::pair{0U, 0U}, std::pair{unsigned(sw - 1), 0U},
                             std::pair{unsigned(sw - 1), unsigned(sh - 1)}, std::pair{0U, unsigned(sh - 1)}}) {
        const auto q = warp(h, point.first, point.second);
        if (!q)
            throw std::invalid_argument("Unbounded reference union");
        left = std::min(left, q->first);
        right = std::max(right, q->first);
        top = std::min(top, q->second);
        bottom = std::max(bottom, q->second);
    }
    const auto ox = static_cast<long long>(std::floor(left)), oy = static_cast<long long>(std::floor(top));
    const auto w = static_cast<std::size_t>(std::ceil(right) - ox + 1),
               height = static_cast<std::size_t>(std::ceil(bottom) - oy + 1);
    if (alpha.width != w || alpha.height != height)
        throw std::runtime_error("Composition canvas differs from independent full union");
    CompositeOracle out{
        w, height, ox, oy, std::vector<std::uint8_t>(3 * w * height), std::vector<std::uint8_t>(w * height)};
    const auto back = inverse(h);
    std::array<std::vector<float>, 3> planes;
    for (std::size_t c = 0; c < 3; ++c) {
        planes[c].resize(sw * sh);
        for (std::size_t i = 0; i < sw * sh; ++i)
            planes[c][i] = static_cast<float>(linear(source[3 * i + c]));
    }
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto i = y * w + x;
            const Real wx = Real(ox) + x, wy = Real(oy) + y;
            const auto p = warp(back, wx, wy);
            std::array<float, 3> a{}, b{};
            if (p && p->first >= -1e-9L && p->second >= -1e-9L && p->first <= sw - 1 + 1e-9L &&
                p->second <= sh - 1 + 1e-9L) {
                out.valid[i] |= 1;
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto value =
                        static_cast<float>(bilinear(planes[c], sw, sh, std::clamp(p->first, 0.0L, Real(sw - 1)),
                                                    std::clamp(p->second, 0.0L, Real(sh - 1))));
                    Real mapped = Real(gain[c]) * value + bias[c];
                    if (highlight_samples[c] >= 32 && value > .98L) {
                        const Real t = std::clamp((Real(value) - .98L) / .02L, 0.0L, 1.0L);
                        mapped += t * t * (3 - 2 * t) * (highlight[c] - (gain[c] + bias[c]));
                    }
                    a[c] = static_cast<float>(std::clamp(mapped, 0.0L, 1.0L));
                }
            }
            if (wx >= 0 && wy >= 0 && wx <= tw - 1 && wy <= th - 1) {
                out.valid[i] |= 2;
                const auto ti = static_cast<std::size_t>(wy) * tw + static_cast<std::size_t>(wx);
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto raw = static_cast<float>(linear(target[3 * ti + c]));
                    b[c] = static_cast<float>(std::clamp(Real(target_gain[c]) * raw + target_bias[c], 0.0L, 1.0L));
                }
            }
            const auto weight = alpha.pixels[i];
            if (!std::isfinite(weight) || weight < 0 || weight > 1)
                throw std::runtime_error("Invalid exported pixel source weight");
            if (out.valid[i] == 1 && weight != 1)
                throw std::runtime_error("A source-only pixel was discarded");
            if (out.valid[i] == 2 && weight != 0)
                throw std::runtime_error("A target-only pixel was discarded");
            if (out.valid[i])
                for (std::size_t c = 0; c < 3; ++c)
                    out.rgb[3 * i + c] = encode(Real(weight) * a[c] + (1 - Real(weight)) * b[c]);
        }
    return out;
}
} // namespace reference
