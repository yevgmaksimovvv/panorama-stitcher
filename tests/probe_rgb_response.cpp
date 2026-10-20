#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/radiometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Vec = std::array<double, 3>;
using Row = std::array<double, 4>;
using Matrix = std::array<Row, 3>;
using Table = std::vector<std::vector<std::string>>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
double number(const std::string &s) {
    std::size_t used = 0;
    const double value = std::stod(s, &used);
    require(used == s.size() && std::isfinite(value), "Malformed RGB response evidence");
    return value;
}
std::size_t integer(const std::string &s) {
    const auto value = number(s);
    require(value >= 0 && value == std::floor(value) && value < 1000000, "Invalid RGB response index");
    return std::size_t(value);
}
Table csv(const fs::path &path, std::size_t columns) {
    require(fs::is_regular_file(path) && fs::file_size(path) < 128000000, "Missing/oversize frozen RGB evidence");
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)), "Missing CSV header");
    Table rows;
    while (std::getline(in, line)) {
        std::istringstream stream(line);
        std::vector<std::string> row;
        std::string cell;
        while (std::getline(stream, cell, ','))
            row.push_back(cell);
        require(row.size() == columns, "RGB response CSV schema differs");
        rows.push_back(std::move(row));
    }
    require(!in.bad(), "Cannot read frozen RGB evidence");
    return rows;
}
double percentile(std::vector<double> values, double p) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(p * (values.size() - 1))];
}
double correlation(const std::vector<double> &a, const std::vector<double> &b) {
    require(a.size() == b.size(), "Correlation lost paired observations");
    if (a.size() < 2)
        return -1;
    const double ma = std::accumulate(a.begin(), a.end(), 0.) / a.size();
    const double mb = std::accumulate(b.begin(), b.end(), 0.) / b.size();
    long double aa = 0, bb = 0, ab = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto x = a[i] - ma, y = b[i] - mb;
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    return aa > 0 && bb > 0 ? double(ab / std::sqrt(aa * bb)) : -1;
}
double predict(const Row &map, const Vec &value) {
    return map[0] * value[0] + map[1] * value[1] + map[2] * value[2] + map[3];
}
std::optional<Row> least_squares(std::span<const Vec> x, std::span<const double> y, std::span<const double> weights) {
    require(x.size() == y.size() && x.size() == weights.size(), "Lost regression pairs");
    if (x.size() < 4)
        return {};
    Vec centre{}, scale{};
    for (const auto &point : x)
        for (std::size_t c = 0; c < 3; ++c)
            centre[c] += point[c] / x.size();
    for (const auto &point : x)
        for (std::size_t c = 0; c < 3; ++c)
            scale[c] += (point[c] - centre[c]) * (point[c] - centre[c]) / x.size();
    for (auto &s : scale)
        s = std::sqrt(s);
    if (std::any_of(scale.begin(), scale.end(), [](double s) { return s < 1e-8; }))
        return {};
    std::vector<Row> a(x.size());
    std::vector<double> rhs(y.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto w = std::sqrt(weights[i]);
        for (std::size_t c = 0; c < 3; ++c)
            a[i][c] = w * (x[i][c] - centre[c]) / scale[c];
        a[i][3] = w;
        rhs[i] = w * y[i];
    }
    // Own Householder QR; no normal equations or external linear algebra.
    for (std::size_t k = 0; k < 4; ++k) {
        double norm = 0;
        for (std::size_t i = k; i < a.size(); ++i)
            norm = std::hypot(norm, a[i][k]);
        if (!(norm > 1e-7 * std::sqrt(double(x.size()))))
            return {};
        const auto alpha = -std::copysign(norm, a[k][k]);
        std::vector<double> v(a.size() - k);
        for (std::size_t i = k; i < a.size(); ++i)
            v[i - k] = a[i][k];
        v[0] -= alpha;
        double squared = 0;
        for (const auto value : v)
            squared += value * value;
        require(squared > 0, "Householder reflector unavailable");
        for (std::size_t c = k; c < 4; ++c) {
            double dot = 0;
            for (std::size_t i = k; i < a.size(); ++i)
                dot += v[i - k] * a[i][c];
            for (std::size_t i = k; i < a.size(); ++i)
                a[i][c] -= 2 * v[i - k] * dot / squared;
        }
        double dot = 0;
        for (std::size_t i = k; i < a.size(); ++i)
            dot += v[i - k] * rhs[i];
        for (std::size_t i = k; i < a.size(); ++i)
            rhs[i] -= 2 * v[i - k] * dot / squared;
    }
    Row result{};
    for (std::size_t i = 4; i-- > 0;) {
        double value = rhs[i];
        for (std::size_t j = i + 1; j < 4; ++j)
            value -= a[i][j] * result[j];
        result[i] = value / a[i][i];
    }
    for (std::size_t c = 0; c < 3; ++c) {
        result[c] /= scale[c];
        result[3] -= result[c] * centre[c];
    }
    if (std::any_of(result.begin(), result.end(), [](double v) { return !std::isfinite(v); }))
        return {};
    return result;
}
std::optional<Matrix> inverse(const Matrix &a) {
    const auto det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                     a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                     a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if (!std::isfinite(det) || std::abs(det) < 1e-12)
        return {};
    Matrix b{{{a[1][1] * a[2][2] - a[1][2] * a[2][1], a[0][2] * a[2][1] - a[0][1] * a[2][2],
               a[0][1] * a[1][2] - a[0][2] * a[1][1], 0},
              {a[1][2] * a[2][0] - a[1][0] * a[2][2], a[0][0] * a[2][2] - a[0][2] * a[2][0],
               a[0][2] * a[1][0] - a[0][0] * a[1][2], 0},
              {a[1][0] * a[2][1] - a[1][1] * a[2][0], a[0][1] * a[2][0] - a[0][0] * a[2][1],
               a[0][0] * a[1][1] - a[0][1] * a[1][0], 0}}};
    for (auto &row : b) {
        for (std::size_t c = 0; c < 3; ++c)
            row[c] /= det;
        for (std::size_t c = 0; c < 3; ++c)
            row[3] -= row[c] * a[c][3];
    }
    return b;
}
struct Observation {
    Vec a{}, b{}, qa{}, qb{};
    std::array<std::size_t, 2> target{};
    std::uint8_t valid = 0, observed = 0;
    bool validation = false;
};
struct Fit {
    bool available = false, forward = true, bounded_inverse = false;
    Matrix map{};
    std::array<std::size_t, 3> training{};
};
Fit fit(const std::vector<Observation> &points) {
    Fit out;
    std::vector<double> a, b;
    constexpr Vec luminance{.2126, .7152, .0722};
    for (const auto &p : points)
        if (!p.validation) {
            a.push_back(std::inner_product(p.a.begin(), p.a.end(), luminance.begin(), 0.));
            b.push_back(std::inner_product(p.b.begin(), p.b.end(), luminance.begin(), 0.));
        }
    out.forward = percentile(a, .9) - percentile(a, .1) >= percentile(b, .9) - percentile(b, .1);
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<Vec> x;
        std::vector<double> y;
        long double variance = 0;
        for (const auto &p : points)
            if (!p.validation && (p.valid & (1U << c))) {
                x.push_back(out.forward ? p.a : p.b);
                y.push_back((out.forward ? p.b : p.a)[c]);
                const auto q = (out.forward ? p.qb : p.qa)[c];
                variance += q * q;
            }
        out.training[c] = x.size();
        if (x.size() < 128)
            return out;
        std::vector<double> weights(x.size(), 1), errors(x.size());
        for (int iteration = 0; iteration < 8; ++iteration) {
            const auto row = least_squares(x, y, weights);
            if (!row)
                return out;
            out.map[c] = *row;
            for (std::size_t i = 0; i < x.size(); ++i)
                errors[i] = std::abs(predict(*row, x[i]) - y[i]);
            const double delta =
                std::max(3 * std::sqrt(double(variance / x.size())), 2.5 * percentile(errors, .5) / .6744897501960817);
            for (std::size_t i = 0; i < x.size(); ++i)
                weights[i] = errors[i] > delta && errors[i] > 0 ? delta / errors[i] : 1;
        }
    }
    const auto back = inverse(out.map);
    if (!back)
        return out;
    if (!out.forward)
        out.map = *back;
    const auto inverse_map = inverse(out.map);
    if (!inverse_map)
        return out;
    out.bounded_inverse = true;
    for (const auto *map : std::array<const Matrix *, 2>{&out.map, &*inverse_map})
        for (const auto &row : *map)
            out.bounded_inverse &= std::isfinite(row[3]) && std::abs(row[3]) <= 16 &&
                                   std::abs(row[0]) + std::abs(row[1]) + std::abs(row[2]) <= 64;
    out.available = true;
    return out;
}
using Pixel = std::array<float, 3>;
struct Image {
    std::size_t width = 0, height = 0;
    std::vector<Pixel> pixels;
};
Image decode(const panorama::RgbImage &rgb) {
    Image out{rgb.width, rgb.height, std::vector<Pixel>(rgb.width * rgb.height)};
    std::array<float, 256> lut;
    for (std::size_t k = 0; k < 256; ++k) {
        const double value = k / 255.;
        lut[k] = float(value <= .04045 ? value / 12.92 : std::pow((value + .055) / 1.055, 2.4));
    }
    for (std::size_t i = 0; i < out.pixels.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c)
            out.pixels[i][c] = lut[rgb.pixels[3 * i + c]];
    return out;
}
std::optional<Pixel> sample(const Image &image, const std::array<double, 9> &h, double x, double y) {
    const auto z = h[6] * x + h[7] * y + h[8];
    if (!std::isfinite(z) || std::abs(z) < 1e-12)
        return {};
    const auto px = (h[0] * x + h[1] * y + h[2]) / z;
    const auto py = (h[3] * x + h[4] * y + h[5]) / z;
    if (!std::isfinite(px) || !std::isfinite(py) || px < 0 || py < 0 || px > image.width - 1 || py > image.height - 1)
        return {};
    const auto ix = std::size_t(px), iy = std::size_t(py);
    const auto xx = std::min(ix + 1, image.width - 1), yy = std::min(iy + 1, image.height - 1);
    const double u = px - ix, v = py - iy;
    Pixel colour;
    for (std::size_t c = 0; c < 3; ++c)
        colour[c] = float((1 - u) * (1 - v) * image.pixels[iy * image.width + ix][c] +
                          u * (1 - v) * image.pixels[iy * image.width + xx][c] +
                          (1 - u) * v * image.pixels[yy * image.width + ix][c] +
                          u * v * image.pixels[yy * image.width + xx][c]);
    return colour;
}
std::uint8_t encode(double value) {
    require(std::isfinite(value), "Nonfinite native RGB prediction");
    value = std::clamp(value, 0., 1.);
    return std::uint8_t(
        std::llround(255 * (value <= .0031308 ? 12.92 * value : 1.055 * std::pow(value, 1 / 2.4) - .055)));
}
void native_evidence(const fs::path &input, const fs::path &output, std::size_t source, std::size_t target,
                     const std::array<double, 9> &h, const Fit &candidate, const std::vector<Observation> &points,
                     const std::array<double, 3> &limits) {
    const auto a = panorama::read_rgb8(input / ("F" + std::to_string(source) + ".png"));
    const auto b = panorama::read_rgb8(input / ("F" + std::to_string(target) + ".png"));
    const auto linear = decode(a), other = decode(b);
    auto warped = b, predicted = b;
    std::size_t covered = 0, outside_gamut = 0, mean_values_checked = 0;
    double maximum_mean_error = 0;
    for (std::size_t y = 0; y < b.height; ++y)
        for (std::size_t x = 0; x < b.width; ++x) {
            const auto value = sample(linear, h, double(x), double(y));
            bool clipped = false;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto i = 3 * (y * b.width + x) + c;
                warped.pixels[i] = value ? encode((*value)[c]) : 25;
                if (candidate.available && value) {
                    const auto p = predict(candidate.map[c], {(*value)[0], (*value)[1], (*value)[2]});
                    clipped |= p < 0 || p > 1;
                    predicted.pixels[i] = encode(p);
                } else
                    predicted.pixels[i] = 25;
            }
            covered += bool(value);
            outside_gamut += clipped;
        }
    for (const auto &p : points) {
        Vec sa{}, sb{};
        for (int dy = -3; dy <= 3; ++dy)
            for (int dx = -3; dx <= 3; ++dx) {
                const auto x = double(p.target[0]) + dx, y = double(p.target[1]) + dy;
                const auto value = sample(linear, h, x, y);
                require(value && x >= 0 && y >= 0 && x < b.width && y < b.height,
                        "Frozen RGB observation left its original image");
                for (std::size_t c = 0; c < 3; ++c) {
                    sa[c] += (*value)[c];
                    sb[c] += other.pixels[std::size_t(y) * b.width + std::size_t(x)][c];
                }
            }
        for (std::size_t c = 0; c < 3; ++c) {
            maximum_mean_error = std::max(
                {maximum_mean_error, std::abs(float(sa[c] / 49) - p.a[c]), std::abs(float(sb[c] / 49) - p.b[c])});
            mean_values_checked += 2;
        }
    }
    require(maximum_mean_error < 3e-7, "RGB model covariates differ from original-image mean arithmetic");
    using namespace panorama::detail::raster;
    Canvas plot(1800, 1100);
    plot.rectangle(0, 0, 1800, 96, ink);
    plot.text(24, 20, "RGB MATRIX / ORIGINAL PHOTOS / FIXED EDGE 0 / NOT A PANORAMA", 3, white);
    plot.text(24, 63, "NO REFERENCE H / NO CNN TRAINING / DISPLAY CLAMPING NEVER ENTERS NUMERIC VALIDATION", 2, white);
    plot.text(24, 118, "SOURCE WARPED BY OUR MODEL", 2);
    plot.text(620, 118, "OBSERVED TARGET F" + std::to_string(target), 2);
    plot.text(1216, 118, "PREDICTED RGB / VIEW ONLY", 2);
    plot.fit(warped, 24, 150, 552, 368, true);
    plot.fit(b, 620, 150, 552, 368, true);
    plot.fit(predicted, 1216, 150, 552, 368, true);
    plot.text(24, 560, "FIXED HELDOUT WINDOWS / BLUE: WITHIN LOCKED P95 LIMIT / RED: ABOVE LIMIT / NOT OBJECT MASKS",
              2);
    for (std::size_t c = 0; c < 3; ++c) {
        auto dimmed = b;
        for (auto &value : dimmed.pixels)
            value = std::uint8_t(.55 * value);
        const auto x = 24 + 596 * c;
        plot.text(x, 610, std::string(1, "RGB"[c]) + " / ACTUAL TARGET / UNWEIGHTED ERRORS", 2);
        plot.fit(dimmed, x, 650, 552, 368, true);
        const double ratio = std::min(552. / b.width, 368. / b.height);
        const auto dw = std::size_t(b.width * ratio), dh = std::size_t(b.height * ratio);
        for (const auto &p : points)
            if (p.validation && (p.valid & (1U << c)) && candidate.available) {
                const auto px = std::size_t(std::llround((p.target[0] + .5) * dw / b.width - .5));
                const auto py = std::size_t(std::llround((p.target[1] + .5) * dh / b.height - .5));
                const auto error = std::abs(predict(candidate.map[c], p.a) - p.b[c]);
                plot.rectangle(x + (552 - dw) / 2 + std::min(px, dw - 4), 650 + (368 - dh) / 2 + std::min(py, dh - 4),
                               4, 4, error > limits[c] ? Colour{255, 70, 40} : Colour{60, 165, 255});
            }
    }
    plot.text(24, 1050, "A NATIVE DISPLAY IS NOT A PASSED EDGE / SEE THE COMPLETE UNCLIPPED HELDOUT VALUES", 2);
    plot.save(output / "matrix-native-evidence.png");
    std::ofstream json(output / "native-evidence.json");
    json << std::setprecision(17) << "{\"original_mean_values_checked\":" << mean_values_checked
         << ",\"maximum_mean_error\":" << maximum_mean_error << ",\"covered_target_pixels\":" << covered
         << ",\"out_of_gamut_prediction_pixels\":" << outside_gamut
         << ",\"clamped_only_for_display\":true,\"prediction_uses_one_original_linear_rgb_sample\":true}\n";
    json.flush();
    require(bool(json), "Cannot save original RGB prediction proof");
}
using Manifest = std::vector<std::pair<std::string, std::string>>;
Manifest snapshot(const fs::path &root) {
    Manifest out;
    for (const auto &entry : fs::recursive_directory_iterator(root)) {
        require(!entry.is_symlink(), "Frozen RGB evidence contains a symlink");
        if (entry.is_regular_file())
            out.emplace_back(fs::relative(entry.path(), root).generic_string(),
                             verification::file_sha256(entry.path()));
    }
    std::sort(out.begin(), out.end());
    return out;
}
std::string digest(const Manifest &files) {
    std::string s;
    for (const auto &[name, hash] : files)
        s += name + '\0' + hash + '\n';
    return verification::sha256({reinterpret_cast<const std::uint8_t *>(s.data()), s.size()});
}
void self_test() {
    const Matrix known{{{.6, .1, .05, .03}, {-.03, .7, .09, .02}, {.07, -.02, .55, .01}}};
    std::vector<Observation> points;
    for (std::size_t i = 0; i < 2048; ++i) {
        Observation p;
        p.a = {.1 + .7 * ((i * 17) % 257) / 256., .12 + .6 * ((i * 31) % 251) / 250.,
               .09 + .72 * ((i * 47) % 241) / 240.};
        for (std::size_t c = 0; c < 3; ++c) {
            p.b[c] = predict(known[c], p.a);
            p.qa[c] = p.qb[c] = .0001;
        }
        p.valid = 7;
        p.validation = i % 4 == 0;
        points.push_back(p);
    }
    const auto result = fit(points);
    require(result.available && result.bounded_inverse && result.forward, "Known RGB mixing was not fitted");
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t j = 0; j < 4; ++j)
            require(std::abs(result.map[c][j] - known[c][j]) < 1e-11, "Own QR disagrees with known RGB coefficients");
    const auto back = inverse(known);
    require(bool(back), "Known RGB matrix was not inverted");
    const auto initial = points;
    {
        const Matrix cyclic{{{0, 2, 0, .05}, {0, 0, .5, -.03}, {1.5, 0, 0, .02}}};
        const Matrix expected{{{0, 0, 2. / 3, -.02 * 2 / 3}, {.5, 0, 0, -.025}, {0, 2, 0, .06}}};
        const auto calculated = inverse(cyclic);
        require(bool(calculated), "Cyclic RGB map was not inverted");
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t j = 0; j < 4; ++j)
                require(std::abs((*calculated)[c][j] - expected[c][j]) < 1e-12,
                        "RGB inverse disagrees with explicit algebraic control");
    }
    {
        std::vector<Vec> x;
        std::vector<double> y, weights;
        std::array<std::array<long double, 5>, 4> normal{};
        for (std::size_t i = 0; i < 512; ++i) {
            const auto &p = initial[i];
            const double target = p.b[0] + .0002 * std::sin(double(i));
            const double weight = .5 + .25 * std::cos(.7 * i);
            x.push_back(p.a);
            y.push_back(target);
            weights.push_back(weight);
            const std::array<long double, 4> row{p.a[0], p.a[1], p.a[2], 1};
            for (std::size_t a = 0; a < 4; ++a) {
                for (std::size_t b = 0; b < 4; ++b)
                    normal[a][b] += weight * row[a] * row[b];
                normal[a][4] += weight * row[a] * target;
            }
        }
        // Independent raw-coordinate normal equations with pivoted Gauss-Jordan,
        // not production QR, standardization, reflectors or their backsolve.
        for (std::size_t c = 0; c < 4; ++c) {
            auto pivot = c;
            for (std::size_t row = c + 1; row < 4; ++row)
                if (std::abs(normal[row][c]) > std::abs(normal[pivot][c]))
                    pivot = row;
            std::swap(normal[c], normal[pivot]);
            require(std::abs(normal[c][c]) > 1e-14L, "Independent RGB oracle lost rank");
            const auto divisor = normal[c][c];
            for (auto &value : normal[c])
                value /= divisor;
            for (std::size_t row = 0; row < 4; ++row)
                if (row != c) {
                    const auto factor = normal[row][c];
                    for (std::size_t k = 0; k < 5; ++k)
                        normal[row][k] -= factor * normal[c][k];
                }
        }
        const auto weighted = least_squares(x, y, weights);
        require(bool(weighted), "Weighted RGB QR refused the independent control");
        for (std::size_t c = 0; c < 4; ++c)
            require(std::abs((*weighted)[c] - double(normal[c][4])) < 1e-10,
                    "RGB QR differs from independent weighted normal-equation oracle");
    }
    for (auto &p : points)
        std::swap(p.a, p.b);
    const auto reversed = fit(points);
    require(reversed.available && !reversed.forward && reversed.bounded_inverse, "Reversed RGB fit was not inverted");
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t j = 0; j < 4; ++j)
            require(std::abs(reversed.map[c][j] - (*back)[c][j]) < 1e-10,
                    "Algebraic reversal changed RGB coefficients");
    points = initial;
    for (auto &p : points) {
        for (std::size_t c = 0; c < 3; ++c)
            require(std::abs(predict((*back)[c], p.b) - p.a[c]) < 1e-12, "RGB inverse failed independent values");
        if (p.validation)
            p.b.fill(.95); // Held-out values must not alter parameter fitting.
    }
    const auto heldout_changed = fit(points);
    require(heldout_changed.map == result.map && heldout_changed.forward == result.forward,
            "RGB parameter fit or direction leaked held-out values");
    points = initial;
    for (std::size_t i = 0; i < points.size(); ++i)
        if (!points[i].validation && i % 10 == 1)
            for (auto &v : points[i].b)
                v += .1;
    const auto robust = fit(points);
    require(robust.available, "Robust RGB control was not fitted");
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t j = 0; j < 4; ++j)
            require(std::abs(robust.map[c][j] - known[c][j]) < .001, "RGB IRLS failed known contamination control");
    points = initial;
    points.resize(100);
    require(!fit(points).available, "Insufficient RGB training observations were accepted");
    points = initial;
    for (auto &p : points)
        p.a = {p.a[0], p.a[0], p.a[0]};
    require(!fit(points).available, "Collinear RGB scene was falsely fitted");
    points = initial;
    for (auto &p : points)
        p.a.fill(.5);
    require(!fit(points).available, "Degenerate RGB scene was falsely fitted");
    require(!inverse(Matrix{}), "Singular RGB map was inverted");
    std::cout << "RGB response QR, algebraic inverse, heldout isolation and degeneracy passed\n";
}
void probe(const fs::path &input_root, const fs::path &output_root) {
    const auto original = fs::weakly_canonical(input_root);
    const auto root = fs::weakly_canonical(
        output_root / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())));
    require(root != original && root.generic_string().find(original.generic_string() + "/") != 0,
            "Probe output must not mutate its input evidence");
    const auto frozen = snapshot(original);
    const auto data = original / "result/photometry";
    const auto edges = csv(data / "edges.csv", 11), channels = csv(data / "channels.csv", 16);
    const auto rows = csv(data / "observations.csv", 17);
    const auto models = csv(data / "sampling-models.csv", 10);
    require(!edges.empty() && edges.size() <= 105 && channels.size() == 3 * edges.size(), "No complete RGB graph");
    std::vector<std::map<std::size_t, Observation>> indexed(edges.size());
    for (const auto &row : rows) {
        const auto e = integer(row[0]), k = integer(row[1]), c = integer(row[7]);
        require(e < edges.size() && c < 3, "Invalid RGB observation identity");
        auto &p = indexed[e][k];
        require(!(p.observed & (1U << c)), "Duplicated RGB observation channel");
        const std::array<std::size_t, 2> xy{integer(row[5]), integer(row[6])};
        const bool val = integer(row[2]) != 0;
        require(!p.observed || (p.target == xy && p.validation == val), "RGB channels changed their location/split");
        p.target = xy;
        p.validation = val;
        p.observed |= std::uint8_t(1U << c);
        require(integer(row[16]) <= 1, "Invalid RGB channel eligibility");
        if (integer(row[16]))
            p.valid |= std::uint8_t(1U << c);
        p.a[c] = number(row[8]);
        p.b[c] = number(row[9]);
        p.qa[c] = number(row[12]);
        p.qb[c] = number(row[13]);
        require(p.a[c] >= 0 && p.a[c] <= 1 && p.b[c] >= 0 && p.b[c] <= 1 && p.qa[c] > 0 && p.qa[c] < .02 &&
                    p.qb[c] > 0 && p.qb[c] < .02,
                "Frozen colour mean or native quantization is outside its measured range");
    }
    require(fs::create_directories(root), "RGB probe output already exists");
    std::ofstream stats(root / "channels.csv"), maps(root / "candidate-matrices.csv");
    stats << std::setprecision(17)
          << "edge,source,target,channel,training,validation,old_supported,matrix_available,bounded_inverse,"
             "prediction_correlation,median,p95,locked_median_limit,locked_p95_limit,predictive_gate\n";
    maps << std::setprecision(17) << "edge,channel,fit_forward,m0,m1,m2,bias\n";
    panorama::detail::raster::Canvas plot(1800, 950);
    using namespace panorama::detail::raster;
    plot.rectangle(0, 0, 1800, 100, ink);
    plot.text(24, 20, "RGB 3X3 RESPONSE / OWN C++ / FROZEN OBSERVATIONS / NO PRODUCTION MAPS", 3, white);
    plot.text(24, 66, "ALL ORIGINAL PER-CHANNEL HOLDOUT / ORIGINAL ERROR LIMITS / NO REFERENCE H / NO CNN TRAINING", 2,
              white);
    std::size_t old_eligible = 0, predictive_eligible = 0, bounded_eligible = 0;
    for (std::size_t e = 0; e < edges.size(); ++e) {
        std::vector<Observation> points;
        for (const auto &[id, p] : indexed[e]) {
            (void)id;
            require(p.observed == 7, "RGB model lost a known colour channel");
            points.push_back(p);
        }
        const auto candidate = fit(points);
        bool supported = candidate.available;
        Vec limits{};
        for (std::size_t c = 0; c < 3; ++c) {
            const auto &saved = channels[3 * e + c];
            require(integer(saved[0]) == e && integer(saved[1]) == c, "Original channel limit changed its identity");
            const auto scale = integer(saved[4]) ? 1. : number(saved[7]);
            const auto median_limit = number(saved[10]) * scale, p95_limit = number(saved[11]) * scale;
            limits[c] = p95_limit;
            std::vector<double> predicted, observed, errors;
            for (const auto &p : points)
                if (p.validation && (p.valid & (1U << c)) && candidate.available) {
                    const auto value = predict(candidate.map[c], p.a);
                    require(std::isfinite(value), "Nonfinite heldout RGB prediction");
                    predicted.push_back(value);
                    observed.push_back(p.b[c]);
                    errors.push_back(std::abs(value - p.b[c]));
                }
            const auto corr = correlation(predicted, observed), median = percentile(errors, .5),
                       p95 = percentile(errors, .95);
            const bool pass = candidate.available && integer(saved[3]) && median_limit > 0 && p95_limit > 0 &&
                              errors.size() >= 32 && corr >= .94 && median <= median_limit && p95 <= p95_limit;
            supported &= pass;
            stats << e << ',' << edges[e][2] << ',' << edges[e][3] << ',' << c << ',' << candidate.training[c] << ','
                  << errors.size() << ',' << saved[2] << ',' << candidate.available << ',' << candidate.bounded_inverse
                  << ',' << corr << ',' << median << ',' << p95 << ',' << median_limit << ',' << p95_limit << ','
                  << pass << '\n';
            if (candidate.available) {
                maps << e << ',' << c << ',' << candidate.forward;
                for (const auto value : candidate.map[c])
                    maps << ',' << value;
                maps << '\n';
            }
            if (e == 0) {
                const int px = 24 + 592 * int(c), py = 170, width = 536, height = 530;
                plot.text(px, 130, std::string(1, "RGB"[c]) + " / PREDICTION VS OBSERVED", 2);
                plot.rectangle(px, py, width, height, white);
                const double range =
                    std::max(.1, std::ceil(std::max(percentile(predicted, 1), percentile(observed, 1)) * 10) / 10);
                for (std::size_t i = 0; i < predicted.size(); ++i) {
                    const auto x = px + int(std::clamp(predicted[i] / range, 0., 1.) * (width - 3));
                    const auto y = py + height - 3 - int(std::clamp(observed[i] / range, 0., 1.) * (height - 3));
                    plot.rectangle(x, y, 3, 3, errors[i] <= p95_limit ? Colour{40, 130, 210} : Colour{240, 80, 40});
                }
                plot.text(px, 730, "CORRELATION " + std::to_string(corr).substr(0, 7), 2);
                plot.text(px, 770, pass ? "PAIR CHANNEL PASSES" : "PAIR CHANNEL FAILS", 2);
                plot.text(px, 810, "AXES 0 TO " + std::to_string(range).substr(0, 4), 2);
            }
        }
        old_eligible += integer(edges[e][4]) != 0;
        predictive_eligible += supported;
        bounded_eligible += supported && candidate.bounded_inverse;
        if (e == 0) {
            const auto model =
                std::find_if(models.begin(), models.end(), [](const auto &row) { return integer(row[0]) == 0; });
            require(model != models.end(), "Native RGB evidence lacks the original sampling model");
            std::array<double, 9> h;
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = number((*model)[k + 1]);
            native_evidence(original / "input", root, integer(edges[e][2]), integer(edges[e][3]), h, candidate, points,
                            limits);
        }
    }
    plot.text(24, 886, "FIXED EDGE 0 / PREDICTION CORRELATION IS NOT A FINAL PANORAMA OR AN INVERTIBLE CAMERA RESPONSE",
              2);
    plot.save(root / "matrix-holdout.png");
    require(snapshot(original) == frozen, "RGB probe modified frozen production evidence");
    std::ofstream json(root / "probe.json");
    json << "{\"production_inputs_unchanged\":true,\"reference_H_loaded\":false,\"production_maps_exported\":false,"
            "\"auxiliary_channels_observed_but_may_be_clipped\":true,\"same_holdout_and_error_limits\":true,"
            "\"unclipped_native_linear_predictions\":true,\"neural_training_run\":false,\"old_eligible_edges\":"
         << old_eligible << ",\"matrix_predictive_edges\":" << predictive_eligible
         << ",\"bounded_matrix_predictive_edges\":" << bounded_eligible << ",\"total_edges\":" << edges.size()
         << ",\"frozen_digest\":\"" << digest(frozen) << "\"}\n";
    for (auto *stream : {&stats, &maps, &json}) {
        stream->flush();
        require(bool(*stream), "Cannot save RGB model probe");
    }
    std::cout << root << " old/matrix/bounded edges " << old_eligible << '/' << predictive_eligible << '/'
              << bounded_eligible << " of " << edges.size() << '\n';
}
void compare(const fs::path &first, const fs::path &second) {
    for (const auto name : {"matrix-native-evidence.png", "matrix-holdout.png", "probe.json", "native-evidence.json"})
        require(verification::file_sha256(first / name) == verification::file_sha256(second / name),
                "RGB images or decisions differ across builds");
    double maximum = 0;
    std::size_t compared = 0;
    for (const auto &[name, columns] : {std::pair{"channels.csv", 15}, {"candidate-matrices.csv", 7}}) {
        const auto a = csv(first / name, columns), b = csv(second / name, columns);
        require(!a.empty() && a.size() == b.size(), "RGB numeric evidence presence differs");
        for (std::size_t i = 0; i < a.size(); ++i)
            for (std::size_t c = 0; c < std::size_t(columns); ++c) {
                maximum = std::max(maximum, std::abs(number(a[i][c]) - number(b[i][c])));
                ++compared;
            }
    }
    require(maximum <= 1e-12, "RGB numeric evidence differs beyond rounding tolerance");
    std::cout << std::setprecision(17)
              << "{\"PNGs_and_decisions_byte_identical\":true,\"numeric_values_checked\":" << compared
              << ",\"maximum_numeric_difference\":" << maximum << "}\n";
}
} // namespace
namespace {
void pair_probe(const fs::path &input, const fs::path &requested) {
    const auto original = fs::canonical(input);
    const auto frozen = snapshot(original);
    const auto records = csv(original / "radiometry/observations.csv", 9);
    const auto eligibility = csv(original / "radiometry/observation-eligibility.csv", 4);
    std::map<std::size_t, Observation> indexed;
    std::map<std::size_t, std::uint8_t> eligible_seen;
    std::map<std::size_t, std::size_t> row_pixels;
    for (const auto &r : records) {
        const auto c = integer(r[0]), pixel = integer(r[1]);
        require(c < 3 && integer(r[4]) <= 1, "Malformed pair RGB observation");
        auto &p = indexed[pixel];
        require(!(p.observed & (1U << c)), "Duplicate pair RGB channel");
        const std::array location{integer(r[2]), integer(r[3])};
        require(!p.observed || (p.target == location && p.validation == bool(integer(r[4]))),
                "Pair channel identity changed");
        p.observed |= std::uint8_t(1U << c);
        p.target = location;
        p.validation = integer(r[4]);
        p.a[c] = number(r[5]);
        p.b[c] = number(r[6]);
        require(p.a[c] >= 0 && p.a[c] <= 1 && p.b[c] >= 0 && p.b[c] <= 1, "Pair mean outside observed RGB");
    }
    for (const auto &r : eligibility) {
        const auto c = integer(r[0]), row = integer(r[1]), pixel = integer(r[2]), valid = integer(r[3]);
        require(c < 3 && valid <= 1 && indexed.contains(pixel) && !(eligible_seen[pixel] & (1U << c)),
                "Malformed pair RGB eligibility");
        const auto [it, inserted] = row_pixels.emplace(row, pixel);
        require(inserted || it->second == pixel, "Pair mean row changed pixel identity");
        eligible_seen[pixel] |= std::uint8_t(1U << c);
        if (valid)
            indexed[pixel].valid |= std::uint8_t(1U << c);
    }
    std::vector<Observation> points;
    for (const auto &[pixel, p] : indexed) {
        require(p.observed == 7 && eligible_seen[pixel] == 7, "Pair calibration lost an explicit channel");
        points.push_back(p);
    }
    std::array<panorama::radiometry::AffineRelation, 3> baseline;
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<panorama::radiometry::Sample> scalar;
        for (const auto &p : points)
            if (p.valid & (1U << c))
                scalar.push_back({p.a[c], p.b[c], p.validation});
        baseline[c] = panorama::radiometry::fit_relation(scalar);
        for (auto &p : points) {
            p.qa[c] = baseline[c].source_quantization_sigma;
            p.qb[c] = baseline[c].target_quantization_sigma;
        }
    }
    std::vector<Observation> training;
    for (const auto &p : points)
        if (p.valid == 7)
            training.push_back(p);
    const auto candidate = fit(training);
    const auto output = fs::weakly_canonical(
        requested / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())));
    require(output != original && !output.generic_string().starts_with(original.generic_string() + "/"),
            "RGB probe output inside frozen input");
    require(fs::create_directories(output), "Pair RGB probe output exists");
    std::ofstream report(output / "channels.csv"), matrices(output / "candidate.csv");
    report << std::setprecision(17)
           << "channel,training,validation,scalar_supported,matrix_available,correlation,median,p95,locked_median_"
              "limit,locked_p95_limit,predictive_gate\n";
    matrices << std::setprecision(17) << "channel,m0,m1,m2,bias\n";
    bool supported = candidate.available && candidate.bounded_inverse;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &scalar = baseline[c];
        const auto scale = scalar.fitted_source_to_target ? 1. : scalar.gain;
        const auto median_limit = scale * scalar.validation_median_limit,
                   p95_limit = scale * scalar.validation_p95_limit;
        std::vector<double> predictions, values, errors;
        if (candidate.available)
            for (const auto &p : points)
                if (p.validation && (p.valid & (1U << c))) {
                    const auto value = predict(candidate.map[c], p.a);
                    predictions.push_back(value);
                    values.push_back(p.b[c]);
                    errors.push_back(std::abs(value - p.b[c]));
                }
        const auto corr = correlation(predictions, values), median = percentile(errors, .5),
                   p95 = percentile(errors, .95);
        const bool pass = candidate.available && errors.size() >= 32 && median_limit > 0 && p95_limit > 0 &&
                          corr >= .94 && median <= median_limit && p95 <= p95_limit;
        supported &= pass;
        report << c << ',' << candidate.training[c] << ',' << errors.size() << ',' << scalar.supported << ','
               << candidate.available << ',' << corr << ',' << median << ',' << p95 << ',' << median_limit << ','
               << p95_limit << ',' << pass << '\n';
        if (candidate.available) {
            matrices << c;
            for (const auto v : candidate.map[c])
                matrices << ',' << v;
            matrices << '\n';
        }
    }
    report.close();
    matrices.close();
    require(bool(report) && bool(matrices), "Cannot save pair RGB response evidence");
    require(snapshot(original) == frozen, "Pair RGB probe modified frozen original observations");
    std::ofstream json(output / "probe.json");
    json << "{\"own_cpp_householder_qr\":true,\"all_original_eligible_validation_retained\":true,\"reference_"
            "homography_used\":false,\"production_changed\":false,\"bounded_predictive_gate\":"
         << (supported ? "true" : "false") << "}\n";
    json.close();
    require(bool(json), "Cannot save pair RGB probe marker");
    std::cout << output << " bounded predictive gate " << supported << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--pair") {
            pair_probe(argv[2], argv[3]);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--compare") {
            compare(argv[2], argv[3]);
            return 0;
        }
        require(argc == 3, "Usage: panorama_probe_rgb_response FROZEN_RUN_WITH_INPUT NEW_OUTPUT_ROOT | --self-test");
        probe(argv[1], argv[2]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
