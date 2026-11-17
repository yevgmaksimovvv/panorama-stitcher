#pragma once
#include "image_feature_fixture.hpp"
#include "panorama/series_refinement.hpp"
#include <algorithm>
#include <cmath>
namespace verification::camera_photo {
using namespace panorama;
using namespace native_io;
inline Homography mul(const Homography &a, const Homography &b) {
    Homography m{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned j = 0; j < 3; ++j)
                m[3 * r + c] += a[3 * r + j] * b[3 * j + c];
    return m;
}
inline Homography rotation(double yaw, double pitch, double roll) {
    const auto a = std::cos(yaw), b = std::sin(yaw), c = std::cos(pitch), d = std::sin(pitch),
               e = std::cos(roll), f = std::sin(roll);
    return mul(mul({a, 0, b, 0, 1, 0, -b, 0, a}, {1, 0, 0, 0, c, -d, 0, d, c}), {e, -f, 0, f, e, 0, 0, 0, 1});
}
struct Inputs {
    std::vector<RgbImage> images;
    std::vector<Homography> poses, known_rotations;
    std::vector<double> known_focals;
    std::vector<double> known_division;
    std::vector<NativeGeometryPair> pairs;
    std::vector<SeriesFitMatch> fitting;
    std::size_t reference = 0;
};
inline Inputs controlled(const fs::path &photo, const fs::path &root, bool mirror,
                         std::span<const double> division = {}) {
    require(division.empty() || (division.size() == 5 && !mirror), "Invalid controlled lens protocol");
    const auto original = read_rgb8(photo);
    Inputs out;
    out.reference = 2;
    const std::size_t w = 321, h = 257;
    const double cx = (w - 1) / 2., cy = (h - 1) / 2., fr = .86 * w;
    const Homography kr{fr, 0, cx, 0, fr, cy, 0, 0, 1};
    const auto fsource = .5 * std::max(original.width, original.height);
    std::array<long double, 256> lut{};
    for (unsigned i = 0; i < 256; ++i) {
        const auto v = i / 255.L;
        lut[i] = v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
    }
    fs::create_directories(root / "input");
    for (unsigned i = 0; i < 5; ++i) {
        const auto offset = double(i) - 2, fi = (.70 + .08 * i) * w;
        const auto r = rotation(.07 * offset, .02 * std::sin(offset), .015 * offset);
        const auto beta = division.empty() ? 0 : division[i];
        require(std::isfinite(beta) && std::abs(beta) < 1, "Invalid known control lens");
        const long double radius_squared = (long double)w * w / 4 + (long double)h * h / 4;
        RgbImage im{w, h, std::vector<std::uint8_t>(3 * w * h)};
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                // Independent generating equation in long double; no production
                // camera, division inverse, estimator or fitted output is used.
                const auto denominator = 1 + (long double)beta *
                    ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / radius_squared;
                const long double u = (x - cx) / fi / denominator, v = (y - cy) / fi / denominator;
                const auto z = r[6] * u + r[7] * v + r[8];
                const auto sx = fsource * (r[0] * u + r[1] * v + r[2]) / z + (original.width - 1) / 2.L,
                           sy = fsource * (r[3] * u + r[4] * v + r[5]) / z + (original.height - 1) / 2.L;
                require(
                    z > 0 && sx >= 0 && sy >= 0 && sx < original.width - 1 && sy < original.height - 1,
                    "Known camera control escaped the original photograph; no padded control pixels allowed");
                const auto ax = std::size_t(sx), ay = std::size_t(sy);
                const auto dx = sx - ax, dy = sy - ay;
                for (unsigned c = 0; c < 3; ++c) {
                    long double value = 0;
                    for (unsigned yy = 0; yy < 2; ++yy)
                        for (unsigned xx = 0; xx < 2; ++xx)
                            value += (xx ? dx : 1 - dx) * (yy ? dy : 1 - dy) *
                                     lut[original.pixels[3 * ((ay + yy) * original.width + ax + xx) + c]];
                    const auto s =
                        value <= .0031308L ? 12.92L * value : 1.055L * std::pow(value, 1 / 2.4L) - .055L;
                    im.pixels[3 * (y * w + x) + c] = std::uint8_t(std::lround(255 * std::clamp(s, 0.L, 1.L)));
                }
            }
        out.images.push_back(std::move(im));
        out.known_rotations.push_back(r);
        out.known_focals.push_back(fi);
        out.known_division.push_back(beta);
        out.poses.push_back(mul(mul(kr, r), {1 / fi, 0, -cx / fi, 0, 1 / fi, -cy / fi, 0, 0, 1}));
    }
    if (mirror) {
        auto im = out.images.front();
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x)
                for (unsigned c = 0; c < 3; ++c)
                    im.pixels[3 * (y * w + x) + c] = out.images.front().pixels[3 * (y * w + w - 1 - x) + c];
        out.images.push_back(std::move(im));
        out.poses.push_back(mul(out.poses.front(), {-1, 0, double(w - 1), 0, 1, 0, 0, 0, 1}));
        out.known_rotations.push_back(mul(out.known_rotations.front(), {1, 0, 0, 0, -1, 0, 0, 0, -1}));
        out.known_focals.push_back(out.known_focals.front());
        out.known_division.push_back(out.known_division.front());
    }
    for (std::size_t f = 0; f < out.images.size(); ++f)
        write_rgb_png(root / "input" / ("F" + std::to_string(f) + ".png"), out.images[f]);
    for (std::size_t i = 0; i < out.images.size(); ++i)
        for (std::size_t j = i + 1; j < out.images.size(); ++j)
            out.pairs.push_back({i, j, true});
    return out;
}
inline Inputs captured(const fs::path &features, const fs::path &frozen, std::size_t reference) {
    const auto data = verification::image_feature_fixture(features);
    Inputs out;
    out.images = data.images;
    out.reference = reference;
    std::ifstream f(frozen / "geometry.json");
    const std::string meta((std::istreambuf_iterator<char>(f)), {});
    require(verification::json_root_flag(meta, "geometry_supported") &&
                verification::json_root_flag(meta, "initial_graph_supported") &&
                !verification::json_root_flag(meta, "reference_matrices_loaded"),
            "Captured review requires an image-only supported working graph");
    const auto poses = csv(frozen / "diagnostic-poses.csv", 10), edges = csv(frozen / "edges.csv", 12);
    require(poses.size() == out.images.size(), "Captured source pose slots differ");
    for (std::size_t i = 0; i < poses.size(); ++i) {
        require(index(poses[i][0]) == i, "Captured pose order differs");
        const auto im = read_rgb8(frozen / ("F" + std::to_string(i) + ".png"));
        require(im.width == out.images[i].width && im.height == out.images[i].height &&
                    im.pixels == out.images[i].pixels,
                "Working pixels cannot stand in for original captures");
        Homography h{};
        for (unsigned j = 0; j < 9; ++j)
            h[j] = number(poses[i][j + 1]);
        out.poses.push_back(h);
    }
    require(edges.size() == poses.size() * (poses.size() - 1) / 2, "Captured graph omitted pair attempts");
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto &e = edges[i];
        require(index(e[0]) == i, "Captured pair order differs");
        out.pairs.push_back({index(e[1]), index(e[2]), bool(index(e[5]))});
    }
    std::vector<std::size_t> counts(out.images.size() * out.images.size());
    for (const auto &o : data.observations)
        ++counts[std::min(o.source, o.target) * out.images.size() + std::max(o.source, o.target)];
    for (const auto &o : data.observations) {
        const auto n =
            counts[std::min(o.source, o.target) * out.images.size() + std::max(o.source, o.target)];
        out.fitting.push_back(
            {o.source, o.target, {o.source_point, o.target_point}, 1 / std::sqrt(double(n))});
    }
    return out;
}

} // namespace verification::camera_photo
