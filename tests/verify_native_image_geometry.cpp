#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>

// Deliberately no native_image_geometry.hpp and no production projection,
// grayscale, normalization, correspondence search or aggregate-gate calls.
namespace {
namespace fs = std::filesystem;
using namespace verification::native_io;
using panorama::RgbImage;
using Real = long double;
using Matrix = std::array<Real, 9>;
struct Point {
    Real x = 0, y = 0;
};
struct Camera {
    std::size_t width = 0, height = 0;
    Real fx = 0, fy = 0, cx = 0, cy = 0;
    Matrix rotation{};
};
std::optional<Point> camera_map(const Camera &a, const Camera &b, Point p) {
    if (p.x < -.5L || p.y < -.5L || p.x > a.width - .5L || p.y > a.height - .5L)
        return {};
    const std::array<Real, 3> native{(p.x - a.cx) / a.fx, (p.y - a.cy) / a.fy, 1};
    std::array<Real, 3> world{}, target{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            world[r] += a.rotation[3 * r + c] * native[c];
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            target[r] += b.rotation[3 * c + r] * world[c];
    if (!(target[2] > 0))
        return {};
    const Point q{b.fx * target[0] / target[2] + b.cx, b.fy * target[1] / target[2] + b.cy};
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || q.x < -.5L || q.y < -.5L || q.x > b.width - .5L ||
        q.y > b.height - .5L)
        return {};
    return q;
}
Real distance(Point a, Point b = {}) { return std::hypot(a.x - b.x, a.y - b.y); }
Point projected(const Matrix &m, Point p) {
    const auto z = m[6] * p.x + m[7] * p.y + m[8];
    require(std::abs(z) > 1e-15L, "Independent native projection encountered a pole");
    return {(m[0] * p.x + m[1] * p.y + m[2]) / z, (m[3] * p.x + m[4] * p.y + m[5]) / z};
}
Matrix inverse(Matrix m) {
    std::array<std::array<Real, 6>, 3> a{};
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 3; ++x) {
            a[y][x] = m[3 * y + x];
            a[y][x + 3] = y == x;
        }
    for (std::size_t k = 0; k < 3; ++k) {
        auto best = k;
        for (std::size_t y = k + 1; y < 3; ++y)
            if (std::abs(a[y][k]) > std::abs(a[best][k]))
                best = y;
        std::swap(a[best], a[k]);
        require(std::abs(a[k][k]) > 1e-18L, "Independent native matrix is singular");
        const auto scale = a[k][k];
        for (auto &v : a[k])
            v /= scale;
        for (std::size_t y = 0; y < 3; ++y)
            if (y != k) {
                const auto f = a[y][k];
                for (std::size_t x = 0; x < 6; ++x)
                    a[y][x] -= f * a[k][x];
            }
    }
    Matrix result;
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 3; ++x)
            result[3 * y + x] = a[y][x + 3];
    return result;
}
Matrix product(const Matrix &a, const Matrix &b) {
    Matrix result{};
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 3; ++x)
            for (std::size_t k = 0; k < 3; ++k)
                result[3 * y + x] += a[3 * y + k] * b[3 * k + x];
    return result;
}
std::array<Real, 256> table() {
    std::array<Real, 256> lut;
    for (std::size_t k = 0; k < 256; ++k) {
        const Real x = k / 255.L;
        lut[k] = x <= .04045L ? x / 12.92L : std::pow((x + .055L) / 1.055L, 2.4L);
    }
    return lut;
}
Real sample(const RgbImage &image, Point p, std::optional<std::size_t> channel = {}) {
    static const auto lut = table();
    require(std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 && p.x <= image.width - 1 &&
                p.y <= image.height - 1,
            "Independent native sampler escaped original pixels");
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto u = p.x - x, v = p.y - y;
    Real value = 0;
    for (std::size_t dy = 0; dy < 2; ++dy)
        for (std::size_t dx = 0; dx < 2; ++dx) {
            const auto q =
                3 * (std::min(y + dy, image.height - 1) * image.width + std::min(x + dx, image.width - 1));
            const auto gray = channel ? lut[image.pixels[q + *channel]]
                                      : .2126L * lut[image.pixels[q]] + .7152L * lut[image.pixels[q + 1]] +
                                            .0722L * lut[image.pixels[q + 2]];
            value += (dx ? u : 1 - u) * (dy ? v : 1 - v) * gray;
        }
    return value;
}
struct PatchCheck {
    Real distance = -1, source_stddev = 0, target_stddev = 0;
};
template <class Mapper>
PatchCheck mapped_patch_distance(const RgbImage &a, const RgbImage &b, Point centre, const Mapper &map,
                                 Point shift, std::size_t radius, std::optional<std::size_t> channel = {}) {
    std::vector<Real> x, y;
    for (int dy = -int(radius); dy <= int(radius); ++dy)
        for (int dx = -int(radius); dx <= int(radius); ++dx) {
            const Point p{centre.x + dx, centre.y + dy};
            auto q = map(p);
            q.x += shift.x;
            q.y += shift.y;
            x.push_back(sample(a, p, channel));
            y.push_back(sample(b, q, channel));
        }
    const auto ma = std::accumulate(x.begin(), x.end(), Real{}) / x.size(),
               mb = std::accumulate(y.begin(), y.end(), Real{}) / y.size();
    Real aa = 0, bb = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] -= ma;
        y[i] -= mb;
        aa += x[i] * x[i];
        bb += y[i] * y[i];
    }
    PatchCheck result{-1, std::sqrt(aa / x.size()), std::sqrt(bb / y.size())};
    if (aa <= 0 || bb <= 0)
        return result;
    Real error = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto d = x[i] / std::sqrt(aa) - y[i] / std::sqrt(bb);
        error += d * d;
    }
    result.distance = std::sqrt(error);
    return result;
}
PatchCheck patch_distance(const RgbImage &a, const RgbImage &b, Point centre, const Matrix &h, Point shift,
                          std::size_t radius) {
    return mapped_patch_distance(a, b, centre, [&](Point p) { return projected(h, p); }, shift, radius);
}
Table observations(const fs::path &path) {
    require(fs::file_size(path) <= 64'000'000, "Independent native observations budget exceeded");
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)) && row(line).size() == 26, "Bad native observations header");
    Table result;
    while (std::getline(in, line)) {
        require(line.size() < 2048 && result.size() < 200'000, "Native observation row budget exceeded");
        result.push_back(row(line));
        require(result.back().size() == 26, "Bad native observation schema");
    }
    require(!in.bad(), "Cannot read native observations");
    return result;
}
std::size_t largest_component(std::vector<bool> mask, std::size_t width) {
    std::size_t result = 0;
    for (std::size_t start = 0; start < mask.size(); ++start)
        if (mask[start]) {
            std::vector<std::size_t> stack{start};
            mask[start] = false;
            std::size_t count = 0;
            while (!stack.empty()) {
                const auto p = stack.back();
                stack.pop_back();
                ++count;
                for (std::size_t q = 0; q < mask.size(); ++q)
                    if (mask[q] && ((p / width == q / width && (p + 1 == q || q + 1 == p)) ||
                                    p + width == q || q + width == p)) {
                        mask[q] = false;
                        stack.push_back(q);
                    }
            }
            result = std::max(result, count);
        }
    return result;
}
// Jarvis march is intentionally different from production monotone-chain hull.
Real hull(std::vector<Point> points, std::size_t width, std::size_t height) {
    if (points.size() < 3)
        return 0;
    std::size_t first = 0;
    for (std::size_t i = 1; i < points.size(); ++i)
        if (points[i].x < points[first].x ||
            (points[i].x == points[first].x && points[i].y < points[first].y))
            first = i;
    auto p = first;
    Real twice_area = 0;
    for (std::size_t work = 0; work <= points.size(); ++work) {
        auto q = (p + 1) % points.size();
        for (std::size_t r = 0; r < points.size(); ++r)
            if (r != p) {
                const auto a = points[p], b = points[q], c = points[r];
                const auto cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if (cross < -1e-12L || (std::abs(cross) <= 1e-12L && distance(a, c) > distance(a, b)))
                    q = r;
            }
        twice_area += points[p].x * points[q].y - points[p].y * points[q].x;
        p = q;
        if (p == first)
            return std::abs(twice_area) / (2 * Real(width - 1) * (height - 1));
    }
    throw std::runtime_error("Independent native hull did not close");
}
void close(Real actual, Real expected, Real tolerance, const char *message) {
    require(std::isfinite(actual) && std::isfinite(expected) && std::abs(actual - expected) <= tolerance,
            message);
}
Real percentile(std::vector<Real> values, Real q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(q * (values.size() - 1))];
}
void verify(const fs::path &root, const fs::path &output) {
    require(!fs::exists(root / "source-mesh") && !fs::exists(root / "sampling.csv"),
            "This legacy point/H/RBF verifier cannot certify mesh/common-footprint observations");
    require(!fs::exists(output), "Independent native verification output already exists");
    std::ifstream state_file(root / "metrics.json");
    const std::string state((std::istreambuf_iterator<char>(state_file)), {});
    const bool camera_mode = state.find("\"source_camera_warp\"") != std::string::npos &&
                             verification::json_root_flag(state, "source_camera_warp");
    require(camera_mode == fs::exists(root / "source-cameras.csv"),
            "Native oracle camera snapshot is missing or contradicts declared source maps");
    const auto config = csv(root / "config.csv", 15), sources = csv(root / "sources.csv", 4),
               inputs = csv(root / "inputs.csv", 3), matrices = csv(root / "poses.csv", 10),
               pairs = csv(root / "pairs.csv", 17), data = observations(root / "observations.csv");
    require(config.size() == 1 && sources.size() == inputs.size() && sources.size() == matrices.size() &&
                sources.size() >= 2 && sources.size() <= 15,
            "Independent native source arrays differ");
    const auto &c = config[0];
    std::size_t inverse_iterations = 64;
    if (fs::exists(root / "inverse-work.csv")) {
        const auto work = csv(root / "inverse-work.csv", 1);
        require(work.size() == 1 && index(work[0][0]) >= 1 && index(work[0][0]) <= 256,
                "Independent native oracle refused invalid inverse work budget");
        inverse_iterations = index(work[0][0]);
    }
    std::optional<std::size_t> channel;
    if (fs::exists(root / "appearance.csv")) {
        const auto appearance = csv(root / "appearance.csv", 2);
        require(appearance.size() == 1 && appearance[0][0] == "original_rgb_channel" &&
                    index(appearance[0][1]) < 3,
                "Independent native oracle refused unknown appearance policy");
        channel = index(appearance[0][1]);
    }
    const auto columns = index(c[0]), rows = index(c[1]), radius = index(c[2]), grid = columns * rows;
    require(columns >= 4 && columns <= 32 && rows >= 4 && rows <= 32 && radius >= 3 && radius <= 12 &&
                data.size() == 2 * grid * pairs.size(),
            "Independent native fixed-grid count is wrong");
    require(index(c[3]) >= 2 && index(c[3]) <= 8 && index(c[4]) >= 16 && index(c[4]) <= 2 * grid &&
                index(c[5]) >= 1 && index(c[5]) <= 16 && number(c[6]) > 0 && number(c[6]) <= .1 &&
                number(c[7]) > 0 && number(c[7]) <= .25 && number(c[8]) > 0 && number(c[8]) <= .5 &&
                number(c[9]) > 0 && number(c[9]) < 1 && number(c[10]) > 0 && number(c[10]) <= .5 &&
                number(c[11]) > 0 && number(c[11]) <= 1 && number(c[12]) >= number(c[11]) &&
                number(c[12]) <= 2 && number(c[13]) >= .8 && number(c[13]) <= 1 && number(c[14]) >= .01 &&
                number(c[14]) <= .5,
            "Independent native oracle refused loosened configuration");
    std::vector<RgbImage> images;
    std::vector<Matrix> poses;
    std::vector<Camera> cameras;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        require(index(sources[i][0]) == i && index(inputs[i][0]) == i && index(matrices[i][0]) == i &&
                    verification::file_sha256(inputs[i][1]) == inputs[i][2],
                "Native oracle input hash changed");
        const fs::path path(inputs[i][1]);
        images.push_back(path.extension() == ".ppm" ? verification::read_ppm(path)
                                                    : panorama::read_rgb8(path, 32'000'000));
        require(images.back().width == index(sources[i][1]) && images.back().height == index(sources[i][2]),
                "Native oracle original dimensions changed");
        std::uint64_t fingerprint = 14695981039346656037ULL;
        const auto append = [&](std::uint8_t byte) {
            fingerprint ^= byte;
            fingerprint *= 1099511628211ULL;
        };
        for (const auto extent : {images.back().width, images.back().height})
            for (unsigned byte = 0; byte < 8; ++byte)
                append(std::uint8_t(std::uint64_t(extent) >> (8 * byte)));
        for (const auto byte : images.back().pixels)
            append(byte);
        require(sources[i][3] == std::to_string(fingerprint),
                "Native oracle decoded-original fingerprint changed");
        Matrix m;
        for (std::size_t k = 0; k < 9; ++k)
            m[k] = number(matrices[i][k + 1]);
        poses.push_back(m);
    }
    if (camera_mode) {
        const auto rows = csv(root / "source-cameras.csv", 17);
        require(rows.size() == images.size(), "Independent camera snapshot slots differ");
        for (std::size_t f = 0; f < rows.size(); ++f) {
            const auto &r = rows[f];
            require(index(r[0]) == f && r[1] == sources[f][3] && index(r[2]) == images[f].width &&
                        index(r[3]) == images[f].height,
                    "Independent camera source binding changed");
            Camera camera;
            camera.width = index(r[2]);
            camera.height = index(r[3]);
            camera.fx = number(r[4]);
            camera.fy = number(r[5]);
            camera.cx = number(r[6]);
            camera.cy = number(r[7]);
            require(camera.fx > 0 && camera.fy > 0, "Independent camera focal must be positive");
            for (unsigned j = 0; j < 9; ++j)
                camera.rotation[j] = number(r[j + 8]);
            for (unsigned a = 0; a < 3; ++a)
                for (unsigned b = 0; b < 3; ++b) {
                    Real dot = 0;
                    for (unsigned j = 0; j < 3; ++j)
                        dot += camera.rotation[3 * j + a] * camera.rotation[3 * j + b];
                    close(dot, a == b ? 1 : 0, 1024 * std::numeric_limits<double>::epsilon(),
                          "Saved camera orientation is not orthogonal");
                }
            const auto &m = camera.rotation;
            close(m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                      m[2] * (m[3] * m[7] - m[4] * m[6]),
                  1, 1024 * std::numeric_limits<double>::epsilon(), "Saved camera orientation is not proper");
            cameras.push_back(camera);
        }
    }
    namespace field_reference = verification::reference_deformation;
    const auto fields = field_reference::read(root, images.size());
    require(!camera_mode ||
                std::none_of(fields.begin(), fields.end(), [](const auto &f) { return f.has_value(); }),
            "Camera and RBF maps cannot be combined in this oracle");
    const bool nonlinear =
        std::any_of(fields.begin(), fields.end(), [](const auto &f) { return f.has_value(); });
    const auto mapped = [&](std::size_t from, std::size_t to, const Matrix &h, Point p) {
        if (camera_mode) {
            const auto q = camera_map(cameras[from], cameras[to], p);
            require(q.has_value(), "Eligible camera query or patch sample is not physically coobservable");
            return *q;
        }
        if (!fields[from] && !fields[to])
            return projected(h, p);
        const auto a =
            field_reference::forward(fields[from], images[from].width, images[from].height, {p.x, p.y});
        const auto q = projected(h, {a[0], a[1]});
        const auto b = field_reference::inverse(fields[to], images[to].width, images[to].height, {q.x, q.y});
        return Point{b[0], b[1]};
    };
    Real maximum_cost_error = 0, maximum_coordinate_error = 0;
    std::size_t costs_checked = 0, coordinates_checked = 0, matched_total = 0, rounding_sensitive = 0;
    std::vector<std::vector<bool>> graph(images.size(), std::vector<bool>(images.size()));
    bool supported = true;
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto &p = pairs[pair];
        const auto first = index(p[1]), second = index(p[2]);
        require(index(p[0]) == pair && first < second && second < images.size(),
                "Invalid native oracle pair");
        if (index(p[3]))
            graph[first][second] = graph[second][first] = true;
        std::size_t eligible = 0, matched = 0, exceeded = 0, largest = 0, unproved = 0;
        std::array<std::size_t, 2> matched_direction{};
        std::array<std::vector<Point>, 2> points;
        std::vector<Real> drifts;
        for (std::size_t reverse = 0; reverse < 2; ++reverse) {
            const auto from = reverse ? second : first, to = reverse ? first : second;
            const auto h = product(inverse(poses[to]), poses[from]),
                       back = product(inverse(poses[from]), poses[to]);
            const auto forward = [&](Point p) { return mapped(from, to, h, p); };
            const auto backward = [&](Point p) { return mapped(to, from, back, p); };
            std::vector<bool> bad(grid);
            for (std::size_t cell = 0; cell < grid; ++cell) {
                const auto &o = data[(pair * 2 + reverse) * grid + cell];
                require(index(o[0]) == pair && index(o[1]) == reverse && index(o[2]) == cell &&
                            index(o[3]) == from && index(o[4]) == to,
                        "Native fixed grid row missing or reordered");
                const Point source{number(o[5]), number(o[6])}, prediction{number(o[7]), number(o[8])},
                    measured{number(o[9]), number(o[10])}, returned{number(o[11]), number(o[12])};
                const Point expected{Real(cell % columns + 1) * (images[from].width - 1) / (columns + 1),
                                     Real(cell / columns + 1) * (images[from].height - 1) / (rows + 1)};
                close(distance(source, expected), 0, 1e-8L,
                      "Native grid no longer covers fixed original points");
                if (o[25] == "native_nonlinear_mapping_unproved") {
                    require(nonlinear && !index(o[24]), "Unproved nonlinear map became a valid match");
                    ++unproved;
                }
                if (!index(o[23])) {
                    if (o[25] == "outside_camera_target_support")
                        require(camera_mode && !camera_map(cameras[from], cameras[to], source),
                                "Geometric camera absence is not independently confirmed");
                    require(!index(o[24]) && number(o[22]) == -1,
                            "Unobservable native point became zero-error evidence");
                    continue;
                }
                ++eligible;
                const auto projected_source = forward(source);
                if (camera_mode)
                    close(distance(projected_source, projected(h, source)), 0, 1e-7L,
                          "Legacy H chart does not represent the saved camera mapping");
                const auto coordinate_error = distance(prediction, projected_source);
                maximum_coordinate_error = std::max(maximum_coordinate_error, coordinate_error);
                close(coordinate_error, 0, 1e-7L,
                      "Native pose projection disagrees with independent matrix oracle");
                ++coordinates_checked;
                const auto check_cost = [&](Real actual, Point centre, const auto &map, Point shift,
                                            const RgbImage &a, const RgbImage &b) {
                    const auto patch = mapped_patch_distance(a, b, centre, map, shift, radius, channel);
                    const auto deviation = std::min(patch.source_stddev, patch.target_stddev);
                    const auto minimum = number(c[6]);
                    // Float32 grayscale cache plus positive bilinear weights:
                    // stddev is an L2 contraction, so its rounding interval is
                    // bounded too. This is NOT a relaxed geometry/image gate.
                    constexpr Real cache_rounding_bound = std::numeric_limits<float>::epsilon() / 2;
                    if ((actual < 0) != (deviation < minimum))
                        ++rounding_sensitive;
                    require(actual < 0 ? deviation <= minimum + cache_rounding_bound
                                       : deviation >= minimum - cache_rounding_bound,
                            "Native texture gate disagrees beyond float-cache rounding interval");
                    if (actual >= 0) {
                        require(patch.distance >= 0, "Native finite cost has zero-variance original pixels");
                        const auto error = std::abs(actual - patch.distance);
                        maximum_cost_error = std::max(maximum_cost_error, error);
                        close(actual, patch.distance, 2e-5L,
                              "Native patch distance disagrees with independent raw-RGB oracle");
                        ++costs_checked;
                    }
                };
                check_cost(number(o[15]), source, forward, {}, images[from], images[to]);
                if (number(o[16]) >= 0) {
                    const Point shift{measured.x - prediction.x, measured.y - prediction.y};
                    require(std::abs(shift.x) <= number(c[3]) + 1e-7L &&
                                std::abs(shift.y) <= number(c[3]) + 1e-7L,
                            "Native match escaped fixed bounded search");
                    check_cost(number(o[16]), source, forward, shift, images[from], images[to]);
                    close(number(o[20]), distance(measured, prediction), 1e-7L,
                          "Native forward drift is wrong");
                }
                if (number(o[18]) >= 0) {
                    const auto predicted_back = backward(measured);
                    check_cost(number(o[18]), measured, backward,
                               {returned.x - predicted_back.x, returned.y - predicted_back.y}, images[to],
                               images[from]);
                    close(number(o[19]), distance(returned, source), 1e-7L, "Native roundtrip is wrong");
                    close(number(o[21]), distance(returned, predicted_back), 1e-7L,
                          "Native reverse drift is wrong");
                    close(number(o[22]), std::max(number(o[20]), number(o[21])), 1e-7L,
                          "Native symmetric drift is wrong");
                }
                const bool valid = index(o[24]);
                if (valid) {
                    require(number(o[16]) >= 0 && number(o[16]) <= number(c[8]) && number(o[18]) >= 0 &&
                                number(o[18]) <= number(c[8]) && number(o[19]) >= 0 &&
                                number(o[19]) <= number(c[10]),
                            "Native accepted match violates frozen patch/roundtrip gates");
                    const auto drift = number(o[22]);
                    require(drift >= 0 && o[25] == (drift > number(c[12]) ? "native_drift_exceeded"
                                                                          : "native_match_measured"),
                            "Native drift failure was relabelled or hidden");
                    ++matched;
                    ++matched_direction[reverse];
                    exceeded += drift > number(c[12]);
                    drifts.push_back(drift);
                    points[reverse].push_back(source);
                }
                bad[cell] = !valid || number(o[22]) > number(c[12]);
            }
            largest = std::max(largest, largest_component(bad, columns));
        }
        const auto fraction = eligible ? Real(matched) / eligible : 0, median = percentile(drifts, .5L),
                   tail = percentile(drifts, .95L),
                   a = hull(points[0], images[first].width, images[first].height),
                   b = hull(points[1], images[second].width, images[second].height);
        const bool assessable = eligible >= index(c[4]);
        const bool pair_ok = matched >= index(c[4]) &&
                             std::min(matched_direction[0], matched_direction[1]) >= index(c[4]) / 4 &&
                             fraction >= number(c[13]) && median >= 0 && median <= number(c[11]) &&
                             tail >= 0 && tail <= number(c[12]) && std::min(a, b) >= number(c[14]) &&
                             largest <= index(c[5]) && unproved == 0;
        require(index(p[4]) == assessable && index(p[5]) == pair_ok && index(p[6]) == 2 * grid &&
                    index(p[7]) == eligible && index(p[8]) == matched && index(p[12]) == exceeded &&
                    index(p[13]) == largest,
                "Native aggregate gate/count/connected-failure cluster disagrees with independent oracle");
        for (auto [actual, expected] : {std::pair{number(p[9]), fraction},
                                        {number(p[10]), median},
                                        {number(p[11]), tail},
                                        {number(p[14]), a},
                                        {number(p[15]), b}})
            close(actual, expected, 1e-8L, "Native percentile/hull/coverage aggregate is wrong");
        if ((index(p[3]) || assessable) && !pair_ok)
            supported = false;
        matched_total += matched;
    }
    std::vector<bool> reachable(images.size());
    reachable[0] = true;
    for (std::size_t pass = 0; pass < images.size(); ++pass)
        for (std::size_t i = 0; i < images.size(); ++i)
            if (reachable[i])
                for (std::size_t j = 0; j < images.size(); ++j)
                    if (graph[i][j])
                        reachable[j] = true;
    const bool connected = std::all_of(reachable.begin(), reachable.end(), [](bool v) { return v; });
    supported &= connected;
    std::ifstream metrics_file(root / "metrics.json");
    const std::string metrics((std::istreambuf_iterator<char>(metrics_file)), {});
    const auto inverse_token = "\"maximum_inverse_iterations\":" + std::to_string(inverse_iterations);
    const auto inverse_position = metrics.find(inverse_token);
    const bool inverse_value_matches = inverse_position != std::string::npos &&
                                       inverse_position + inverse_token.size() < metrics.size() &&
                                       (metrics[inverse_position + inverse_token.size()] == ',' ||
                                        metrics[inverse_position + inverse_token.size()] == '}');
    require(inverse_iterations == 64 ? metrics.find("\"maximum_inverse_iterations\":") == std::string::npos
                                     : inverse_value_matches,
            "Native oracle inverse work snapshot is missing or disagrees with the declared operator");
    require(channel
                ? metrics.find("\"original_rgb_channel\":" + std::to_string(*channel)) != std::string::npos
                : metrics.find("\"original_rgb_channel\":") == std::string::npos,
            "Native oracle channel snapshot is missing or disagrees with the declared operator");
    require((metrics.find("\"nonlinear_fields_applied\":true") != std::string::npos) == nonlinear,
            "Native oracle field snapshot is missing or disagrees with the declared geometry");
    require(metrics.find(std::string("\"native_image_alignment_supported\":") +
                         (supported ? "true" : "false")) != std::string::npos &&
                metrics.find(std::string("\"required_graph_connected\":") + (connected ? "true" : "false")) !=
                    std::string::npos &&
                metrics.find("\"native_geometry_certified\":false") != std::string::npos,
            "Native top-level acceptance overstates independently reconstructed evidence");
    std::ofstream json(output);
    json << std::setprecision(17)
         << "{\"verified\":true,\"own_cpp_long_double_raw_rgb_oracle\":true,\"production_matching_or_"
            "projection_called\":false,"
            "\"original_sha256_checked\":true,\"all_grid_rows_checked\":"
         << data.size() << ",\"raw_patch_distances_checked\":" << costs_checked
         << ",\"native_projections_checked\":" << coordinates_checked
         << ",\"matched_points_checked\":" << matched_total
         << ",\"oracle_significand_bits\":" << std::numeric_limits<Real>::digits
         << ",\"maximum_patch_distance_error\":" << double(maximum_cost_error)
         << ",\"maximum_projection_error\":" << double(maximum_coordinate_error)
         << ",\"texture_gate_float_rounding_cases\":" << rounding_sensitive
         << ",\"nonlinear_fields_independently_checked\":" << (nonlinear ? "true" : "false")
         << ",\"physical_camera_maps_independently_checked\":" << (camera_mode ? "true" : "false")
         << ",\"camera_source_snapshots\":" << cameras.size()
         << ",\"aggregate_gates_reconstructed\":true,\"native_image_alignment_supported\":"
         << (supported ? "true" : "false")
         << ",\"native_geometry_certified\":false,\"final_panorama_certified\":false}\n";
    finish(json);
    std::cout << root << " independent rows " << data.size() << " costs " << costs_checked
              << " max cost error " << double(maximum_cost_error) << " / image support " << supported
              << std::endl;
}
void self_test() {
    const Matrix m{1, .1L, 9, -.2L, 1, 3, .0003L, -.0001L, 1};
    const Point p{42, 29};
    close(distance(projected(inverse(m), projected(m, p)), p), 0, 1e-12L,
          "Independent matrix self-test failed");
    close(hull({{0, 0}, {4, 0}, {4, 4}, {0, 4}, {2, 2}, {2, 0}}, 5, 5), 1, 1e-12L,
          "Independent hull self-test failed");
    require(largest_component({true, true, false, false, true, false, false, true, false}, 3) == 4,
            "Independent component self-test failed");
    RgbImage image{24, 24, std::vector<std::uint8_t>(24 * 24 * 3)};
    for (std::size_t y = 0; y < 24; ++y)
        for (std::size_t x = 0; x < 24; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * (y * 24 + x) + c] = std::uint8_t(30 + (x * x + 3 * y * y + 7 * x * y) % 180);
    const Matrix identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const auto exact = patch_distance(image, image, {10.25L, 11.5L}, identity, {}, 3),
               wrong = patch_distance(image, image, {10.25L, 11.5L}, identity, {1, 0}, 3);
    close(exact.distance, 0, 1e-12L, "Independent raw patch identity failed");
    require(exact.source_stddev > .005 && wrong.distance > .1,
            "Independent raw patch oracle failed its wrong-position control");
    bool rejected = false;
    try {
        close(wrong.distance, 0, 2e-5L, "Deliberate native-oracle negative control");
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "Independent raw patch verifier accepted deliberately false evidence");
    std::cout << "independent native geometry oracle controls passed\n";
}
void tamper_controls(const fs::path &source, const fs::path &output) {
    require(!fs::exists(output), "Native tamper-control summary already exists");
    require(fs::exists(source / "deformation-frames.csv"), "Tamper controls need actual nonlinear evidence");
    const auto work = fs::temp_directory_path() /
                      ("panorama-native-oracle-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(work), "Cannot create isolated native tamper-control directory");
    const auto copy = [&](const char *name) {
        fs::copy_file(source / name, work / name, fs::copy_options::overwrite_existing);
    };
    try {
        for (const auto *name :
             {"config.csv", "sources.csv", "inputs.csv", "poses.csv", "pairs.csv", "observations.csv",
              "metrics.json", "deformation-frames.csv", "deformation-coefficients.csv"})
            copy(name);
        const bool channel_evidence = fs::exists(source / "appearance.csv");
        if (channel_evidence)
            copy("appearance.csv");
        const bool inverse_work_evidence = fs::exists(source / "inverse-work.csv");
        if (inverse_work_evidence)
            copy("inverse-work.csv");
        const auto rejects = [&] {
            bool refused = false;
            try {
                verify(work, work / "check.json");
            } catch (const std::runtime_error &) {
                refused = true;
            }
            require(refused, "Independent native oracle accepted tampered nonlinear evidence");
            require(!fs::exists(work / "check.json"), "Rejected native evidence left a success artifact");
        };
        if (channel_evidence) {
            fs::remove(work / "appearance.csv");
            rejects();
            copy("appearance.csv");
        }
        if (inverse_work_evidence) {
            fs::remove(work / "inverse-work.csv");
            rejects();
            copy("inverse-work.csv");
        }
        fs::remove(work / "deformation-frames.csv");
        fs::remove(work / "deformation-coefficients.csv");
        rejects();
        copy("deformation-frames.csv");
        copy("deformation-coefficients.csv");
        auto controls = csv(work / "deformation-coefficients.csv", 6);
        require(!controls.empty(), "Tamper control has no nonlinear coefficient");
        controls[0][2] = std::to_string(number(controls[0][2]) + .015);
        {
            std::ofstream changed(work / "deformation-coefficients.csv");
            changed << "frame,control,u,v,du,dv\n";
            for (const auto &r : controls) {
                for (std::size_t i = 0; i < r.size(); ++i)
                    changed << (i ? "," : "") << r[i];
                changed << '\n';
            }
            finish(changed);
        }
        rejects();
        copy("deformation-coefficients.csv");
        auto data = observations(work / "observations.csv");
        const auto found =
            std::find_if(data.begin(), data.end(), [](const auto &r) { return index(r[23]) != 0; });
        require(found != data.end(), "Tamper control has no measured native projection");
        (*found)[7] = std::to_string(number((*found)[7]) + .25);
        {
            std::ifstream original(source / "observations.csv");
            std::string header;
            require(bool(std::getline(original, header)), "Tamper control lost observations header");
            std::ofstream changed(work / "observations.csv");
            changed << header << '\n';
            for (const auto &r : data) {
                for (std::size_t i = 0; i < r.size(); ++i)
                    changed << (i ? "," : "") << r[i];
                changed << '\n';
            }
            finish(changed);
        }
        rejects();
        copy("observations.csv");
        verify(work, work / "check.json");
        std::ofstream json(output);
        json << "{\"missing_fields_rejected\":true,\"moved_kernel_rejected\":true,"
                "\"forged_projection_rejected\":true,\"restored_evidence_verified\":true,"
                "\"original_evidence_modified\":false,\"own_cpp_only\":true,"
                "\"missing_inverse_work_snapshot_rejected\":"
             << (inverse_work_evidence ? "true" : "false") << "}\n";
        finish(json);
    } catch (...) {
        fs::remove_all(work);
        throw;
    }
    fs::remove_all(work);
    std::cout << "native nonlinear oracle: tamper controls refused; restored evidence verified\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || (argc == 4 && (std::string_view(argv[2]) == "--output" ||
                                            std::string_view(argv[1]) == "--check-tamper")),
                "Usage: panorama_verify_native_image_geometry AUDIT_DIR [--output NEW_JSON] | --self-test "
                "| --check-tamper AUDIT_DIR NEW_JSON");
        if (std::string_view(argv[1]) == "--self-test") {
            require(argc == 2, "Bad native oracle self-test argument count");
            self_test();
        } else if (std::string_view(argv[1]) == "--check-tamper") {
            require(argc == 4, "Bad native oracle tamper-control argument count");
            tamper_controls(fs::canonical(argv[2]), fs::absolute(argv[3]));
        } else {
            const auto root = fs::canonical(argv[1]);
            verify(root, argc == 4 ? fs::absolute(argv[3]) : root / "independent-verification.json");
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
