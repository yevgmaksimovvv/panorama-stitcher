#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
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
Real sample(const RgbImage &image, Point p) {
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
            const auto gray = .2126L * lut[image.pixels[q]] + .7152L * lut[image.pixels[q + 1]] +
                              .0722L * lut[image.pixels[q + 2]];
            value += (dx ? u : 1 - u) * (dy ? v : 1 - v) * gray;
        }
    return value;
}
struct PatchCheck {
    Real distance = -1, source_stddev = 0, target_stddev = 0;
};
PatchCheck patch_distance(const RgbImage &a, const RgbImage &b, Point centre, const Matrix &h, Point shift,
                          std::size_t radius) {
    std::vector<Real> x, y;
    for (int dy = -int(radius); dy <= int(radius); ++dy)
        for (int dx = -int(radius); dx <= int(radius); ++dx) {
            const Point p{centre.x + dx, centre.y + dy};
            auto q = projected(h, p);
            q.x += shift.x;
            q.y += shift.y;
            x.push_back(sample(a, p));
            y.push_back(sample(b, q));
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
    require(!fs::exists(output), "Independent native verification output already exists");
    const auto config = csv(root / "config.csv", 15), sources = csv(root / "sources.csv", 4),
               inputs = csv(root / "inputs.csv", 3), matrices = csv(root / "poses.csv", 10),
               pairs = csv(root / "pairs.csv", 17), data = observations(root / "observations.csv");
    require(config.size() == 1 && sources.size() == inputs.size() && sources.size() == matrices.size() &&
                sources.size() >= 2 && sources.size() <= 15,
            "Independent native source arrays differ");
    const auto &c = config[0];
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
        std::size_t eligible = 0, matched = 0, exceeded = 0, largest = 0;
        std::array<std::size_t, 2> matched_direction{};
        std::array<std::vector<Point>, 2> points;
        std::vector<Real> drifts;
        for (std::size_t reverse = 0; reverse < 2; ++reverse) {
            const auto from = reverse ? second : first, to = reverse ? first : second;
            const auto h = product(inverse(poses[to]), poses[from]),
                       back = product(inverse(poses[from]), poses[to]);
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
                if (!index(o[23])) {
                    require(!index(o[24]) && number(o[22]) == -1,
                            "Unobservable native point became zero-error evidence");
                    continue;
                }
                ++eligible;
                const auto projected_source = projected(h, source);
                const auto coordinate_error = distance(prediction, projected_source);
                maximum_coordinate_error = std::max(maximum_coordinate_error, coordinate_error);
                close(coordinate_error, 0, 1e-7L,
                      "Native pose projection disagrees with independent matrix oracle");
                ++coordinates_checked;
                const auto check_cost = [&](Real actual, Point centre, const Matrix &model, Point shift,
                                            const RgbImage &a, const RgbImage &b) {
                    const auto patch = patch_distance(a, b, centre, model, shift, radius);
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
                check_cost(number(o[15]), source, h, {}, images[from], images[to]);
                if (number(o[16]) >= 0) {
                    const Point shift{measured.x - prediction.x, measured.y - prediction.y};
                    require(std::abs(shift.x) <= number(c[3]) + 1e-7L &&
                                std::abs(shift.y) <= number(c[3]) + 1e-7L,
                            "Native match escaped fixed bounded search");
                    check_cost(number(o[16]), source, h, shift, images[from], images[to]);
                    close(number(o[20]), distance(measured, prediction), 1e-7L,
                          "Native forward drift is wrong");
                }
                if (number(o[18]) >= 0) {
                    const auto predicted_back = projected(back, measured);
                    check_cost(number(o[18]), measured, back,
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
                             largest <= index(c[5]);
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
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || (argc == 4 && std::string_view(argv[2]) == "--output"),
                "Usage: panorama_verify_native_image_geometry AUDIT_DIR [--output NEW_JSON] | --self-test");
        if (std::string_view(argv[1]) == "--self-test")
            self_test();
        else {
            const auto root = fs::canonical(argv[1]);
            verify(root, argc == 4 ? fs::absolute(argv[3]) : root / "independent-verification.json");
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
