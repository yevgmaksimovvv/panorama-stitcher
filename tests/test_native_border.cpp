#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_image_geometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool value, const char *text) {
    if (!value)
        throw std::runtime_error(text);
}
void line(RgbImage &image, int x, int y, int tx, int ty, std::array<std::uint8_t, 3> colour) {
    const auto dx = std::abs(tx - x), dy = -std::abs(ty - y), sx = x < tx ? 1 : -1, sy = y < ty ? 1 : -1;
    int error = dx + dy;
    for (;;) {
        if (x >= 0 && y >= 0 && x < int(image.width) && y < int(image.height))
            std::copy(colour.begin(), colour.end(),
                      image.pixels.begin() + 3 * (std::size_t(y) * image.width + std::size_t(x)));
        if (x == tx && y == ty)
            break;
        const auto twice = 2 * error;
        if (twice >= dy) {
            error += dy;
            x += sx;
        }
        if (twice <= dx) {
            error += dx;
            y += sy;
        }
    }
}
RgbImage crop(const RgbImage &im, std::size_t x, std::size_t y) {
    require(x + 128 <= im.width && y + 128 <= im.height, "Border control crop outside source photo");
    RgbImage out{128, 128, std::vector<std::uint8_t>(128 * 128 * 3)};
    for (std::size_t yy = 0; yy < 128; ++yy)
        for (std::size_t xx = 0; xx < 128; ++xx)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (yy * 128 + xx) + c] = im.pixels[3 * ((y + yy) * im.width + x + xx) + c];
    return out;
}
RgbImage texture() {
    RgbImage out{256, 256, std::vector<std::uint8_t>(3 * 256 * 256)};
    for (std::size_t y = 0; y < 256; ++y)
        for (std::size_t x = 0; x < 256; ++x) {
            const auto linear = .45 + .12 * std::sin(.23 * x + .05 * y) + .10 * std::cos(.15 * y - .07 * x) +
                                .08 * std::sin(.11 * x + .31 * y) + .06 * std::cos(.53 * x - .17 * y);
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * 256 + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(linear)));
        }
    return out;
}
void verify_mask(const NativeBorderObservation &row, std::size_t direction, Point2d centre, double tx,
                 double ty) {
    // Independent affine arithmetic; no production projection/support routine.
    const auto &offsets = direction ? row.reverse_offsets : row.forward_offsets;
    std::vector<std::array<int, 2>> expected;
    for (int dy = -12; dy <= 12; ++dy)
        for (int dx = -12; dx <= 12; ++dx) {
            const auto x = centre.x + dx, y = centre.y + dy;
            if (x >= 1 && y >= 1 && x <= 126 && y <= 126 && x + tx >= 4 && y + ty >= 4 && x + tx <= 123 &&
                y + ty <= 123)
                expected.push_back({dx, dy});
        }
    require(expected == offsets,
            "Frozen border mask differs from independent all-offset visibility enumeration");
}
struct Case {
    int x, y;
    Point2d query;
};
const std::array<Case, 4> cases{
    {{4, 0, {6.5, 64}}, {-4, 0, {120.5, 64}}, {0, 4, {64, 6.5}}, {0, -4, {64, 120.5}}}};
void controls() {
    const auto full = texture(), source = crop(full, 64, 64);
    for (const auto &c : cases) {
        const auto target = crop(full, std::size_t(64 + c.x), std::size_t(64 + c.y));
        auto h = identity_homography;
        h[2] = -c.x + .75;
        h[5] = -c.y - .5;
        const std::array<Point2d, 1> points{c.query};
        const auto before = measure_native_pair_points(source, target, h, points);
        require(!before[0].eligible && !before[0].match_valid,
                "Border fixture did not actually defeat the full square patch");
        const auto measured = measure_native_border_points(source, target, h, points);
        const auto &r = measured[0];
        const auto &o = r.point;
        require(o.match_valid && r.forward_offsets.size() >= 121 && r.reverse_offsets.size() >= 121,
                "A known observed border translation did not pass the unchanged native gates");
        require(std::hypot(o.matched.x - (c.query.x - c.x), o.matched.y - (c.query.y - c.y)) < .01 &&
                    o.roundtrip < .01,
                "Border matching failed independent known crop-coordinate correspondence");
        verify_mask(r, 0, c.query, h[2], h[5]);
        verify_mask(r, 1, o.matched, -h[2], -h[5]);
        auto flat = target;
        std::fill(flat.pixels.begin(), flat.pixels.end(), 127);
        const auto invalid = measure_native_border_points(source, flat, h, points);
        require(invalid[0].forward_offsets == r.forward_offsets && !invalid[0].point.match_valid,
                "RGB-dependent mask selection or flat-target false correspondence");
    }
    const auto missing = crop(full, 72, 64);
    auto h = identity_homography;
    h[2] = -7;
    const std::array<Point2d, 1> q{{{6.5, 64}}};
    const auto outside = measure_native_border_points(source, missing, h, q);
    require(!outside[0].point.match_valid && outside[0].point.status == "matched_centre_unobserved",
            "An extrapolated correspondence centre outside the acquired target became an observation");
    const std::array<Point2d, 2> absent{{{-1, 20}, {128, 30}}};
    const auto unobserved = measure_native_border_points(source, source, identity_homography, absent);
    for (const auto &r : unobserved)
        require(!r.point.match_valid && r.forward_offsets.empty(),
                "Unobserved source query borrowed an interior border patch");
    const auto displaced = crop(full, 76, 64);
    const std::array<Point2d, 1> interior{{{32, 64}}};
    const auto far =
        measure_native_border_points(source, displaced, identity_homography, interior, {}, 12, {16, false});
    require(
        far[0].point.match_valid && far[0].point.status == "native_drift_exceeded" &&
            std::hypot(far[0].point.matched.x - 20, far[0].point.matched.y - 64) < .01 &&
            far[0].point.roundtrip < .01,
        "Extended FITTING search failed a known 12-pixel correction or falsely accepted the original pose");
    auto periodic = source;
    for (std::size_t y = 0; y < 128; ++y)
        for (std::size_t x = 0; x < 128; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                periodic.pixels[3 * (y * 128 + x) + c] =
                    std::uint8_t(64 + ((x % 12) * 17 + (y % 12) * 31 + (x % 12) * (y % 12) * 7) % 128);
    const std::array<Point2d, 1> centre{{{64, 64}}};
    const auto rival =
        measure_native_border_points(periodic, periodic, identity_homography, centre, {}, 12, {16, false});
    require(!rival[0].point.match_valid && rival[0].point.status == "ambiguous_local_match",
            "Extended search hid a competing repeated-pattern basin");
    auto stripes = source;
    for (std::size_t y = 0; y < 128; ++y)
        for (std::size_t x = 0; x < 128; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                stripes.pixels[3 * (y * 128 + x) + c] = std::uint8_t(110 + 60 * std::sin(.2 * x));
    const auto aperture = measure_native_border_points(stripes, stripes, identity_homography, q);
    require(!aperture[0].point.match_valid && aperture[0].point.status == "source_aperture",
            "One-dimensional border texture escaped the 2-D corner gate");
    std::cout << "native border immutable-mask/known-translation/unobserved/aperture controls passed\n";
}
void photos(const fs::path &data, const fs::path &output) {
    const auto root =
        output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directories(root), "Photo border evidence output already exists");
    std::ofstream rows(root / "attempts.csv"), manifest(root / "inputs.csv");
    rows << std::setprecision(17)
         << "photo,edge,query,x,y,target_x,target_y,forward_samples,reverse_samples,eligible,valid,truth_"
            "error,roundtrip,status\n";
    manifest << "photo,sha256\n";
    std::array<std::size_t, 4> passed{};
    std::size_t planned = 0, matched = 0;
    double worst = 0;
    for (const auto name : {"coffee", "camera", "astronaut"}) {
        const auto path = data / (std::string(name) + ".png");
        const auto hash = verification::file_sha256(path);
        const auto full = read_rgb8(path);
        require(full.width >= 144 && full.height >= 144, "Photo too small for border control");
        const auto bx = (full.width - 128) / 2, by = (full.height - 128) / 2;
        const auto source = crop(full, bx, by);
        manifest << name << ',' << hash << '\n';
        for (std::size_t side = 0; side < 4; ++side) {
            const auto &c = cases[side];
            const auto target = crop(full, std::size_t(static_cast<long long>(bx) + c.x),
                                     std::size_t(static_cast<long long>(by) + c.y));
            auto h = identity_homography;
            h[2] = -c.x + .75;
            h[5] = -c.y - .5;
            std::vector<Point2d> query;
            for (unsigned i = 0; i < 13; ++i) {
                auto p = c.query;
                if (side < 2)
                    p.y = 16.5 + 8 * i;
                else
                    p.x = 16.5 + 8 * i;
                query.push_back(p);
            }
            const auto old = measure_native_pair_points(source, target, h, query);
            const auto result = measure_native_border_points(source, target, h, query);
            using namespace detail::raster;
            Canvas picture(640, 416);
            picture.rectangle(0, 0, 640, 76, ink);
            picture.text(16, 16, std::string(name) + " / BORDER " + std::to_string(side), 2, white);
            picture.text(16, 44, "REAL PHOTO CROP / KNOWN PIXEL SHIFT / NOT INDEPENDENT VIEWS", 1, white);
            picture.fit(source, 16, 96, 256, 256, false);
            picture.fit(target, 352, 96, 256, 256, false);
            for (std::size_t i = 0; i < query.size(); ++i) {
                const auto &r = result[i];
                const auto &o = r.point;
                const auto p = query[i];
                require(!old[i].eligible,
                        "Photo border negative control contained an observable full square");
                const auto error =
                    o.match_valid ? std::hypot(o.matched.x - (p.x - c.x), o.matched.y - (p.y - c.y)) : -1;
                rows << name << ',' << side << ',' << i << ',' << p.x << ',' << p.y << ',' << o.matched.x
                     << ',' << o.matched.y << ',' << r.forward_offsets.size() << ','
                     << r.reverse_offsets.size() << ',' << o.eligible << ',' << o.match_valid << ',' << error
                     << ',' << o.roundtrip << ',' << o.status << '\n';
                if (o.match_valid) {
                    require(error <= .25, "Real-photo border control accepted a wrong correspondence");
                    ++passed[side];
                    ++matched;
                    worst = std::max(worst, error);
                    line(picture.image, 16 + int(std::lround(2 * p.x)), 96 + int(std::lround(2 * p.y)),
                         352 + int(std::lround(2 * o.matched.x)), 96 + int(std::lround(2 * o.matched.y)),
                         {20, 200, 70});
                } else {
                    const auto x = 16 + int(std::lround(2 * p.x)), y = 96 + int(std::lround(2 * p.y));
                    line(picture.image, x - 3, y - 3, x + 3, y + 3, {235, 30, 30});
                    line(picture.image, x - 3, y + 3, x + 3, y - 3, {235, 30, 30});
                }
                ++planned;
            }
            picture.text(16, 376, "ALL QUERIES RETAINED / GREEN = VERIFIED SHIFT / RED = REJECTED", 1);
            picture.save(root / (std::string(name) + "-edge-" + std::to_string(side) + ".png"));
        }
        require(verification::file_sha256(path) == hash, "Photo border test changed original file");
    }
    rows.close();
    manifest.close();
    require(bool(rows) && bool(manifest), "Cannot save complete border controls");
    require(matched >= 32 && *std::min_element(passed.begin(), passed.end()) >= 4,
            "Insufficient real-photo border control coverage");
    std::ofstream json(root / "summary.json");
    json << std::setprecision(17) << "{\"planned\":" << planned << ",\"matched\":" << matched
         << ",\"maximum_truth_error\":" << worst
         << ",\"same_photo_control\":true,\"independent_scene\":false,\"minimum_observed_samples\":121,"
            "\"quality_thresholds_changed\":false}\n";
    json.close();
    require(bool(json), "Cannot save border control summary");
    std::cout << "real photo border correspondences " << matched << '/' << planned
              << " max original-coordinate error " << worst << '\n';
}
void reference_pair(const fs::path &frozen, const fs::path &queries, const fs::path &reference,
                    std::size_t source, std::size_t target, const fs::path &output) {
    using namespace verification::native_io;
    require(!fs::exists(output), "Reference evaluation output must be new");
    const auto inputs = csv(frozen / "inputs.csv", 3),
               poses = csv(frozen / "working/diagnostic-poses.csv", 10),
               rows = csv(queries / "local-native-attempts.csv", 14);
    require(inputs.size() == poses.size() && source < inputs.size() && target < inputs.size(),
            "Reference source slots changed");
    const auto read = [&](std::size_t i) {
        require(verification::file_sha256(inputs[i][1]) == inputs[i][2],
                "Reference evaluator original file identity changed");
        const fs::path path = inputs[i][1];
        return path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path);
    };
    const auto a = read(source), b = read(target);
    const auto truth = [&](std::size_t i) {
        const auto stem = fs::path(inputs[i][1]).stem().string();
        require(stem.size() == 4 && stem.starts_with("img") && stem[3] >= '1' && stem[3] <= '6',
                "Unsupported published reference source name");
        if (stem[3] == '1')
            return verification::ReferenceHomography{1, 0, 0, 0, 1, 0, 0, 0, 1};
        return verification::read_reference_homography(reference / (std::string("H1to") + stem[3] + "p"));
    };
    const auto multiply = [](const auto &x, const auto &y) {
        Homography h{};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                for (std::size_t k = 0; k < 3; ++k)
                    h[3 * i + j] += x[3 * i + k] * y[3 * k + j];
        return h;
    };
    const auto correct = multiply(truth(target), verification::inverse_reference_homography(truth(source)));
    Homography hs, ht;
    for (std::size_t k = 0; k < 9; ++k) {
        hs[k] = number(poses[source][k + 1]);
        ht[k] = number(poses[target][k + 1]);
    }
    const auto own = multiply(verification::inverse_reference_homography(ht), hs);
    std::vector<Point2d> points;
    for (const auto &r : rows)
        points.push_back({number(r[1]), number(r[2])});
    // Published matrix is evaluated ONLY here. These results are NEVER saved
    // under the reusable fitting-landmark schema or used to update a pose.
    const auto evaluated = measure_native_border_points(a, b, correct, points);
    fs::create_directories(output);
    std::ofstream out(output / "reference-evaluation.csv");
    out << std::setprecision(17)
        << "query,source_x,source_y,own_x,own_y,truth_x,truth_y,truth_observed,own_reference_drift,truth_"
           "match_valid,truth_status\n";
    std::size_t original = 0, overlap = 0, valid = 0;
    double minimum = 1e9, maximum = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto p = points[i];
        const auto coord = [&](const auto &h) {
            const auto z = h[6] * p.x + h[7] * p.y + h[8];
            return Point2d{(h[0] * p.x + h[1] * p.y + h[2]) / z, (h[3] * p.x + h[4] * p.y + h[5]) / z};
        };
        const auto q = coord(correct), r = coord(own);
        const bool seen = p.x >= 0 && p.y >= 0 && p.x < a.width && p.y < a.height;
        const bool both = seen && q.x >= 0 && q.y >= 0 && q.x <= b.width - 1 && q.y <= b.height - 1;
        const auto drift = std::hypot(q.x - r.x, q.y - r.y);
        original += seen;
        overlap += both;
        valid += evaluated[i].point.match_valid;
        if (both) {
            minimum = std::min(minimum, drift);
            maximum = std::max(maximum, drift);
        }
        out << i << ',' << p.x << ',' << p.y << ',' << r.x << ',' << r.y << ',' << q.x << ',' << q.y << ','
            << both << ',' << drift << ',' << evaluated[i].point.match_valid << ','
            << evaluated[i].point.status << '\n';
    }
    out.close();
    require(bool(out), "Cannot save every reference-only query");
    std::ofstream state(output / "summary.json");
    state << std::setprecision(17)
          << "{\"reference_evaluation_only\":true,\"reference_used_for_fitting\":false,\"source_queries\":"
          << original << ",\"true_overlap\":" << overlap << ",\"matches_under_published_pose\":" << valid
          << ",\"minimum_own_reference_drift\":" << (overlap ? minimum : -1)
          << ",\"maximum_own_reference_drift\":" << (overlap ? maximum : -1) << "}\n";
    state.close();
    require(bool(state), "Cannot save reference-only result");
    std::cout << "reference-only overlap " << overlap << '/' << original << " valid native matches " << valid
              << " own pose drift " << minimum << ".." << maximum << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test")
            controls();
        else if (argc == 8 && std::string_view(argv[1]) == "--reference-pair")
            reference_pair(argv[2], argv[3], argv[4], std::stoull(argv[5]), std::stoull(argv[6]), argv[7]);
        else {
            require(argc == 4 && std::string_view(argv[1]) == "--photos",
                    "Usage: panorama_native_border_tests --self-test | --photos DATA_DIR OUTPUT");
            photos(argv[2], argv[3]);
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
