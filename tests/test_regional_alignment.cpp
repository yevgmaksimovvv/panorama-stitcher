#include "panorama/regional_alignment.hpp"
#include "reference_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *text) {
    if (!ok)
        throw std::runtime_error(text);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid regional controller state accepted");
}
RgbImage texture(int shift = 0) {
    RgbImage out{320, 256, std::vector<std::uint8_t>(320 * 256 * 3)};
    for (std::size_t y = 0; y < 256; ++y)
        for (std::size_t x = 0; x < 320; ++x) {
            const double xx = double(x) - (y >= 192 ? shift : 0);
            const auto value =
                std::uint8_t(std::lround(128 + 38 * std::sin(.27 * xx + .071 * y) + 31 * std::sin(.113 * xx - .31 * y) +
                                         22 * std::cos(.41 * xx + .17 * y)));
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * 320 + x) + c] = value;
        }
    return out;
}
PairAlignment controlled(double shift = 0) {
    PairAlignment out;
    AlignmentStage stage;
    stage.name = "controlled_global";
    std::vector<PointPair> points;
    for (double y = 16; y <= 240; y += 16)
        for (double x = 16; x <= 288; x += 16) {
            const PointPair p{{x, y}, {x + (y >= 192 ? shift : 0), y}};
            stage.matches.push_back({points.size(), points.size(), p, 0, 1});
            points.push_back(p);
        }
    const auto h = fit_homography(points);
    require(bool(h), "Controlled global fit missing");
    stage.geometry = assess_pair_geometry_candidate(points, *h, 320, 256, 320, 256);
    std::cout << "controlled global shift=" << shift << " accepted=" << stage.geometry.accepted
              << " support=" << stage.geometry.inlier_count << '/' << points.size() << '\n';
    stage.adopted = stage.geometry.accepted;
    out.accepted = stage.geometry.accepted;
    out.stages.push_back(std::move(stage));
    return out;
}
void exact() {
    const auto image = texture();
    const auto r = refine_pair_regional(image, image, controlled());
    require(r.geometry_supported && !r.selected_candidate && r.triggers.empty() && r.candidates.empty(),
            "Exact one-model data manufactured a regional update");
    require(r.common.size() == 270 && r.points.size() == 270, "One-model raw evidence was pruned");
    rejects([&] { (void)accepted_regional_motion(r); });
    (void)accepted_regional_global(r);
}
void refusal() {
    const RgbImage flat{64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 128)};
    const auto r = align_pair_regional(flat, flat);
    require(!r.geometry_supported && !r.selected_candidate && r.candidates.empty(),
            "Flat RGB invented usable local geometry");
    rejects([&] { (void)accepted_regional_global(r); });
    rejects([&] { (void)regional_registration_views(flat, flat, r); });
}
void positive() {
    const auto a = texture(), b = texture(4);
    auto base = controlled(4);
    require(base.accepted, "Controlled two-motion baseline not supported");
    const auto original = base.stages[0].matches.size();
    RegionalPairConfig config;
    config.comparison.point_policy = RegionalPointPolicy::geometry_and_spatial;
    const auto r = refine_pair_regional(a, b, std::move(base), {}, config);
    std::cout << "controller status " << r.status << " triggers=" << r.triggers.size()
              << " gains=" << r.comparison.conditional_gains << " ranked=" << r.ranked_candidates << '\n';
    for (const auto &c : r.candidates) {
        std::cout << "candidate " << c.split << ' ' << c.decision;
        if (c.update)
            for (auto reason : c.update->reasons)
                std::cout << ' ' << reason;
        std::cout << '\n';
    }
    require(r.geometry_supported && r.selected_candidate && r.points.size() == original && r.common.size() == original,
            "Supported image-derived two-motion controller did not adopt a typed map");
    const auto &m = accepted_regional_motion(r);
    rejects([&] { (void)accepted_regional_global(r); });
    require(m.forward[0] != m.forward[1], "Two-motion control collapsed to one H");
    for (const auto &p : r.common) {
        const auto q = map_regional_point(m, p.points.left);
        const auto back = map_regional_point(m, p.points.right, true);
        require(
            q && back && std::hypot(q->x - p.points.right.x, q->y - p.points.right.y) < 1e-7 &&
                std::hypot(back->x - p.points.left.x, back->y - p.points.left.y) < 1e-7,
            "Known two-motion controller selected an approximate competing field instead of the exact supported map");
    }
    const auto views = regional_registration_views(a, b, r);
    require(views.overlap_pixels > 320 * 256 * .9, "Selected field lost most registration coverage");
}
void budget() {
    const auto a = texture(), b = texture(4);
    RegionalPairConfig config;
    config.comparison.point_policy = RegionalPointPolicy::geometry_and_spatial;
    config.maximum_candidates = 3;
    const auto r = refine_pair_regional(a, b, controlled(4), {}, config);
    require(!r.geometry_supported && !r.selected_candidate && r.ranked_candidates > 3 && r.candidates.size() == 3 &&
                r.status == "rejected_regional_budget_incomplete",
            "Unassessed regional candidates escaped the bounded-search refusal");
    rejects([&] { (void)accepted_regional_motion(r); });
    rejects([&] { (void)accepted_regional_global(r); });
}
void boundary() {
    RegionalGeometrySplit split;
    split.omission = SpatialOmission::row;
    split.partition = 3;
    split.full_models = {Homography{1, 0, 0, 0, 1, 5e-14, 0, 0, 1}, Homography{1, 0, 4, 0, 1, -5e-14, 0, 0, 1}};
    const auto m = make_regional_motion(split, 320, 256, 320, 256);
    require(bool(m), "Roundoff boundary fixture invalid");
    const auto q = map_regional_point(*m, {40, 192});
    const auto p = q ? map_regional_point(*m, *q, true) : std::nullopt;
    require(q && p && std::abs(p->x - 40) < 1e-12 && std::abs(p->y - 192) < 1e-12,
            "DLT-scale roundoff manufactured inverse ambiguity on a fixed partition boundary");
    require(q->y != 192, "Domain stabilization moved the actual projected coordinate");
}
void common() {
    const auto image = texture();
    auto base = controlled();
    std::vector<AlignmentAuditPoint> extra;
    for (const auto &p : base.stages[0].matches)
        extra.push_back({p.points, 2});
    extra.push_back({{{52, 53}, {59, 57}}, 0});
    const auto r = refine_pair_regional(image, image, base, {}, {}, extra);
    require(r.common.size() == 271 && r.common.front().seen_attempts == 3 && r.common.back().seen_attempts == 0,
            "Additional profiles replaced or weighted away raw claims");
}
void registration() {
    const auto a = texture(), b = texture(1);
    const Homography h{1.01, .02, 3, -.015, .98, 5, .0001, -.00007, 1};
    const auto inverse = invert_homography(h);
    require(bool(inverse), "Projective oracle control singular");
    const auto old = registration_views(a, b, h),
               callback = registration_views_mapping(a, b, [&](Point2d p) { return project(*inverse, p); });
    require(old.checkerboard.pixels == callback.checkerboard.pixels &&
                old.coverage.pixels == callback.coverage.pixels && old.overlap_pixels == callback.overlap_pixels,
            "Single-H registration wrapper changed raster output");
    const auto expected = reference::registration_oracle(a.pixels, a.width, a.height, b.pixels, b.width, b.height, h);
    require(old.checkerboard.pixels == expected.checkerboard && old.overlay.pixels == expected.overlay &&
                old.coverage.pixels == expected.coverage,
            "Generalized registration differs from independent raster oracle");
    const auto missing =
        registration_views_mapping(a, b, [](Point2d) -> std::optional<Point2d> { return std::nullopt; });
    require(missing.overlap_pixels == 0 && missing.checkerboard.pixels == b.pixels,
            "Unavailable inverse manufactured a source observation");
    const auto bad =
        registration_views_mapping(a, b, [](Point2d) -> std::optional<Point2d> { return Point2d{NAN, 0}; });
    require(bad.overlap_pixels == 0, "Nonfinite inverse became covered");
}
void invalid() {
    const auto image = texture();
    RegionalPairConfig c;
    c.maximum_candidates = 65;
    rejects([&] { (void)refine_pair_regional(image, image, controlled(), {}, c); });
    c = {};
    c.comparison.geometric_error_threshold = 3;
    rejects([&] { (void)validate_regional_pair_config(c); });
    c = {};
    c.spatial.maximum_selected_points = 1001;
    rejects([&] { (void)validate_regional_pair_config(c); });
    auto forged = controlled();
    forged.stages[0].geometry.inliers.clear();
    rejects([&] { (void)refine_pair_regional(image, image, forged); });
    auto malformed = image;
    malformed.pixels.pop_back();
    rejects([&] { (void)refine_pair_regional(malformed, image, controlled()); });
    std::vector<AlignmentAuditPoint> invalid_points{{{{-1, 20}, {30, 40}}, 0}};
    rejects([&] { (void)refine_pair_regional(image, image, controlled(), {}, {}, invalid_points); });
    rejects([&] { (void)registration_views_mapping(image, image, {}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional controller test");
        const std::string_view n = argv[1];
        if (n == "exact")
            exact();
        else if (n == "refusal")
            refusal();
        else if (n == "positive")
            positive();
        else if (n == "common")
            common();
        else if (n == "budget")
            budget();
        else if (n == "boundary")
            boundary();
        else if (n == "registration")
            registration();
        else if (n == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown regional controller test");
        std::cout << "regional_alignment." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
