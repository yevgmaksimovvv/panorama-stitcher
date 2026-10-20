#include "panorama/regional_validation.hpp"
#include "reference_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid regional guard input was accepted");
}
Homography translation(double x, double y = 0) { return {1, 0, x, 0, 1, y, 0, 0, 1}; }
RegionalMotionMap motion(double primary = 0, double secondary = 0, double secondary_y = 0, bool target = false) {
    RegionalGeometrySplit split;
    split.omission = SpatialOmission::row;
    split.partition = 3;
    split.target_partition = target;
    split.full_models = {translation(primary), translation(secondary, secondary_y)};
    const auto model = make_regional_motion(split, 320, 256, 320, 256);
    require(bool(model), "Controlled regional motion construction failed");
    return *model;
}
RgbImage texture(double upper = 0, double lower = 0) {
    RgbImage out{320, 256, std::vector<std::uint8_t>(320 * 256 * 3)};
    for (std::size_t y = 0; y < out.height; ++y)
        for (std::size_t x = 0; x < out.width; ++x) {
            const double xx = double(x) - (y < 192 ? upper : lower);
            const double value = 128 + 38 * std::sin(.27 * xx + .071 * y) + 31 * std::sin(.113 * xx - .31 * y) +
                                 22 * std::cos(.41 * xx + .17 * y);
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * (y * out.width + x) + k] = std::uint8_t(std::lround(value));
        }
    return out;
}
std::vector<AlignmentAuditPoint> claims(double upper = 0, double lower = 0) {
    std::vector<AlignmentAuditPoint> out;
    for (double y = 24; y < 245; y += 24)
        for (double x = 24; x < 300; x += 24)
            out.push_back({{{x, y}, {x + (y < 192 ? upper : lower), y}}, std::uint8_t(out.size() % 2 ? 255 : 0)});
    return out;
}
bool has(const RegionalUpdateAudit &r, std::string_view text) {
    return std::find(r.reasons.begin(), r.reasons.end(), text) != r.reasons.end();
}
void mapping() {
    const auto m = motion(1, 3);
    for (double y : {0., 63.9, 64., 191.9, 192., 255.})
        for (double x : {8., 48., 280.}) {
            const Point2d p{x, y};
            const auto q = map_regional_point(m, p);
            require(q && q->x == x + (y < 192 ? 1 : 3) && q->y == y,
                    "Forward domain classification changed at a partition boundary");
            const auto back = map_regional_point(m, *q, true);
            require(back && back->x == x && back->y == y,
                    "Bidirectional branch selection failed the analytic translation oracle");
        }
    const auto duplicate = motion(1, 1);
    require(bool(map_regional_point(duplicate, {40, 200}, true)),
            "Identical component maps manufactured inverse ambiguity");
    require(!map_regional_point(m, {-1, 20}) && !map_regional_point(m, {NAN, 20}),
            "Out of domain point was clipped to a model");
}
void inverse() {
    const auto overlap = motion(0, 0, -8), gap = motion(0, 0, 8);
    require(!map_regional_point(overlap, {80, 188}, true), "An overlapping inverse branch was chosen arbitrarily");
    require(!map_regional_point(gap, {80, 196}, true), "An inverse hole was filled with an extrapolated branch");
    require(bool(map_regional_point(overlap, {80, 170}, true)) && bool(map_regional_point(gap, {80, 210}, true)),
            "A unique inverse branch was marked ambiguous");
}
void target() {
    const auto m = motion(1, 3, 0, true);
    for (double y : {30., 191.9, 192., 220.}) {
        const auto q = map_regional_point(m, {60, y});
        const auto p = q ? map_regional_point(m, *q, true) : std::nullopt;
        require(q && p && p->x == 60 && p->y == y && q->x == 60 + (y < 192 ? 1 : 3),
                "Target-defined partition used source classification");
    }
    auto split = RegionalGeometrySplit{};
    split.omission = SpatialOmission::column;
    split.partition = 1;
    split.full_models = {translation(0, 1), translation(0, 3)};
    const auto columns = make_regional_motion(split, 320, 256, 320, 256);
    require(columns && map_regional_point(*columns, {81, 50})->y == 53 &&
                map_regional_point(*columns, {79, 50})->y == 51,
            "Column partition used row coordinates");
    split.omission = SpatialOmission::cell;
    split.partition = 13;
    const auto cells = make_regional_motion(split, 320, 256, 320, 256);
    require(cells && map_regional_point(*cells, {81, 200})->y == 203 && map_regional_point(*cells, {81, 100})->y == 101,
            "Cell partition membership is wrong");
}
void noop() {
    const auto image = texture();
    const auto points = claims();
    const auto r = guard_regional_update(image, image, points, identity_homography, motion());
    require(r.safe_update && !r.material_gain && !r.adoptable_update && r.paired_patches == 216 &&
                r.largest_regression_cluster == 0 && r.pixels_before.errors == r.pixels_after.errors,
            "A duplicate piecewise identity changed fixed observations or invented an improvement");
    require(r.common_before.inliers == points.size() && r.common_after.inliers == points.size(),
            "Common raw points were pruned");
}
void improvement() {
    const auto image = texture(), shifted = texture(2, 2);
    const auto points = claims(2, 2);
    const auto r = guard_regional_update(image, shifted, points, identity_homography, motion(2, 2));
    std::cout << "improving image median " << r.median_before << " -> " << r.median_after << " reasons";
    for (auto reason : r.reasons)
        std::cout << ' ' << reason;
    std::cout << '\n';
    require(r.safe_update && r.material_gain && r.adoptable_update && r.median_after < .01 && r.median_before > .1,
            "Exact integer translated pixels failed the relative image guard");
    // Separate motion at the bottom: all raw observed correspondences stay in
    // the audit; the secondary region is not dropped to improve a statistic.
    const auto piece = guard_regional_update(image, texture(0, 2), claims(0, 2), identity_homography, motion(0, 2));
    require(piece.common_after.inliers == piece.common_before.inliers && piece.common_after.p95_error == 0 &&
                piece.common_before.p95_error == 2 && piece.material_gain,
            "A correct secondary component lost its raw observations or was not measured");
}
void regression() {
    const auto image = texture();
    const auto r = guard_regional_update(image, image, claims(), translation(1), motion(0, 2));
    require(!r.safe_update && !r.adoptable_update && has(r, "worse_regional_image_median") &&
                r.median_after < r.median_before,
            "Improvement in the large region compensated for wrong secondary pixels");
    auto concentrated = claims();
    for (double x : {84., 85., 86.})
        concentrated.push_back({{{x, 224}, {x, 224}}, 0});
    const auto dropped = guard_regional_update(image, image, concentrated, identity_homography, motion(0, 20));
    require(!dropped.safe_update && has(dropped, "lost_common_support") && has(dropped, "lost_local_raw_support"),
            "A regional model hid common raw evidence by excluding a component");
}
void coverage() {
    const auto image = texture();
    const auto r = guard_regional_update(image, image, claims(), identity_homography, motion(0, 0, 8));
    require(!r.safe_update && !r.adoptable_update && r.lost_patches > 0 && r.largest_lost_cluster >= 2 &&
                has(r, "lost_local_image_region"),
            "A piecewise inverse hole silently became good image evidence");
    auto flat = image;
    std::fill(flat.pixels.begin(), flat.pixels.end(), 128);
    const auto unknown = guard_regional_update(flat, flat, claims(), identity_homography, motion());
    require(!unknown.safe_update && unknown.pixels_before.measured == 0 && unknown.median_before == -1 &&
                has(unknown, "insufficient_paired_regional_image_evidence"),
            "Textureless unknown regions became a positive check");
}
void audit() {
    auto points = claims(1, 3);
    const auto m = motion(1, 3);
    points.push_back({{{60, 220}, {70, 220}}, 0});
    const auto r = audit_alignment_mapping(
        points, [&](Point2d p) { return map_regional_point(m, p); },
        [&](Point2d p) { return map_regional_point(m, p, true); }, 320, 256, 320, 256);
    require(r.errors.size() == points.size() && r.inliers + 1 == points.size() && r.errors.back() == 7,
            "Mapped common audit did not match the independent analytic residuals");
    const auto single = translation(1), back = translation(-1);
    const auto a = audit_alignment_model(points, single, 320, 256, 320, 256);
    const auto b = audit_alignment_mapping(
        points, [&](Point2d p) { return project(single, p); }, [&](Point2d p) { return project(back, p); }, 320, 256,
        320, 256);
    require(a.errors == b.errors && a.inliers == b.inliers && a.hull_left == b.hull_left &&
                a.hull_right == b.hull_right && a.p95_error == b.p95_error &&
                a.conflict_centres.size() == b.conflict_centres.size(),
            "Single homography wrapper changed the old common audit");
    const auto unavailable = audit_alignment_mapping(
        points, [](Point2d) -> std::optional<Point2d> { return Point2d{NAN, 0}; },
        [](Point2d p) -> std::optional<Point2d> { return p; }, 320, 256, 320, 256);
    require(unavailable.inliers == 0 && std::isinf(unavailable.errors.front()),
            "Nonfinite callback projection became support");
    const Homography projective{1.01, .02, 3, -.015, .98, 5, .0001, -.00007, 1};
    auto measured = claims();
    std::vector<reference::PlanarPair> independent;
    for (std::size_t i = 0; i < measured.size(); ++i) {
        auto &p = measured[i].points;
        const long double z = static_cast<long double>(projective[6]) * p.left.x +
                              static_cast<long double>(projective[7]) * p.left.y + projective[8];
        p.right = {double((static_cast<long double>(projective[0]) * p.left.x +
                           static_cast<long double>(projective[1]) * p.left.y + projective[2]) /
                          z),
                   double((static_cast<long double>(projective[3]) * p.left.x +
                           static_cast<long double>(projective[4]) * p.left.y + projective[5]) /
                          z)};
        if (i % 7 == 0)
            p.right.x += 5;
        independent.push_back({p.left.x, p.left.y, p.right.x, p.right.y});
    }
    const auto actual = audit_alignment_model(measured, projective, 320, 256, 320, 256);
    const auto expected = reference::alignment_audit_oracle(independent, projective, 320, 256, 320, 256);
    require(actual.inliers == expected.inliers && std::abs(actual.hull_left - expected.hull_left) < 1e-12 &&
                std::abs(actual.hull_right - expected.hull_right) < 1e-12 &&
                actual.conflict_centres.size() == expected.conflicts.size(),
            "Common audit refactor differs from the independent inverse/hull/conflict oracle");
    for (std::size_t i = 0; i < measured.size(); ++i)
        require(std::abs(actual.errors[i] - expected.errors[i]) < 1e-10,
                "Common audit refactor differs from independent projective native residuals");
}
void invalid() {
    RegionalGeometrySplit s;
    s.full_models = {identity_homography, identity_homography};
    s.partition = 20;
    require(!make_regional_motion(s, 320, 256, 320, 256), "Invalid partition was constructed");
    s.partition = 0;
    (*s.full_models[0])[0] = NAN;
    require(!make_regional_motion(s, 320, 256, 320, 256), "Nonfinite regional model was constructed");
    const auto image = texture();
    auto m = motion();
    m.inverse[1][2] = 4;
    rejects([&] { (void)guard_regional_update(image, image, claims(), identity_homography, m); });
    rejects([&] { (void)guard_regional_update(image, image, claims(), identity_homography, motion(), {}, {}, 1, 9); });
    auto p = claims();
    p[0].points.left.x = -1;
    rejects([&] { (void)guard_regional_update(image, image, p, identity_homography, motion()); });
    SeriesUpdateConfig c;
    c.inlier_threshold = NAN;
    rejects([&] { (void)guard_regional_update(image, image, claims(), identity_homography, motion(), {}, c); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional validation test name");
        const std::string_view name = argv[1];
        if (name == "mapping")
            mapping();
        else if (name == "inverse")
            inverse();
        else if (name == "target")
            target();
        else if (name == "noop")
            noop();
        else if (name == "improvement")
            improvement();
        else if (name == "regression")
            regression();
        else if (name == "coverage")
            coverage();
        else if (name == "audit")
            audit();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown regional validation test");
        std::cout << "regional_validation." << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
