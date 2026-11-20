#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/rotation_translation.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numbers>

namespace {
using namespace panorama;
using namespace verification::native_io;
using namespace panorama::detail::raster;
struct AuditPoint {
    std::size_t observation, source;
    PointPair points;
};
struct Pair {
    std::size_t first, second;
    bool required;
    std::array<std::vector<Point2d>,2> queries;
    std::vector<TranslationPairObservation> fitting;
    std::vector<AuditPoint> measured;
    std::size_t excluded_fitting = 0, planned = 0, expected_measurements = 0;
};
bool near(Point2d a, Point2d b, double radius) {
    return std::max(std::abs(a.x-b.x), std::abs(a.y-b.y)) <= radius;
}
bool aliases(const PointPair &a, const PointPair &b, double radius) {
    return near(a.left,b.left,radius) || near(a.right,b.right,radius);
}
struct SpatialRepeat {
    std::array<std::size_t,2> counts{};
    double angle_degrees = -1;
};
SpatialRepeat spatial_repeat(const RotationCamera &left, const RotationCamera &right,
                             std::span<const TranslationPairObservation> training, double radius) {
    std::array<std::vector<TranslationPairObservation>,2> groups;
    const auto &k = left.intrinsics();
    for (const auto &r : training) {
        const auto x = unsigned(std::clamp(4*(r.points.left.x+.5)/k.width,0.,3.));
        const auto y = unsigned(std::clamp(4*(r.points.left.y+.5)/k.height,0.,3.));
        groups[(x+y)%2].push_back(r);
    }
    SpatialRepeat result;
    std::array<RotationTranslationFit,2> fitted;
    for (std::size_t i = 0; i < 2; ++i) {
        std::vector<TranslationPairObservation> isolated;
        for (const auto &r : groups[i])
            if (std::ranges::none_of(groups[1-i],[&](const auto &s) { return aliases(r.points,s.points,radius); }))
                isolated.push_back(r);
        result.counts[i] = isolated.size();
        fitted[i] = fit_rotation_translation(left,right,isolated);
    }
    if (fitted[0].available && fitted[1].available) {
        const auto a = fitted[0].baseline, b = fitted[1].baseline;
        const auto dot = std::clamp(a.x*b.x+a.y*b.y+a.z*b.z,-1.,1.);
        result.angle_degrees = std::acos(dot)*180/std::numbers::pi;
    }
    return result;
}
double quantile(std::vector<double> &v, std::size_t percent) {
    if (v.empty())
        return -1;
    std::ranges::sort(v);
    return v[(v.size()-1)*percent/100];
}
constexpr std::array<Colour,5> colours{{{74,172,248}, {53,245,131}, {255,175,30}, {238,50,180}, {183,191,202}}};
void mark(Canvas &sheet, const RgbImage &photo, std::size_t offset, Point2d p, Colour colour) {
    constexpr int width = 684, height = 480, top = 96;
    const auto scale = std::min(double(width)/photo.width, double(height)/photo.height);
    const auto dw = int(photo.width*scale), dh = int(photo.height*scale);
    const auto x = std::lround(offset + (width-dw)/2 + (p.x+.5)*dw/photo.width-.5);
    const auto y = std::lround(top + (height-dh)/2 + (p.y+.5)*dh/photo.height-.5);
    sheet.rectangle(x-4,y-4,9,9,ink);
    sheet.rectangle(x-3,y-3,7,7,colour);
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 3 || argc >= 7,
            "Supply CAMERA_REVIEW NEW_OUTPUT [PAIR_INDEX ORIGINAL_0 ORIGINAL_1 ...]");
    const fs::path root(argv[1]), out(argv[2]), native = root/"native-audit";
    require(!fs::exists(out), "Translation review output must be new");
    const auto table = camera_csv(root/"cameras.csv",17), bound = camera_csv(native/"source-cameras.csv",17);
    require(table.rows == bound.rows, "Camera model differs from the original-RGB audit");
    const auto originals = csv(native/"sources.csv",4);
    std::vector<RotationCamera> cameras;
    std::vector<std::uint64_t> fingerprints;
    require(table.rows.size() == originals.size() && !originals.empty(), "Original RGB source slots differ");
    for (const auto &r : table.rows) {
        const auto i = cameras.size();
        require(index(r[0]) == i && originals[i][0] == r[0] && originals[i][1] == r[2] &&
                    originals[i][2] == r[3] && originals[i][3] == r[1], "Camera and RGB bindings differ");
        Homography rotation{};
        for (std::size_t k = 0; k < 9; ++k)
            rotation[k] = number(r[8+k]);
        cameras.emplace_back(PinholeIntrinsics{index(r[2]),index(r[3]),number(r[4]),number(r[5]),
                                               number(r[6]),number(r[7])},
                             rotation, table.division ? number(r[17]) : 0);
        fingerprints.push_back(std::stoull(r[1]));
    }
    const auto config = csv(native/"config.csv",15);
    const auto descriptor = csv(native/"descriptor-operator.csv",7);
    require(config.size() == 1 && descriptor.size() == 1 && descriptor[0][0] == "gaussian_grid",
            "Translation probe requires the frozen Gaussian RGB audit");
    const auto radius = number(config[0][2]) + number(config[0][3]) + number(descriptor[0][3]);
    const auto comparison_px = number(config[0][12]);
    std::vector<Pair> pairs;
    for (const auto &r : csv(native/"pairs.csv",17)) {
        const auto a = index(r[1]), b = index(r[2]);
        require(index(r[0]) == pairs.size() && a < b && b < cameras.size(), "Invalid required pair ledger");
        pairs.push_back({a,b,index(r[3]) != 0, {},{},{},0,index(r[6]),index(r[8])});
    }
    const auto observations = csv(native/"observations.csv",26,32'000'000);
    std::vector<std::size_t> observation_counts(pairs.size());
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const auto &r = observations[i];
        auto &pair = pairs.at(index(r[0]));
        ++observation_counts.at(index(r[0]));
        const auto source = index(r[3]), target = index(r[4]);
        const bool reverse = source == pair.second;
        require(source == (reverse ? pair.second : pair.first) &&
                    target == (reverse ? pair.first : pair.second), "Observation direction changed");
        const Point2d p{number(r[5]),number(r[6])};
        if (r[25] != "source_no_harris_corner")
            pair.queries[reverse].push_back(p);
        if (!index(r[24]))
            continue;
        require(index(r[23]) == 1, "Measured native row is not eligible");
        const Point2d q{number(r[9]),number(r[10])};
        pair.measured.push_back({i,source,reverse ? PointPair{q,p} : PointPair{p,q}});
    }
    for (std::size_t i = 0; i < pairs.size(); ++i)
        require(pairs[i].measured.size() == pairs[i].expected_measurements &&
                    observation_counts[i] == pairs[i].planned, "Native RGB ledger lost records");
    for (const auto &r : csv(root/"bundle/fitting-matches.csv",7,4'000'000)) {
        const auto a = index(r[0]), b = index(r[1]);
        auto it = std::ranges::find_if(pairs,[&](const auto &p) {
            return p.first == std::min(a,b) && p.second == std::max(a,b);
        });
        require(it != pairs.end(), "A training link is missing from the audit");
        PointPair p{{number(r[2]),number(r[3])},{number(r[4]),number(r[5])}};
        if (a > b)
            std::swap(p.left,p.right);
        if (std::ranges::any_of(it->queries[0],[&](auto q) { return near(q,p.left,radius); }) ||
            std::ranges::any_of(it->queries[1],[&](auto q) { return near(q,p.right,radius); })) {
            ++it->excluded_fitting;
            continue;
        }
        it->fitting.push_back({p,number(r[6])});
    }

    std::optional<std::size_t> shown_pair;
    std::optional<Canvas> sheet;
    std::array<RgbImage,2> photos;
    if (argc >= 7) {
        require(std::size_t(argc-4) == cameras.size(), "Expected all original source paths in camera order");
        shown_pair = index(argv[3]);
        const auto &p = pairs.at(*shown_pair);
        sheet.emplace(1420,688);
        sheet->text(20,18,"PAIR F" + std::to_string(p.first) + " TO F" + std::to_string(p.second) +
                              " / CAMERA TRANSLATION CHECK",3);
        sheet->text(20,59,"MEASURED POINTS ON AUDITED RGB / CAMERA ANGLES HELD FIXED",2);
        const std::array slots{p.first,p.second};
        for (std::size_t i = 0; i < 2; ++i) {
            photos[i] = read_rgb8(argv[4 + slots[i]]);
            require(rgb8_fingerprint(photos[i]) == fingerprints[slots[i]], "Preview original RGB differs");
            sheet->fit(photos[i],16+704*i,96,684,480);
        }
    }
    fs::create_directories(out);
    std::ofstream summary(out/"pairs.csv"), detail(out/"observations.csv");
    summary << std::setprecision(17)
            << "pair,first,second,required,training_rows,training_near_queries_excluded,fit_status,"
               "tx,ty,tz,training_positive_inliers,training_opposite_inliers,training_loss,"
               "checkerboard_a_rows,checkerboard_b_rows,checkerboard_baseline_angle_deg,"
               "native_measured,native_near_training_excluded,evaluated,rigid_observable,positive_reprojected,"
               "informative_rigid_exceeds_limit,informative_explained,common_count,rotation_common_median_px,"
               "translation_common_median_px,rotation_common_p95_px,translation_common_p95_px\n";
    detail << std::setprecision(17)
           << "pair,audit_observation,source,left_x,left_y,right_x,right_y,rotation_px,translation_px,"
              "left_depth_baselines,right_depth_baselines,status\n";
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto &pair = pairs[i];
        const auto &left = cameras[pair.first], &right = cameras[pair.second];
        const auto model = fit_rotation_translation(left,right,pair.fitting);
        const auto spatial = spatial_repeat(left,right,pair.fitting,radius);
        std::size_t excluded = 0, rigid_observable = 0, translated = 0, informative = 0, explained = 0;
        std::vector<double> rigid, translation;
        for (const auto &o : pair.measured) {
            const auto &p = o.points;
            const bool overlaps = std::ranges::any_of(pair.fitting,[&](const auto &f) {
                return aliases(p,f.points,radius);
            });
            RotationTranslationMeasurement result;
            if (overlaps) {
                ++excluded;
                result.status = "near_fitting_correspondence";
            } else {
                result = measure_rotation_translation(left,right,model,p);
            }
            const bool rotational = result.rotation_correction_px >= 0;
            const bool positive = result.translation_correction_px >= 0;
            const bool large = result.rotation_correction_px > comparison_px;
            const bool explained_here = large && positive && result.translation_correction_px <= comparison_px;
            rigid_observable += rotational;
            translated += positive;
            informative += large;
            explained += explained_here;
            if (rotational && positive) {
                rigid.push_back(result.rotation_correction_px);
                translation.push_back(result.translation_correction_px);
            }
            detail << i << ',' << o.observation << ',' << o.source << ',' << p.left.x << ',' << p.left.y << ','
                   << p.right.x << ',' << p.right.y << ',' << result.rotation_correction_px << ','
                   << result.translation_correction_px << ',' << result.left_depth_in_baselines << ','
                   << result.right_depth_in_baselines << ',' << result.status << '\n';
            if (shown_pair == i) {
                const auto colour = overlaps ? colours[4] : rotational && !large ? colours[0] :
                                    explained_here ? colours[1] : positive ? colours[2] : colours[3];
                const bool reverse = o.source == pair.second;
                mark(*sheet,photos[reverse],16+704*reverse,reverse ? p.right : p.left,colour);
            }
        }
        const auto t = model.available ? model.baseline : Direction3d{0,0,0};
        summary << i << ',' << pair.first << ',' << pair.second << ',' << int(pair.required) << ','
                << model.fitting_rows << ',' << pair.excluded_fitting << ',' << model.status << ','
                << t.x << ',' << t.y << ',' << t.z << ','
                << model.positive_depth_inliers << ',' << model.opposite_depth_inliers << ','
                << model.robust_training_loss << ',' << spatial.counts[0] << ',' << spatial.counts[1] << ','
                << spatial.angle_degrees << ',' << pair.measured.size() << ',' << excluded << ','
                << pair.measured.size()-excluded << ',' << rigid_observable << ',' << translated << ','
                << informative << ',' << explained << ',' << rigid.size() << ',' << quantile(rigid,50) << ','
                << quantile(translation,50) << ',' << quantile(rigid,95) << ',' << quantile(translation,95) << '\n';
        if (shown_pair == i) {
            sheet->text(20,590,"OF " + std::to_string(informative) + " POINTS ABOVE " +
                std::to_string(int(comparison_px)) + " PX FOR ROTATION, " + std::to_string(explained) +
                " FIT WITH TRANSLATION",2);
            sheet->text(20,624,"BLUE - ROTATION FITS     GREEN - TRANSLATION FITS     ORANGE - ERROR REMAINS",2);
            sheet->text(20,652,"MAGENTA - DEPTH OR REPROJECTION UNAVAILABLE     GRAY - NEAR FITTING POINTS",2);
            sheet->save(out/"translation-review.png");
        }
    }
    finish(summary);
    finish(detail);
    require(summary.tellp() > 0 && detail.tellp() > 0, "Translation review ledgers are empty");
    std::cout << "Reviewed " << pairs.size() << " pairs at " << comparison_px
              << " original pixels. Existing panorama acceptance is independent of this review.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
