#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/coupled_deformation.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/moving_dlt.hpp"
#include "panorama/series_graph.hpp"
#include "panorama/series_update_guard.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>

namespace {
using namespace panorama;
using namespace verification::native_io;
struct PairModels {
    std::vector<PointPair> fitting;
    std::vector<PointPair> qualified;
    bool use_qualification = false;
    const std::vector<PointPair> &estimation_points() const {
        return use_qualification ? qualified : fitting;
    }
    std::unique_ptr<MovingDlt> forward, reverse;
    std::optional<Homography> global;
};
struct Query {
    std::size_t region, id, source, target;
    Point2d p, q;
    std::optional<Homography> local;
    double global_error = -1, local_error = -1;
    double nearest_fitting_distance = -1;
    std::size_t nonfloor_weights = 0;
    double bandwidth_pixels = 0;
};
struct BundlePatch {
    Homography pair = identity_homography;
    CoupledDeformationRefinement fit;
    Point2d reference_query{};
    double bandwidth = 0, nearest = -1;
    std::size_t local_weights = 0;
};
double error(Point2d a, Point2d b) { return std::hypot(a.x - b.x, a.y - b.y); }
std::optional<Point2d> independent_project(const Homography &h, Point2d p) {
    const auto x = static_cast<long double>(p.x), y = static_cast<long double>(p.y);
    const auto z = h[6] * x + h[7] * y + h[8];
    if (z == 0)
        return {};
    return Point2d{double((h[0] * x + h[1] * y + h[2]) / z), double((h[3] * x + h[4] * y + h[5]) / z)};
}
double percentile(std::vector<double> values, double p) {
    if (values.empty() || std::any_of(values.begin(), values.end(), [](auto x) { return x < 0; }))
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(std::ceil(p * (values.size() - 1)))];
}
void line(detail::raster::Canvas &canvas, Point2d p, Point2d q, detail::raster::Colour colour) {
    const auto steps = std::size_t(std::ceil(std::max(std::abs(q.x - p.x), std::abs(q.y - p.y))));
    for (std::size_t i = 0; i <= steps; ++i) {
        const auto t = steps ? double(i) / steps : 0;
        const auto x = std::llround(p.x + t * (q.x - p.x)), y = std::llround(p.y + t * (q.y - p.y));
        if (x >= 0 && y >= 0 && x < static_cast<long long>(canvas.image.width) &&
            y < static_cast<long long>(canvas.image.height))
            std::copy(colour.begin(), colour.end(),
                      canvas.image.pixels.begin() + 3 * (y * canvas.image.width + x));
    }
}
std::string contents(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing fixed partition");
    return {std::istreambuf_iterator<char>(in), {}};
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 4, "Usage: panorama_probe_moving_dlt FROZEN_RUN "
                           "FEATURE_RUN NEW_OUTPUT [--density-adaptive|--joint-bundle|--robust-density] "
                           "[--evaluation QUERIES_CSV]");
        bool joint_bundle = false, robust_density = false, density_adaptive = false, method_selected = false;
        fs::path evaluation_queries;
        for (int i = 4; i < argc; ++i) {
            const auto option = std::string_view(argv[i]);
            if (option == "--evaluation") {
                require(evaluation_queries.empty() && i + 1 < argc,
                        "Expected one separate evaluation query file");
                evaluation_queries = fs::canonical(argv[++i]);
            } else {
                require(!method_selected, "Select one local geometry method");
                method_selected = true;
                joint_bundle = option == "--joint-bundle";
                robust_density = option == "--robust-density";
                density_adaptive = joint_bundle || robust_density || option == "--density-adaptive";
                require(density_adaptive, "Unknown local geometry evaluation option");
            }
        }
        const auto frozen = fs::canonical(argv[1]), training = fs::canonical(argv[2]),
                   root = fs::weakly_canonical(argv[3]);
        require(!fs::exists(root), "Moving DLT evidence output must be new");
        const bool full_input = fs::exists(training / "native-features.json");
        if (full_input) {
            require(verification::json_root_flag(contents(training / "native-features.json"),
                                                 "image_only_native_features") &&
                        !evaluation_queries.empty(),
                    "Image-only collection needs separately supplied evaluation queries");
        } else {
            require(evaluation_queries.empty(),
                    "A pixel-withholding stress test must retain its original reserved query set");
            require(verification::json_root_flag(contents(training / "native-anchor-partition.json"),
                                                 "legacy_training_independence_proved"),
                    "Moving DLT cannot fit the old unpartitioned local data");
        }
        const auto inputs = csv(frozen / "inputs.csv", 3);
        require(csv(training / "training-inputs.csv", 3) == inputs,
                "Native training original binding differs from the supplied frozen photographs");
        const auto source_poses = csv(frozen / "working/diagnostic-poses.csv", 10),
                   training_poses = csv(training / "training-initial-poses.csv", 10);
        require(source_poses.size() == training_poses.size(), "Native training initial pose slots differ");
        if (!full_input)
            for (std::size_t f = 0; f < source_poses.size(); ++f)
                for (unsigned k = 0; k < 10; ++k)
                    require(number(source_poses[f][k]) == number(training_poses[f][k]),
                            "Native training initial pose binding differs");
        const auto pooled = csv(full_input ? evaluation_queries : training / "pooled-observations.csv", 13),
                   partition = full_input ? Table{} : csv(training / "legacy-training-partition.csv", 13),
                   anchors = csv(training / "native-anchor-training.csv", 8);
        std::vector<RgbImage> images;
        for (const auto &r : inputs) {
            require(index(r[0]) == images.size() && verification::file_sha256(r[1]) == r[2],
                    "Moving DLT source identity changed");
            images.push_back(fs::path(r[1]).extension() == ".ppm" ? verification::read_ppm(r[1])
                                                                  : read_rgb8(r[1]));
            const auto working = read_rgb8(frozen / "working" / ("F" + r[0] + ".png"));
            require(full_input ||
                        (working.width == images.back().width && working.height == images.back().height &&
                         working.pixels == images.back().pixels),
                    "Pixel stress probe requires native original-equal coordinates");
        }
        std::map<std::pair<std::size_t, std::size_t>, bool> used;
        for (const auto &r : partition)
            require(used.emplace(std::pair{index(r[0]), index(r[1])}, index(r[10]) == 1).second,
                    "Duplicate legacy partition row");
        std::map<std::pair<std::size_t, std::size_t>, PairModels> models;
        std::vector<Query> queries;
        std::size_t legacy_used = 0;
        for (const auto &r : pooled) {
            const auto region = index(r[0]), source = index(r[1]), target = index(r[2]), id = index(r[3]);
            require(source < images.size() && target < images.size() && source != target && index(r[12]) == 1,
                    "Invalid pooled model slots");
            const Point2d p{number(r[4]), number(r[5])}, q{number(r[6]), number(r[7])};
            if (!full_input && index(r[10]) && index(r[11])) {
                const auto selected = used.find({region, id});
                require(selected != used.end(), "Missing legacy read decision");
                if (selected->second) {
                    models[{source, target}].fitting.push_back({p, q});
                    ++legacy_used;
                }
            }
            if (index(r[10]) && !index(r[11]))
                queries.push_back({region, id, source, target, p, q, {}});
        }
        for (const auto &r : anchors) {
            const auto source = index(r[2]), target = index(r[3]);
            require(source < images.size() && target < images.size() && source != target,
                    "Invalid native anchor slots");
            const Point2d p{number(r[4]), number(r[5])}, q{number(r[6]), number(r[7])};
            if (source < target)
                models[{source, target}].fitting.push_back({p, q});
            else
                models[{target, source}].fitting.push_back({q, p});
        }
        for (const auto &q : queries)
            if (q.source > q.target && !models.contains({q.source, q.target})) {
                const auto found = models.find({q.target, q.source});
                if (found != models.end()) {
                    auto reversed = found->second.fitting;
                    for (auto &p : reversed)
                        std::swap(p.left, p.right);
                    models[{q.source, q.target}].fitting = std::move(reversed);
                }
            }
        fs::create_directories(root);
        std::ofstream qualification, qualification_points;
        if (robust_density) {
            qualification.open(root / "geometric-training-qualification.csv");
            qualification_points.open(root / "geometric-training-points.csv");
            qualification << "source,target,candidates,inliers,accepted,median,p95,hull_source,hull_target\n";
            qualification_points
                << "source,target,point,ax,ay,bx,by,estimated_error,candidate_inlier,used_for_moving_dlt\n";
        }
        // APAP assumes geometrically qualified matches, not merely unique
        // photometric peaks. Preserve all raw candidates and rejected rows.
        for (auto &[pair, model] : models) {
            model.use_qualification = robust_density;
            if (robust_density && model.fitting.size() >= 8) {
                const auto g =
                    estimate_pair_geometry(model.fitting, images[pair.first].width, images[pair.first].height,
                                           images[pair.second].width, images[pair.second].height);
                qualification << std::setprecision(17) << pair.first << ',' << pair.second << ','
                              << model.fitting.size() << ',' << g.inlier_count << ',' << g.accepted << ','
                              << g.median_error << ',' << g.p95_error << ',' << g.hull_fraction_left << ','
                              << g.hull_fraction_right << '\n';
                for (std::size_t i = 0; i < model.fitting.size(); ++i) {
                    const auto &p = model.fitting[i];
                    const bool inlier = i < g.inliers.size() && g.inliers[i];
                    const bool used = g.accepted && inlier;
                    qualification_points << std::setprecision(17) << pair.first << ',' << pair.second << ','
                                         << i << ',' << p.left.x << ',' << p.left.y << ',' << p.right.x << ','
                                         << p.right.y << ',' << (i < g.errors.size() ? g.errors[i] : -1)
                                         << ',' << inlier << ',' << used << '\n';
                    if (used)
                        model.qualified.push_back(p);
                }
            }
            const auto &estimating = model.estimation_points();
            if (estimating.size() >= 8) {
                model.forward = std::make_unique<MovingDlt>(estimating);
                auto reversed = estimating;
                for (auto &p : reversed)
                    std::swap(p.left, p.right);
                model.reverse = std::make_unique<MovingDlt>(reversed);
                model.global = fit_homography(estimating);
            }
        }
        if (robust_density) {
            finish(qualification);
            finish(qualification_points);
        }
        MovingDltConfig config; // Same policy for every pair; no validation-error selection.
        if (density_adaptive)
            config.nearest_neighbors = SeriesUpdateConfig{}.minimum_support;
        std::map<std::size_t, BundlePatch> bundle_patches;
        std::size_t bundle_observations = 0;
        if (joint_bundle) {
            const auto seed = full_input ? training_poses : csv(frozen / "working/diagnostic-poses.csv", 10);
            require(seed.size() == images.size(), "Local bundle lost its original projective initialization");
            std::vector<CoupledDeformationFrame> frames;
            std::optional<std::size_t> reference;
            for (std::size_t f = 0; f < seed.size(); ++f) {
                require(index(seed[f][0]) == f, "Local bundle seed order differs");
                Homography h{};
                for (unsigned k = 0; k < 9; ++k)
                    h[k] = number(seed[f][k + 1]);
                frames.push_back({images[f].width, images[f].height, h, {}});
                bool identity = h[8] != 0;
                for (unsigned k = 0; k < 9 && identity; ++k)
                    identity = std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
                if (identity) {
                    require(!reference, "Ambiguous local bundle reference");
                    reference = f;
                }
            }
            require(bool(reference), "Local bundle reference is absent");
            std::vector<CoupledDeformationObservation> observations;
            for (const auto &[pair, model] : models)
                if (pair.first < pair.second)
                    for (const auto &p : model.fitting)
                        observations.push_back({pair.first, pair.second, p.left, p.right});
            bundle_observations = observations.size();
            CoupledDeformationConfig options;
            options.refine_global_poses = true;
            options.refine_local_fields = false;
            const auto bootstrap = refine_coupled_deformations(frames, observations, *reference, options);
            require(bootstrap.proposed_poses.size() == frames.size(),
                    "Global bundle initialization was refused");
            for (std::size_t f = 0; f < frames.size(); ++f)
                frames[f].pose = bootstrap.proposed_poses[f];
            for (auto &[pair, model] : models) {
                const auto inv = invert_homography(frames[pair.second].pose);
                model.global = inv ? multiply_homographies(*inv, frames[pair.first].pose) : std::nullopt;
                require(model.global.has_value(), "Shared global bundle comparator is singular");
            }
            const auto inv_ref = invert_homography(frames[*reference].pose);
            require(bool(inv_ref), "Singular bundle reference");
            std::vector<Homography> canonical;
            for (const auto &f : frames) {
                const auto h = multiply_homographies(*inv_ref, f.pose);
                require(bool(h), "Unbounded canonical bundle map");
                canonical.push_back(*h);
            }
            std::vector<Point2d> locations;
            for (const auto &o : observations) {
                const auto p = independent_project(canonical[o.source], o.source_point),
                           q = independent_project(canonical[o.target], o.target_point);
                require(p && q, "Unbounded fitting-only bundle location");
                locations.push_back({(p->x + q->x) / 2, (p->y + q->y) / 2});
            }
            struct Centre {
                Point2d p{};
                std::size_t n = 0, source = 0, target = 0;
            };
            std::map<std::size_t, Centre> centres;
            for (const auto &q : queries) {
                auto &c = centres[q.region];
                c.p.x += q.p.x;
                c.p.y += q.p.y;
                ++c.n;
                c.source = q.source;
                c.target = q.target;
            }
            std::ofstream ledger(root / "local-bundle-fits.csv"), parameters(root / "local-bundle-poses.csv");
            ledger << std::setprecision(17)
                   << "region,reference_x,reference_y,bandwidth,observations,local_weights,initial_weighted,"
                      "final_weighted,initial_unweighted,final_unweighted,iterations\n";
            parameters << std::setprecision(17) << "region,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
            for (const auto &[region, c] : centres) {
                const Point2d centre{c.p.x / c.n, c.p.y / c.n};
                const auto anchor = independent_project(canonical[c.source], centre);
                require(bool(anchor), "Unbounded local query centre");
                BundlePatch patch;
                patch.reference_query = *anchor;
                patch.bandwidth = config.sigma_pixels;
                std::vector<double> distances;
                for (auto p : locations)
                    distances.push_back(error(p, *anchor));
                patch.nearest = *std::min_element(distances.begin(), distances.end());
                const auto k = std::min(config.nearest_neighbors, distances.size()) - 1;
                std::nth_element(distances.begin(), distances.begin() + std::ptrdiff_t(k), distances.end());
                patch.bandwidth = std::max(patch.bandwidth, distances[k]);
                std::vector<double> weights;
                for (auto p : locations) {
                    const auto weight = std::max(config.weight_floor,
                                                 std::exp(-std::pow(error(p, *anchor) / patch.bandwidth, 2)));
                    weights.push_back(weight);
                    patch.local_weights += weight > config.weight_floor;
                }
                patch.fit = refine_coupled_deformations(frames, observations, *reference, options, weights);
                require(patch.fit.proposed_poses.size() == frames.size(),
                        "Local weighted projective bundle was refused");
                require(patch.fit.proposed_poses[*reference] == frames[*reference].pose,
                        "Local bundle changed its fixed reference");
                const auto inv = invert_homography(patch.fit.proposed_poses[c.target]);
                const auto h =
                    inv ? multiply_homographies(*inv, patch.fit.proposed_poses[c.source]) : std::nullopt;
                require(bool(h), "Local bundle pair is singular");
                patch.pair = *h;
                ledger << region << ',' << anchor->x << ',' << anchor->y << ',' << patch.bandwidth << ','
                       << observations.size() << ',' << patch.local_weights << ','
                       << patch.fit.initial_squared_error << ',' << patch.fit.final_squared_error << ','
                       << patch.fit.initial_unweighted_squared_error << ','
                       << patch.fit.final_unweighted_squared_error << ',' << patch.fit.iterations << '\n';
                for (std::size_t f = 0; f < frames.size(); ++f) {
                    parameters << region << ',' << f;
                    for (auto v : patch.fit.proposed_poses[f])
                        parameters << ',' << v;
                    parameters << '\n';
                }
                std::cout << "Joint local bundle region " << region << " weights " << patch.local_weights
                          << " / " << observations.size() << " bandwidth " << patch.bandwidth << std::endl;
                bundle_patches.emplace(region, std::move(patch));
            }
            finish(ledger);
            finish(parameters);
        }
        std::ofstream data(root / "heldout.csv");
        data << std::setprecision(17)
             << "region,query,source,target,source_x,source_y,target_x,target_y,global_error,mdlt_error,"
                "forward_sweeps,reverse_sweeps,nearest_fitting_distance,nonfloor_weights,bandwidth_pixels,"
                "status\n";
        double arithmetic_error = 0;
        std::size_t checked = 0;
        for (auto &query : queries) {
            auto &model = models[{query.source, query.target}];
            for (const auto &p : model.estimation_points()) {
                const auto distance = error(p.left, query.p);
                if (query.nearest_fitting_distance < 0 || distance < query.nearest_fitting_distance)
                    query.nearest_fitting_distance = distance;
            }
            std::size_t forward_sweeps = 0, reverse_sweeps = 0;
            std::string_view status = "insufficient_independent_fitting";
            if (model.global) {
                const auto inv = invert_homography(*model.global);
                const auto a = independent_project(*model.global, query.p),
                           b = inv ? independent_project(*inv, query.q) : std::nullopt;
                if (a && b)
                    query.global_error = std::max(error(*a, query.q), error(*b, query.p));
            }
            if (!joint_bundle && model.forward && model.reverse) {
                const auto forward = model.forward->estimate(query.p, config),
                           reverse = model.reverse->estimate(query.q, config);
                forward_sweeps = forward.sweeps;
                reverse_sweeps = reverse.sweeps;
                query.bandwidth_pixels = forward.bandwidth_pixels;
                status = forward.status;
                if (forward.available && reverse.available) {
                    query.local = *forward.homography;
                    const auto a = independent_project(*forward.homography, query.p),
                               b = independent_project(*reverse.homography, query.q);
                    require(a && b, "Moving DLT query lost an independently finite projection");
                    arithmetic_error =
                        std::max({arithmetic_error, error(*a, *forward.mapped), error(*b, *reverse.mapped)});
                    checked += 2;
                    require(
                        arithmetic_error < 1e-7,
                        "Moving DLT original-coordinate projection disagrees with independent arithmetic");
                    query.local_error = std::max(error(*a, query.q), error(*b, query.p));
                    status = "two_directed_local_proposals";
                }
            }
            if (joint_bundle) {
                const auto &patch = bundle_patches.at(query.region);
                query.local = patch.pair;
                const auto inv = invert_homography(patch.pair);
                require(bool(inv), "Local bundle lost its inverse");
                const auto a = independent_project(patch.pair, query.p),
                           b = independent_project(*inv, query.q);
                const auto pa = project(patch.pair, query.p), pb = project(*inv, query.q);
                require(a && b && pa && pb, "Local bundle query crosses a horizon");
                arithmetic_error = std::max({arithmetic_error, error(*a, *pa), error(*b, *pb)});
                checked += 2;
                require(arithmetic_error < 1e-7, "Independent local bundle projection disagrees");
                query.local_error = std::max(error(*a, query.q), error(*b, query.p));
                query.bandwidth_pixels = patch.bandwidth;
                query.nearest_fitting_distance = patch.nearest;
                query.nonfloor_weights = patch.local_weights;
                forward_sweeps = reverse_sweeps = patch.fit.sweeps;
                status = "joint_local_projective_patch_proposal";
            }
            for (const auto &p : model.estimation_points())
                if (!joint_bundle)
                    if (query.bandwidth_pixels > 0)
                        query.nonfloor_weights +=
                            std::exp(-std::pow(error(p.left, query.p) / query.bandwidth_pixels, 2)) >
                            config.weight_floor;
            data << query.region << ',' << query.id << ',' << query.source << ',' << query.target << ','
                 << query.p.x << ',' << query.p.y << ',' << query.q.x << ',' << query.q.y << ','
                 << query.global_error << ',' << query.local_error << ',' << forward_sweeps << ','
                 << reverse_sweeps << ',' << query.nearest_fitting_distance << ',' << query.nonfloor_weights
                 << ',' << query.bandwidth_pixels << ',' << status << '\n';
        }
        finish(data);
        std::map<std::size_t, std::vector<std::size_t>> regions;
        for (std::size_t i = 0; i < queries.size(); ++i)
            regions[queries[i].region].push_back(i);
        require(!regions.empty() && regions.size() <= 8, "Moving DLT review needs the fixed local regions");
        std::ofstream metrics(root / "regions.csv");
        metrics << std::setprecision(17)
                << "region,source,target,fitting,heldout,global_median,global_p95,mdlt_median,mdlt_p95,"
                   "unproved,locally_weighted_queries,correspondence_gate\n";
        using namespace detail::raster;
        Canvas sheet(1020, 150 + 320 * regions.size());
        sheet.rectangle(0, 0, 1020, 90, ink);
        sheet.text(18, 18,
                   robust_density     ? "RANSAC + DENSITY MOVING DLT / ORIGINAL CROPS"
                   : joint_bundle     ? "LOCAL PROJECTIVE BUNDLE / ORIGINAL CROPS"
                   : density_adaptive ? "DENSITY-ADAPTIVE MOVING DLT / ORIGINAL CROPS"
                                      : "MOVING DLT / FIXED INDEPENDENT TRAINING / ORIGINAL CROPS",
                   2, white);
        sheet.text(18, 55, "SOURCE / ONE GLOBAL H / APAP LOCAL H - DIAGNOSTIC ONLY, NOT ADOPTED", 1, white);
        std::size_t row = 0, passed = 0;
        for (const auto &[region, indices] : regions) {
            const auto source = queries[indices[0]].source, target = queries[indices[0]].target;
            auto &model = models[{source, target}];
            const auto fitting_count = joint_bundle ? bundle_observations : model.estimation_points().size();
            std::vector<double> ge, le;
            Point2d centre{};
            std::size_t unknown = 0, locally_weighted = 0;
            for (auto i : indices) {
                const auto &q = queries[i];
                ge.push_back(q.global_error);
                le.push_back(q.local_error);
                unknown += q.local_error < 0;
                locally_weighted += q.nonfloor_weights > 0;
                centre.x += q.p.x / indices.size();
                centre.y += q.p.y / indices.size();
            }
            const auto gm = percentile(ge, .5), gp = percentile(ge, .95), lm = percentile(le, .5),
                       lp = percentile(le, .95);
            const bool gate = unknown == 0 && lm >= 0 && lm <= 1 && lp <= 2;
            passed += gate;
            metrics << region << ',' << source << ',' << target << ',' << fitting_count << ','
                    << indices.size() << ',' << gm << ',' << gp << ',' << lm << ',' << lp << ',' << unknown
                    << ',' << locally_weighted << ',' << gate << '\n';
            std::cout << "Moving DLT region " << region << " fitting " << fitting_count << " heldout "
                      << indices.size() << " median " << lm << " p95 " << lp << " local queries "
                      << locally_weighted << " gate " << gate << std::endl;
            const auto side = std::min<std::size_t>({128, images[source].width, images[source].height});
            const auto x0 = std::clamp(std::llround(centre.x) - static_cast<long long>(side / 2), 0LL,
                                       static_cast<long long>(images[source].width - side));
            const auto y0 = std::clamp(std::llround(centre.y) - static_cast<long long>(side / 2), 0LL,
                                       static_cast<long long>(images[source].height - side));
            const auto top = 100 + 320 * row;
            for (unsigned panel = 0; panel < 3; ++panel) {
                RgbImage crop{side, side, std::vector<std::uint8_t>(3 * side * side, 95)};
                for (std::size_t cy = 0; cy < side; cy += 4)
                    for (std::size_t cx = 0; cx < side; cx += 4) {
                        std::optional<Homography> h;
                        if (panel == 1)
                            h = model.global;
                        if (panel == 2 && joint_bundle)
                            h = bundle_patches.at(region).pair;
                        if (panel == 2 && !joint_bundle && model.forward)
                            h = model.forward
                                    ->estimate({double(x0 + cx) + 1.5, double(y0 + cy) + 1.5}, config)
                                    .homography;
                        for (std::size_t y = cy; y < std::min(cy + 4, side); ++y)
                            for (std::size_t x = cx; x < std::min(cx + 4, side); ++x) {
                                const Point2d p{double(x0 + x), double(y0 + y)};
                                const auto q = panel ? (h ? independent_project(*h, p) : std::nullopt)
                                                     : std::optional<Point2d>{p};
                                const auto &image = images[panel ? target : source];
                                if (!q || q->x < 0 || q->y < 0 || q->x > image.width - 1 ||
                                    q->y > image.height - 1)
                                    continue;
                                const auto pixel = 3 * (std::size_t(std::llround(q->y)) * image.width +
                                                        std::size_t(std::llround(q->x)));
                                std::copy_n(image.pixels.begin() + std::ptrdiff_t(pixel), 3,
                                            crop.pixels.begin() + std::ptrdiff_t(3 * (y * side + x)));
                            }
                    }
                const auto left = 20 + 340 * panel;
                sheet.text(left, top,
                           (panel == 0     ? "SOURCE / F"
                            : panel == 1   ? "GLOBAL / F"
                            : joint_bundle ? "LOCAL BUNDLE / F"
                                           : "APAP / F") +
                               std::to_string(panel ? target : source),
                           1);
                sheet.fit(crop, left, top + 20, 256, 256, true);
                std::ostringstream label;
                label << std::fixed << std::setprecision(2);
                if (!panel)
                    label << "REGION " << region << " / " << indices.size() << " CONTROL POINTS";
                else
                    label << "MED " << (panel == 1 ? gm : lm) << " / P95 " << (panel == 1 ? gp : lp) << " PX";
                sheet.text(left, top + 286, label.str(), 1);
                for (auto i : indices) {
                    const auto &q = queries[i];
                    if (q.p.x < x0 || q.p.y < y0 || q.p.x >= x0 + double(side) || q.p.y >= y0 + double(side))
                        continue;
                    const auto display = [&](Point2d p) {
                        return Point2d{left + (p.x - x0 + .5) * 256 / side - .5,
                                       top + 20 + (p.y - y0 + .5) * 256 / side - .5};
                    };
                    const auto a = display(q.p);
                    line(sheet, {a.x - 2, a.y}, {a.x + 2, a.y}, {0, 235, 255});
                    const auto h = panel == 1   ? model.global
                                   : panel == 2 ? q.local
                                                : std::optional<Homography>{};
                    const auto inv = h ? invert_homography(*h) : std::nullopt;
                    const auto back = inv ? independent_project(*inv, q.q) : std::nullopt;
                    if (back && back->x >= x0 && back->y >= y0 && back->x < x0 + double(side) &&
                        back->y < y0 + double(side))
                        line(sheet, a, display(*back), {255, 50, 40});
                }
            }
            ++row;
        }
        finish(metrics);
        sheet.text(20, 110 + 320 * row,
                   joint_bundle
                       ? "ONE BUNDLE MODEL PER CROP / CYAN QUERY / RED RESIDUAL / NOT A CONTINUOUS SERIES MAP"
                       : "CYAN: FIXED QUERY / RED: LOCAL-H RESIDUAL / GREY: NO SAMPLE / NO COLOUR FIT",
                   1);
        sheet.save(root / "moving-dlt-review.png");
        std::ofstream json(root / "verification.json");
        json << std::setprecision(17) << "{\"own_cpp_moving_dlt\":" << (joint_bundle ? "false" : "true")
             << ",\"own_cpp_local_projective_bundle\":" << (joint_bundle ? "true" : "false")
             << ",\"bundle_fitting_observations\":" << bundle_observations
             << ",\"ransac_training_qualification\":" << (robust_density ? "true" : "false")
             << ",\"ransac_inlier_threshold_px\":" << GeometryConfig{}.inlier_threshold
             << ",\"complete_input_images_used_for_registration\":" << (full_input ? "true" : "false")
             << ",\"withheld_pixel_stress_test\":" << (full_input ? "false" : "true")
             << ",\"evaluation_coordinates_consumed_by_collector\":false"
             << ",\"shared_global_bundle_baseline\":" << (joint_bundle ? "true" : "false")
             << ",\"bundle_preview_is_region_centred_not_global_mesh\":" << (joint_bundle ? "true" : "false")
             << ",\"legacy_training_used\":" << legacy_used << ",\"native_anchors\":" << anchors.size()
             << ",\"heldout_points\":" << queries.size() << ",\"regions\":" << regions.size()
             << ",\"correspondence_gates_passed\":" << passed << ",\"sigma_pixels\":" << config.sigma_pixels
             << ",\"weight_floor\":" << config.weight_floor
             << ",\"density_nearest_neighbors\":" << config.nearest_neighbors
             << ",\"bandwidth_uses_fitting_locations_only\":true"
             << ",\"independent_projections_checked\":" << checked
             << ",\"maximum_arithmetic_error\":" << arithmetic_error
             << ",\"forward_reverse_are_independent_fits\":" << (joint_bundle ? "false" : "true")
             << ",\"one_bijective_series_map_certified\":false"
                ",\"conditioning_fixed_before_local_queries\":true,\"measurement_independence_conditioned_on_"
                "frozen_geometry\":"
             << (full_input ? "false" : "true") << ",\"independent_scene_test\":false,\"heldout_used_for_"
                                                "fitting\":false,\"reference_geometry_"
                                                "loaded\":false"
                                                ",\"global_series_validation_completed\":false,\"parameters_"
                                                "retuned\":false,\"thresholds_"
                                                "changed\":false,\"adopted\":false}\n";
        finish(json);
        for (const auto &r : inputs)
            require(verification::file_sha256(r[1]) == r[2], "Moving DLT probe modified original RGB");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
