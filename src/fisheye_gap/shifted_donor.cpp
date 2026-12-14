#include "planar_donor.hpp"
#include "shifted_lightglue.hpp"
#include "grab_cut.hpp"
#include "lama_runtime.hpp"
#include "sphere_gap.hpp"
#include "opencv_inpaint.hpp"
#include "../fisheye_mixed_export.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <numbers>
#include <random>
#include <set>
namespace panorama::fisheye_cli {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using V = cv::Vec3d;
void write_report(const fs::path &path, const Json &report) {
    std::ofstream out(path);
    out << report.dump(2) << '\n';
    out.close();
    if (!out)
        throw std::runtime_error("Cannot write shifted donor receipt");
}
std::vector<SeriesFitMatch> learned_matches(const fs::path &weights, const std::vector<RgbImage> &working,
                                            std::span<const PlanarDonorView> views, std::size_t donor,
                                            Json &audit) {
    auto raw = lightglue_reference::match(weights, working, donor);
    std::vector<SeriesFitMatch> result;
    using Vec = cv::Vec3d;
    struct RayPair {
        Vec a, b;
    };
    std::vector<RayPair> seed;
    const auto sensor = views[donor].model.sensor();
    const auto source_cell = [&](Point2d at) {
        const auto w = views[donor].model.working;
        return std::pair{int(at.x * 9 / w.width), int(at.y * 9 / w.height)};
    };
    const auto is_seed = [&](Point2d at) {
        const auto [x, y] = source_cell(at);
        return (x + y) % 3 == 0;
    };
    const auto norm = [](Vec v) { return v / cv::norm(v); };
    for (auto m : raw) {
        const auto &peer = views[m.target];
        if (!peer.model.optical_to_reference)
            continue;
        if (!is_seed(m.points.left)) {
            result.push_back(m);
            continue;
        }
        auto a = sensor.direction(m.points.left), b = peer.model.sensor().direction(m.points.right);
        if (a && b)
            seed.push_back({{a->x, a->y, a->z},
                            cv::Matx33d(peer.model.optical_to_reference->data()) * Vec(b->x, b->y, b->z)});
    }
    const auto fit = [&](const std::vector<std::size_t> &indices) {
        cv::Matx33d m = cv::Matx33d::zeros();
        for (auto i : indices)
            m += seed[i].b * seed[i].a.t();
        cv::SVD svd{cv::Mat(m)};
        cv::Mat u = svd.u.clone();
        if (cv::determinant(u * svd.vt) < 0)
            u.col(2) *= -1;
        cv::Mat r = u * svd.vt;
        return cv::Matx33d(r);
    };
    const auto inliers = [&](cv::Matx33d r) {
        std::vector<std::size_t> ids;
        for (std::size_t i = 0; i < seed.size(); ++i)
            if ((r * seed[i].a).dot(seed[i].b) > std::cos(5. * std::numbers::pi / 180.))
                ids.push_back(i);
        return ids;
    };
    std::vector<std::size_t> best;
    if (seed.size() >= 3) {
        std::mt19937 gen(2297);
        std::uniform_int_distribution<std::size_t> pick(0, seed.size() - 1);
        for (int i = 0; i < 1000; ++i) {
            const auto a = pick(gen), b = pick(gen), c = pick(gen);
            if (a == b || b == c || a == c || cv::norm(seed[a].a.cross(seed[b].a)) < .05)
                continue;
            const auto selected = inliers(fit({a, b, c}));
            if (selected.size() > best.size())
                best = selected;
        }
    }
    auto seedRotation = cv::Matx33d::eye();
    if (best.size() >= 3) {
        seedRotation = fit(best);
        best = inliers(seedRotation);
    }
    audit = {{"source", views[donor].original.string()},
             {"raw", raw.size()},
             {"raw_not_in_seed_cells", result.size()},
             {"seed_cell_pairs", seed.size()},
             {"angular_seed_inliers_5deg", best.size()},
             {"scope", "Approximate rotation used only to orient matching charts. No seed-cell "
                       "correspondence enters plane validation."}};
    audit["chart_attempts"] = nlohmann::json::array();
    if (best.size() >= 8) {
        std::vector<cv::Matx33d> rotations;
        for (const auto &v : views)
            rotations.push_back(v.model.optical_to_reference
                                    ? cv::Matx33d(v.model.optical_to_reference->data())
                                    : seedRotation);
        constexpr int n = 640;
        constexpr double centre = (n - 1) * .5;
        const double focal = centre / std::tan(50. * std::numbers::pi / 180.);
        for (Vec a :
             {Vec(0, 0, 1), norm({.6, 0, 1}), norm({-.6, 0, 1}), norm({0, .6, 1}), norm({0, -.6, 1})}) {
            const Vec target = seedRotation * a, right = norm(seedRotation * Vec(0, 1, 0).cross(a)),
                      down = target.cross(right);
            const auto fromChart = [&](Point2d point) {
                return norm(target + right * ((point.x - centre) / focal) +
                            down * ((point.y - centre) / focal));
            };
            std::vector<RgbImage> charts;
            for (std::size_t f = 0; f < views.size(); ++f) {
                RgbImage chart{n, n, std::vector<std::uint8_t>(3 * n * n)};
                const auto lens = views[f].model.sensor();
                const auto &image = working[f];
                for (int y = 0; y < n; ++y)
                    for (int x = 0; x < n; ++x) {
                        const Vec ray = rotations[f].t() * fromChart({double(x), double(y)});
                        const auto p = lens.coordinate({ray[0], ray[1], ray[2]});
                        if (!p)
                            continue;
                        const int u = int(std::floor(p->x)), v = int(std::floor(p->y));
                        if (u < 0 || v < 0 || u + 1 >= int(image.width) || v + 1 >= int(image.height))
                            continue;
                        const auto dx = p->x - u, dy = p->y - v;
                        for (int i = 0; i < 3; ++i) {
                            auto at = [&](int row, int col) {
                                return double(image.pixels[3 * (row * image.width + col) + i]);
                            };
                            chart.pixels[3 * (y * n + x) + i] = cv::saturate_cast<uchar>(
                                (1. - dy) * ((1. - dx) * at(v, u) + dx * at(v, u + 1)) +
                                dy * ((1. - dx) * at(v + 1, u) + dx * at(v + 1, u + 1)));
                        }
                    }
                charts.push_back(std::move(chart));
            }
            const auto matches = lightglue_reference::match(weights, charts, donor);
            int linked = 0;
            for (auto m : matches) {
                if (!views[m.target].model.optical_to_reference)
                    continue;
                auto back = [&](std::size_t slot, Point2d point) {
                    Vec ray = rotations[slot].t() * fromChart(point);
                    return views[slot].model.sensor().coordinate({ray[0], ray[1], ray[2]});
                };
                const auto l = back(donor, m.points.left), r = back(m.target, m.points.right);
                if (!l || !r || is_seed(*l))
                    continue;
                result.push_back({donor, m.target, {*l, *r}, 1.});
                ++linked;
            }
            audit["chart_attempts"].push_back(
                {{"total", matches.size()}, {"retained_outside_seed_cells", linked}});
        }
    }
    // Multiple virtual views of the same two features are one claim, not independent votes.
    std::set<std::tuple<std::size_t, int, int, int, int>> bins;
    std::erase_if(result, [&](const auto &p) {
        return !bins.emplace(p.target, int(p.points.left.x / 4), int(p.points.left.y / 4),
                             int(p.points.right.x / 4), int(p.points.right.y / 4))
                    .second;
    });
    audit["distinct_claims"] = result.size();
    return result;
}
double median(std::vector<double> v) {
    auto p = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), p, v.end());
    return *p;
}

void mark_disagreement(const cv::Mat &strict, const cv::Mat &donor, const cv::Mat &component, V forward,
                       cv::Mat &risk, Json &checks) {
    const int w = strict.cols, h = strict.rows;
    forward = cv::normalize(forward);
    const V axis = std::abs(forward[1]) > .99 ? V(0, 0, 1) : V(0, 1, 0);
    const V right = cv::normalize(axis.cross(forward)), down = forward.cross(right);
    const int n = std::max(160, w / 2);
    const double mid = (n - 1.) / 2., f = mid / std::tan(50. * std::numbers::pi / 180.);
    cv::Mat grid(n, n, CV_32FC2), back(h, w, CV_32FC2);
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            V r = forward + ((x - mid) / f) * right + ((y - mid) / f) * down;
            auto p = panorama::equirectangular_coordinate({r[0], r[1], r[2]}, w, h);
            grid.at<cv::Vec2f>(y, x) = {float(p.x), float(std::clamp(p.y, 0., double(h - 1)))};
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            auto v = panorama::equirectangular_direction({double(x), double(y)}, w, h);
            V r(v.x, v.y, v.z);
            double z = forward.dot(r);
            back.at<cv::Vec2f>(y, x) = z > 0
                                           ? cv::Vec2f(mid + f * r.dot(right) / z, mid + f * r.dot(down) / z)
                                           : cv::Vec2f(-10, -10);
        }
    auto chart = [&](const cv::Mat &img, int interpolation) {
        cv::Mat out;
        cv::remap(img, out, grid, {}, interpolation, cv::BORDER_WRAP);
        return out;
    };
    auto world = chart(strict, cv::INTER_LINEAR), shot = chart(donor, cv::INTER_LINEAR);
    cv::Mat sa, da;
    cv::extractChannel(world, sa, 3);
    cv::extractChannel(shot, da, 3);
    cv::Mat missing = (sa == 0) & (da == 255) & (chart(component, cv::INTER_NEAREST) != 0);
    auto gap = cv::countNonZero(missing);
    if (!gap)
        return;
    cv::Mat dist;
    cv::distanceTransform(~missing, dist, cv::DIST_L2, 5);
    // All labels are learned outside the insertion, from real overlap only.
    const double band = std::max(6., std::sqrt(gap / std::numbers::pi));
    cv::Mat near = dist <= band;
    cv::Mat overlap = (sa == 255) & (da == 255) & near;
    cv::erode(overlap, overlap, cv::Mat::ones(5, 5, CV_8U));
    Json info = {{"examined_overlap_samples", cv::countNonZero(overlap)}, {"target_samples", gap}};
    if (cv::countNonZero(overlap) < 50) {
        info["status"] = "insufficient_overlap";
        checks.push_back(info);
        return;
    }
    cv::Mat original, alternate;
    cv::cvtColor(world, original, cv::COLOR_BGRA2BGR);
    cv::cvtColor(shot, alternate, cv::COLOR_BGRA2BGR);
    cv::Mat lab[2];
    for (int i = 0; i < 2; ++i) {
        cv::Mat smooth;
        cv::GaussianBlur(i ? alternate : original, smooth, {5, 5}, 1.);
        cv::cvtColor(smooth, lab[i], cv::COLOR_BGR2Lab);
    }
    std::array<std::vector<double>, 3> deltas;
    std::vector<cv::Point> samples;
    cv::findNonZero(overlap, samples);
    for (auto p : samples)
        for (int k = 0; k < 3; ++k)
            deltas[k].push_back(double(lab[1].at<cv::Vec3b>(p)[k]) - lab[0].at<cv::Vec3b>(p)[k]);
    const V offset{median(deltas[0]), median(deltas[1]), median(deltas[2])};
    std::vector<double> err;
    for (auto p : samples)
        err.push_back(cv::norm(V(lab[1].at<cv::Vec3b>(p)) - V(lab[0].at<cv::Vec3b>(p)) - offset));
    double typical = median(err);
    std::vector<double> absdiff;
    for (double e : err)
        absdiff.push_back(std::abs(e - typical));
    const double noise = 1.4826 * median(absdiff);
    cv::Mat seed = cv::Mat::zeros(near.size(), CV_8U), agree = seed.clone();
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (err[i] > std::max(18., typical + 3. * noise))
            seed.at<uchar>(samples[i]) = 255;
        if (err[i] <= std::max(6., typical))
            agree.at<uchar>(samples[i]) = 255;
    }
    cv::morphologyEx(seed, seed, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    info["seed_outliers"] = cv::countNonZero(seed);
    info["typical_lab_residual"] = typical;
    if (cv::countNonZero(seed) < 9 || cv::countNonZero(agree) < 9) {
        info["status"] = "no_coherent_disagreement";
        checks.push_back(info);
        return;
    }
    cv::Mat roi;
    cv::bitwise_and(near, da == 255, roi);
    auto box = cv::boundingRect(roi);
    cv::Mat classes(near.size(), CV_8U, cv::Scalar(cv::GC_BGD));
    classes.setTo(cv::GC_PR_BGD, roi);
    classes.setTo(cv::GC_BGD, agree);
    classes.setTo(cv::GC_FGD, seed);
    cv::Mat bg, fg;
    auto sub = classes(box);
    panorama::opencv_port::grab_cut(alternate(box), sub, {}, bg, fg, 5, cv::GC_INIT_WITH_MASK);
    cv::Mat regions;
    cv::connectedComponents((classes & 1) != 0, regions);
    std::set<int> anchored;
    for (auto p : samples)
        if (seed.at<uchar>(p))
            anchored.insert(regions.at<int>(p));
    cv::Mat block = cv::Mat::zeros(classes.size(), CV_8U);
    for (int id : anchored)
        if (id)
            block.setTo(255, regions == id);
    cv::dilate(block, block, cv::Mat::ones(3, 3, CV_8U));
    cv::Mat rejected;
    cv::remap(block, rejected, back, {}, cv::INTER_NEAREST, cv::BORDER_CONSTANT);
    cv::Mat valid;
    cv::extractChannel(donor, valid, 3);
    risk |= rejected & component & (valid == 255);
    info["status"] = "review_mask";
    info["flagged_chart_samples"] = cv::countNonZero(block & missing);
    checks.push_back(info);
}

void make_layers(const fs::path &native, const fs::path &out, const Json &rec, const cv::Mat &reject,
                 const fs::path &model, const std::string &matcher_hash, const Json &raw,
                 const Json &photometric) {
    const auto &run = out;
    if (rec.at("strict_sha256") != file_sha256(native / "panorama.png") ||
        rec.at("image_sha256") != file_sha256(out / "planar-donor-preview.png") ||
        rec.at("labels_sha256") != file_sha256(out / "planar-donor-labels.png"))
        throw std::runtime_error("Detached planar candidate");
    const auto sha = file_sha256;
    auto strict = cv::imread((native / "panorama.png").string(), -1),
         candidate = cv::imread((run / "planar-donor-preview.png").string(), -1);
    auto labels = cv::imread((run / "planar-donor-labels.png").string(), -1);
    if (strict.empty() || strict.type() != CV_8UC4 || candidate.size() != strict.size() ||
        candidate.type() != CV_8UC4 || labels.type() != CV_8U || labels.size() != strict.size() ||
        reject.type() != CV_8U || reject.size() != strict.size() ||
        cv::countNonZero((reject != 0) & (reject != 255)) || cv::countNonZero(reject & (labels == 0)))
        throw std::runtime_error("Invalid layers or mask");
    cv::Mat alpha, ca;
    cv::extractChannel(strict, alpha, 3);
    cv::extractChannel(candidate, ca, 3);
    if (cv::norm(candidate, strict, cv::NORM_INF, labels == 0) != 0. ||
        cv::countNonZero((labels != 0) & ((alpha != 0) | (ca != 255))))
        throw std::runtime_error("Invalid donor evidence");
    if (!cv::imwrite((out / "disagreement-mask.png").string(), reject))
        throw std::runtime_error("Cannot encode disagreement mask");
    cv::Mat use = (labels != 0) & ~reject;
    cv::Mat partial = strict.clone();
    candidate.copyTo(partial, use);
    cv::Mat context, color;
    cv::extractChannel(partial, context, 3);
    cv::cvtColor(partial, color, cv::COLOR_BGRA2BGR);
    auto lama = partial.clone(), telea = partial.clone();
    missing::LamaRuntime runtime(model);
    Json checks = Json::array();
    for (const auto &hole : missing::sphereHoles(reject)) {
        auto local = missing::makeGapChart(hole, color, context);
        // Existing context tests bound the preview. Neither near-by photographed colours nor
        // a plausible guess certify that this was the actual surface in the omitted frame.
        bool enough = local && local->boundaryObservedFraction >= missing::minimumSurroundingSupport;
        Json chk = {
            {"radius_degrees", hole.radiusDegrees}, {"rays", hole.pixels.size()}, {"eligible", enough}};
        if (local) {
            chk["boundary_observed_fraction"] = local->boundaryObservedFraction;
            chk["depth_degrees"] = local->maxMissingDepthDegrees;
        }
        auto chart = enough ? missing::makeComponentCompletionChart(hole, color, context) : std::nullopt;
        if (chart) {
            missing::compositeGap(
                hole, *chart,
                [&](const cv::Mat &img, const cv::Mat &observed) { return runtime.inpaint(img, ~observed); },
                lama);
            missing::compositeGap(
                hole, *chart,
                [](const cv::Mat &img, const cv::Mat &observed) {
                    cv::Mat r;
                    preview::opencv_port::inpaint(img, ~observed, r, 3., preview::opencv_port::INPAINT_TELEA);
                    return r;
                },
                telea);
        }
        checks.push_back(chk);
    }

    cv::Mat la;
    cv::extractChannel(lama, la, 3);
    const cv::Mat synthetic = reject & (la == 255);
    cv::Mat source = labels.clone();
    source.setTo(0, ~use);
    cv::Mat kind = cv::Mat::zeros(labels.size(), CV_8U);
    kind.setTo(1, alpha == 255);
    kind.setTo(2, use);
    kind.setTo(3, synthetic);
    const auto save = [&](const char *name, const cv::Mat &m) {
        auto path = out / name;
        if (!cv::imwrite(path.string(), m) || cv::norm(m, cv::imread(path.string(), -1), cv::NORM_INF) != 0.)
            throw std::runtime_error("Bad encoded image");
    };
    for (const auto &m : {lama, telea})
        if (cv::norm(m, partial, cv::NORM_INF, synthetic == 0) != 0.)
            throw std::runtime_error("Changed pixels outside intended area");
    save("preview.png", lama);
    save("telea.png", telea);
    save("partial.png", partial);
    save("synthetic-mask.png", synthetic);
    save("source-ids.png", source);
    save("provenance.png", kind);
    Json report = {{"matcher_sha256", matcher_hash},
                   {"photometric_checks", photometric},
                   {"raw_matching", raw},
                   {"status", "experimental_approximate_preview_not_verified"},
                   {"released_as_full_sphere", false},
                   {"strict_hash", rec.at("strict_sha256")},
                   {"donor_layer_hash", rec.at("image_sha256")},
                   {"donor_labels_hash", rec.at("labels_sha256")},
                   {"rejected_mask_hash", sha(out / "disagreement-mask.png")},
                   {"model_sha256", sha(model)},
                   {"checks", checks},
                   {"observed_native", cv::countNonZero(alpha == 255)},
                   {"photographed_plane_candidate", cv::countNonZero(use)},
                   {"synthetic", cv::countNonZero(synthetic)},
                   {"unknown", cv::countNonZero(la != 255)},
                   {"protected_rgba_changes", 0},
                   {"preview_sha256", sha(out / "preview.png")},
                   {"labels",
                    {{"0", "unknown"},
                     {"1", "observed in native export"},
                     {"2", "photographed donor, validated planar model but surface not certified"},
                     {"3", "synthetic, not observed"}}},
                   {"sources", rec.at("sources")}};
    for (const char *item : {"preview.png", "telea.png", "partial.png", "source-ids.png",
                             "synthetic-mask.png", "provenance.png", "disagreement-mask.png"})
        report["files"][item] = sha(out / item);
    write_report(out / "report.json", report);
}
} // namespace

void write_shifted_donor_review(const fs::path &native, const std::vector<RgbImage> &working,
                                std::span<const PlanarDonorView> views, const fs::path &matcher,
                                const fs::path &lama) {
    if (views.size() != working.size())
        throw std::runtime_error("Missing native working images");
    fs::path pending = native / "shifted-donor-review.pending", finished = native / "shifted-donor-review";
    if (fs::exists(finished) || !fs::create_directory(pending))
        throw std::runtime_error("Refusing to overwrite donor review");
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{pending};
    const auto matcher_hash = file_sha256(matcher);
    if (matcher_hash != "20b35e9d3c4e505ae718f25fc4a95a5ec666c001f18308e600a93d158b43b5a8")
        throw std::runtime_error("Expected the tested DISK + LightGlue v2 ONNX release");
    Json raw = Json::array(), checks = Json::array();
    std::vector<SeriesFitMatch> matches;
    for (std::size_t i = 0; i < views.size(); ++i) {
        if (views[i].model.optical_to_reference || !views[i].aperture_measured)
            continue;
        Json audit;
        auto found = learned_matches(matcher, working, views, i, audit);
        matches.insert(matches.end(), found.begin(), found.end());
        raw.push_back(std::move(audit));
    }
    cv::Mat risk;
    write_planar_donor_preview(
        pending, views, matches, native,
        [&](const cv::Mat &strict, const cv::Mat &donor, const cv::Mat &component, V direction) {
            if (risk.empty())
                risk = cv::Mat::zeros(strict.size(), CV_8U);
            mark_disagreement(strict, donor, component, direction, risk, checks);
        });
    const auto receipt = pending / "planar-donor-review.json";
    if (fs::exists(receipt)) {
        auto rec = Json::parse(std::ifstream(receipt));
        if (rec.at("candidate_pixels").get<int>() > 0) {
            // Multiple plane projections may conflict. Never flag or fill an unlabelled pixel.
            auto ids = cv::imread((pending / "planar-donor-labels.png").string(), cv::IMREAD_GRAYSCALE);
            risk.setTo(0, ids == 0);
            make_layers(native, pending, rec, risk, lama, matcher_hash, raw, checks);
        }
    }
    if (!fs::exists(pending / "report.json"))
        write_report(pending / "report.json", {{"status", "no_independently_supported_donor_layer"},
                                               {"released_as_full_sphere", false},
                                               {"strict_hash", file_sha256(native / "panorama.png")},
                                               {"matcher_sha256", matcher_hash},
                                               {"raw_matching", raw}});
    fs::rename(pending, finished);
}
} // namespace panorama::fisheye_cli
