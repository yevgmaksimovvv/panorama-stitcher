#include "pair_common.hpp"
#include "../fisheye_mixed_export.hpp"
#include "../fisheye_verification_error.hpp"
#include "panorama/detail/fisheye_pair_fit.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include "panorama/rotation_camera.hpp"
#include <fstream>
#include <iomanip>
#include <random>
#include <limits>
#include <set>
namespace panorama::fisheye_cli::profile_pair {
namespace {
Matrix proper(Matrix h) {
    cv::SVD svd{cv::Mat(h), cv::SVD::FULL_UV};
    cv::Mat u = svd.u.clone();
    if (cv::determinant(u * svd.vt) < 0)
        u.col(2) *= -1;
    return Matrix(cv::Mat(u * svd.vt));
}
Matrix rotate(V x) {
    cv::Mat r;
    cv::Rodrigues(x, r);
    return Matrix(r);
}
Matrix basis(V a, V b) {
    auto z = cv::normalize(a.cross(b)), y = z.cross(a);
    return {a[0], y[0], z[0], a[1], y[1], z[1], a[2], y[2], z[2]};
}
int part(cv::Point2d a, const Photo &v) {
    double side = std::min(v.source.native.width, v.source.native.height) / 8.;
    double x = std::fmod(a.x, side), y = std::fmod(a.y, side);
    if (std::min({x, y, side - x, side - y}) < .08 * side)
        return -1;
    return (int(a.x / side) + int(a.y / side)) % 2;
}
struct Partition {
    Matches train, held;
};
Partition partition(const Matches &matches, int fold, const std::array<Photo, 2> &photos) {
    Partition p;
    for (const auto &m : matches)
        if (part(m.a, photos[0]) == fold)
            p.train.push_back(m);
    const auto margin = std::min(photos[1].source.native.width, photos[1].source.native.height) / 160.;
    for (const auto &m : matches)
        if (part(m.a, photos[0]) == 1 - fold && std::ranges::none_of(p.train, [&](const auto &t) {
                auto delta = t.b - m.b;
                return delta.dot(delta) <= margin * margin;
            }))
            p.held.push_back(m);
    return p;
}
cv::Vec2d working_delta(cv::Point2d d, const ProfileExposure &s) {
    return {d.x * s.working.width / s.native.width, d.y * s.working.height / s.native.height};
}
cv::Vec4d residual(const NativeMatch &m, const PairFit &fit, const std::array<Photo, 2> &photos) {
    const auto &a = fit.lenses[0];
    const auto &b = fit.lenses[1];
    const auto forward = working_delta(b.sensor(fit.rotation * a.ray(m.a)) - m.b, photos[1].source);
    const auto reverse = working_delta(a.sensor(fit.rotation.t() * b.ray(m.b)) - m.a, photos[0].source);
    return {forward[0], forward[1], reverse[0], reverse[1]};
}
double worst_error(cv::Vec4d r) { return std::max(std::hypot(r[0], r[1]), std::hypot(r[2], r[3])); }
std::optional<Matrix> initial_rotation(const Matches &matches, const PairOptics &optics) {
    int n = int(matches.size());
    if (n < 3)
        return {};
    std::vector<V> a, b;
    for (auto &m : matches) {
        a.push_back(optics[0].ray(m.a));
        b.push_back(optics[1].ray(m.b));
    }
    Matrix best{};
    std::pair<int, double> strength{-1, 0.};
    const double threshold = std::cos(.7 * rad);
    auto test = [&](int i, int j) {
        auto x = a[i].dot(a[j]), y = b[i].dot(b[j]);
        if (std::abs(x) >= .992 || std::abs(y) >= 1. ||
            std::abs(std::acos(std::clamp(x, -1., 1.)) - std::acos(std::clamp(y, -1., 1.))) > 1.4 * rad)
            return;
        auto r = basis(b[i], b[j]) * basis(a[i], a[j]).t();
        int count = 0;
        double loss = 0.;
        for (int k = 0; k < n; ++k) {
            auto dot = (r * a[k]).dot(b[k]);
            if (dot >= threshold) {
                ++count;
                loss += 1. - dot;
            }
        }
        std::pair rank{count, -loss};
        if (rank > strength) {
            strength = rank;
            best = r;
        }
    };
    if (n < 245) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                test(i, j);
    } else {
        std::mt19937 gen(81471);
        std::uniform_int_distribution<int> pick(0, n - 1);
        for (int k = 0; k < 30000; ++k) {
            int i = pick(gen), j = pick(gen);
            test(i, j);
        }
    }
    if (strength.first < 3)
        return {};
    for (int pass = 0; pass < 5; ++pass) {
        Matrix h = Matrix::zeros();
        int count = 0;
        for (int k = 0; k < n; ++k)
            if ((best * a[k]).dot(b[k]) >= threshold) {
                h += b[k] * a[k].t();
                ++count;
            }
        if (count < 3)
            break;
        best = proper(h);
    }
    return best;
}
std::optional<PairFit> seed_rotation(const Matches &train, const std::array<Photo, 2> &photos) {
    std::optional<PairFit> best;
    std::pair<int, double> score{-1, 0.};
    for (auto a : photos[0].layouts)
        for (auto b : photos[1].layouts) {
            auto r = initial_rotation(train, {a, b});
            if (!r)
                continue;
            PairFit candidate{*r, {a, b}, 0};
            for (int pass = 0; pass < 4; ++pass) {
                Matrix h = Matrix::zeros();
                int count = 0;
                for (auto &m : train)
                    if (worst_error(residual(m, candidate, photos)) <= 3.) {
                        h += b.ray(m.b) * a.ray(m.a).t();
                        ++count;
                    }
                if (count < 3)
                    break;
                candidate.rotation = proper(h);
            }
            int good = 0;
            double loss = 0.;
            for (auto &m : train) {
                double e = worst_error(residual(m, candidate, photos));
                good += e <= 3.;
                loss += std::min(9., e * e);
            }
            if (std::pair{good, -loss} > score) {
                best = candidate;
                score = {good, -loss};
            }
        }
    return best;
}
using Params = cv::Vec<double, 6>;
PairFit unpack(const Params &p, const Matrix &initial, const std::array<Photo, 2> &photos,
               const PairOptics *fixed = nullptr) {
    PairFit result{rotate({.01 * p[0], .01 * p[1], .01 * p[2]}) * initial, {}, 0};
    if (fixed) {
        result.lenses = *fixed;
        return result;
    }
    for (int i = 0; i < 2; ++i) {
        auto a = photos[i].layouts[0], b = photos[i].layouts[1];
        double s = .01 * std::min(photos[i].source.native.width, photos[i].source.native.height);
        a.x = (a.x + b.x) * .5 + p[3] * s;
        a.y = (a.y + b.y) * .5 + p[4] * s;
        a.fx *= std::exp(.01 * p[5]);
        a.fy *= std::exp(.01 * p[5]);
        result.lenses[i] = a;
    }
    return result;
}
PairFit polish(const Matches &train, const Matrix &seed, const std::array<Photo, 2> &photos,
               const PairOptics *fixed = nullptr) {
    Params p = Params::all(0.);
    auto initial = unpack(p, seed, photos, fixed);
    Matches nearby;
    for (auto &m : train)
        if (worst_error(residual(m, initial, photos)) < 12)
            nearby.push_back(m);
    if (nearby.size() < 8)
        throw GeometryNotVerified("Profile pair: no initial patch support for optical refinement");
    auto cost = [&](Params values) {
        auto fit = unpack(values, seed, photos, fixed);
        double loss = 0.;
        for (auto &m : nearby) {
            auto e = residual(m, fit, photos);
            loss += 9. * std::log1p(e.dot(e) / 18.);
        }
        for (int j = 3; j < 6; ++j)
            loss += 2. * values[j] * values[j];
        return loss;
    };
    double lambda = .01, loss = cost(p);
    for (int it = 0; it < 24; ++it) {
        cv::Matx<double, 6, 6> H = cv::Matx<double, 6, 6>::zeros();
        Params g = Params::all(0.);
        auto current = unpack(p, seed, photos, fixed);
        std::array<PairFit, 6> probes;
        for (int j = 0; j < 6; ++j) {
            auto q = p;
            q[j] += 1.e-4;
            probes[j] = unpack(q, seed, photos, fixed);
        }
        for (const auto &m : nearby) {
            auto e = residual(m, current, photos);
            double weight = 1. / (1. + e.dot(e) / 18.);
            cv::Matx<double, 4, 6> J;
            for (int j = 0; j < 6; ++j) {
                auto col = (residual(m, probes[j], photos) - e) * 1.e4;
                for (int k = 0; k < 4; ++k)
                    J(k, j) = col[k];
            }
            H += weight * (J.t() * J);
            g += weight * (J.t() * e);
        }
        for (int j = 3; j < 6; ++j) {
            H(j, j) += 4.;
            g[j] += 4. * p[j];
        }
        for (int j = 0; j < 6; ++j)
            H(j, j) += lambda * std::max(H(j, j), 1.);
        Params step;
        if (!cv::solve(H, -g, step, cv::DECOMP_CHOLESKY))
            break;
        if (cv::norm(step) < 1.e-6)
            break;
        auto q = p + step;
        if (std::max({std::abs(q[3]), std::abs(q[4]), std::abs(q[5])}) <= 4) {
            double next = cost(q);
            if (next < loss) {
                p = q;
                loss = next;
                lambda = std::max(1e-8, lambda * .4);
                continue;
            }
        }
        lambda *= 5.;
    }
    auto r = unpack(p, seed, photos, fixed);
    r.cost = loss;
    return r;
}
struct Check {
    FisheyePairSupport support;
    std::size_t total;
    Json report() const {
        return {{"inliers", support.inliers},
                {"total", total},
                {"first_hull", support.first_hull_fraction},
                {"second_hull", support.second_hull_fraction},
                {"status", support.status}};
    }
};
Check check(const Matches &data, const PairFit &fit, const std::array<Photo, 2> &photos) {
    std::vector<PointPair> good;
    for (auto &m : data)
        if (worst_error(residual(m, fit, photos)) <= GeometryConfig{}.inlier_threshold)
            good.push_back({{m.a.x, m.a.y}, {m.b.x, m.b.y}});
    return {detail::measure_fisheye_pair_support(good, data.size(), photos[0].source.native,
                                                 photos[1].source.native),
            data.size()};
}
V in_reference(const PairFit &r, int camera, cv::Point2d uv) {
    auto a = r.lenses[camera].ray(uv);
    return camera ? r.rotation.t() * a : a;
}
struct Stability {
    std::array<Matrix, 2> gauge;
    std::array<double, 2> p90;
};
Stability compare(const PairFit &a, const PairFit &b, const std::array<Photo, 2> &photos) {
    Stability out;
    std::array<std::vector<std::pair<V, V>>, 2> samples;
    for (int i = 0; i < 2; ++i) {
        const auto &s = photos[i].source;
        const auto &disk = s.aperture;
        const double step = std::max(1., std::min(s.native.width, s.native.height) / 128.);
        Matrix covariance = Matrix::zeros();
        for (double y = step / 4; y < s.native.height; y += step)
            for (double x = step / 4; x < s.native.width; x += step) {
                if (!disk.contains_interpolation_taps({x, y}))
                    continue;
                auto u = in_reference(a, i, {x, y}), v = in_reference(b, i, {x, y});
                covariance += v * u.t();
                samples[i].emplace_back(u, v);
            }
        if (samples[i].size() < 8)
            throw GeometryNotVerified("Profile pair: insufficient optical samples to measure stability");
        out.gauge[i] = proper(covariance);
    }
    for (int i = 0; i < 2; ++i) {
        std::vector<double> errors;
        for (auto [u, v] : samples[i])
            errors.push_back(std::acos(std::clamp((out.gauge[1 - i] * u).dot(v), -1., 1.)) / rad);
        auto q = errors.begin() + std::size_t(std::ceil(.9 * errors.size())) - 1;
        std::nth_element(errors.begin(), q, errors.end());
        out.p90[i] = *q;
    }
    return out;
}
// Compare the spatial predictions, not just the two rotation matrices. A shifted
// principal point can trade off against rotation on a single textured patch.
cv::Mat stable_source_field(const PairFit &chosen, const std::vector<PairFit> &alternatives,
                            const std::array<Photo, 2> &photos, int width, Json &evidence) {
    std::array<std::vector<cv::Point2d>, 2> sites;
    for (int i = 0; i < 2; ++i) {
        const auto &s = photos[i].source;
        double step = std::max(1., std::min(s.native.width, s.native.height) / 128.);
        for (double y = step / 4; y < s.native.height; y += step)
            for (double x = step / 4; x < s.native.width; x += step)
                if (s.aperture.contains_interpolation_taps({x, y}))
                    sites[i].emplace_back(x, y);
    }
    std::vector<Matrix> gauges;
    for (const auto &model : alternatives) {
        Matrix combined = Matrix::zeros();
        for (int i = 0; i < 2; ++i) {
            Matrix covariance = Matrix::zeros();
            for (auto p : sites[i])
                covariance += in_reference(chosen, i, p) * in_reference(model, i, p).t();
            combined += covariance * (1. / sites[i].size());
        }
        gauges.push_back(proper(combined));
    }
    const double threshold = std::cos((720. / width) * rad);
    cv::Mat field = cv::Mat::zeros(width / 2, width, CV_8U);
    std::array<int, 4> count{};
    int nominal = 0, ambiguous = 0;
    std::array<std::vector<V>, 2> directions;
    for (auto &path : directions)
        path.reserve(alternatives.size() + 1);
    for (int y = 0; y < field.rows; ++y)
        for (int x = 0; x < width; ++x) {
            auto ray = equirectangular_direction({double(x), double(y)}, width, width / 2);
            V world(ray.x, ray.y, ray.z);
            int mask = 0;
            directions[0].clear();
            directions[1].clear();
            for (int i = 0; i < 2; ++i) {
                const auto cam = i ? chosen.rotation * world : world;
                const auto point = chosen.lenses[i].sensor(cam);
                const auto &src = photos[i].source;
                auto acquired = [&](cv::Point2d p) {
                    return p.x >= 0 && p.y >= 0 && p.x < src.native.width - 1. &&
                           p.y < src.native.height - 1. &&
                           src.aperture.contains_interpolation_taps({p.x, p.y});
                };
                if (!acquired(point))
                    continue;
                mask |= 1 << i;
                directions[i].push_back(world);
                for (std::size_t j = 0; j < alternatives.size(); ++j) {
                    auto &alt = alternatives[j];
                    auto local = gauges[j].t() * world;
                    if (i)
                        local = alt.rotation * local;
                    const auto back = gauges[j] * in_reference(alt, i, point);
                    if (!acquired(alt.lenses[i].sensor(local)) ||
                        std::ranges::any_of(directions[i], [&](V r) { return r.dot(back) < threshold; })) {
                        mask &= ~(1 << i);
                        break;
                    }
                    directions[i].push_back(back);
                }
            }
            nominal += (!directions[0].empty() || !directions[1].empty());
            if (mask == 3)
                for (std::size_t i = 0; i < directions[0].size(); ++i)
                    if (directions[0][i].dot(directions[1][i]) < threshold) {
                        mask = 0;
                        ++ambiguous;
                        break;
                    }
            field.at<uchar>(y, x) = static_cast<uchar>(mask);
            ++count[mask];
        }
    evidence = {{"encoding", "bit 0 = source 0, bit 1 = source 1"},
                {"neither", count[0]},
                {"only_first", count[1]},
                {"only_second", count[2]},
                {"both", count[3]},
                {"nominal_before_stability", nominal},
                {"relative_conflicts", ambiguous},
                {"compared_fits", alternatives.size()},
                {"maximum_pairwise_difference_deg", 720. / width},
                {"gauge", "one proper rotation per model, equally weighted optical grids of both cameras"},
                {"scope", "survivor-model agreement, not a proof of absolute attitude or that an unconfirmed "
                          "ray was never photographed"}};
    return field;
}

void save(const fs::path &path, const Json &value) {
    std::ofstream out(path);
    out << value.dump(2) << '\n';
    out.close();
    if (!out)
        throw std::runtime_error("Cannot record pair evidence");
}
} // namespace
} // namespace panorama::fisheye_cli::profile_pair

namespace panorama::fisheye_cli {
bool profile_full_raster_supported(const std::filesystem::path &result) {
    const auto report = nlohmann::json::parse(std::ifstream(result / "export-report.json"));
    if (!report.contains("geometry_review") || !report.contains("horizon") ||
        !report.at("horizon").is_object())
        return false;
    const auto &g = report.at("geometry_review");
    return g.value("aligned", 0) > 0 && g.value("displaced", -1) == 0 && g.value("unmeasured", -1) == 0 &&
           report.value("colour_conflicts", -1) == 0 &&
           report.at("horizon").value("status", std::string{}) == "measured";
}
ProfilePairSolution recover_calibrated_pair(const PairProfileRequest &request,
                                            const std::array<ProfileExposure, 2> &exposures,
                                            const std::filesystem::path &logs, std::size_t width) {
    using namespace profile_pair;
    auto d = logs / "profile-pair";
    if (!fs::create_directory(d))
        throw std::runtime_error("Profile pair evidence already exists");
    Json ledger = {{"schema", "survivor-calibrated-pair-v1"},
                   {"up", "first camera optical frame, not verified gravity"},
                   {"folds", Json::array()}};
    try {
        if (file_sha256(request.matcher) !=
            "20b35e9d3c4e505ae718f25fc4a95a5ec666c001f18308e600a93d158b43b5a8")
            throw std::runtime_error("Expected the tested DISK + LightGlue v2 ONNX graph");
        ledger["matcher_sha256"] = file_sha256(request.matcher);
        auto photos = read_profile_pair(request, exposures, ledger);
        const auto coarse = initial_matches(photos);
        ledger["distinct_coarse_points"] = coarse.size();
        std::array<PairFit, 2> fits;
        std::array<Partition, 2> groups;
        std::array<Matches, 2> proposed;
        for (int i = 0; i < 2; ++i) {
            auto initial = partition(coarse, i, photos);
            auto seed = seed_rotation(initial.train, photos);
            if (!seed)
                throw GeometryNotVerified("Profile pair: independent camera charts did not seed a rotation");
            Json charts;
            proposed[i] = rectified_matches(request.matcher, photos, *seed, charts);
            groups[i] = partition(proposed[i], i, photos);
            fits[i] = polish(groups[i].train, seed->rotation, photos);
            auto train = check(groups[i].train, fits[i], photos),
                 held = check(groups[i].held, fits[i], photos);
            ledger["folds"].push_back(
                {{"seed_train", initial.train.size()},
                 {"charts", charts},
                 {"distinct_rectified", proposed[i].size()},
                 {"train", train.report()},
                 {"held", held.report()},
                 {"rotation", std::vector<double>(fits[i].rotation.val, fits[i].rotation.val + 9)},
                 {"optics", {describe(fits[i].lenses[0]), describe(fits[i].lenses[1])}}});
        }
        for (auto &f : ledger.at("folds"))
            if (f.at("train").at("status") != "supported" || f.at("held").at("status") != "supported")
                throw GeometryNotVerified(
                    "Profile pair: matching is not supported on independent spatial groups");
        const auto stability = compare(fits[0], fits[1], photos);
        ledger["peer_anchored_p90_deg"] = stability.p90;
        ledger["limit_deg"] = 720. / width;
        if (std::max(stability.p90[0], stability.p90[1]) > 720. / width)
            throw GeometryNotVerified(
                "Profile pair: supported local matches allow incompatible camera projections elsewhere");
        auto fit = fits[0];
        fit.rotation = proper(fits[0].rotation + fits[1].rotation);
        for (int f = 0; f < 2; ++f) {
            auto &a = fit.lenses[f];
            const auto &b = fits[1].lenses[f];
            a.x = (a.x + b.x) * .5;
            a.y = (a.y + b.y) * .5;
            a.fx = (a.fx + b.fx) * .5;
            a.fy = (a.fy + b.fy) * .5;
        }
        ProfilePairSolution result;
        std::vector<PairFit> plausible{fits[0], fits[1]};
        ledger["competing_layouts"] = Json::array();
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                PairOptics fixed{photos[0].layouts[i], photos[1].layouts[j]};
                Json checked = {{"layout", {i, j}}, {"folds", Json::array()}};
                std::vector<PairFit> hypotheses;
                for (int f = 0; f < 2; ++f) {
                    try {
                        const auto alternative = polish(groups[f].train, fits[f].rotation, photos, &fixed);
                        const auto tr = check(groups[f].train, alternative, photos),
                                   te = check(groups[f].held, alternative, photos);
                        checked["folds"].push_back(
                            {{"rotation",
                              std::vector<double>(alternative.rotation.val, alternative.rotation.val + 9)},
                             {"train", tr.report()},
                             {"held", te.report()}});
                        // A small hull cannot prove a whole-sensor solution, but is not evidence that
                        // this layout is false. Keep locally supported competitors in the uncertainty test.
                        auto local = [](const Check &c) {
                            return c.support.inliers >= GeometryConfig{}.minimum_inliers &&
                                   c.support.inliers >= GeometryConfig{}.minimum_inlier_ratio * c.total;
                        };
                        if (local(tr) && local(te))
                            hypotheses.push_back(alternative);
                    } catch (const GeometryNotVerified &error) {
                        checked["folds"].push_back({{"reason", error.what()}});
                    }
                }
                checked["retained_as_uncertainty"] = hypotheses.size() == 2;
                if (hypotheses.size() == 2)
                    plausible.insert(plausible.end(), hypotheses.begin(), hypotheses.end());
                ledger["competing_layouts"].push_back(std::move(checked));
            }
        result.stable_sources =
            stable_source_field(fit, plausible, photos, int(width), ledger["stable_domain"]);
        if (!cv::imwrite((d / "stable-sources.png").string(), result.stable_sources))
            throw std::runtime_error("Cannot encode profile agreement mask");
        ledger["stable_domain"]["mask"] = "stable-sources.png";
        ledger["stable_domain"]["sha256"] = file_sha256(d / "stable-sources.png");
        if (!cv::countNonZero(result.stable_sources == 3))
            throw GeometryNotVerified("Profile pair: no independently stable shared spherical region");

        for (int i = 0; i < 2; ++i) {
            auto final = check(groups[i].held, fit, photos);
            ledger["folds"][i]["final_on_held"] = final.report();
            if (!final.support.accepted())
                throw GeometryNotVerified("Profile pair: sealed solution lost a held-out connection");
        }
        fs::create_directories(logs / "calibration");
        std::ofstream cams(logs / "calibration/cameras.csv");
        cams << std::setprecision(17)
             << "sensor,work_width,work_height,projection,focal,cubic_coefficient_per_rad2,shift_x,shift_y,"
                "located,r00,r01,r02,r10,r11,r12,r20,r21,r22,quintic_coefficient_per_rad4\n";
        for (int i = 0; i < 2; ++i) {
            const auto &v = photos[i].source;
            const auto &p = fit.lenses[i];
            double sx = double(v.working.width) / v.native.width,
                   sy = double(v.working.height) / v.native.height;
            const double side = std::min(v.working.width, v.working.height);
            const auto focal = (p.fx * sx + p.fy * sy) * .5 / side;
            Point2d shift{((p.x + .5) * sx - .5 * v.working.width) / side,
                          ((p.y + .5) * sy - .5 * v.working.height) / side};
            auto r = i ? fit.rotation.t() : Matrix::eye();
            Homography matrix;
            std::copy_n(r.val, 9, matrix.begin());
            result.geometry.cameras.push_back(
                {v.working, focal, p.k1, shift, matrix, FisheyeProjection::equidistant, p.k2});
            cams << i << ',' << v.working.width << ',' << v.working.height << ",equidistant," << focal << ','
                 << p.k1 << ',' << shift.x << ',' << shift.y << ",1";
            for (double x : matrix)
                cams << ',' << x;
            cams << ',' << p.k2 << '\n';
        }
        cams.close();
        if (!cams)
            throw std::runtime_error("Cannot seal calibrated pair camera ledger");
        std::ofstream edges(logs / "calibration/heldout-edges.csv"), points(logs / "calibration/heldout.csv");
        edges << "from,to,heldout,inliers,first_hull,second_hull,status\n";
        points << "source,target,x0,y0,x1,y1,error\n";
        // Keep both spatial controls in the profile ledger; this legacy-format row reports the first actual
        // disjoint test.
        auto first = check(groups[0].held, fit, photos);
        edges << "0,1," << first.total << ',' << first.support.inliers << ','
              << first.support.first_hull_fraction << ',' << first.support.second_hull_fraction
              << ",supported\n";
        auto convert = [&](int i, cv::Point2d p) {
            auto &v = exposures[i];
            return Point2d{(p.x + .5) * v.working.width / v.native.width - .5,
                           (p.y + .5) * v.working.height / v.native.height - .5};
        };
        for (auto &m : groups[0].held) {
            auto a = convert(0, m.a), b = convert(1, m.b);
            points << std::setprecision(17) << "0,1," << a.x << ',' << a.y << ',' << b.x << ',' << b.y << ','
                   << worst_error(residual(m, fit, photos)) << '\n';
        }
        // No virtual-chart duplicate can become a second original feature in a later stage.
        std::set<std::tuple<int, int, int, int>> bins;
        for (auto &set : proposed)
            for (auto &m : set) {
                auto a = convert(0, m.a), b = convert(1, m.b);
                if (bins.emplace(int(a.x / 3), int(a.y / 3), int(b.x / 3), int(b.y / 3)).second)
                    result.matches.push_back({0, 1, {a, b}, 1.});
            }
        edges.close();
        points.close();
        if (!edges || !points)
            throw std::runtime_error("Cannot store pose evidence");
        ledger["status"] = "relative_rotation_supported_partial_only";
        ledger["scope"] =
            "Acquired pixels under the estimated camera model, not an absolute pose or a complete sphere";
        save(d / "report.json", ledger);
        return result;
    } catch (const GeometryNotVerified &e) {
        ledger["status"] = "pose_not_confirmed";
        ledger["reason"] = e.what();
        save(d / "report.json", ledger);
        throw;
    } catch (const std::exception &e) {
        ledger["status"] = "profile_processing_failed";
        ledger["reason"] = e.what();
        save(d / "report.json", ledger);
        throw;
    }
}
} // namespace panorama::fisheye_cli
