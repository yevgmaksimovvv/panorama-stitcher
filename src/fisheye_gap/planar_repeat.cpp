#include "planar_repeat.hpp"
#include "features.hpp"
#include "affine_ecc.hpp"
#include "vanishing.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <numbers>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <queue>
#include <stdexcept>
#include <vector>

namespace missing {
namespace {
using Ray = cv::Vec3d;
using Frame = cv::Matx33d;
using Json = nlohmann::json;
constexpr double pi = std::numbers::pi;
constexpr int chartSize = 256, atlasSize = 512;
constexpr double atlasFocal = 155.;
const double chartFocal = (chartSize * .5) / std::tan(55 * pi / 180.);
Frame rows(Ray x, Ray y, Ray z) { return {x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]}; }
Frame chartFrame(Ray center) {
    Ray right = Ray(0, 1, 0).cross(center);
    right = cv::norm(right) > 1e-8 ? cv::normalize(right) : Ray(1, 0, 0);
    return rows(right, center.cross(right), center);
}
Ray lift(cv::Point2d p, const Frame &frame, double focal, int size) {
    const double mid = (size - 1) * .5;
    return cv::normalize(frame.t() * Ray((p.x - mid) / focal, (p.y - mid) / focal, 1));
}
cv::Point spherePixel(Ray ray, cv::Size size) {
    int x = int((.5 + std::atan2(ray[0], ray[2]) / (2 * pi)) * size.width);
    int y = int((.5 + std::asin(std::clamp(ray[1], -1., 1.)) / pi) * size.height);
    return {x % size.width, std::clamp(y, 0, size.height - 1)};
}
Ray sphereRay(cv::Point p, cv::Size size) {
    const double y = ((p.x + .5) / size.width - .5) * 2 * pi, t = ((p.y + .5) / size.height - .5) * pi;
    return {std::sin(y) * std::cos(t), std::sin(t), std::cos(y) * std::cos(t)};
}
struct Tile {
    cv::Mat bgr, valid, region;
};
Tile view(const cv::Mat &rgba, const cv::Mat &valid, const cv::Mat &region, const Frame &frame, int size,
          double focal) {
    Tile out{cv::Mat::zeros(size, size, CV_8UC3), cv::Mat::zeros(size, size, CV_8U),
             cv::Mat::zeros(size, size, CV_8U)};
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            const auto p = spherePixel(lift({double(x), double(y)}, frame, focal, size), rgba.size());
            if (!region.empty())
                out.region.at<uchar>(y, x) = region.at<uchar>(p);
            if (!valid.at<uchar>(p))
                continue;
            out.valid.at<uchar>(y, x) = 255;
            const auto c = rgba.at<cv::Vec4b>(p);
            out.bgr.at<cv::Vec3b>(y, x) = {c[0], c[1], c[2]};
        }
    return out;
}
std::vector<Frame> planes(const Tile &t, const Frame &frame) {
    cv::Mat gray, dist;
    cv::cvtColor(t.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::distanceTransform(t.valid, dist, cv::DIST_L2, 5);
    std::vector<cv::Vec4f> segments, known;
    cv::createLineSegmentDetector(cv::LSD_REFINE_NONE)->detect(gray, segments);
    for (const auto &l : segments) {
        const cv::Point2d a(l[0], l[1]), b(l[2], l[3]);
        const auto length = cv::norm(b - a);
        if (length < 15)
            continue;
        bool ok = true;
        const int steps = int(length);
        for (int j = 0; j <= steps; ++j) {
            cv::Point p = a + (b - a) * (double(j) / steps);
            if (!cv::Rect(0, 0, gray.cols, gray.rows).contains(p) || dist.at<float>(p) < 2.) {
                ok = false;
                break;
            }
        }
        if (ok)
            known.push_back(l);
    }
    std::vector<Frame> result;
    const auto model =
        panorama::vendor::lu_vp::estimate(known, {(chartSize - 1) * .5, (chartSize - 1) * .5}, chartFocal);
    if (model) {
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 3; ++j) {
                if (model->supporting_lines[i] < 2 || model->supporting_lines[j] < 2)
                    continue;
                Ray h = model->axes[i], v = cv::normalize(model->axes[j] - h.dot(model->axes[j]) * h);
                if (std::abs(h[1]) > std::abs(v[1]))
                    std::swap(h, v);
                if (v[1] < 0.)
                    v = -v;
                Ray n = h.cross(v);
                if (n[2] < 0.) {
                    n = -n;
                    h = -h;
                }
                result.push_back(rows(h, v, n) * frame);
            }
    }
    // Fronto-parallel repeats remain possible without a Manhattan frame.
    result.push_back(frame);
    return result;
}
struct MatchPair {
    cv::Point2d target, source;
};
struct Reflection {
    cv::Point2d normal;
    double axisOffset;
    int cells;
    double correspondenceMedian;
    double heldError;
    cv::Point2d apply(cv::Point2d p) const { return p + normal * (2. * (axisOffset - normal.dot(p))); }
};
struct Features {
    std::vector<cv::KeyPoint> keys;
    cv::Mat descriptors;
};
Features detect(const cv::Mat &gray, const cv::Mat &mask) {
    Features f;
    panorama::vendor::opencv_features::detect_sift(gray, mask, 1200, f.keys, f.descriptors);
    return f;
}
double median(std::vector<double> vals) {
    std::ranges::sort(vals);
    return .5 * (vals[(vals.size() - 1) / 2] + vals[vals.size() / 2]);
}
std::vector<Reflection> repetitions(const Tile &tile) {
    cv::Mat gray, safe;
    cv::cvtColor(tile.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::erode(tile.valid, safe, cv::Mat::ones(9, 9, CV_8U));
    const auto original = detect(gray, safe);
    if (original.keys.size() < 4)
        return {};
    std::vector<Reflection> result;
    cv::Mat g, m;
    cv::flip(gray, g, 1);
    cv::flip(safe, m, 1);
    const auto peer = detect(g, m);
    if (peer.keys.size() < 4)
        return {};
    std::vector<std::vector<cv::DMatch>> matches;
    cv::BFMatcher(cv::NORM_L2).knnMatch(original.descriptors, peer.descriptors, matches, 4);
    using Grid = std::pair<int, int>;
    using Ballot = std::map<Grid, MatchPair>;
    std::map<Grid, Ballot> votes;
    for (const auto &group : matches)
        for (const auto &m : group) {
            if (m.distance > 260.f)
                continue;
            cv::Point2d a = original.keys[m.queryIdx].pt, b = peer.keys[m.trainIdx].pt;
            b.x = atlasSize - 1 - b.x;
            if (cv::norm(a - b) < 12.)
                continue;
            const cv::Point2d offset(b.x + a.x, b.y - a.y);
            votes[{cvRound(offset.x / 6.), cvRound(offset.y / 6.)}][{int(a.x / 12), int(a.y / 12)}] = {a, b};
        }
    std::vector<const Ballot *> ranked;
    for (const auto &[key, items] : votes)
        if (items.size() >= 3)
            ranked.push_back(&items);
    std::stable_sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a->size() > b->size(); });
    for (const auto *items : ranked) {
        // An affine glide can carry a row of shelves onto a different row. A genuine
        // planar mirror equals its inverse and every pair has the same perpendicular bisector.
        cv::Point2d center{};
        for (const auto &[cell, m] : *items)
            center += (m.target + m.source) * .5;
        center *= 1. / items->size();
        cv::Matx22d covariance = cv::Matx22d::zeros();
        std::vector<MatchPair> pairs;
        for (const auto &[cell, m] : *items) {
            pairs.push_back(m);
            auto q = (m.target + m.source) * .5 - center, d = m.source - m.target;
            cv::Vec2d v(q.x, q.y), w(d.x, d.y);
            covariance += 4. * (v * v.t()) - w * w.t();
        }
        cv::Vec2d e;
        cv::Matx22d eigenvectors;
        cv::eigen(covariance, e, eigenvectors);
        cv::Point2d n(eigenvectors(1, 0), eigenvectors(1, 1));
        if (n.x < 0)
            n = -n;
        std::vector<double> offsets;
        for (const auto &m : pairs)
            offsets.push_back(n.dot((m.target + m.source) * .5));
        Reflection fit{n, median(offsets), int(items->size()), 0., 0.};
        std::vector<double> errors;
        for (const auto &m : pairs)
            errors.push_back(cv::norm(fit.apply(m.target) - m.source));
        fit.correspondenceMedian = median(errors);
        if (fit.correspondenceMedian > 6.)
            continue;
        // Count a descriptor pair and its mirror counterpart only once for the support test.
        // A withheld pair did not help determine its own perpendicular bisector.
        std::vector<MatchPair> physical;
        for (const auto &m : pairs) {
            const auto near = [&](const MatchPair &q) {
                return (cv::norm(q.target - m.target) < 6. && cv::norm(q.source - m.source) < 6.) ||
                       (cv::norm(q.source - m.target) < 6. && cv::norm(q.target - m.source) < 6.);
            };
            if (!std::ranges::any_of(physical, near))
                physical.push_back(m);
        }
        // Fitting a line from one pair leaves no witness. Two can only check one
        // another, not provide a majority in the presence of a false match.
        if (physical.size() < 3)
            continue;
        std::vector<double> held;
        for (size_t j = 0; j < physical.size(); ++j) {
            const auto &m = physical[j];
            std::vector<double> errorsFromOthers;
            for (size_t k = 0; k < physical.size(); ++k)
                if (k != j) {
                    const auto &peer = physical[k];
                    const cv::Point2d u = (peer.source - peer.target) / cv::norm(peer.source - peer.target);
                    auto predicted = m.target + u * (2. * u.dot((peer.source + peer.target) * .5 - m.target));
                    errorsFromOthers.push_back(cv::norm(predicted - m.source));
                }
            held.push_back(median(errorsFromOthers));
        }
        fit.heldError = median(held);
        fit.cells = int(physical.size());
        if (fit.heldError > 6.)
            continue;

        const auto redundant = std::ranges::any_of(result, [&](const Reflection &old) {
            return cv::norm(old.apply({128, 128}) - fit.apply({128, 128})) < 8. &&
                   cv::norm(old.apply({384, 384}) - fit.apply({384, 384})) < 8.;
        });
        if (!redundant)
            result.push_back(fit);
        if (result.size() == 16)
            break;
    }
    return result;
}
struct Transform {
    Frame frame;
    Reflection shift;
    std::optional<cv::Point> source(Ray w, cv::Size size) const {
        const Ray q = frame * w;
        if (q[2] <= .12)
            return {};
        const double mid = (atlasSize - 1) * .5;
        double x = q[0] / q[2] * atlasFocal + mid, y = q[1] / q[2] * atlasFocal + mid;
        return spherePixel(lift(shift.apply({x, y}), frame, atlasFocal, atlasSize), size);
    }
};
// An involution alone is not evidence that the scene actually repeats. Test
// against displaced mirrors in the measured part of the rectified plane.
// All five hypotheses must use the exact same support. Require two disjoint
// groups of tiles to agree in both intensity and normalized correlation.
struct Moments {
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0, absolute = 0;
    int count = 0;
    void add(double a, double b) {
        x += a;
        y += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
        absolute += std::abs(a - b);
        ++count;
    }
    Moments excluding(const Moments &other) const {
        return {x - other.x,        y - other.y,   xx - other.xx,
                yy - other.yy,      xy - other.xy, absolute - other.absolute,
                count - other.count};
    }
    double correlation() const {
        const auto vx = xx * count - x * x, vy = yy * count - y * y;
        return vx > 0 && vy > 0 ? (xy * count - x * y) / std::sqrt(vx * vy) : 0.;
    }
};
Json inspectContext(const Tile &tile, const Reflection &fit) {
    cv::Mat gray, valid;
    cv::cvtColor(tile.bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    cv::GaussianBlur(gray, gray, {13, 13}, 2.);
    cv::erode(tile.valid, valid, cv::Mat::ones(13, 13, CV_8U));
    constexpr int block = atlasSize / 16;
    const auto normal = fit.normal;
    const cv::Point2d tangent(-normal.y, normal.x);
    const std::array<cv::Point2d, 5> shifts{
        {{}, normal * block, -normal * block, tangent * block, -tangent * block}};
    using Fold = std::array<Moments, 5>;
    std::array<Fold, 2> folds{};
    // A flat sky or repeated ornament can win by a fraction of a level in one
    // favourable tile. Remove each contributing block in turn, not each pixel.
    // Nearby pixels are correlated and are not independent witnesses.
    std::array<std::map<int, Fold>, 2> tiles;
    for (int y = 0; y < atlasSize; ++y)
        for (int x = 0; x < atlasSize; ++x) {
            const cv::Point2d pixel(x, y);
            if (!valid.at<uchar>(y, x) || normal.dot(pixel) - fit.axisOffset <= block)
                continue;
            const auto reflected = fit.apply(pixel);
            std::array<cv::Point, 5> samples;
            bool common = true;
            for (size_t i = 0; i < samples.size(); ++i) {
                samples[i] = reflected + shifts[i];
                if (!cv::Rect(0, 0, atlasSize, atlasSize).contains(samples[i]) ||
                    !valid.at<uchar>(samples[i])) {
                    common = false;
                    break;
                }
            }
            if (!common)
                continue;
            const int group = (x / block + y / block) % 2;
            auto &tileStats = tiles[group][(y / block) * (atlasSize / block) + x / block];
            for (size_t i = 0; i < samples.size(); ++i) {
                const auto a = gray.at<float>(y, x), b = gray.at<float>(samples[i]);
                folds[group][i].add(a, b);
                tileStats[i].add(a, b);
            }
        }
    bool supported = true;
    Json evidence = Json::array();
    for (size_t group = 0; group < folds.size(); ++group) {
        const auto &fold = folds[group];
        const int count = fold[0].count;
        double bestOther = -1., leastError = 255.;
        for (size_t i = 1; i < fold.size(); ++i) {
            bestOther = std::max(bestOther, fold[i].correlation());
            if (count)
                leastError = std::min(leastError, fold[i].absolute / count);
        }
        const double rho = fold[0].correlation();
        const double error = count ? fold[0].absolute / count : 255.;
        double minimumGain = leastError - error;
        double minimumCorrelationGain = rho - std::max(0., bestOther);
        int omittedCases = 0;
        for (const auto &[index, part] : tiles[group]) {
            const auto mirror = fold[0].excluding(part[0]);
            if (!mirror.count)
                continue;
            ++omittedCases;
            for (size_t i = 1; i < fold.size(); ++i) {
                const auto control = fold[i].excluding(part[i]);
                minimumGain = std::min(minimumGain, (control.absolute - mirror.absolute) / mirror.count);
                minimumCorrelationGain = std::min(minimumCorrelationGain,
                                                  mirror.correlation() - std::max(0., control.correlation()));
            }
        }
        const bool passes =
            count >= block * block && omittedCases >= 2 && minimumGain > 0. && minimumCorrelationGain > 0.;
        supported &= passes;
        evidence.push_back({{"samples", count},
                            {"mirror_correlation", rho},
                            {"strongest_control", bestOther},
                            {"mirror_luma_mae", error},
                            {"lowest_control_mae", leastError},
                            {"leave_one_tile_out_count", omittedCases},
                            {"minimum_luma_gain", minimumGain},
                            {"minimum_correlation_gain", minimumCorrelationGain},
                            {"supported", passes}});
    }
    return {{"supported", supported}, {"tile_size", block}, {"folds", evidence}};
}

struct Sample {
    Ray ray;
    cv::Vec3b lab;
    int sector;
};
struct Candidate {
    Transform transform;
    double score;
    std::array<double, 2> fold;
    std::array<int, 2> compared;
};
std::optional<Candidate> score(Transform tr, const std::vector<Sample> &boundary,
                               const std::vector<Ray> &interior, const cv::Mat &lab,
                               const cv::Mat &observed) {
    for (auto w : interior) {
        auto s = tr.source(w, lab.size());
        if (!s || !observed.at<uchar>(*s))
            return {};
    }
    std::array<double, 2> sum{};
    std::array<int, 2> measured{}, all{};
    for (const auto &p : boundary) {
        const int i = p.sector % 2;
        ++all[i];
        const auto s = tr.source(p.ray, lab.size());
        if (!s || !observed.at<uchar>(*s))
            continue;
        const auto c = lab.at<cv::Vec3b>(*s);
        double err = 0.;
        for (int ch = 0; ch < 3; ++ch)
            err += std::abs(int(p.lab[ch]) - int(c[ch]));
        sum[i] += std::min(err / 3, 90.);
        ++measured[i];
    }
    for (int i = 0; i < 2; ++i)
        if (all[i] < 12 || measured[i] < minimumSurroundingSupport * all[i])
            return {};
    const double total = (sum[0] + sum[1]) / (measured[0] + measured[1]) +
                         12. * (1. - double(measured[0] + measured[1]) / (all[0] + all[1]));
    for (int i = 0; i < 2; ++i)
        sum[i] = sum[i] / measured[i] + 12. * (1. - double(measured[i]) / all[i]);
    return Candidate{tr, total, sum, measured};
}
cv::Point neighbour(cv::Point q, cv::Size size);
#include "affine_repeat.inc"

Json propose(const cv::Mat &strict, const cv::Mat &lab, const cv::Mat &observed, cv::Mat &region,
             const SphereHole &hole, RepeatPreview &out, bool refine) {
    Json report = {{"rays", hole.pixels.size()}, {"radius_deg", hole.radiusDegrees}};
    auto refuse = [&](const char *reason) {
        report["status"] = reason;
        return report;
    };
    if (hole.radiusDegrees >= 55.)
        return refuse("region_extends_beyond_context_view");
    if (hole.radiusDegrees < supportedInteriorDepthDegrees)
        return refuse("below_structural_chart_scale");
    // A clipped silhouette is not a complete repeat. Require real support
    // around its perimeter, including across a periodic longitude seam.
    for (auto p : hole.pixels)
        region.at<uchar>(p) = 255;
    const auto frame = chartFrame(hole.direction);
    const auto chart = view(strict, observed, region, frame, chartSize, chartFocal);
    for (auto p : hole.pixels)
        region.at<uchar>(p) = 0;
    cv::Mat ring;
    cv::dilate(chart.region, ring, cv::Mat::ones(11, 11, CV_8U));
    ring &= ~chart.region;
    const auto ringSize = cv::countNonZero(ring);
    ring &= chart.valid;
    if (!ringSize || cv::countNonZero(ring) < minimumSurroundingSupport * ringSize)
        return refuse("incomplete_measured_border");
    std::vector<Sample> boundary;
    std::vector<Ray> interior;
    for (int y = 0; y < chartSize; ++y)
        for (int x = 0; x < chartSize; ++x) {
            if (!ring.at<uchar>(y, x) && !chart.region.at<uchar>(y, x))
                continue;
            const Ray w = lift({double(x), double(y)}, frame, chartFocal, chartSize);
            if (chart.region.at<uchar>(y, x)) {
                interior.push_back(w);
                continue;
            }
            const int sector =
                int((std::atan2(y - (chartSize - 1) * .5, x - (chartSize - 1) * .5) + pi) * 4 / pi) % 8;
            boundary.push_back({w, lab.at<cv::Vec3b>(spherePixel(w, strict.size())), sector});
        }
    if (interior.empty() || boundary.size() < 24)
        return refuse("insufficient_measured_boundary");
    std::vector<Candidate> options;
    auto frames = planes(chart, frame);
    size_t numShifts = 0;
    for (const auto &plane : frames) {
        const auto tile = view(strict, observed, {}, plane, atlasSize, atlasFocal);
        for (auto shift : repetitions(tile)) {
            ++numShifts;
            if (auto fit = score({plane, shift}, boundary, interior, lab, observed))
                options.push_back(*fit);
        }
    }
    report["plane_frames"] = frames.size();
    report["mode_count"] = numShifts;
    report["covered_hypotheses"] = options.size();
    std::stable_sort(options.begin(), options.end(),
                     [](const auto &a, const auto &b) { return a.score < b.score; });
    for (const auto &c : options) {
        std::vector<cv::Point> sources;
        sources.reserve(hole.pixels.size());
        bool supported = true;
        for (auto p : hole.pixels) {
            const auto mapped = c.transform.source(sphereRay(p, strict.size()), strict.size());
            if (!mapped || !observed.at<uchar>(*mapped) || strict.at<cv::Vec4b>(*mapped)[3] != 255) {
                supported = false;
                break;
            }
            sources.push_back(*mapped);
        }
        if (!supported)
            continue;
        report["other_pair_median_atlas_px"] = c.transform.shift.heldError;
        const auto evidence = inspectContext(
            view(strict, observed, {}, c.transform.frame, atlasSize, atlasFocal), c.transform.shift);
        report["context"] = evidence;
        if (!evidence.at("supported").get<bool>())
            return refuse("mirror_not_distinct_from_displaced_controls");
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto p = hole.pixels[i], s = sources[i];
            if (strict.at<cv::Vec4b>(p)[3] != 0)
                throw std::runtime_error("A structural analogy may not replace an observed ray");
            out.rgba.at<cv::Vec4b>(p) = strict.at<cv::Vec4b>(s);
            out.synthetic.at<uchar>(p) = 255;
            const unsigned v = 1u + unsigned(s.y) * unsigned(strict.cols) + unsigned(s.x);
            out.sourcePixels.at<cv::Vec3b>(p) = {uchar(v & 255), uchar((v >> 8) & 255),
                                                 uchar((v >> 16) & 255)};
        }
        if (refine) {
            try {
                report["affine"]=alignRepeat(strict,observed,region,hole,c.transform,out);
            } catch(const cv::Exception& e) {
                for (auto p:hole.pixels)region.at<uchar>(p)=0;
                report["affine"]={{"status","alignment_unavailable"},{"reason",e.what()},{"recommended",false}};
            }
        }
        report.update({{"status", "complete_synthetic_hypothesis"},
                       {"mirror_normal", {c.transform.shift.normal.x, c.transform.shift.normal.y}},
                       {"mirror_offset", c.transform.shift.axisOffset},
                       {"reflection", true},
                       {"descriptor_median_px", c.transform.shift.correspondenceMedian},
                       {"matched_descriptor_cells", c.transform.shift.cells},
                       {"measured_boundary_lab_l1", c.score},
                       {"alternating_boundary_sector_errors", c.fold},
                       {"boundary_sample_counts", c.compared},
                       {"rectified_world_axes",
                        std::vector<double>(c.transform.frame.val, c.transform.frame.val + 9)}});
        return report;
    }
    return refuse("no_repeat_maps_the_whole_hole_to_observed_pixels");
}
// Positions along the inner seam keep the previous prediction exactly.
// Longitude wraps and stepping through a pole turns the bearing by 180 degrees.
cv::Point neighbour(cv::Point q, cv::Size size) {
    if (q.y < 0 || q.y >= size.height) {
        q.y = q.y < 0 ? 0 : size.height - 1;
        q.x += size.width / 2;
    }
    q.x = (q.x + size.width) % size.width;
    return q;
}

cv::Mat influence(const cv::Mat &mask) {
    const auto size = mask.size();
    const double step = 180. / size.height;
    cv::Mat distance = cv::Mat::zeros(size, CV_32F);
    using Vertex = std::pair<float, int>;
    std::priority_queue<Vertex, std::vector<Vertex>, std::greater<Vertex>> visit;
    const std::array<cv::Point, 4> sides{{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const cv::Point p(x, y);
            if (!mask.at<uchar>(p))
                continue;
            const auto boundary = [&](cv::Point d) { return !mask.at<uchar>(neighbour(p + d, size)); };
            if (std::ranges::any_of(sides, boundary))
                visit.emplace(0, y * size.width + x);
            else
                distance.at<float>(p) = float(repeatBlendDegrees);
        }
    while (!visit.empty()) {
        const auto [v, id] = visit.top();
        visit.pop();
        const cv::Point p(id % size.width, id / size.width);
        if (distance.at<float>(p) < v)
            continue;
        for (int dy = -1; dy <= 1; ++dy) {
            const double cosLatitude = std::sin(pi * (p.y + .5 + .5 * dy) / size.height);
            for (int dx = -1; dx <= 1; ++dx) {
                const auto q = neighbour(p + cv::Point(dx, dy), size);
                const auto candidate = float(v + std::hypot(double(dy), dx * cosLatitude) * step);
                if (candidate < distance.at<float>(q)) {
                    distance.at<float>(q) = candidate;
                    visit.emplace(candidate, q.y * size.width + q.x);
                }
            }
        }
    }
    cv::Mat weights(size, CV_16U);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const double u = distance.at<float>(y, x) / repeatBlendDegrees;
            weights.at<uint16_t>(y, x) = cv::saturate_cast<uint16_t>(65535. * u * u * (3. - 2. * u));
        }
    return weights;
}
} // namespace

RepeatPreview proposePlanarRepeats(const cv::Mat &strict, const cv::Mat &observed, const cv::Mat &baseline,
                                   const std::vector<SphereHole> &holes, bool refine) {
    if (strict.empty() || strict.type() != CV_8UC4 || strict.cols != strict.rows * 2 ||
        strict.total() > 0xffffff || observed.type() != CV_8UC1 || observed.size() != strict.size() ||
        baseline.type() != strict.type() || baseline.size() != strict.size())
        throw std::invalid_argument("Invalid structural sphere grid");
    cv::Mat bgr, lab, alpha;
    cv::extractChannel(strict, alpha, 3);
    if (cv::countNonZero(observed & (alpha != 255)))
        throw std::invalid_argument("Structural analogy requires observed source pixels");
    cv::cvtColor(strict, bgr, cv::COLOR_BGRA2BGR);
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    cv::Mat region = cv::Mat::zeros(strict.size(), CV_8U);
    RepeatPreview out{
        strict.clone(), region.clone(), cv::Mat::zeros(strict.size(), CV_8UC3), {}, Json::array()};
    for (const auto &h : holes) {
        // Decline the entire component rather than mixing ambiguous coverage into a preview.
        if (std::ranges::any_of(h.pixels, [&](cv::Point p) {
                return !cv::Rect(0, 0, strict.cols, strict.rows).contains(p) || alpha.at<uchar>(p) != 0 ||
                       baseline.at<cv::Vec4b>(p)[3] != 255;
            })) {
            out.components.push_back(
                {{"status", "not_a_complete_unobserved_component"}, {"rays", h.pixels.size()}});
            continue;
        }
        out.components.push_back(propose(strict, lab, observed, region, h, out, refine));
    }
    if (!cv::countNonZero(out.synthetic))
        return out;
    out.weights = influence(out.synthetic);
    for (int y = 0; y < strict.rows; ++y)
        for (int x = 0; x < strict.cols; ++x) {
            if (!out.synthetic.at<uchar>(y, x))
                continue;
            auto &pixel = out.rgba.at<cv::Vec4b>(y, x);
            const auto prior = baseline.at<cv::Vec4b>(y, x);
            const unsigned w = out.weights.at<uint16_t>(y, x);
            const auto mix=[&](cv::Vec4b& result) {
                for(int ch=0;ch<3;++ch)
                    result[ch]=uchar(((65535-w)*prior[ch]+w*result[ch]+32767)/65535);
            };
            mix(pixel);
            if(!out.aligned.empty() && out.alignedMask.at<uchar>(y,x))
                mix(out.aligned.at<cv::Vec4b>(y,x));
        }
    return out;
}
} // namespace missing
