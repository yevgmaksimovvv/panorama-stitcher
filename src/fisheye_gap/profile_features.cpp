#include "pair_common.hpp"
#include "shifted_lightglue.hpp"
#include "features.hpp"
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <map>
#include <numeric>
namespace panorama::fisheye_cli::profile_pair {
namespace {
constexpr int side = 640;
struct Pair {
    cv::Point2f a, b;
    double score;
};
struct Lens {
    cv::Mat bgr;
    Optics optics;
    CircularFisheyeAperture aperture;
    Matrix fromWorld;
    cv::Point2d sensor(V w) const { return optics.sensor(fromWorld * w); }
    bool supports(cv::Point2d p) const {
        return p.x >= 1 && p.y >= 1 && p.x < bgr.cols - 2 && p.y < bgr.rows - 2 &&
               std::hypot(p.x - aperture.centre.x, p.y - aperture.centre.y) < aperture.usable_radius - 2.;
    }
};
struct Feature {
    cv::Point2f sensor;
};
struct Set {
    std::vector<Feature> feat;
    cv::Mat desc;
};
Set features(const Photo &photo) {
    const auto &model = photo.layouts.front();
    // Decode luma directly, as for the original rotation feature path.
    const auto image =
        cv::imread(photo.source.original.string(), cv::IMREAD_GRAYSCALE | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.size() != photo.bgr.size())
        throw std::runtime_error("Mismatched luma and colour source");
    const auto &disk = photo.source.aperture;
    const auto guard = disk.usable_radius;
    constexpr int n = 512;
    const double cx = (n - 1) * .5, focal = cx / std::tan(40 * rad);
    auto normalize = cv::createCLAHE();
    std::vector<std::pair<double, double>> directions{{0, 0}};
    for (double tilt : {45., 80.})
        for (int az = 0; az < 360; az += 45)
            directions.emplace_back(tilt, az);
    Set out;
    for (auto [tilt, az] : directions) {
        V f(std::sin(tilt * rad) * std::cos(az * rad), std::sin(tilt * rad) * std::sin(az * rad),
            std::cos(tilt * rad));
        V u = cv::normalize(V(0, 1, 0).cross(f)), v = f.cross(u);
        auto coords = [&](cv::Point2d p) {
            return model.sensor(f + u * ((p.x - cx) / focal) + v * ((p.y - cx) / focal));
        };
        cv::Mat grid(n, n, CV_32FC2), valid(n, n, CV_8U), chart;
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                auto p = coords({double(x), double(y)});
                grid.at<cv::Vec2f>(y, x) = {float(p.x), float(p.y)};
                valid.at<uchar>(y, x) =
                    (p.x >= 1 && p.y >= 1 && p.x < image.cols - 2 && p.y < image.rows - 2 &&
                     std::hypot(p.x - disk.centre.x, p.y - disk.centre.y) < guard - 2)
                        ? 255
                        : 0;
            }
        cv::remap(image, chart, grid, {}, cv::INTER_LINEAR);
        cv::Mat gray, dist;
        normalize->apply(chart, gray);
        cv::distanceTransform(valid, dist, cv::DIST_L2, 5);
        std::vector<cv::KeyPoint> keys;
        cv::Mat desc;
        panorama::vendor::opencv_features::detect_sift(gray, valid, 0, keys, desc);
        for (std::size_t z = 0; z < keys.size(); ++z) {
            auto k = keys[z];
            if (dist.at<float>(k.pt) < 3 * k.size ||
                std::min({k.pt.x, k.pt.y, float(n - 1) - k.pt.x, float(n - 1) - k.pt.y}) < 3 * k.size)
                continue;
            auto p = coords(k.pt);
            out.feat.push_back({cv::Point2f(p)});
            auto d = desc.row(int(z));
            cv::Mat a;
            cv::normalize(d, a, 1., 0., cv::NORM_L1);
            cv::sqrt(a, a);
            out.desc.push_back(a);
        }
    }
    return out;
}
struct Match {
    int src, peer;
    double ratio;
};
std::map<int, Match> search(const Set &a, const Set &b, float apart) {
    std::map<int, Match> out;
    if (a.desc.empty() || b.desc.rows < 12)
        return out;
    std::vector<std::vector<cv::DMatch>> raw;
    cv::FlannBasedMatcher(cv::makePtr<cv::flann::KDTreeIndexParams>(4),
                          cv::makePtr<cv::flann::SearchParams>(96))
        .knnMatch(a.desc, b.desc, raw, 12);
    for (const auto &neighbours : raw) {
        if (neighbours.empty())
            continue;
        const auto best = neighbours.front();
        for (const auto &other : neighbours) {
            if (cv::norm(b.feat[other.trainIdx].sensor - b.feat[best.trainIdx].sensor) < apart)
                continue;
            if (best.distance < .8 * other.distance)
                out[best.queryIdx] = {best.queryIdx, best.trainIdx, best.distance / other.distance};
            break;
        }
    }
    return out;
}
struct Basis {
    V f, u, v;
    double scale;
    explicit Basis(V d, double fov)
        : f(d), u(V(0, 1, 0).cross(d)), scale(2. * std::tan(fov * .5 * rad) / side) {
        if (cv::norm(u) < .01)
            u = {1, 0, 0};
        u = cv::normalize(u);
        v = f.cross(u);
    }
    V lift(cv::Point2d p) const {
        return f + u * ((p.x + .5 - side * .5) * scale) + v * ((p.y + .5 - side * .5) * scale);
    }
};

} // namespace
Matches initial_matches(const std::array<Photo, 2> &photos) {
    auto a = features(photos[0]), b = features(photos[1]);
    double c1 = photos[0].source.aperture.usable_radius, c2 = photos[1].source.aperture.usable_radius;
    const double g1 = c1 / 160., g2 = c2 / 160.;
    auto ab = search(a, b, 2 * g2), ba = search(b, a, 2 * g1);
    std::vector<Match> pool;
    for (auto [id, m] : ab) {
        auto i = ba.find(m.peer);
        if (i != ba.end() && cv::norm(a.feat[id].sensor - a.feat[i->second.peer].sensor) < g1)
            pool.push_back(m);
    }
    std::ranges::sort(pool, {}, &Match::ratio);
    std::set<std::pair<int, int>> ua, ub;
    Matches result;
    for (auto m : pool) {
        auto x = a.feat[m.src].sensor, y = b.feat[m.peer].sensor;
        auto i = std::pair{int(x.x / g1), int(x.y / g1)}, j = std::pair{int(y.x / g2), int(y.y / g2)};
        if (ua.contains(i) || ub.contains(j))
            continue;
        ua.insert(i);
        ub.insert(j);
        result.push_back({x, y, m.ratio});
    }
    return result;
}
Matches rectified_matches(const fs::path &weights, const std::array<Photo, 2> &photos, const PairFit &seed,
                          Json &audit) {
    std::array<Lens, 2> lenses;
    for (int i = 0; i < 2; ++i)
        lenses[i] = {photos[i].bgr, seed.lenses[i], photos[i].source.aperture,
                     i ? seed.rotation : Matrix::eye()};
    // Evenly distributed directions in predicted overlap; greedy angular covering avoids reading the same
    // texture dozens of times.
    std::vector<V> possible, centres;
    constexpr int count = 4096;
    for (int i = 0; i < count; ++i) {
        double y = 1. - (2. * i + 1) / count, phi = std::numbers::pi * (3. - std::sqrt(5.)) * i;
        V w(std::cos(phi) * std::sqrt(1 - y * y), y, std::sin(phi) * std::sqrt(1 - y * y));
        if (lenses[0].supports(lenses[0].sensor(w)) && lenses[1].supports(lenses[1].sensor(w)))
            possible.push_back(w);
    }
    if (possible.empty())
        return {};
    centres.push_back(possible[possible.size() / 2]);
    while (true) {
        double worst = 1.;
        V next{};
        for (auto w : possible) {
            double nearest = -2.;
            for (auto centre : centres)
                nearest = std::max(nearest, centre.dot(w));
            if (nearest < worst) {
                worst = nearest;
                next = w;
            }
        }
        if (worst >= std::cos(24 * rad))
            break;
        centres.push_back(next);
    }
    Matches classicPoints, learnedPoints;
    audit = Json::array();
    for (std::size_t chartId = 0; chartId < centres.size(); ++chartId) {
        Basis basis(centres[chartId], 70.);
        std::array<cv::Mat, 2> patches, safe, desc;
        std::array<std::vector<cv::KeyPoint>, 2> kp;
        for (int j = 0; j < 2; ++j) {
            cv::Mat grid(side, side, CV_32FC2), valid(side, side, CV_8U), dist;
            const auto &lens = lenses[j];
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x) {
                    auto p = lens.sensor(basis.lift({double(x), double(y)}));
                    grid.at<cv::Vec2f>(y, x) = {float(p.x), float(p.y)};
                    valid.at<uchar>(y, x) = lens.supports(p) ? 255 : 0;
                }
            cv::remap(lens.bgr, patches[j], grid, {}, cv::INTER_LINEAR);
            patches[j].setTo(cv::Scalar::all(0), ~valid);
            cv::distanceTransform(valid, dist, cv::DIST_L2, 5);
            safe[j] = dist > 8.f;
            panorama::vendor::opencv_features::detect_sift(patches[j], safe[j], 0, kp[j], desc[j]);
        }
        auto dump = [&](const std::vector<Pair> &matches, Matches &matchesOut) {
            int good = 0;
            for (auto &m : matches) {
                auto inside = [](const cv::Mat &mask, cv::Point2f p) {
                    return p.x >= 8 && p.y >= 8 && p.x < side - 8 && p.y < side - 8 &&
                           mask.at<uchar>(cvRound(p.y), cvRound(p.x));
                };
                if (!inside(safe[0], m.a) || !inside(safe[1], m.b))
                    continue;
                auto a = lenses[0].sensor(basis.lift(m.a)), b = lenses[1].sensor(basis.lift(m.b));
                matchesOut.push_back({a, b, m.score});
                ++good;
            }
            return good;
        };
        std::array<RgbImage, 2> tensors;
        for (int i = 0; i < 2; ++i) {
            cv::Mat rgb;
            cv::cvtColor(patches[i], rgb, cv::COLOR_BGR2RGB);
            tensors[i] = {side, side, std::vector<std::uint8_t>(rgb.data, rgb.data + 3 * side * side)};
        }
        std::vector<Pair> network;
        for (const auto &m : lightglue_reference::match(weights, tensors, 0, true)) {
            network.push_back({cv::Point2f(m.points.left.x, m.points.left.y),
                               cv::Point2f(m.points.right.x, m.points.right.y), m.weight});
        }
        int learned = dump(network, learnedPoints);
        std::vector<Pair> classic;
        if (desc[0].rows >= 2 && desc[1].rows >= 2) {
            auto nn = [&](int i) {
                std::vector<std::vector<cv::DMatch>> m;
                cv::BFMatcher().knnMatch(desc[i], desc[1 - i], m, 2);
                std::map<int, int> ok;
                for (auto &x : m)
                    if (x.size() == 2 && x[0].distance < .75 * x[1].distance)
                        ok[x[0].queryIdx] = x[0].trainIdx;
                return ok;
            };
            auto ab = nn(0), ba = nn(1);
            for (auto [i, j] : ab)
                if (ba.contains(j) && ba.at(j) == i)
                    classic.push_back({kp[0][i].pt, kp[1][j].pt, 1.});
        }
        int native = dump(classic, classicPoints);
        audit.push_back(
            {{"normal", {basis.f[0], basis.f[1], basis.f[2]}}, {"sift", native}, {"learned", learned}});
    }

    auto distinct = [&](Matches seq) {
        std::stable_sort(seq.begin(), seq.end(), [](auto &a, auto &b) { return a.score > b.score; });
        Matches out;
        std::array<std::set<std::pair<int, int>>, 2> used;
        auto bin = [&](int i, cv::Point2d p) {
            double cell = std::min(photos[i].bgr.cols, photos[i].bgr.rows) / 320.;
            return std::pair{int(p.x / cell), int(p.y / cell)};
        };
        for (const auto &m : seq) {
            auto a = bin(0, m.a), b = bin(1, m.b);
            if (used[0].contains(a) || used[1].contains(b))
                continue;
            used[0].insert(a);
            used[1].insert(b);
            out.push_back(m);
        }
        return out;
    };
    auto classic = distinct(std::move(classicPoints)), learned = distinct(std::move(learnedPoints));
    for (auto &c : classic)
        c.score = 2.;
    for (auto &c : learned)
        c.score = 1.;
    classic.insert(classic.end(), learned.begin(), learned.end());
    return distinct(std::move(classic));
}
} // namespace panorama::fisheye_cli::profile_pair
