#pragma once
#include "pair_api.hpp"
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <numbers>

namespace panorama::fisheye_cli::profile_pair {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using V = cv::Vec3d;
using Matrix = cv::Matx33d;
constexpr double rad = std::numbers::pi / 180.;
struct Optics {
    double x, y, fx, fy, k1, k2;
    cv::Point2d sensor(V d) const {
        const double s = std::hypot(d[0], d[1]), a = std::atan2(s, d[2]), t = a * a;
        const double f = s > 1e-12 ? a * (1 + t * (k1 + t * k2)) / s : 0.;
        return {x + fx * d[0] * f, y + fy * d[1] * f};
    }
    V ray(cv::Point2d pixel) const {
        auto x0 = (pixel.x - x) / fx, y0 = (pixel.y - y) / fy, r = std::hypot(x0, y0);
        if (r <= 1e-12)
            return {0., 0., 1.};
        double theta = r;
        for (int i = 0; i < 10; ++i) {
            const auto t = theta * theta;
            const auto change = (theta * (1 + t * (k1 + t * k2)) - r) / (1 + t * (3 * k1 + t * 5 * k2));
            theta -= change;
            if (std::abs(change) < 1e-12)
                break;
        }
        const auto scale = std::sin(theta) / r;
        return {x0 * scale, y0 * scale, std::cos(theta)};
    }
};
using PairOptics = std::array<Optics, 2>;
struct Photo {
    ProfileExposure source;
    std::array<Optics, 2> layouts;
    cv::Mat bgr;
};
struct NativeMatch {
    cv::Point2d a, b;
    double score = 0.;
};
using Matches = std::vector<NativeMatch>;
struct PairFit {
    Matrix rotation;
    PairOptics lenses;
    double cost;
};
Json describe(const Optics &p);
std::array<Photo, 2> read_profile_pair(const PairProfileRequest &request,
                                       const std::array<ProfileExposure, 2> &sources, Json &evidence);
Matches initial_matches(const std::array<Photo, 2> &images);
Matches rectified_matches(const fs::path &weights, const std::array<Photo, 2> &images, const PairFit &seed,
                          Json &evidence);
} // namespace panorama::fisheye_cli::profile_pair
