#include "planar_donor.hpp"
#include "../fisheye_mixed_export.hpp"
#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"
#include "panorama/rotation_camera.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <numbers>
#include <set>

namespace panorama::fisheye_cli {
namespace fs = std::filesystem;
using Json = nlohmann::json;

void write_outer_signal_evidence(const fs::path &result, std::span<const PlanarDonorView> views) {
    if (views.size() < 2)
        return;
    const auto dimensions = cv::Size(views[0].aperture.width, views[0].aperture.height);
    std::set<std::string> files;
    for (const auto &v : views) {
        if (!v.model.optical_to_reference || !v.aperture_measured || !v.aperture.circle ||
            v.model.projection != FisheyeProjection::equidistant ||
            cv::Size(v.aperture.width, v.aperture.height) != dimensions || !files.insert(v.sha256).second)
            return;
    }
    const auto diagnosisPath = result / "coverage-diagnosis.png", imagePath = result / "panorama.png";
    auto diag = cv::imread(diagnosisPath.string(), cv::IMREAD_COLOR);
    if (diag.empty())
        throw std::runtime_error("Missing native aperture diagnosis");
    cv::Mat pending;
    cv::inRange(diag, cv::Scalar(0, 161, 235), cv::Scalar(0, 161, 235), pending);
    std::vector<cv::Point> queries;
    cv::findNonZero(pending, queries);
    if (queries.empty())
        return;
    cv::Mat possible = cv::Mat::zeros(dimensions, CV_8U);
    std::vector<double> guards;
    Json sources = Json::array();
    for (const auto &v : views) {
        if (file_sha256(v.original) != v.sha256)
            throw std::runtime_error("Source changed during optical audit");
        auto rgb = read_rgb8(v.original, maximum_resampling_source_pixels);
        const auto aperture = measure_fisheye_aperture(rgb, true, true);
        if (rgb.width != v.aperture.width || rgb.height != v.aperture.height)
            throw std::runtime_error("Source dimensions changed");
        if (!aperture.aperture || !aperture.heldout_inliers)
            return;
        const auto disk = *aperture.aperture;
        if (disk.measured_radius != v.aperture.circle->measured_radius ||
            disk.centre.x != v.aperture.circle->centre.x || disk.centre.y != v.aperture.circle->centre.y ||
            disk.usable_radius != v.aperture.circle->usable_radius)
            return;
        const double guard = std::max(aperture.step, disk.measured_radius - disk.usable_radius);
        guards.push_back(guard);
        for (int y = 0; y < dimensions.height; ++y)
            for (int x = 0; x < dimensions.width; ++x) {
                auto px = rgb.pixels.data() + 3 * (std::size_t(y) * rgb.width + x);
                if (std::hypot(x - disk.centre.x, y - disk.centre.y) <= disk.measured_radius ||
                    std::max({px[0], px[1], px[2]}) >
                        fisheye_rim_black_level_limit + aperture.border_black_level)
                    possible.at<uchar>(y, x) = 255;
            }
        sources.push_back({{"original", v.original.string()},
                           {"sha256", v.sha256},
                           {"native_guard_pixels", guard},
                           {"border_code", aperture.border_black_level},
                           {"heldout_radial_inliers", aperture.heldout_inliers}});
    }
    cv::Mat black = ~possible, labels;
    const auto regions = cv::connectedComponents(black, labels);
    std::vector<bool> boundary(regions);
    for (int y = 0; y < black.rows; ++y) {
        boundary[labels.at<int>(y, 0)] = true;
        boundary[labels.at<int>(y, black.cols - 1)] = true;
    }
    for (int x = 0; x < black.cols; ++x) {
        boundary[labels.at<int>(0, x)] = true;
        boundary[labels.at<int>(black.rows - 1, x)] = true;
    }
    boundary[0] = false;
    for (int i = 0; i < black.rows * black.cols; ++i)
        black.data[i] = boundary[labels.ptr<int>()[i]] ? 255 : 0;
    cv::Mat distance;
    cv::distanceTransform(black, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    cv::Mat clearance(diag.size(), CV_32F, cv::Scalar(std::numeric_limits<float>::max()));
    for (std::size_t id = 0; id < views.size(); ++id) {
        const auto &model = views[id].model;
        auto sensor = model.sensor();
        const auto inv = cv::Matx33d(model.optical_to_reference->data()).t();
        for (auto p : queries) {
            auto v = equirectangular_direction({double(p.x), double(p.y)}, diag.cols, diag.rows);
            auto cam = inv * cv::Vec3d(v.x, v.y, v.z);
            auto xy = sensor.model_coordinate({cam[0], cam[1], cam[2]});
            if (!xy)
                continue;
            double x = (xy->x + .5) * dimensions.width / model.working.width - .5;
            double y = (xy->y + .5) * dimensions.height / model.working.height - .5;
            const double bx = std::clamp(x, 0., double(dimensions.width - 1)),
                         by = std::clamp(y, 0., double(dimensions.height - 1));
            const int cx = cvRound(bx), cy = cvRound(by);
            // Projection to a convex rectangle gives a lower bound even for a
            // nominal point just outside the cropped JPEG. Protect all four taps.
            const auto inner =
                std::max(0., double(distance.at<float>(cy, cx)) - std::hypot(cx - bx, cy - by));
            const auto d = std::hypot(std::hypot(x - bx, y - by), inner) - std::numbers::sqrt2;
            auto &at = clearance.at<float>(p);
            at = std::min(at, float(d / guards[id]));
        }
    }
    const cv::Mat strong = pending & (clearance > 1.f) & (clearance < std::numeric_limits<float>::max());
    const auto mask = result / "outer-signal-exclusion.png";
    if (!cv::imwrite(mask.string(), strong))
        throw std::runtime_error("Cannot encode exterior mask");
    Json rec = {{"scope", "conditional_on_fitted_cameras_not_a_calibration_guarantee"},
                {"strict_sha256", file_sha256(imagePath)},
                {"diagnosis_sha256", file_sha256(diagnosisPath)},
                {"mask", mask.filename().string()},
                {"mask_sha256", file_sha256(mask)},
                {"guarded_pixels", cv::countNonZero(strong)},
                {"examined_aperture_unknown", queries.size()},
                {"sources", sources},
                {"rule", "All fitted source projections beyond every recorded signal and measured disk on "
                         "the common sensor grid, outside the union by at least the source's measured "
                         "optical guard. Dark objects inside a disk are not excluded."}};
    std::ofstream out(result / "outer-signal-evidence.json");
    out << rec.dump(2) << '\n';
    out.close();
    if (!out)
        throw std::runtime_error("Cannot seal exterior evidence");
}
} // namespace panorama::fisheye_cli
