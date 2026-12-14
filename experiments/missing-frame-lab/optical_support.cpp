#include "optical_support.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace missing {
namespace {
using Circle = panorama::CircularFisheyeAperture;
using Json = nlohmann::json;

Circle rescale(const Aperture& sensor, cv::Size size) {
    const auto& circle = *sensor.circle;
    const double scaleX = double(size.width) / sensor.width;
    const double scaleY = double(size.height) / sensor.height;
    const double scale = std::min(scaleX, scaleY);
    return {{(circle.centre.x + .5) * scaleX - .5, (circle.centre.y + .5) * scaleY - .5},
            circle.measured_radius * scale, circle.usable_radius * scale};
}

double median(std::vector<double>& values) {
    std::ranges::sort(values);
    return .5 * (values[values.size()/2] + values[(values.size()-1)/2]);
}
}

std::optional<Aperture> measureSupport(const cv::Mat& bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    const auto width = std::size_t(rgb.cols);
    const auto height = std::size_t(rgb.rows);
    const panorama::RgbImage pixels{width,height,{rgb.data,rgb.data + 3*width*height}};
    const auto review = panorama::measure_fisheye_aperture(pixels, true, true);
    if (!review.aperture && !review.rectangular_corners) return {};
    return Aperture{width,height,review.aperture};
}

std::optional<Aperture> inferSupport(cv::Size size, std::span<const Aperture> sensors) {
    if (sensors.empty()) return {};
    std::vector<Circle> circles;
    const double aspect = double(size.width) / size.height;
    for (const auto& sensor : sensors) {
        if (std::abs(double(sensor.width) / sensor.height - aspect) > .005) return {};
        if (sensor.circle) circles.push_back(rescale(sensor,size));
    }
    Aperture result{std::size_t(size.width),std::size_t(size.height),{}};
    if (circles.empty()) return result;
    std::vector<double> xs, ys;
    for (const auto& circle : circles) {
        xs.push_back(circle.centre.x);
        ys.push_back(circle.centre.y);
    }
    const panorama::Point2d center{median(xs),median(ys)};
    Circle intersection{center,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity()};
    for (const auto& circle : circles) {
        const auto displacement=std::hypot(circle.centre.x-center.x,circle.centre.y-center.y);
        intersection.measured_radius=std::min(intersection.measured_radius,circle.measured_radius-displacement);
        intersection.usable_radius=std::min(intersection.usable_radius,circle.usable_radius-displacement);
    }
    if (intersection.usable_radius <= 1.) return {};
    result.circle=intersection;
    return result;
}

Json supportEvidence(const Aperture& support) {
    Json circle=nullptr;
    if (support.circle)
        circle={{"x",support.circle->centre.x},{"y",support.circle->centre.y},
                {"measured_radius",support.circle->measured_radius},{"usable_radius",support.circle->usable_radius}};
    return {{"width",support.width},{"height",support.height},{"circle",circle}};
}

Aperture readSupport(const Json& evidence) {
    Aperture support{evidence.at("width").get<std::size_t>(),evidence.at("height").get<std::size_t>(),{}};
    const auto& circle=evidence.at("circle");
    if (!circle.is_null())
        support.circle=Circle{{circle.at("x").get<double>(),circle.at("y").get<double>()},
            circle.at("measured_radius").get<double>(),circle.at("usable_radius").get<double>()};
    return support;
}
} // namespace missing
