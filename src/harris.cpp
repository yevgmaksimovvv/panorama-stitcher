#include "local_maxima.hpp"
#include "panorama/detail/oriented_harris.hpp"
#include "panorama/filters.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

namespace panorama {
std::array<const FloatImage *, 5> harris_fields(const HarrisMaps &maps) {
    return {&maps.smoothed, &maps.tensor_xx, &maps.tensor_xy, &maps.tensor_yy, &maps.response};
}
void validate_harris_config(const HarrisConfig &c) {
    if (!std::isfinite(c.pre_sigma) || c.pre_sigma < 0 || c.pre_sigma > 8 || (c.pre_sigma > 0 && c.pre_sigma < 0.25) ||
        !std::isfinite(c.tensor_sigma) || c.tensor_sigma < 0.25 || c.tensor_sigma > 8 || !std::isfinite(c.k) ||
        c.k <= 0 || c.k >= 0.25)
        throw std::invalid_argument("Harris requires pre_sigma=0 or [0.25,8], tensor_sigma in [0.25,8], k in (0,0.25)");
}
std::size_t harris_support_border(const HarrisConfig &c) {
    validate_harris_config(c);
    return static_cast<std::size_t>(std::ceil(3 * c.pre_sigma)) + 1 +
           static_cast<std::size_t>(std::ceil(3 * c.tensor_sigma));
}
namespace {
struct HarrisCalculation {
    HarrisMaps maps;
    SobelResult gradients;
};
HarrisCalculation compute_harris(const FloatImage &image, const HarrisConfig &c) {
    validate_harris_config(c);
    if (image.pixels().size() > harris_pixel_budget)
        throw std::invalid_argument("Harris input exceeds 8 million pixels");
    validate_finite(image);
    for (auto v : image.pixels())
        if (v < 0 || v > 1)
            throw std::invalid_argument("Harris input must be linear luminance in [0,1]");
    auto smooth = c.pre_sigma > 0 ? gaussian_blur(image, c.pre_sigma) : image;
    auto gradient = sobel(smooth);
    FloatImage xx(image.width(), image.height()), xy(image.width(), image.height()), yy(image.width(), image.height());
    for (std::size_t i = 0; i < image.pixels().size(); ++i) {
        const double x = gradient.x.pixels()[i], y = gradient.y.pixels()[i];
        xx.pixels()[i] = static_cast<float>(x * x);
        xy.pixels()[i] = static_cast<float>(x * y);
        yy.pixels()[i] = static_cast<float>(y * y);
    }
    auto a = gaussian_blur(xx, c.tensor_sigma), b = gaussian_blur(xy, c.tensor_sigma),
         d = gaussian_blur(yy, c.tensor_sigma);
    FloatImage response(image.width(), image.height());
    for (std::size_t i = 0; i < image.pixels().size(); ++i) {
        const double av = a.pixels()[i], bv = b.pixels()[i], dv = d.pixels()[i], trace = av + dv;
        response.pixels()[i] = static_cast<float>(av * dv - bv * bv - c.k * trace * trace);
    }
    validate_finite(response);
    return {{std::move(smooth), std::move(a), std::move(b), std::move(d), std::move(response)}, std::move(gradient)};
}
} // namespace
HarrisMaps harris_response(const FloatImage &image, const HarrisConfig &c) {
    return compute_harris(image, c).maps;
}
detail::OrientedHarrisLevel detail::oriented_harris_level(const FloatImage &image, const HarrisConfig &c) {
    constexpr double descriptor_sigma = 1.0;
    if (c.pre_sigma == descriptor_sigma) {
        auto [maps, gradients] = compute_harris(image, c);
        return {std::move(maps.response), std::move(maps.smoothed), std::move(gradients)};
    }
    auto response = harris_response(image, c).response;
    auto smooth = gaussian_blur(image, descriptor_sigma);
    auto gradients = sobel(smooth);
    return {std::move(response), std::move(smooth), std::move(gradients)};
}
void validate_nms_config(const NmsConfig &c) {
    if (c.radius < 1 || c.radius > 64 || c.border > 4096 || c.maximum_points == 0 || c.maximum_points > 100'000 ||
        !std::isfinite(c.relative_threshold) || c.relative_threshold < 0 || c.relative_threshold > 1 ||
        !std::isfinite(c.absolute_threshold) || c.absolute_threshold < 0)
        throw std::invalid_argument("Invalid NMS radius, border, threshold or point limit");
}
NmsResult detail::collect_local_maxima(const FloatImage &response, const NmsConfig &c) {
    validate_nms_config(c);
    if (response.pixels().size() > harris_pixel_budget)
        throw std::invalid_argument("NMS input exceeds 8 million pixels");
    validate_finite(response);
    const auto w = response.width(), h = response.height();
    NmsResult result{FloatImage(w, h), FloatImage(w, h), {}, 0, 0, 0, c.absolute_threshold};
    if (c.border >= w || c.border >= h || w - c.border <= c.border || h - c.border <= c.border)
        return result;
    const auto xend = w - c.border, yend = h - c.border;
    for (std::size_t y = c.border; y < yend; ++y)
        for (std::size_t x = c.border; x < xend; ++x)
            result.positive_peak = std::max(result.positive_peak, static_cast<double>(response.at(x, y)));
    result.threshold = std::max(c.absolute_threshold, c.relative_threshold * result.positive_peak);
    if (result.positive_peak <= 0)
        return result;
    for (std::size_t y = c.border; y < yend; ++y)
        for (std::size_t x = c.border; x < xend; ++x) {
            const auto value = response.at(x, y);
            if (value > 0 && value >= result.threshold) {
                result.candidates.at(x, y) = 1;
                ++result.candidate_count;
            }
        }
    // Separable sliding argmax: linear work, including large radii and plateaus.
    // Each deque stores BOTH the window coordinate and the winning original index.
    constexpr auto missing = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> horizontal(w * h, missing);
    const auto better = [&](std::size_t a, std::size_t b) {
        return response.pixels()[a] > response.pixels()[b] || (response.pixels()[a] == response.pixels()[b] && a < b);
    };
    using Entry = std::pair<std::size_t, std::size_t>;
    for (std::size_t y = c.border; y < yend; ++y) {
        std::deque<Entry> queue;
        auto next = c.border;
        for (std::size_t x = c.border; x < xend; ++x) {
            const auto right = std::min(xend - 1, x + c.radius),
                       left = x > c.radius ? std::max(c.border, x - c.radius) : c.border;
            while (next <= right) {
                const auto index = y * w + next;
                if (result.candidates.pixels()[index] > 0) {
                    while (!queue.empty() && better(index, queue.back().second))
                        queue.pop_back();
                    queue.emplace_back(next, index);
                }
                ++next;
            }
            while (!queue.empty() && queue.front().first < left)
                queue.pop_front();
            if (!queue.empty())
                horizontal[y * w + x] = queue.front().second;
        }
    }
    for (std::size_t x = c.border; x < xend; ++x) {
        std::deque<Entry> queue;
        auto next = c.border;
        for (std::size_t y = c.border; y < yend; ++y) {
            const auto bottom = std::min(yend - 1, y + c.radius),
                       top = y > c.radius ? std::max(c.border, y - c.radius) : c.border;
            while (next <= bottom) {
                const auto index = horizontal[next * w + x];
                if (index != missing) {
                    while (!queue.empty() && better(index, queue.back().second))
                        queue.pop_back();
                    queue.emplace_back(next, index);
                }
                ++next;
            }
            while (!queue.empty() && queue.front().first < top)
                queue.pop_front();
            const auto index = y * w + x;
            if (!queue.empty() && queue.front().second == index && result.candidates.pixels()[index] > 0) {
                result.local_maxima.pixels()[index] = 1;
                result.points.push_back({x, y, response.pixels()[index]});
            }
        }
    }
    result.local_maximum_count = result.points.size();
    return result;
}
NmsResult suppress_nonmaxima(const FloatImage &response, const NmsConfig &c) {
    auto result = detail::collect_local_maxima(response, c);
    auto &maxima = result.points;
    std::sort(maxima.begin(), maxima.end(), [](const Keypoint &a, const Keypoint &b) {
        if (a.response != b.response)
            return a.response > b.response;
        return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    if (maxima.size() > c.maximum_points)
        maxima.resize(c.maximum_points);
    return result;
}
} // namespace panorama
