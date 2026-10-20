#pragma once
#include "panorama/image.hpp"
#include <algorithm>

namespace panorama::detail {
// Summed-area box average over REAL pixels only. Missing measurements must
// have a separate support mask; they are never reflected into the image.
template <class Sample>
std::vector<double> local_average(std::size_t width, std::size_t height, std::size_t radius, Sample sample) {
    const auto area = checked_area(width, height);
    const auto integral_area = checked_area(width + 1, height + 1);
    const auto stride = width + 1;
    std::vector<double> integral(integral_area);
    for (std::size_t y = 0; y < height; ++y) {
        double row_sum = 0;
        for (std::size_t x = 0; x < width; ++x) {
            row_sum += sample(y * width + x);
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row_sum;
        }
    }
    std::vector<double> result(area);
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto x0 = x > radius ? x - radius : 0, y0 = y > radius ? y - radius : 0;
            const auto x1 = x + std::min(radius, width - 1 - x) + 1, y1 = y + std::min(radius, height - 1 - y) + 1;
            const auto sum = integral[y1 * stride + x1] - integral[y0 * stride + x1] - integral[y1 * stride + x0] +
                             integral[y0 * stride + x0];
            result[y * width + x] = sum / double((x1 - x0) * (y1 - y0));
        }
    return result;
}
} // namespace panorama::detail
