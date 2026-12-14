#pragma once
#include "sphere_gap.hpp"
#include <opencv2/imgproc.hpp>
#include <vector>
#include <algorithm>
#include <array>
#include <cmath>

namespace missing {
struct SupportedColour {
    cv::Mat bgr, support;
};
inline SupportedColour verifiedColourStrips(const cv::Mat &bgr, const cv::Mat &observed) {
    const cv::Mat target = observed == 0;
    // All endpoints are recorded, not recursively propagated estimates. Bounded by the
    // chart, not an arbitrary size in original JPEG pixels. Twelve sensor-independent directions are tested.
    const std::array<cv::Point, 12> axes{{{1, 0},
                                          {4, 1},
                                          {2, 1},
                                          {1, 1},
                                          {1, 2},
                                          {1, 4},
                                          {0, 1},
                                          {-1, 4},
                                          {-1, 2},
                                          {-1, 1},
                                          {-2, 1},
                                          {-4, 1}}};
    std::vector<int> triplets;
    auto angle = [&](int n) { return std::atan2(double(axes[n].y), double(axes[n].x)); };
    for (int i = 0; i < 12; ++i)
        for (int j = i + 1; j < 12; ++j)
            for (int k = j + 1; k < 12; ++k) {
                std::array<double, 3> arcs{angle(j) - angle(i), angle(k) - angle(j),
                                           CV_PI + angle(i) - angle(k)};
                if (*std::min_element(arcs.begin(), arcs.end()) >= CV_PI / 6. - 1e-10 &&
                    *std::max_element(arcs.begin(), arcs.end()) <= CV_PI / 2. + 1e-10)
                    triplets.push_back((1 << i) | (1 << j) | (1 << k));
            }
    cv::Mat lab, smooth, safe;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    cv::medianBlur(lab, smooth, 5);
    cv::erode(observed, safe, cv::Mat::ones(5, 5, CV_8U), {-1, -1}, 1, cv::BORDER_CONSTANT, 0);
    std::array<cv::Mat, 12> candidates, available;
    const auto size = bgr.size();
    for (std::size_t n = 0; n < axes.size(); ++n) {
        const auto axis = axes[n];
        auto nearest = [&](cv::Point delta) {
            cv::Mat hops(size, CV_32S, cv::Scalar(-1));
            const int sy = delta.y < 0 ? -1 : 1, sx = delta.x < 0 ? -1 : 1;
            for (int y = sy < 0 ? size.height - 1 : 0; y >= 0 && y < size.height; y += sy)
                for (int x = sx < 0 ? size.width - 1 : 0; x >= 0 && x < size.width; x += sx) {
                    if (safe.at<uchar>(y, x)) {
                        hops.at<int>(y, x) = 0;
                        continue;
                    }
                    cv::Point prev(x - delta.x, y - delta.y);
                    if (prev.x >= 0 && prev.x < size.width && prev.y >= 0 && prev.y < size.height) {
                        auto a = hops.at<int>(prev);
                        if (a >= 0)
                            hops.at<int>(y, x) = 1 + a;
                    }
                }
            return hops;
        };
        auto left = nearest(axis), right = nearest(-axis);
        candidates[n] = cv::Mat::zeros(size, CV_32FC3);
        available[n] = cv::Mat::zeros(size, CV_8U);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                cv::Point p(x, y);
                if (!target.at<uchar>(p))
                    continue;
                int a = left.at<int>(p), b = right.at<int>(p);
                if (a <= 0 || b <= 0)
                    continue;
                cv::Point q = p - a * axis, r = p + b * axis;
                auto l = cv::Vec3f(smooth.at<cv::Vec3b>(q)), s = cv::Vec3f(smooth.at<cv::Vec3b>(r));

                const int extension = std::max(3, (a + b + 3) / 4);
                const auto leftOutside = q - extension * axis, rightOutside = r + extension * axis;
                const cv::Rect bounds({0, 0}, bgr.size());
                if (!bounds.contains(leftOutside) || !bounds.contains(rightOutside) ||
                    !safe.at<uchar>(leftOutside) || !safe.at<uchar>(rightOutside))
                    continue;
                const auto outerLeft = cv::Vec3f(smooth.at<cv::Vec3b>(leftOutside)),
                           outerRight = cv::Vec3f(smooth.at<cv::Vec3b>(rightOutside));

                // Keep the entire inner collar out of the endpoint fit. Both sides
                // must predict actual colours, not just agree with one another.
                const auto mix = [&](int along) {
                    const float f = float(along) / float(a + b + 2 * extension);
                    return (1.f - f) * outerLeft + f * outerRight;
                };
                if (cv::norm(l - s) > missing::maximumContextChromaShiftLab8 ||
                    cv::norm(outerLeft - outerRight) > missing::maximumContextChromaShiftLab8) {
                    // If this is not a constant surface, independently estimate its first
                    // derivative beyond each held-out strip. Both one-sided forecasts must
                    // agree at the target, without borrowing samples from the opposite side.
                    auto farLeft = leftOutside - extension * axis, farRight = rightOutside + extension * axis;
                    if (!bounds.contains(farLeft) || !bounds.contains(farRight) || !safe.at<uchar>(farLeft) ||
                        !safe.at<uchar>(farRight))
                        continue;
                    auto leftForecast =
                        outerLeft + ((a + extension) / float(extension)) *
                                        (outerLeft - cv::Vec3f(smooth.at<cv::Vec3b>(farLeft)));
                    auto rightForecast =
                        outerRight + ((b + extension) / float(extension)) *
                                         (outerRight - cv::Vec3f(smooth.at<cv::Vec3b>(farRight)));
                    auto twoSided = mix(a + extension);
                    if (cv::norm(leftForecast - rightForecast) > missing::maximumContextChromaShiftLab8 ||
                        cv::norm(leftForecast - twoSided) > missing::maximumContextChromaShiftLab8 ||
                        cv::norm(rightForecast - twoSided) > missing::maximumContextChromaShiftLab8)
                        continue;
                }
                bool verified = true;
                const cv::Point normal(-axis.y, axis.x);
                for (int side = 0; side < 2 && verified; ++side) {
                    int actual = 0, accurate = 0;
                    for (int offset = 0; offset < extension; ++offset) {
                        const cv::Point sample = side ? r + offset * axis : q - offset * axis;
                        auto prediction = mix(side ? a + b + extension + offset : extension - offset);
                        for (int cross = -1; cross <= 1; ++cross) {
                            const auto t = sample + cross * normal;
                            if (!bounds.contains(t) || !observed.at<uchar>(t)) {
                                verified = false;
                                break;
                            }
                            ++actual;
                            accurate += cv::norm(cv::Vec3f(lab.at<cv::Vec3b>(t)) - prediction) <=
                                        missing::maximumContextChromaShiftLab8;
                        }
                        if (!verified)
                            break;
                    }
                    if (accurate * 10 < 9 * actual)
                        verified = false;
                }
                if (!verified)
                    continue;
                candidates[n].at<cv::Vec3f>(p) = mix(a + extension);
                available[n].at<uchar>(p) = 255;
            }
    }
    cv::Mat foreground = cv::Mat::zeros(size, CV_8UC3), mask = cv::Mat::zeros(size, CV_8U);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            cv::Point p(x, y);
            if (!target.at<uchar>(p))
                continue;
            int n = 0;
            cv::Vec3f sum{};
            bool consistent = true;
            int diagonalMask = 0;
            for (std::size_t a = 0; a < axes.size(); ++a)
                if (available[a].at<uchar>(p)) {
                    auto current = candidates[a].at<cv::Vec3f>(p);
                    sum += current;
                    ++n;
                    for (std::size_t b = 0; b < a; ++b)
                        if (available[b].at<uchar>(p) && cv::norm(current - candidates[b].at<cv::Vec3f>(p)) >
                                                             missing::maximumContextChromaShiftLab8)
                            consistent = false;
                    diagonalMask |= 1 << a;
                }

            if (!consistent || n < 3)
                continue;
            bool surrounds =
                std::ranges::any_of(triplets, [&](int bits) { return (diagonalMask & bits) == bits; });
            if (!surrounds)
                continue; // Well-conditioned directions bracket the target in two dimensions.
            foreground.at<cv::Vec3b>(p) = cv::Vec3b(sum * (1.f / n));
            mask.at<uchar>(p) = 255;
        }
    cv::Mat rgb;
    cv::cvtColor(foreground, rgb, cv::COLOR_Lab2BGR);
    return {rgb, mask};
}

} // namespace missing
