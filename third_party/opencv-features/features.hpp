#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace panorama::vendor::opencv_features {
struct Neighbour {
    int index;
    float distance;
};

void detect_sift(const cv::Mat &image,const cv::Mat &mask,int limit,
                 std::vector<cv::KeyPoint> &points,cv::Mat &descriptors);
std::vector<std::array<Neighbour,2>> two_neighbours(const cv::Mat &queries,const cv::Mat &training);
cv::Mat precise_mask_distance(const cv::Mat &mask);
void fill_equal_region_8(cv::Mat &image,cv::Point seed,std::uint8_t value);
} // namespace panorama::vendor::opencv_features
