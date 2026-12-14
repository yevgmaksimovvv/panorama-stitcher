#pragma once

#include "features.hpp"
#include "panorama/series_refinement.hpp"
#include <opencv2/core.hpp>

namespace panorama::fisheye_cli::sift {
struct Features {
    std::vector<Point2d> positions;
    cv::Mat descriptors;
};
using SiftNeighbours = std::array<vendor::opencv_features::Neighbour,2>;

cv::Mat support(const cv::Mat& gray);
std::vector<std::pair<int,int>> reciprocal_sift_matches(std::span<const SiftNeighbours> forward,
                                                        std::span<const SiftNeighbours> reverse);
std::vector<std::pair<int,int>> match(const Features& first,const Features& second);
double circular_chart_distance(Point2d first,Point2d second,double period);
std::vector<std::pair<int,int>> match_in_circular_neighbourhood(const Features& first,const Features& second,
                                                               double period,double radius);
void verify_annular_recovery();
} // namespace panorama::fisheye_cli::sift
