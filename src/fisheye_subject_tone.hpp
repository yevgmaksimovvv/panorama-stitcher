#pragma once
#include <opencv2/core.hpp>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace panorama::fisheye_cli::subject {
using NativeColour=std::function<std::optional<cv::Vec3b>(std::uint8_t,int)>;

// Return donor pixels with a smooth per-channel correction determined only
// by the original background at the component boundary. No floor synthesis.
bool colour_component(const cv::Mat& prior,cv::Mat& edited,std::span<const int> pixels,
                      std::span<const std::uint8_t> owners,const NativeColour& read,
                      std::vector<int>& local_index);
}
