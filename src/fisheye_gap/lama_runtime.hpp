#pragma once

#include <filesystem>
#include <memory>

#include <opencv2/core.hpp>

namespace missing {

class LamaRuntime {
public:
    explicit LamaRuntime(const std::filesystem::path& model);
    ~LamaRuntime();

    // Predict only the supplied unknown mask. The source is in BGR.
    cv::Mat inpaint(const cv::Mat& image,const cv::Mat& mask) const;

private:
    struct Session;
    std::unique_ptr<Session> session_;
};

} // namespace missing
