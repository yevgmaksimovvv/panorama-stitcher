#pragma once

#include "panorama/image.hpp"
#include "panorama/series_refinement.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace lightglue_reference {

inline constexpr int side = 640;
inline constexpr int channels = 3;
inline constexpr std::size_t pixels = side * side;

struct Letterbox {
    cv::Rect content;
    double scaleX, scaleY;

    panorama::Point2d original(int x, int y) const {
        return {(x - content.x + .5) / scaleX - .5, (y - content.y + .5) / scaleY - .5};
    }
};

inline Letterbox prepare(const panorama::RgbImage &image, float *tensor) {
    const auto scale = double(side) / std::max(image.width, image.height);
    const cv::Size size(cvRound(scale * image.width), cvRound(scale * image.height));
    const cv::Rect content((side - size.width) / 2, (side - size.height) / 2, size.width, size.height);
    const cv::Mat original(int(image.height), int(image.width), CV_8UC3,
                           const_cast<std::uint8_t *>(image.pixels.data()));
    cv::Mat resized;
    cv::resize(original, resized, size, 0., 0., cv::INTER_AREA);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const auto value = resized.at<cv::Vec3b>(y, x);
            const auto at = std::size_t(y + content.y) * side + x + content.x;
            for (std::size_t c = 0; c < channels; ++c)
                tensor[c * pixels + at] = value[c] / 255.f;
        }
    return {content, double(size.width) / image.width, double(size.height) / image.height};
}

inline std::vector<panorama::SeriesFitMatch>
match(const std::filesystem::path &weights, std::span<const panorama::RgbImage> images, std::size_t donor, bool rank_by_model_score=false) {
    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "disk-lightglue-audit");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(3);
    options.SetInterOpNumThreads(1);
    Ort::Session model(environment, weights.c_str(), options);
    if (model.GetInputCount() != 1 || model.GetOutputCount() != 3)
        throw std::runtime_error("Expected the DISK+LightGlue v2 ONNX interface");
    constexpr std::array<std::int64_t, 4> shape{2, channels, side, side};
    constexpr std::array<const char *, 1> inputs{"images"};
    constexpr std::array<const char *, 3> outputs{"keypoints", "matches", "mscores"};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<panorama::SeriesFitMatch> result;
    for (std::size_t peer = 0; peer < images.size(); ++peer) {
        if (peer == donor)
            continue;
        std::vector<float> batch(2 * channels * pixels);
        const auto first = prepare(images[donor], batch.data());
        const auto second = prepare(images[peer], batch.data() + channels * pixels);
        const auto tensor =
            Ort::Value::CreateTensor<float>(memory, batch.data(), batch.size(), shape.data(), shape.size());
        const auto prediction =
            model.Run(Ort::RunOptions{nullptr}, inputs.data(), &tensor, 1, outputs.data(), outputs.size());
        const auto keys = prediction[0].GetTensorTypeAndShapeInfo();
        const auto matches = prediction[1].GetTensorTypeAndShapeInfo();
        const auto extent = keys.GetShape(), pairs = matches.GetShape();
        if (keys.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            matches.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || extent.size() != 3 ||
            extent[0] != 2 || extent[2] != 2 || pairs.size() != 2 || pairs[1] != 3)
            throw std::runtime_error("Unexpected DISK+LightGlue match tensor layout");
        const auto *coordinates = prediction[0].GetTensorData<std::int64_t>();
        const auto *indices = prediction[1].GetTensorData<std::int64_t>();
        const float* confidence=nullptr;
        if(rank_by_model_score){
            auto scores=prediction[2].GetTensorTypeAndShapeInfo();
            if(scores.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
               scores.GetElementCount()!=std::size_t(pairs[0]))throw std::runtime_error("Invalid match confidence vector");
            confidence=prediction[2].GetTensorData<float>();
        }
        for (std::int64_t i = 0; i < pairs[0]; ++i) {
            const auto left = indices[3 * i + 1], right = indices[3 * i + 2];
            if (indices[3 * i] != 0 || left < 0 || right < 0 || left >= extent[1] || right >= extent[1])
                throw std::runtime_error("DISK+LightGlue returned an invalid point index");
            const cv::Point p{int(coordinates[2 * left]), int(coordinates[2 * left + 1])};
            const cv::Point q{int(coordinates[2 * (extent[1] + right)]),
                              int(coordinates[2 * (extent[1] + right) + 1])};
            if (!first.content.contains(p) || !second.content.contains(q))
                continue;
            result.push_back({donor, peer, {first.original(p.x, p.y), second.original(q.x, q.y)}, confidence?double(confidence[i]):1.});
        }
    }
    return result;
}

} // namespace lightglue_reference
