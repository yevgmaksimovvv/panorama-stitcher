#pragma once
#include "cnn_detector.hpp"
#include "object_dataset.hpp"
#include <random>
namespace panorama {
struct CnnTarget {
    ObjectBox box;
    std::uint32_t category = 0;
    bool ignored = false;
};
struct CnnSample {
    std::vector<float> pixels;
    std::vector<CnnTarget> targets;
    double scale = 1, offset_x = 0, offset_y = 0;
    std::size_t original_width = 0, original_height = 0, input_size = 0;
    bool flipped = false;
};
CnnSample prepare_cnn_sample(const RgbImage &image, std::span<const AnnotatedObject> objects, std::uint32_t size,
                             std::mt19937_64 *augmentation = nullptr);
struct CnnLoss {
    double total = 0, geometry = 0, objectness = 0, classification = 0;
    std::size_t positives = 0, collisions = 0;
};
CnnLoss cnn_detection_loss(std::span<const float> head, std::span<const CnnSample> samples, const CnnWeights &config,
                           std::span<float> gradient);
std::vector<ObjectDetection> decode_cnn(std::span<const float> head, const CnnSample &sample, const CnnWeights &config,
                                        double threshold = .25, std::size_t maximum = 100);
void cnn_loss_self_test();
} // namespace panorama
