#pragma once
#include "panorama/image.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace panorama {
struct ObjectBox {
    double left = 0, top = 0, right = 0, bottom = 0; // half-open coordinates, original image
};
double object_iou(ObjectBox a, ObjectBox b);
inline constexpr std::array<std::string_view, 21> object_classes{
    "background", "aeroplane", "bicycle",     "bird",  "boat",        "bottle", "bus",
    "car",        "cat",       "chair",       "cow",   "diningtable", "dog",    "horse",
    "motorbike",  "person",    "pottedplant", "sheep", "sofa",        "train",  "tvmonitor"};
// Own 64x64 resampling + spatially interpolated unsigned HOG + colour/context.
inline constexpr std::size_t object_feature_count = 7 * 7 * 36 + 4 * 4 * 6 + 4;
std::vector<float> object_descriptor(const RgbImage &image, ObjectBox box, bool flip = false, double exposure = 1);
struct ObjectDetection {
    ObjectBox box;
    std::uint32_t category = 0;
    float score = 0;
};
std::vector<ObjectDetection> suppress_object_overlaps(std::span<const ObjectDetection> detections,
                                                      double threshold = .4, std::size_t maximum = 100);

struct ObjectExample {
    std::vector<float> features;
    std::uint32_t category = 0;
};
struct ObjectNetwork {
    std::size_t inputs = 0, hidden = 0, classes = 0;
    std::vector<float> mean, scale, weights1, bias1, weights2, bias2;
};
struct ObjectGradient {
    std::vector<float> weights1, bias1, weights2, bias2;
};
ObjectNetwork initialize_object_network(std::size_t inputs, std::size_t hidden, std::size_t classes,
                                        std::uint64_t seed);
std::vector<float> object_probabilities(const ObjectNetwork &network, std::span<const float> input);
double object_loss_gradient(const ObjectNetwork &network, std::span<const float> input, std::uint32_t category,
                            ObjectGradient *gradient);
struct ObjectFitConfig {
    std::size_t epochs = 30, batch_size = 32;
    double learning_rate = .015, momentum = .9, weight_decay = .0001;
    std::uint64_t seed = 0x6f626a65637473ULL;
    bool fit_normalization = true;
};
struct ObjectEpoch {
    std::size_t epoch = 0;
    double loss = 0, accuracy = 0;
};
struct ObjectEvaluation {
    double loss = 0, accuracy = 0, macro_recall = 0;
    std::vector<std::size_t> counts, hits, confusion;
};
ObjectEvaluation evaluate_object_network(const ObjectNetwork &network, std::span<const ObjectExample> examples);
std::vector<ObjectEpoch> train_object_network(ObjectNetwork &network, std::span<const ObjectExample> examples,
                                              const ObjectFitConfig &config = {},
                                              const std::function<void(const ObjectEpoch &)> &on_epoch = {});
std::vector<ObjectBox> propose_object_boxes(const RgbImage &image);
std::vector<ObjectDetection> detect_objects(const RgbImage &image, const ObjectNetwork &network, double threshold = .6,
                                            std::size_t maximum = 40);
void write_object_network(const std::filesystem::path &path, const ObjectNetwork &network);
ObjectNetwork read_object_network(const std::filesystem::path &path);
struct ObjectMask {
    std::size_t origin_x = 0, origin_y = 0, width = 0, height = 0, step = 1, foreground_pixels = 0;
    std::vector<std::uint8_t> foreground; // local analysis grid, not a semantic class map
    std::vector<double> energy_before, energy_after;
    bool supported = false;
};
// Own colour-mixture learning + iterative mincut. A box is supplied by the
// learned detector; component validation may explicitly use a reference box.
ObjectMask refine_object_mask(const RgbImage &image, ObjectBox box, std::size_t iterations = 5);
} // namespace panorama
