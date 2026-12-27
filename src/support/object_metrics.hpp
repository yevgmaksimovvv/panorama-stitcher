#pragma once
#include <array>
#include <cstddef>
#include <span>
#include <vector>
namespace object_reference {
struct Truth {
    std::size_t image = 0, category = 0;
    std::array<double, 4> box{};
    bool difficult = false;
};
struct Prediction {
    std::size_t image = 0, category = 0;
    std::array<double, 4> box{};
    double score = 0;
};
struct CategoryScore {
    std::size_t positives = 0, true_positives = 0, false_positives = 0;
    double ap = 0, ap_11point = 0, recall = 0;
};
std::vector<CategoryScore> evaluate(std::span<const Truth> truth, std::span<const Prediction> predictions,
                                    std::size_t classes, double iou_threshold = .5);
void self_test();
} // namespace object_reference
