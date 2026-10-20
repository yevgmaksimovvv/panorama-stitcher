#pragma once
#include "panorama/objects.hpp"
namespace panorama {
RgbImage object_overlay(const RgbImage &image, std::span<const ObjectDetection> detections,
                        std::span<const ObjectMask> masks = {});
RgbImage object_mask_coverage(const RgbImage &image, const ObjectMask &mask);
} // namespace panorama
