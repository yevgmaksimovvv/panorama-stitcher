#pragma once
#include "panorama/image.hpp"
#include <span>
namespace panorama {
enum class LineAssessment { Unknown, Consistent, Borderline, Inconsistent };
struct CorrespondenceLine {
    std::size_t ax = 0, ay = 0, bx = 0, by = 0;
    LineAssessment assessment = LineAssessment::Unknown;
};
// Pure raster drawing, no geometry estimation, no classification of matches.
RgbImage correspondence_image(const RgbImage &left, const RgbImage &right, std::span<const CorrespondenceLine> lines);
} // namespace panorama
