#pragma once
#include "panorama/inverse_mesh.hpp"

namespace panorama {
// Exact projective pixel map. The 2x2 carrier is ONLY its acquired footprint;
// its bilinear UV coordinates must never be used to sample this source.
class NativeProjectiveSource {
  public:
    NativeProjectiveSource(std::size_t width, std::size_t height, const Homography &original_to_reference);
    [[nodiscard]] std::size_t width() const { return width_; }
    [[nodiscard]] std::size_t height() const { return height_; }
    [[nodiscard]] const Homography &homography() const { return h_; }
    [[nodiscard]] bool reverses_orientation() const { return reversed_; }
    [[nodiscard]] const ForwardSourceMesh &coverage_only_footprint() const { return footprint_; }
    [[nodiscard]] std::optional<Point2d> original_to_reference(Point2d native) const;
    [[nodiscard]] std::optional<Point2d> reference_to_original(Point2d reference) const;
    // TL,TR,BR,BL in native order; may be clockwise under a reflection.
    [[nodiscard]] std::array<Point2d, 4> native_pixel_relative_quad(std::size_t x, std::size_t y,
                                                                    Point2d output_centre) const;

  private:
    std::size_t width_, height_;
    Homography h_, inverse_;
    ForwardSourceMesh footprint_;
    bool reversed_ = false;
};
} // namespace panorama
