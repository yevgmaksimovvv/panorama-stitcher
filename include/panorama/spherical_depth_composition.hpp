#pragma once

#include "panorama/scene_depth_surface.hpp"

namespace panorama {
struct SceneDepthWitness {
    std::size_t view = 0;
    Point2d source;
};
enum class SphericalDepthPixel : std::uint8_t {
    unobserved, reciprocal_not_proved, no_rgb_witness, colour_disagreement, corroborated
};
struct SphericalDepthSample {
    std::size_t pixel;
    Point2d original_pixel, peer_pixel;
    std::uint8_t peer;
};
struct SphericalDepthResult {
    RgbImage rgb;
    std::vector<SphericalDepthPixel> status;
    std::vector<std::uint8_t> owner; // Original slot, or 255.
    std::vector<std::uint16_t> corroborating_sources;
    std::vector<SphericalDepthSample> samples; // Only emitted centres.
    std::size_t accepted_witnesses = 0;
};

// Render the nearest bounded surface while streaming one acquired image pair.
// A triangle must have a held-out RGB witness. Each emitted texel also needs
// reciprocal geometry and colour agreement between two original samples.
// The output proves sampled support only. No fill or panorama approval.
class SphericalDepthCanvas {
  public:
    SphericalDepthCanvas(std::size_t width, Direction3d origin);
    void append(const SceneDepthSurface &surface, const SceneDepthSurface *extension,
                const RgbImage &first, const RgbImage &second, std::array<std::uint8_t,2> slots,
                std::span<const SceneDepthWitness> witnesses);
    SphericalDepthResult finish() const;

  private:
    struct Pixel {
        double distance = 0; // Zero means no finite surface.
        double pitch = 0;
        std::array<double,3> low{}, high{};
        std::array<std::uint8_t,3> rgb{};
        Point2d original_pixel{},peer_pixel{};
        std::uint16_t sources = 0;
        std::uint8_t owner = 255, peer = 255;
        SphericalDepthPixel status = SphericalDepthPixel::unobserved;
    };
    std::size_t width_;
    Direction3d origin_;
    std::vector<Pixel> pixels_;
    std::size_t accepted_witnesses_ = 0;
};
} // namespace panorama
