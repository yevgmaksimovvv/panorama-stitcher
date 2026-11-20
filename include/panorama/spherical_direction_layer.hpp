#pragma once

#include "panorama/native_image_geometry.hpp"
#include "panorama/spherical_depth_composition.hpp"

namespace panorama {
struct DirectionalAuditRow {
    std::size_t pixel = 0;
    NativeGeometryObservation rgb;
    bool confirmed = false;
};
struct SphericalDirectionPairReport {
    std::size_t coobserved = 0, colour_consistent = 0, stride = 1, confirmed = 0;
    std::vector<DirectionalAuditRow> audit;
};
struct SphericalDirectionResult {
    SphericalDepthResult image;
    std::vector<std::uint8_t> sample_kind; // 0 absent, 1 finite depth, 2 common direction.
    std::size_t direction_conflicts = 0;
};

// Preserve the finite-depth layer. On rays with no modelled depth, test
// the common-direction hypothesis at actual output centres, without
// extending a tested centre to its neighbours.
class SphericalDirectionLayer {
  public:
    explicit SphericalDirectionLayer(SphericalDepthResult depth);
    SphericalDirectionPairReport append(
        const RgbImage &first,const RgbImage &second,const RotationCamera &a,const RotationCamera &b,
        std::array<std::uint8_t,2> slots,const Homography &frozen_sampling,
        const NativeImageGeometryConfig &config);
    SphericalDirectionResult finish() &&;
  private:
    struct Pixel {
        std::array<double,3> low{},high{};
        std::array<std::uint8_t,3> rgb{};
        Point2d primary{},peer_pixel{};
        double density = 0;
        std::uint16_t sources = 0;
        std::uint8_t owner = 255,peer = 255;
        bool conflict = false;
    };
    SphericalDepthResult depth_;
    std::vector<Pixel> angular_;
};
} // namespace panorama
