#pragma once

#include "panorama/native_image_geometry.hpp"
#include "panorama/spherical_depth_composition.hpp"

namespace panorama {
struct DirectionalAuditRow {
    std::size_t pixel = 0;
    NativeGeometryObservation rgb;
    // Present only when the smaller patch had no usable two-dimensional texture.
    std::optional<std::string_view> fine_status;
    bool confirmed = false;
};
struct SphericalDirectionPairReport {
    std::size_t coobserved = 0, colour_consistent = 0, stride = 1, confirmed = 0;
    std::size_t context_patch_radius = 0;
    std::vector<DirectionalAuditRow> audit;
};
struct SphericalDirectionResult {
    SphericalDepthResult image;
    std::vector<std::uint8_t> sample_kind; // 0 absent, 1 finite depth, 2 common direction.
    std::size_t direction_conflicts = 0;
};

// Preserve the finite-depth layer. On rays with no modelled depth, test
// the common-direction hypothesis at actual output centres, without
// extending a tested centre to its neighbours. The optional wider native
// patch is tested only when source texture is insufficient at the first scale.
class SphericalDirectionLayer {
  public:
    explicit SphericalDirectionLayer(SphericalDepthResult depth);
    SphericalDirectionPairReport append(
        const RgbImage &first,const RgbImage &second,const RotationCamera &a,const RotationCamera &b,
        std::array<std::uint8_t,2> slots,const Homography &frozen_sampling,
        const NativeImageGeometryConfig &config,bool try_wider_context = false);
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
