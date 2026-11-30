#pragma once

#include "panorama/rotation_camera.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace panorama {
struct FloorPreviewPixel {
    std::size_t index;
    std::array<std::uint8_t,3> rgb;
    std::uint8_t inferred_alpha;
};

struct FloorPreviewOriginal {
    std::filesystem::path path;
    std::uint64_t fingerprint;
    std::function<std::optional<Point2d>(const RgbImage &,Direction3d)> coordinate;
};

struct FloorPreviewGuide {
    std::size_t width=0,height=0,original_frame=0;
    std::vector<std::uint8_t> rgba;
    bool requires_registration=false;
    std::optional<FloorPreviewOriginal> original{};
};

enum class FloorGuideAxis {none,x,y};
struct FloorGuideRegistration {
    Point2d shift,span_delta;
    FloorGuideAxis axis=FloorGuideAxis::none;
    double axis_begin=0,axis_end=0;
    std::size_t training=0,held_out=0,before=0,after=0,improved=0,lost=0;
    bool supported=false,applied=false;
};

struct FloorPreview {
    std::vector<FloorPreviewPixel> pixels;
    std::vector<FloorPreviewPixel> candidate_pixels;
    std::vector<FloorPreviewPixel> seam_pixels;
    std::vector<FloorPreviewPixel> seam_candidate_pixels;
    std::vector<FloorGuideRegistration> seam_guide_registration;
    std::size_t seam_candidate_replaced_observed=0;
    std::size_t seam_replaced_partial=0,seam_candidate_replaced_partial=0;
    std::size_t seam_cut_attempts=0,seam_shifted_components=0,seam_replaced_observed=0;
    std::size_t seam_tapered_components=0;
    std::size_t seam_detail_components=0,seam_crossing_components=0;
    double maximum_crossing_rmse_before=0,maximum_crossing_rmse_after=0;
    double maximum_detail_gradient_rmse_before=0,maximum_detail_gradient_rmse_after=0;
    std::size_t seam_control_masks=0,seam_control_passes=0;
    double maximum_shifted_control_error=0,maximum_shifted_seam_excess=0;
    std::size_t guided_components=0,guided_control_masks=0,guided_control_passes=0;
    double maximum_guided_control_error=0,maximum_guided_seam_excess=0;
    std::size_t floor_components = 0, accepted_components = 0, oversized_components = 0;
    std::size_t unsupported_components = 0, failed_control_components = 0, control_masks = 0;
    double maximum_accepted_control_rgb_error = 0;
};

// Optional visual completion. Each reported pixel includes its inferred
// fraction. The input RGBA and its coverage/ownership evidence are immutable.
FloorPreview infer_floor_preview(std::size_t width,std::size_t height,
                                std::span<const std::uint8_t> rgba,Direction3d down,
                                const FloorPreviewGuide *guide=nullptr);

struct FloorRimPreview {
    std::vector<FloorPreviewPixel> pixels;
    std::size_t rim_pixels=0,guided_controls=0,seam_controls=0;
    double maximum_guided_error=0,maximum_seam_error=0,maximum_seam_excess=0;
    std::size_t crossing_components=0;
    double maximum_crossing_rmse_before=0,maximum_crossing_rmse_after=0;
    std::size_t occlusion_extension_pixels=0;
    std::vector<FloorPreviewPixel> observed_tone;
    std::size_t tone_controls=0;
    double tone_reference_error_before=0,tone_reference_error_after=0;
};
// Extra inferred coverage may join an existing floor gap only through a
// measured dim optical border without a sound observation in another view.
// An independently recorded alternate view prevents expansion of the inferred
// mask into additional pixels. Empty evidence disables that expansion.
std::optional<FloorRimPreview> infer_floor_rim_preview(std::span<const std::uint8_t> rgba,Direction3d down,
    const FloorPreviewGuide &guide,const FloorPreview &baseline,std::span<const std::uint8_t> dim,
    std::span<const std::uint8_t> alternate={});
} // namespace panorama
