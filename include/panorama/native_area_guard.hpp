#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace panorama {
// true: preferred field contributors; false: all mixture contributors. The
// preferred physical field can fill a primary view's absent area from a peer.
// A bound uses the SAME area/point aperture as its output pixel, or a declared
// conservative lower bound (zero for an absolute-jump proof). Missing support
// must never be relabelled as a measured zero gradient.
using NativeAreaContrast = std::function<std::optional<std::array<double, 3>>(
    std::size_t first, std::size_t second, bool primary_only)>;
struct NativeAreaGuardResult {
    bool feasible = false;
    std::string_view status = "not_processed";
    std::vector<std::array<float, 3>> rgb;
    std::vector<std::uint32_t> component; // UINT32_MAX outside variable pixels.
    std::vector<float> primary_weights;
    std::size_t primary_only_components = 0, mixed_components = 0, checked_edges = 0;
    double maximum_excess = 0;
    std::optional<std::array<std::size_t, 2>> blocking_edge;
};
// Keep the original selected source's EXACT area reconstruction whenever it
// passes native edge constraints. Otherwise, each connected variable border
// component uses ONE common convex coordinate between the primary-area field
// and its measured all-source area mixture. Intersect every RGB/edge affine
// inequality analytically, then maximize the retained primary coordinate.
// This is a one-dimensional preference per component, NOT a claim of a global
// per-pixel optimum. Actual FLOAT RGB is checked with ZERO threshold slack;
// bounded nextafter steps can only move toward the lower feasible coordinate.
// Unknown evidence or exhausted numerical work returns refusal, no partial
// adoption. Unrelated components cannot force each other to blur.
NativeAreaGuardResult guard_native_area_preference(
    std::size_t width, std::size_t height, std::span<const std::uint8_t> observed,
    std::span<const std::uint8_t> variable, std::span<const std::array<float, 3>> primary_area,
    std::span<const std::array<float, 3>> area_mixture, const NativeAreaContrast &native_contrast,
    double maximum_excess = .06, std::size_t maximum_rounding_steps = 128);
} // namespace panorama
