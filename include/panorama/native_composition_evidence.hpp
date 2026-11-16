#pragma once
#include "panorama/native_image_geometry.hpp"
#include "panorama/series_composition.hpp"
#include <filesystem>
namespace panorama {
enum class NativeCellEvidence : std::uint8_t {
    no_data, single_view, supported_landmark_cell, measured_drift, unobserved_or_ambiguous
};
struct NativeCompositionEvidence {
    std::size_t width = 0, height = 0;
    std::array<std::size_t,5> cell_class_pixels{};
    std::vector<std::uint8_t> classes;
};
// Projects SOURCE HARRIS CELL diagnostics through the ACTUAL selected source
// meshes. All coobserved image pairs and all recorded blend contributors are
// included. Supported LANDMARK CELLS do not certify every pixel or probability.
// Each actual contributor needs a valid peer witness. Unobservable extra peers
// cannot erase it; a measured drift contradiction in any peer remains visible.
// A scalar publication/adoption flag is neither read nor changed here.
NativeCompositionEvidence project_native_cell_evidence(std::span<const RgbImage> originals,
    const SeriesComposition &composition, const NativeImageGeometryAudit &audit);
void write_native_composition_evidence(const std::filesystem::path &output,
    const SeriesComposition &composition, const NativeCompositionEvidence &evidence);
}
