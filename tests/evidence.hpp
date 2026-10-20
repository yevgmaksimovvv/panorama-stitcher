#pragma once
#include "panorama/image.hpp"
#include "reference.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace verification {
void render_photo(const std::filesystem::path &output, std::string_view photo, const reference::Plane &actual,
                  const reference::Plane &expected, double error);
void render_overview(const std::filesystem::path &output, std::span<const std::string> photos, double error);
void evidence_self_test();
struct QualityEvidenceRow {
    std::string caption;
    std::filesystem::path folder;
    double mean_focus = 0;
    double mean_residual = 0;
};
void render_quality_sheet(const std::filesystem::path &path, std::span<const QualityEvidenceRow> rows,
                          std::string_view title);
struct HarrisEvidenceRow {
    std::string caption;
    std::filesystem::path folder;
    std::size_t candidates = 0, maxima = 0, selected = 0, zoom_x = 0, zoom_y = 0;
};
void render_harris_sheet(const std::filesystem::path &path, std::span<const HarrisEvidenceRow> rows,
                         std::string_view title);
struct MatchEvidencePanel {
    std::string caption;
    std::filesystem::path image;
};
void render_match_sheet(
    const std::filesystem::path &path, std::span<const MatchEvidencePanel> panels, std::string_view title,
    std::string_view subtitle,
    std::string_view method_note = "NORMALIZED AXIS-ALIGNED PATCHES: NO ROTATION OR SCALE INVARIANCE. NO RANSAC YET.");
void render_composition_comparison(const std::filesystem::path &output, const std::filesystem::path &before,
                                   const std::filesystem::path &after, std::string_view title,
                                   std::string_view subtitle,
                                   std::string_view before_caption = "BEFORE / RAW CHECKERBOARD",
                                   std::string_view after_caption = "AFTER / SOURCE SELECTION + SEAM");
void render_region_sheet(const std::filesystem::path &path, std::span<const MatchEvidencePanel> panels,
                         std::string_view title, std::string_view subtitle, std::string_view note);
struct SeriesEvidenceEdge {
    std::size_t source = 0, target = 0;
    bool eligible = false, consistent = false, tree = false;
};
void render_series_graph(const std::filesystem::path &path, std::span<const std::filesystem::path> frames,
                         std::span<const SeriesEvidenceEdge> edges, std::size_t reference, std::string_view status);
} // namespace verification
