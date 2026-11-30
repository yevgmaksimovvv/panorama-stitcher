#pragma once
#include "fisheye_nadir_view.hpp"
#include "fisheye_duplicate_audit.hpp"
#include <filesystem>

namespace panorama::fisheye_cli {

struct SourceLineHorizon {
    std::optional<VerifiedHorizon> horizon;
    std::string_view status = "insufficient_independent_sources";
    std::size_t lines = 0;
    std::array<std::size_t,2> before{},after{},supported_frames{};
    std::optional<double> fold_axis_difference_degrees;
};

SourceLineHorizon review_source_line_horizon(std::span<const std::uint8_t> rgba,std::size_t width,std::size_t height,
        const std::filesystem::path &rig,std::span<const std::filesystem::path> originals,
        std::span<const std::size_t> reference_slots,const std::filesystem::path &evidence);

SourceLineHorizon review_mixed_source_line_horizon(std::span<const std::uint8_t> rgba,
    std::size_t width,std::size_t height,std::span<const std::optional<DuplicateAuditCamera>> cameras,
    std::span<const std::filesystem::path> originals,const std::filesystem::path &evidence);

} // namespace panorama::fisheye_cli
