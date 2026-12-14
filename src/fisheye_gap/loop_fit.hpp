#pragma once

#include "../fisheye_mixed_calibration.hpp"
#include <nlohmann/json.hpp>
#include <functional>

namespace panorama::fisheye_cli::loop_guard {

struct Match {
    SeriesFitMatch observation;
    bool sift = false;
};
using Matcher = std::function<std::vector<Match>(std::size_t, std::size_t)>;

// Refine a connected rig only on genuinely new, independently checked edges.
std::vector<MixedOpticsCamera> proposal(
    const std::filesystem::path& out, std::span<const SeriesFrame> frames,
    std::span<const SeriesFitMatch> original, std::span<const MixedOpticsCamera> current,
    const Matcher& match, nlohmann::json& audit);

} // namespace panorama::fisheye_cli::loop_guard
