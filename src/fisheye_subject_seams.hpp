#pragma once
#include <filesystem>
#include <span>
#include <string>

namespace panorama::fisheye_cli {
// Call on a just-produced result. Ineligible routes retain their original
// publication. Accepted changes retain the baseline and its full audit trail.
std::string refine_subject_seams(const std::filesystem::path& run,
                                 std::span<const std::filesystem::path> originals);
std::string refine_packed_seams(const std::filesystem::path& run,
                               const std::filesystem::path& original);
}
