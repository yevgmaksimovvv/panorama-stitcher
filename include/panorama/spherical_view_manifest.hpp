#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

namespace panorama {
struct PublishedSphericalView {
    std::vector<std::uint8_t> image;
    std::vector<std::uint8_t> inferred_mask;
    std::vector<std::uint8_t> transition_mask;
};

// Bind the selected view and its optional inference mask within a staged
// result directory. Viewer decoding uses the same bytes that were checked.
void write_spherical_view_manifest(const std::filesystem::path &result, std::string_view selection);
PublishedSphericalView read_spherical_view_manifest(const std::filesystem::path &result);
} // namespace panorama
