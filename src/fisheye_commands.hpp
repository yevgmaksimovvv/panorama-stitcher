#pragma once

#include "fisheye_verification.hpp"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <string>
#include <vector>

namespace panorama {
struct RgbImage;
struct SeriesFitMatch;
struct BracketAperturePair;
}

namespace panorama::fisheye_cli {

inline constexpr std::size_t default_sphere_width=1024;

inline bool supported_sphere_width(std::size_t width) {
    return width==default_sphere_width || width==2*default_sphere_width || width==3840;
}

inline std::size_t parse_sphere_width(std::string_view value) {
    std::size_t width=0;
    const auto last=value.data()+value.size();
    const auto parsed=std::from_chars(value.data(),last,width);
    if (parsed.ec!=std::errc{} || parsed.ptr!=last || !supported_sphere_width(width))
        throw std::invalid_argument("Sphere width must be 1024, 2048 or 3840");
    return width;
}

std::vector<SeriesFitMatch> match_opencv_sift(std::span<const RgbImage> images);
int review(int argc, char **argv);
// Only the standalone command links the synthetic control cases.
int verify_tool(int argc, char **argv);
int verify(int argc, char **argv);
int ground_tool(int argc, char **argv);
int ground(int argc, char **argv);

struct PipelineStreams {
    std::ostream &progress, &diagnostics;
};

struct RigSelection {
    bool selected;
    // Keep numeric tokens intact for the verifier's own index and range checks.
    std::string independent_windows, independent_gained, overlapping_rgb_windows;
};

RigSelection read_rig_selection(const std::filesystem::path &path);
std::filesystem::path selected_rig(const std::filesystem::path &run, const std::filesystem::path *chosen_rig = nullptr);

} // namespace panorama::fisheye_cli
