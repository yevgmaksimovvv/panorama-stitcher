#include "panorama/spherical_view_manifest.hpp"
#include "panorama/image.hpp"

#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace panorama {
namespace {
namespace fs = std::filesystem;
constexpr auto manifest_name = "spherical-view.txt";
constexpr auto manifest_magic = "panorama-spherical-view-v1";
constexpr auto transition_manifest_magic = "panorama-spherical-view-v2";
constexpr auto transition_name = "observed-transition-mask.png";
bool has_transition(std::string_view selection) {
    return selection=="transition-preview" || selection=="floor-transition-preview";
}
constexpr std::uintmax_t file_limit = 4 * maximum_original_image_pixels + 1024 * 1024;

bool is_inferred(std::string_view selection) {
    if (selection == "panorama" || selection=="transition-preview")
        return false;
    if (selection == "floor-preview" || selection == "floor-preview-seam" || selection == "floor-preview-rim" ||
        selection=="floor-transition-preview")
        return true;
    throw std::invalid_argument("Unknown selected spherical output");
}

std::vector<std::uint8_t> read_asset(const fs::path &path) {
    if (!fs::is_regular_file(fs::symlink_status(path)))
        throw std::runtime_error("Selected spherical asset is missing or not a regular file: " + path.string());
    const auto size = fs::file_size(path);
    if (!size || size > file_limit)
        throw std::runtime_error("Selected spherical asset exceeds its byte budget");
    std::ifstream stream(path, std::ios::binary);
    std::vector<std::uint8_t> bytes(size);
    if (!stream.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(size)) ||
        stream.peek() != std::char_traits<char>::eof() || stream.bad())
        throw std::runtime_error("Selected spherical asset changed while opening");
    return bytes;
}

std::uint64_t fingerprint(std::span<const std::uint8_t> bytes) {
    std::uint64_t state = 14695981039346656037ULL;
    for (const auto value : bytes)
        state = (state ^ value) * 1099511628211ULL;
    return state;
}

struct Binding {
    std::uintmax_t bytes = 0;
    std::uint64_t hash = 0;
};

Binding file_binding(const fs::path &path) {
    const auto bytes = read_asset(path);
    return {bytes.size(), fingerprint(bytes)};
}

std::vector<std::uint8_t> read_bound_asset(const fs::path &path, Binding expected) {
    auto bytes = read_asset(path);
    if (bytes.size() != expected.bytes || fingerprint(bytes) != expected.hash)
        throw std::runtime_error("Spherical result asset does not match its manifest: " + path.string());
    return bytes;
}
} // namespace

void write_spherical_view_manifest(const std::filesystem::path &result, std::string_view selection) {
    const auto inferred = is_inferred(selection);
    const auto base = std::string(selection);
    const auto image = file_binding(result / (base + ".png"));
    const auto mask = inferred ? file_binding(result / (base + "-inferred.png")) : Binding{};
    const auto transition=has_transition(selection) || (selection=="floor-preview-rim" &&
        fs::is_regular_file(fs::symlink_status(result/transition_name)));
    const auto blend=transition ? file_binding(result / transition_name) : Binding{};
    std::ofstream output(result / manifest_name);
    output << (transition ? transition_manifest_magic : manifest_magic) << '\n'
           << selection << ' ' << image.bytes << ' ' << image.hash << ' ' << mask.bytes << ' ' << mask.hash;
    if (transition)
        output << ' ' << blend.bytes << ' ' << blend.hash;
    output << '\n';
    output.close();
    if (!output)
        throw std::runtime_error("Cannot write the spherical view manifest");
}

PublishedSphericalView read_spherical_view_manifest(const std::filesystem::path &result) {
    const auto path = result / manifest_name;
    if (!fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path) > 1024)
        throw std::invalid_argument("A completed C++ spherical view manifest is required");
    std::ifstream input(path);
    std::string magic, selection;
    Binding image,mask,blend;
    if (!(input >> magic >> selection >> image.bytes >> image.hash >> mask.bytes >> mask.hash) ||
        (magic!=manifest_magic && magic!=transition_manifest_magic) ||
        !image.bytes || image.bytes>file_limit || mask.bytes>file_limit)
        throw std::invalid_argument("Invalid spherical view manifest");
    const bool transition=magic==transition_manifest_magic;
    if ((!transition && has_transition(selection)) ||
        (transition && !has_transition(selection) && selection!="floor-preview-rim") ||
        (transition && (!(input>>blend.bytes>>blend.hash) || !blend.bytes || blend.bytes>file_limit)))
        throw std::invalid_argument("Invalid spherical colour transition declaration");
    input >> std::ws;
    if (!input.eof() || input.bad())
        throw std::invalid_argument("Unexpected data in spherical view manifest");
    const auto inferred = is_inferred(selection);
    if ((inferred && !mask.bytes) || (!inferred && (mask.bytes || mask.hash)))
        throw std::invalid_argument("Spherical view manifest inference declaration differs");
    auto pixels = read_bound_asset(result / (selection + ".png"), image);
    auto annotation = inferred ? read_bound_asset(result / (selection + "-inferred.png"), mask)
                               : std::vector<std::uint8_t>{};
    auto transition_pixels=transition ? read_bound_asset(result/transition_name,blend) : std::vector<std::uint8_t>{};
    return {std::move(pixels),std::move(annotation),std::move(transition_pixels)};
}
} // namespace panorama
