#pragma once

#include "panorama/fisheye_aperture.hpp"

#include <filesystem>
#include <iosfwd>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace panorama {

// Prefer ExifIFD DateTimeOriginal. Fall back to IFD0 DateTime for JPEGs that
// lack a valid capture timestamp. Both dates are ordering hints.
std::optional<std::string> jpeg_datetime_hint(const std::filesystem::path &original);

// Recognize an explicit equirectangular declaration in standard GPano XMP.
// Missing metadata is not evidence that the file contains raw sensor views.
bool jpeg_declares_equirectangular(const std::filesystem::path &file);

struct DeviceApertureReference {
    std::filesystem::path original;
    std::uint64_t fingerprint = 0;
};

struct DeviceApertureCalibration {
    std::string camera;
    std::string capture_time;
    CircularFisheyeAperture disk;
    std::vector<DeviceApertureReference> references;
};

DeviceApertureCalibration measure_device_aperture(const std::filesystem::path &reference_directory);
void write_device_aperture_references(const std::filesystem::path &ledger,
                                      const DeviceApertureCalibration &calibration);
DeviceApertureCalibration replay_device_aperture(const std::filesystem::path &ledger);

// Test the capture signature independently of the filename. Not by itself
// proof of a single sensor: first rule out packed layouts and GPano images.
bool has_pro2_capture_signature(const std::filesystem::path &original);

// Confirm one original JPEG from every lens of a single recorded capture.
bool is_single_pro2_capture(std::span<const std::filesystem::path> originals);
bool is_incomplete_pro2_lens_ring(std::span<const std::filesystem::path> originals);

// Detect native Pro 2 filenames from multiple exposure groups and verify
// the camera identity from at least one file. The selection pass checks the
// complete set, so missing or damaged originals can be reported there.
bool is_pro2_exposure_input(std::span<const std::filesystem::path> originals);

struct DeviceExposure {
    std::filesystem::path original;
    unsigned lens, bracket;
    std::size_t supported_centres;
    std::string_view evidence;
    bool selected = false;
};
struct BracketAperturePair {
    std::filesystem::path primary,witness;
};
struct DeviceExposureSelection {
    std::vector<DeviceExposure> exposures;
    std::vector<std::filesystem::path> selected;
    std::vector<BracketAperturePair> aperture_pairs;
    std::vector<std::string> missing_originals;
};
enum class IncompleteBracketPolicy {
    reject, preserve_witnesses, surviving_lenses_only,
    // Opt-in automatic diagnosis: prefer one bracket across surviving lenses.
    // If none exists, use a measured JPEG from each remaining lens.
    recover_available_lenses
};

struct InsufficientLensPositions : std::invalid_argument {
    InsufficientLensPositions()
        : std::invalid_argument("At least two surviving lens positions are required for an incomplete sphere") {}
};

DeviceExposureSelection select_pro2_exposures(std::span<const std::filesystem::path> originals,
                                              bool preserve_common_exposure=false,
                                              IncompleteBracketPolicy incomplete=IncompleteBracketPolicy::reject,
                                              std::vector<DeviceExposureSelection> *primary_recoveries=nullptr);

struct BracketApertureWitness {
    std::filesystem::path original;
    std::uint64_t fingerprint;
    std::size_t inset;
};
struct BracketAperture {
    FisheyeAcquiredAperture aperture;
    BracketApertureWitness witness;
};
std::optional<BracketAperture> bracket_aperture_for(const std::filesystem::path &original,const RgbImage &image,
                                                     const std::filesystem::path &witness);
std::optional<FisheyeAcquiredAperture> replay_bracket_aperture(const std::filesystem::path &original,
                                                               const RgbImage &image,
                                                               const BracketApertureWitness &witness);
std::vector<std::optional<BracketApertureWitness>> read_bracket_apertures(const std::filesystem::path &ledger,
                                                                         std::size_t frames);
void write_bracket_aperture(std::ostream &out,std::size_t frame,const BracketApertureWitness &witness);

// Check the capture metadata and observed image signal before borrowing the
// conservative intersection of the apertures of the same physical device.
std::optional<CircularFisheyeAperture> device_aperture_for(const DeviceApertureCalibration &calibration,
                                                         const std::filesystem::path &original,
                                                         const RgbImage &image);

} // namespace panorama
