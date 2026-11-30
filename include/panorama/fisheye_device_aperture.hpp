#pragma once

#include "panorama/fisheye_aperture.hpp"

#include <filesystem>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace panorama {

// Prefer ExifIFD DateTimeOriginal. Fall back to IFD0 DateTime for JPEGs that
// lack a valid capture timestamp. Both dates are ordering hints.
std::optional<std::string> jpeg_datetime_hint(const std::filesystem::path &original);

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

// Confirm one original JPEG from every lens of a single recorded capture.
bool is_single_pro2_capture(std::span<const std::filesystem::path> originals);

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
enum class IncompleteBracketPolicy { reject, preserve_witnesses };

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
