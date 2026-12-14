#pragma once

#include "panorama/fisheye_rotation.hpp"
#include "panorama/fisheye_aperture.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace panorama::fisheye_cli {

struct DuplicateAuditCamera {
    FisheyeSensor sensor;
    Homography world_to_camera;
    SeriesFrame working_grid;
    std::size_t width, height;
    std::uint64_t fingerprint;
    std::optional<CircularFisheyeAperture> certified_circle;

    std::optional<Point2d> native_coordinate(Direction3d ray) const {
        const auto &m=world_to_camera;
        const auto p=sensor.coordinate({
            m[0]*ray.x+m[1]*ray.y+m[2]*ray.z,
            m[3]*ray.x+m[4]*ray.y+m[5]*ray.z,
            m[6]*ray.x+m[7]*ray.y+m[8]*ray.z
        });
        if (!p) return {};
        return Point2d{(p->x+.5)*width/working_grid.width-.5,
                       (p->y+.5)*height/working_grid.height-.5};
    }
};

struct DuplicateAudit {
    std::size_t charts = 0;
    std::size_t charts_with_sources = 0;
    std::size_t tested_pairs = 0;
    std::size_t witnesses = 0;

    constexpr std::string_view status() const {
        if (witnesses)
            return "duplicate_confirmed";
        if (!charts_with_sources)
            return "no_testable_source_transition";
        if (!tested_pairs)
            return "no_separated_candidate_tested";
        return "no_duplicate_confirmed";
    }
};

std::vector<std::optional<DuplicateAuditCamera>> read_duplicate_audit_cameras(
    const std::filesystem::path &rig,const std::filesystem::path &certified_circles = {});

DuplicateAudit audit_visible_duplicates(std::span<const std::uint8_t> rgba,
    std::size_t width, std::size_t height, std::span<const std::uint8_t> owners,
    std::span<const std::filesystem::path> originals,
    std::span<const std::optional<DuplicateAuditCamera>> cameras,
    const std::filesystem::path &output);

} // namespace panorama::fisheye_cli
