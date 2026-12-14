#pragma once

#include "fisheye_factory_projection.hpp"

#include <array>
#include <iosfwd>
#include <memory>

namespace panorama::fisheye_cli {

struct FactoryAxialSample {
    int column, row;
    double shift;
};

// Node values are shifts along latitude in the optical overlap chart.
// Longitude is periodic. The two fixed outer rows join the nominal mapping.
struct FactoryDisparityGrid {
    static constexpr int columns = 128, rows = 33, spacing = 32;
    static constexpr int period = columns * spacing, chart_height = (rows - 1) * spacing;
    std::array<float, columns * rows> shifts{};
    std::array<bool, columns * rows> observed{};

    float at(int column, int row) const;
    capture_calibration::Ray apply(capture_calibration::Ray unit) const;
    void write(std::ostream& out) const;
};

std::shared_ptr<const FactoryDisparityGrid> validate_factory_disparity(
    std::span<const FactoryAxialSample> samples, std::ostream& folds);

} // namespace panorama::fisheye_cli
