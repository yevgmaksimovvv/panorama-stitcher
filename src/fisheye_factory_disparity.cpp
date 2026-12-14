#include "fisheye_factory_disparity.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>

namespace panorama::fisheye_cli {
float FactoryDisparityGrid::at(int column, int row) const {
    return shifts[row * columns + (column + columns) % columns];
}

capture_calibration::Ray FactoryDisparityGrid::apply(capture_calibration::Ray unit) const {
    const double longitude = std::atan2(unit[1], unit[0]);
    double latitude = std::atan2(unit[2], std::hypot(unit[0], unit[1]));
    constexpr double scale = period / (2 * capture_calibration::pi);
    const double x = (longitude * scale - .5) / spacing;
    const double y = (latitude * scale + chart_height * .5 - .5) / spacing;
    if (y <= 0 || y >= rows - 1) return unit;
    const int i = int(std::floor(x)), j = int(std::floor(y));
    const auto top = std::lerp(at(i,j), at(i+1,j), x-i);
    const auto bottom = std::lerp(at(i,j+1), at(i+1,j+1), x-i);
    latitude += std::lerp(top, bottom, y-j) / scale;
    return {std::cos(longitude)*std::cos(latitude), std::sin(longitude)*std::cos(latitude), std::sin(latitude)};
}

void FactoryDisparityGrid::write(std::ostream& out) const {
    out << "azimuth_node,latitude_node,shift_chart_px,native_measurement\n"
        << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (int j=0; j<rows; ++j) for (int i=0; i<columns; ++i)
        out << i << ',' << j << ',' << at(i,j) << ',' << int(observed[j*columns+i]) << '\n';
}

namespace {
FactoryDisparityGrid interpolate(std::span<const FactoryAxialSample> samples, int heldout) {
    FactoryDisparityGrid grid;
    for (const auto& s : samples) if (s.column % 2 != heldout) {
        const auto k = s.row * grid.columns + s.column;
        grid.observed[k] = true;
        grid.shifts[k] = float(s.shift);
    }
    // Harmonic interpolation with measured nodes and outer rows held fixed.
    for (int iteration=0; iteration<2048; ++iteration) {
        float largest = 0;
        for (int j=1; j<grid.rows-1; ++j) for (int i=0; i<grid.columns; ++i) {
            const auto k = j * grid.columns + i;
            if (grid.observed[k]) continue;
            const auto value = .25f*(grid.at(i-1,j)+grid.at(i+1,j)+grid.at(i,j-1)+grid.at(i,j+1));
            largest = std::max(largest, std::abs(value-grid.shifts[k]));
            grid.shifts[k] = value;
        }
        if (largest < .001f) break;
    }
    return grid;
}
}

std::shared_ptr<const FactoryDisparityGrid> validate_factory_disparity(
        std::span<const FactoryAxialSample> samples, std::ostream& folds) {
    using Grid = FactoryDisparityGrid;
    std::array<bool, Grid::columns*Grid::rows> seen{};
    for (const auto& s : samples) {
        if (s.column<0 || s.column>=Grid::columns || s.row<=0 || s.row>=Grid::rows-1 ||
            !std::isfinite(s.shift) || seen[s.row*Grid::columns+s.column]) return {};
        seen[s.row*Grid::columns+s.column] = true;
    }
    folds << "heldout_columns,count,sectors,prior_sum_abs,after_sum_abs,prior_p95,after_p95,prior_within4,after_within4\n";
    bool accepted = true;
    for (int fold : {0,1}) {
        const auto model = interpolate(samples,fold);
        std::vector<double> prior, refined;
        double before=0, after=0;
        std::size_t old_inliers=0, new_inliers=0;
        std::array<bool,16> sectors{};
        for (const auto& s : samples) if (s.column % 2 == fold) {
            const auto a=std::abs(s.shift), b=std::abs(s.shift-model.at(s.column,s.row));
            prior.push_back(a); refined.push_back(b);
            before+=a; after+=b;
            constexpr auto tolerance = 2.*Grid::period/2048.;
            old_inliers+=a<=tolerance; new_inliers+=b<=tolerance;
            sectors[s.column*sectors.size()/Grid::columns]=true;
        }
        const auto coverage=std::ranges::count(sectors,true);
        folds << fold << ',' << prior.size() << ',' << coverage << ',' << before << ',' << after << ',';
        if (prior.empty()) {folds << ",,0,0\n"; accepted=false; continue;}
        std::ranges::sort(prior); std::ranges::sort(refined);
        const auto q=(prior.size()-1)*95/100;
        folds << prior[q] << ',' << refined[q] << ',' << old_inliers << ',' << new_inliers << '\n';
        accepted &= prior.size()>=8 && coverage>=3 && after<before && refined[q]<=prior[q] && new_inliers>=old_inliers;
    }
    if (!accepted) return {};
    auto grid=std::make_shared<Grid>(interpolate(samples,-1));
    // Longitude is unchanged and the latitude derivative inside each cell
    // interpolates between the two edge slopes. Both must stay positive.
    for (int j=0; j+1<Grid::rows; ++j) for (int i=0; i<Grid::columns; ++i)
        if (!(Grid::spacing+grid->at(i,j+1)-grid->at(i,j)>0)) return {};
    return grid;
}
} // namespace panorama::fisheye_cli
