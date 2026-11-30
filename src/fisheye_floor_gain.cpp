#include "panorama/fisheye_floor_gain.hpp"

#include "panorama/image.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/radiometry.hpp"

#include "exposure_compensate.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <set>
#include <stdexcept>

namespace panorama {
namespace {
constexpr double tolerance = NativeBlendConfig{}.maximum_colour_difference;
constexpr int native_block = fisheye_original_crop_radius / 2;
constexpr radiometry::FitConfig fit_config;

int partition(Point2d p) {
    const auto within = [](double v) {
        const auto residue = std::fmod(v, native_block);
        return residue > 1 && residue < native_block - 2;
    };
    if (!within(p.x) || !within(p.y))
        return -1;
    return int(std::fmod(std::floor(p.x / native_block) + std::floor(p.y / native_block), 2));
}
double gap(FloorRgb first, FloorRgb second) {
    double distance = 0;
    for (std::size_t c = 0; c < first.size(); ++c)
        distance = std::max(distance, std::abs(first[c] - second[c]));
    return distance;
}
bool usable(FloorRgb rgb) {
    return std::ranges::all_of(rgb, [](double x) { return x >= 0 && x < 1; });
}
} // namespace

std::vector<std::size_t> fisheye_floor_gain_overlap(const RgbImage &owners, std::size_t seed) {
    const auto w = owners.width, h = owners.height, area = checked_area(w, h);
    if (w != 2 * h || h < 2 || area > 8'000'000 || owners.pixels.size() != 3 * area || seed >= area)
        throw std::invalid_argument("Invalid spherical floor exposure neighbourhood");
    const auto observed = [&](std::size_t p) { return owners.pixels[3 * p + 1] != 0; };
    if (observed(seed))
        return {};
    std::vector<bool> seen(area);
    std::vector<std::size_t> hole{seed};
    seen[seed] = true;
    const auto add = [&](std::size_t q) {
        if (!seen[q] && !observed(q)) {
            seen[q] = true;
            hole.push_back(q);
        }
    };
    for (std::size_t j = 0; j < hole.size(); ++j) {
        const auto p = hole[j], x = p % w, row = p - x;
        add(row + (x + w - 1) % w);
        add(row + (x + 1) % w);
        if (p >= w)
            add(p - w);
        if (p + w < area)
            add(p + w);
    }
    std::ranges::sort(hole);
    const auto ray = [&](std::size_t p) { return equirectangular_direction({double(p % w), double(p / w)}, w, h); };
    Direction3d centre{0, 0, 0};
    for (const auto p : hole) {
        const auto v = ray(p);
        centre = {centre.x + v.x, centre.y + v.y, centre.z + v.z};
    }
    const auto length = std::hypot(centre.x, centre.y, centre.z);
    if (length <= 1e-10)
        return {};
    const auto agreement = [&](std::size_t p) {
        const auto v = ray(p);
        return (centre.x * v.x + centre.y * v.y + centre.z * v.z) / length;
    };
    double least = 1;
    for (const auto p : hole)
        least = std::min(least, agreement(p));
    const auto radius = std::acos(std::clamp(least, -1., 1.));
    if (radius > std::numbers::pi / 4)
        return {};
    // Small holes still need enough angular area to populate two native
    // partitions after the tap guard. Use the existing fit's sample budget.
    const auto sampling_radius=std::sqrt(fit_config.minimum_training+fit_config.minimum_validation)*std::numbers::pi/h;
    const auto edge=std::cos(std::min(std::numbers::pi,radius+std::max(radius/4,sampling_radius)));
    std::vector<std::size_t> overlap;
    for (std::size_t p = 0; p < area; ++p)
        if (observed(p) && agreement(p) >= edge)
            overlap.push_back(p);
    return overlap;
}

std::optional<FloorRgb> apply_fisheye_floor_gain(FloorRgb raw, const FloorRgb &gain) {
    for (std::size_t c = 0; c < raw.size(); ++c) {
        const auto value = raw[c] * gain[c];
        if (!std::isfinite(value) || value < 0 || (raw[c] < 1 && value >= 1))
            return {};
        raw[c] = std::min(1., value);
    }
    return raw;
}

std::optional<FisheyeFloorGain> fit_fisheye_floor_gain(std::span<const FloorGainSample> samples) {
    std::array<std::vector<const FloorGainSample *>, 2> folds;
    std::set<std::pair<double, double>> used;
    for (const auto &row : samples) {
        const auto fold = partition(row.moved_position);
        if (fold < 0 || fold != partition(row.fixed_position) || !usable(row.moved) || !usable(row.fixed))
            continue;
        if (used.emplace(std::floor(row.moved_position.x), std::floor(row.moved_position.y)).second)
            folds[fold].push_back(&row);
    }
    const auto &training = folds[0];
    const auto &validation = folds[1];
    if (training.size() < fit_config.minimum_training || validation.size() < fit_config.minimum_validation)
        return {};
    FisheyeFloorGain fit;
    fit.training = training.size();
    fit.validation = validation.size();
    FloorRgb largest{};
    for (const auto *row : training)
        for (std::size_t c=0;c<largest.size();++c)
            largest[c]=std::max({largest[c],row->fixed[c],row->moved[c]});
    if (std::ranges::any_of(largest,[](double v){return v<=1e-12;}))
        return {};
    if (training.size()>8'000'000)
        return {};
    const int columns=int(training.size());
    std::vector<cv::UMat> images(2);
    const auto pack=[&](cv::UMat &out,bool fixed) {
        cv::Mat pixels(1,columns,CV_8UC3);
        for (int p=0;p<columns;++p) {
            const auto &value=fixed ? training[p]->fixed : training[p]->moved;
            auto &rgb=pixels.at<cv::Vec3b>(0,p);
            for (std::size_t c=0;c<value.size();++c)
                rgb[c]=std::uint8_t(std::lround(127*value[c]/largest[c]));
        }
        pixels.copyTo(out);
    };
    pack(images[0],true);
    pack(images[1],false);
    cv::UMat mask(1,columns,CV_8UC1,cv::Scalar::all(255));
    try {
        vendor::opencv_exposure::ChannelsCompensator upstream{int(fit_config.iterations)};
        upstream.feed(std::vector<cv::Point>(2),images,{{mask,255},{mask,255}});
        const auto gains=upstream.gains();
        if (gains.size()!=2)
            return {};
        for (std::size_t c=0;c<fit.multiplier.size();++c) {
            fit.multiplier[c]=gains[1][c]/gains[0][c];
            if (!(fit.multiplier[c]>=.5 && fit.multiplier[c]<=2))
                return {};
        }
    } catch (const cv::Exception &) {
        return {};
    }
    double old_error = 0, new_error = 0;
    for (const auto *row : validation) {
        const auto adjusted = apply_fisheye_floor_gain(row->moved, fit.multiplier);
        if (!adjusted)
            return {};
        const auto before = gap(row->moved, row->fixed), after = gap(*adjusted, row->fixed);
        fit.prior_pass += before <= tolerance;
        fit.corrected_pass += after <= tolerance;
        old_error += before;
        new_error += after;
    }
    const auto allowed_failures = fit.validation / 20;
    if (fit.validation - fit.corrected_pass > allowed_failures || fit.corrected_pass < fit.prior_pass ||
        new_error >= old_error - 1e-12 * fit.validation)
        return {};
    return fit;
}
} // namespace panorama
