#pragma once

#include "fisheye_factory_orientation.hpp"
#include "fisheye_factory_disparity.hpp"
#include <iosfwd>

namespace panorama::fisheye_cli {

struct FactoryLocalResidualGrid;

struct FactorySharedOptics {
    capture_calibration::Rotation second_to_world;
    capture_calibration::Ray coefficients;
    std::vector<capture_calibration::Ray> protected_axes{};
    double inner_cosine=1.,outer_cosine=1.;
    std::shared_ptr<const FactoryLocalResidualGrid> local_residual{};
    std::shared_ptr<const FactoryDisparityGrid> axial_residual{};

    void write_residuals(const std::filesystem::path &directory) const;

    capture_calibration::Ray camera_ray(const FactoryCapture &capture,std::size_t source,
                                        capture_calibration::Ray world) const;
};

// The first optical view defines the world frame. This warp estimates image
// alignment at the overlap, without attributing the ray offset to scene depth.
struct FactoryRingAlignment {
    capture_calibration::Rotation rotation;
    capture_calibration::Ray offset;
    std::array<double,2> axial_harmonic{};
    bool patch_correlations=false;
    std::shared_ptr<const FactoryDisparityGrid> disparity{};
    std::optional<FactorySharedOptics> shared_optics{};
    std::vector<capture_calibration::Ray> preserve_native{};
    double preserve_inner_cosine=1.,preserve_outer_cosine=1.;

    capture_calibration::Ray second_bearing(capture_calibration::Ray unit) const {
        // Second azimuth harmonic on the overlap circle, vanishing on both
        // optical axes. Cartesian form is continuous across the angular wrap.
        if (disparity) unit=disparity->apply(cv::normalize(unit));
        const auto x=unit[0],y=unit[1];
        const auto axial=axial_harmonic[0]*(x*x-y*y)+2.*axial_harmonic[1]*x*y;
        return cv::normalize(rotation*unit+offset+capture_calibration::Ray{0,0,axial});
    }
    capture_calibration::Ray camera_ray(const FactoryCapture &capture,std::size_t sensor,
                                        capture_calibration::Ray unit) const {
        if (shared_optics) return shared_optics->camera_ray(capture,sensor,unit);
        if(sensor==0)return capture.camera[0]*unit;
        const auto candidate=second_bearing(unit);
        if(preserve_native.empty())return capture.camera[1]*candidate;
        double closest=-1.;
        for(const auto& site:preserve_native)closest=std::max(closest,site.dot(unit));
        if(closest< preserve_outer_cosine)return capture.camera[1]*candidate;
        if(closest>=preserve_inner_cosine)return capture.camera[1]*unit;
        const auto t=(preserve_inner_cosine-closest)/(preserve_inner_cosine-preserve_outer_cosine);
        const auto weight=t*t*(3.-2.*t);
        return capture.camera[1]*cv::normalize((1.-weight)*unit+weight*candidate);
    }
};

struct FactoryRingMatch {
    capture_calibration::Ray first,second;
    int sector;
};

std::optional<FactoryRingAlignment> validate_factory_ring(std::span<const FactoryRingMatch> pairs,
                                                           std::ostream &sector_metrics);
struct FactoryRingCharts { std::array<cv::Mat,2> gray,mask; cv::Mat overlap; };
enum class RingMatcher { sift, patch, axial, shared, refined, dense };
FactoryRingCharts project_factory_overlap(const FactoryCapture &capture,const FactorySharedOptics *model=nullptr);
std::optional<FactoryRingAlignment> fit_factory_ring(const FactoryRingCharts &charts,RingMatcher matcher,
                                                      const std::filesystem::path &sector_metrics,
                                                      std::vector<FactoryRingMatch>* forward_patches=nullptr);
std::optional<FactoryRingAlignment> refine_factory_shared_optics(const FactoryCapture &capture,
    const FactoryRingAlignment &shared,std::span<const FactoryRingMatch> pairs,
    double support_radius,const std::filesystem::path &local_metrics,const std::filesystem::path &axial_metrics);
std::optional<FactoryRingAlignment> fit_factory_shared_optics(const FactoryCapture &capture,
    std::span<const FactoryRingMatch> pairs,const std::filesystem::path &sector_metrics);
}
