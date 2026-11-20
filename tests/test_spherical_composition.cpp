#include "panorama/spherical_composition.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include "native_probe_io.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>

namespace {
using namespace panorama;
using verification::native_io::require;
namespace fs = std::filesystem;

constexpr double pi = std::numbers::pi;
constexpr std::size_t sensor_width = 241, sensor_height = 161;
constexpr double focal = 140;

Homography yaw_matrix(double yaw) {
    const auto c = std::cos(yaw), s = std::sin(yaw);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}

std::array<double, 3> analytic_colour(Direction3d ray) {
    return {.28+.09*ray.x+.04*std::sin(14*ray.z+13*ray.y),
            .32+.07*ray.y+.05*std::cos(9*ray.x-21*ray.z),
            .36+.13*ray.z+.04*std::cos(23*ray.x+8*ray.y)};
}

std::uint8_t encode(double value) {
    const auto srgb = value < .0031308 ? 12.92*value : 1.055*std::pow(value, 1/2.4)-.055;
    return std::uint8_t(std::lround(255 * srgb));
}

struct Ring {
    std::vector<RgbImage> images;
    std::vector<RotationCamera> cameras;
    std::vector<double> exposures;
};

Ring ring() {
    Ring out;
    for (std::size_t f = 0; f < 8; ++f) {
        const auto heading = pi * f / 4;
        const auto r = yaw_matrix(heading);
        const auto exposure = 1 + .07 * std::sin(2 * heading) + .16 * std::sin(heading);
        out.cameras.emplace_back(PinholeIntrinsics{sensor_width,sensor_height,focal,focal,120,80},r);
        out.exposures.push_back(exposure);
        RgbImage image{sensor_width,sensor_height,std::vector<std::uint8_t>(3*sensor_width*sensor_height)};
        for (std::size_t y=0;y<sensor_height;++y)
            for (std::size_t x=0;x<sensor_width;++x) {
                const auto u=(double(x)-120)/focal, v=(double(y)-80)/focal;
                const auto norm=std::sqrt(1+u*u+v*v);
                const auto colour=analytic_colour({(r[0]*u+r[2])/norm,v/norm,(r[6]*u+r[8])/norm});
                for (std::size_t c=0;c<3;++c)
                    image.pixels[3*(y*sensor_width+x)+c]=encode(colour[c]*exposure);
            }
        out.images.push_back(std::move(image));
    }
    return out;
}

std::uint16_t expected_mask(Direction3d ray) {
    std::uint16_t mask = 0;
    for (std::size_t f=0;f<8;++f) {
        const auto r=yaw_matrix(pi*f/4);
        const auto native_x=r[0]*ray.x+r[6]*ray.z;
        const auto depth=r[2]*ray.x+r[8]*ray.z;
        if (depth>0 && 2*focal*std::abs(native_x)<=depth*sensor_width &&
            2*focal*std::abs(ray.y)<=depth*sensor_height)
            mask|=std::uint16_t(1U<<f);
    }
    return mask;
}

void periodic(const fs::path &output = {}) {
    const auto fixture=ring();
    const SphericalCompositionConfig config{256, 131072, pi/8};
    const auto result=compose_spherical(fixture.images,fixture.cameras,config);
    std::cout<<"Colour "<<result.colour_supported<<" / seam excess "<<result.maximum_seam_excess
             <<" / wrap neighbours "<<result.wrap_neighbour_edges<<" / wrap seams "<<result.wrap_seam_edges<<'\n';
    require(result.colour_supported && result.seams_supported() && !result.introduced_clipped_pixels,
            "Compatible analytic ring failed colour or seam validation");
    require(result.cut_wrap_edges==result.wrap_neighbour_edges && result.cut_wrap_edges>0 &&
                result.wrap_seam_edges>0 && result.energy<=result.initial_energy,
            "Periodic test did not optimize and measure a cut crossing");
    for (std::size_t f=0;f<fixture.cameras.size();++f)
        for (auto gain:result.applied_gains[f])
            require(std::abs(gain*fixture.exposures[f]-1)<.004,
                    "Estimated global exposure gain differs from the known exposure");
    std::size_t covered=0;
    int maximum_colour_error=0;
    for (std::size_t p=0;p<result.coverage.size();++p) {
        const auto longitude=((p%config.width+.5)/config.width-.5)*2*pi+config.longitude_offset;
        const auto latitude=(.5-(p/config.width+.5)/(config.width/2))*pi;
        const Direction3d ray{std::cos(latitude)*std::sin(longitude),-std::sin(latitude),
                              std::cos(latitude)*std::cos(longitude)};
        const auto mask=expected_mask(ray);
        require(mask==result.coverage[p],"Output coverage differs from independent pinhole projection");
        if (mask) {
            ++covered;
            require(result.owner[p]<8 && (mask&(1U<<result.owner[p])),"Selected RGB comes from an absent ray");
            const auto rgb=analytic_colour(ray);
            for (std::size_t c=0;c<3;++c)
                maximum_colour_error=std::max(maximum_colour_error,
                    std::abs(int(result.rgb.pixels[3*p+c])-int(encode(rgb[c]))));
        } else
            require(result.owner[p]==255 && !result.rgb.pixels[3*p] && !result.rgb.pixels[3*p+1] &&
                        !result.rgb.pixels[3*p+2],"Missing rays synthesized output colour");
    }
    std::cout<<"All coverage checked, acquired "<<covered<<" / "<<result.coverage.size()
             <<" / maximum RGB8 error "<<maximum_colour_error<<'\n';
    require(covered==result.covered && covered<result.coverage.size() && maximum_colour_error<=2,
            "Acquired detail or transparent polar gaps changed");
    auto bounded=config;
    bounded.maximum_seam_nodes=300;
    const auto coarse=compose_spherical(fixture.images,fixture.cameras,bounded);
    require(coarse.seam_nodes<=300 && coarse.seam_width<config.width && coarse.coverage==result.coverage &&
                coarse.coverage_fallback_pixels && coarse.covered==covered,
            "Coarsening the cut removed output support or exceeded budget");
    if (!output.empty()) {
        std::vector<NativeGeometryPair> pairs{{0,7,true}};
        for (std::size_t f=0;f<7;++f)
            pairs.push_back({f,f+1,true});
        const auto poses=rotation_camera_pose_matrices(fixture.cameras,0);
        const auto review=review_rotation_camera_images(fixture.images,poses,pairs,0);
        write_spherical_loop_review(output,fixture.images,&review,config);
    }
}

void unobserved_cut() {
    const std::vector<RotationCamera> cameras{
        {{200,120,100,100,99.5,59.5},yaw_matrix(3*pi/4)},
        {{200,120,100,100,99.5,59.5},yaw_matrix(-3*pi/4)}};
    const std::vector<RgbImage> images{{200,120,std::vector<std::uint8_t>(3*200*120,30)},
                                       {200,120,std::vector<std::uint8_t>(3*200*120,200)}};
    const auto result=compose_spherical(images,cameras,{64,131072,0});
    require(result.cut_wrap_edges && result.cut_wrap_edges==result.wrap_seam_edges &&
                result.wrap_seam_edges==result.unmeasured_seams &&
                !result.colour_supported && !result.seams_supported(),
            "A cross-cut transition without a common source was accepted");
}

void conflicting_cut() {
    const std::vector<RotationCamera> cameras{
        {{200,120,80,100,99.5,59.5},yaw_matrix(3*pi/4)},
        {{200,120,80,100,99.5,59.5},yaw_matrix(-3*pi/4)}};
    const std::vector<RgbImage> images{{200,120,std::vector<std::uint8_t>(3*200*120,30)},
                                       {200,120,std::vector<std::uint8_t>(3*200*120,253)}};
    const auto result=compose_spherical(images,cameras,{64,131072,0});
    require(result.cut_wrap_edges && result.conflicting_seams && result.maximum_seam_excess>.5 &&
                !result.colour_supported && !result.seams_supported(),
            "Forced cross-source radiance jump was counted as a safe seam");
}

void periodic_repair() {
    const std::array<double, 2> headings{pi-.62,-pi+.62};
    std::vector<RotationCamera> cameras;
    std::vector<RgbImage> images;
    constexpr std::size_t width=321,height=241;
    constexpr double f=160;
    for (std::size_t slot=0;slot<headings.size();++slot) {
        const auto r=yaw_matrix(headings[slot]);
        cameras.emplace_back(PinholeIntrinsics{width,height,f,f,160,120},r);
        RgbImage image{width,height,std::vector<std::uint8_t>(3*width*height,90)};
        if (slot==1) {
            for (std::size_t x=0;x<width;++x) {
                const auto u=(double(x)-160)/f;
                const auto longitude=std::atan2(r[0]*u+r[2],r[6]*u+r[8]);
                if (std::abs(std::remainder(longitude-pi,2*pi))<.06)
                    for (std::size_t y=100;y<=140;++y)
                        std::fill_n(image.pixels.data()+3*(y*width+x),3,253);
            }
        }
        images.push_back(std::move(image));
    }
    const SphericalCompositionConfig coarse_config{256,512,0,false};
    const auto coarse=compose_spherical(images,cameras,coarse_config);
    auto config=coarse_config;
    config.refine_seams=true;
    const auto repaired=compose_spherical(images,cameras,config);
    std::cout<<"Periodic repair: failures "<<coarse.conflicting_seams<<" -> "<<repaired.conflicting_seams
             <<" / wrapped edges in local solve "<<repaired.repair_wrap_edges
             <<" / changed pixels "<<repaired.repaired_source_pixels<<'\n';
    require(coarse.wrap_seam_edges && coarse.conflicting_seams && repaired.repair_adopted_cuts &&
                repaired.repair_wrap_edges && repaired.repaired_source_pixels &&
                repaired.conflicting_seams<coarse.conflicting_seams,
            "Full-resolution repair did not remove a real conflict across the longitude cut");
    require(coarse.coverage==repaired.coverage && coarse.applied_gains==repaired.applied_gains &&
                repaired.unmeasured_seams<=coarse.unmeasured_seams &&
                repaired.introduced_clipped_pixels<=coarse.introduced_clipped_pixels &&
                repaired.repair_work_nodes<=4*config.maximum_repair_nodes,
            "Periodic seam repair changed coverage, colour, observation or work limits");
    for (std::size_t i=0;i<coarse.seam_risk.size();++i)
        require(repaired.seam_risk[i]<=1 || repaired.seam_risk[i]<=coarse.seam_risk[i],
                "An originally safe pixel gained a failed transition");
    config.maximum_repair_nodes=32;
    const auto bounded=compose_spherical(images,cameras,config);
    require(bounded.repair_budget_refusals && !bounded.repair_adopted_cuts && bounded.owner==coarse.owner &&
                bounded.coverage==coarse.coverage && bounded.conflicting_seams==coarse.conflicting_seams,
            "Budget refusal silently modified the seam");
}
} // namespace

int main(int argc,char **argv) try {
    require(argc==2 || argc==3,"Supply spherical test and optional output folder");
    const std::string_view mode=argv[1];
    if (mode=="periodic")
        periodic(argc==3?fs::path(argv[2]):fs::path{});
    else if (mode=="unobserved_cut" && argc==2)
        unobserved_cut();
    else if (mode=="conflicting_cut" && argc==2)
        conflicting_cut();
    else if (mode=="periodic_repair" && argc==2)
        periodic_repair();
    else
        throw std::invalid_argument("Unknown spherical composition test");
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
