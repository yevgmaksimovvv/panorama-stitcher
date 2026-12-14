#include "fisheye_factory_aperture.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace panorama;
using namespace panorama::fisheye_cli;
constexpr int side=256;
constexpr Point2d centre{127.5,127.5};
void require(bool ok,const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

RgbImage single_channel_disk() {
    RgbImage image{side,side,std::vector<std::uint8_t>(3*side*side)};
    for(int y=0;y<side;++y) for(int x=0;x<side;++x) {
        if (std::hypot(x-centre.x,y-centre.y)<=110.)
            image.pixels[3*(y*side+x)+1]=32;
    }
    return image;
}

FisheyeApertureReview observed_rays() {
    FisheyeApertureReview rims;
    rims.step=1.;
    for(std::size_t angle=0;angle<360;++angle) {
        const double a=angle*std::numbers::pi/180.;
        FisheyeRimObservation ray;
        ray.angle=angle;
        ray.held_out=(angle/5)%3==1;
        ray.state=FisheyeRimState::rim;
        ray.pixel={centre.x+109.*std::cos(a),centre.y+109.*std::sin(a)};
        ray.fit_error=.5;
        rims.observations.push_back(ray);
    }
    return rims;
}
}

int main() try {
    const auto image=single_channel_disk();
    const auto rims=observed_rays();
    const auto bound=measure_factory_inner_disk(image,rims,1,centre,120.);
    require(bound.disk.has_value() && bound.usable_radius<109. && bound.usable_radius>100.,
            "Native light from one channel did not certify the interior");
    require(bound.disk->measured_radius==bound.disk->usable_radius,
            "The unobserved outer rim became available for sampling");
    const auto capped=measure_factory_inner_disk(image,rims,1,centre,99.);
    require(capped.disk && capped.usable_radius==99. &&
            !capped.disk->contains_interpolation_taps({centre.x+99.,centre.y}),
            "Peer cap or interpolation margin was exceeded");

    FisheyeAcquiredAperture clipped{8,8,std::nullopt};
    clipped.native_rows.assign(8,{1,6});
    clipped.native_rows[3]={3,5};
    require(clipped.contains_interpolation_taps({3.1,2.4}) &&
            !clipped.contains_interpolation_taps({2.9,2.4}),
            "Both bilinear rows must contain every contributing column");
    clipped.native_rows[3]={};
    require(!clipped.contains_interpolation_taps({3.,3.}) &&
            !clipped.covers_cell({3.,2.8},1.,0.,0.,.25) && clipped.contains_interpolation_taps({3.,2.}),
            "A missing native scanline must refuse taps and cell footprints");
    std::size_t measured_centres=0;
    for (auto &row:bound.native_rows) if(row.first<=row.last) {
        require(row.last<side,"An observed row escaped the native image");
        measured_centres+=row.last-row.first+1;
    }
    require(measured_centres==bound.supported_centres && measured_centres>0,
            "The aperture ledger did not replay the supported native centres");

    auto empty=image;
    std::ranges::fill(empty.pixels,0);
    require(!measure_factory_inner_disk(empty,rims,1,centre,120.).disk,
            "A dark sensor was accepted on its peer's evidence");

    auto sparse=rims;
    std::erase_if(sparse.observations,[](const auto &p){return p.held_out && p.angle>=180;});
    require(!measure_factory_inner_disk(image,sparse,1,centre,120.).disk,"A missing hemisphere passed validation");

    auto smaller=rims;
    for(auto &p:smaller.observations) if(p.held_out){
        p.pixel.x=centre.x+.8*(p.pixel.x-centre.x);
        p.pixel.y=centre.y+.8*(p.pixel.y-centre.y);
    }
    require(!measure_factory_inner_disk(image,smaller,1,centre,120.).disk,
            "The proposed disk was resized using held-out evidence");

    auto contradicted=rims;
    for(auto &p:contradicted.observations) if(p.held_out && p.angle%2==0){
        p.fit_error=40.;p.pixel={centre.x+10.,centre.y};
    }
    require(!measure_factory_inner_disk(image,contradicted,1,centre,120.).disk,
            "Contradictory independent bounds were discarded");
    std::cout<<"Native hull, held-out refusal and peer-cap controls passed\n";
} catch(const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
