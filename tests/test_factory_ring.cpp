#include "fisheye_factory_ring.hpp"
#include <iostream>
#include <sstream>

namespace {
using namespace panorama::fisheye_cli;
using namespace capture_calibration;
void require(bool ok,const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::vector<FactoryRingMatch> sample(const FactoryRingAlignment &model) {
    std::vector<FactoryRingMatch> pairs;
    for (int sector=0;sector<16;++sector) for (int column=0;column<3;++column)
        for (int row=-2;row<=2;++row) {
            const double yaw=2.*pi*(3*sector+column+.5)/48,tilt=row*.035;
            const Ray ray{std::cos(yaw)*std::cos(tilt),std::sin(yaw)*std::cos(tilt),std::sin(tilt)};
            pairs.push_back({ray,model.second_bearing(ray),sector});
        }
    return pairs;
}
}
int main() try {
    using Grid=FactoryDisparityGrid;
    std::vector<FactoryAxialSample> shifts;
    for(int col=0;col<Grid::columns;++col)for(int row=12;row<=20;++row)
        shifts.push_back({col,row,6.+2.*std::cos(2*pi*col/Grid::columns)});
    std::ostringstream axial_folds;
    const auto grid=validate_factory_disparity(shifts,axial_folds);
    require(bool(grid),"A smooth disparity field with interleaved independent support was refused");
    const double scale=Grid::period/(2*pi);
    const auto bearing=[](double lon,double lat){return Ray{std::cos(lon)*std::cos(lat),std::sin(lon)*std::cos(lat),std::sin(lat)};};
    const auto first=bearing(.5/scale,.5/scale);
    const auto moved=grid->apply(first);
    require(std::abs((std::asin(moved[2])-std::asin(first[2]))*scale-8.)<1.e-5,"Wrong grid origin, scale or sign");
    require(cv::norm(grid->apply(bearing(-1.e-8,0))-grid->apply(bearing(1.e-8,0)))<1.e-6,"Broken azimuth wrap");
    require(cv::norm(grid->apply(Ray{0,0,1})-Ray{0,0,1})==0,"Polar ray changed outside the grid");
    auto invalid=shifts;
    for(auto& s:invalid)if(s.column%2)s.shift=-s.shift;
    require(!validate_factory_disparity(invalid,axial_folds),"Contradictory column groups agreed");
    invalid=shifts;
    std::erase_if(invalid,[](const auto& s){return s.column>7;});
    require(!validate_factory_disparity(invalid,axial_folds),"One small sector justified an entire ring");
    invalid=shifts;invalid.push_back(invalid.front());
    require(!validate_factory_disparity(invalid,axial_folds),"A repeated grid cell got another vote");
    invalid=shifts;
    for(auto& s:invalid)s.shift=s.row==16?30.:-30.;
    require(!validate_factory_disparity(invalid,axial_folds),"A locally reversed latitude mapping was accepted");
    const FactoryRingAlignment truth{turn_x(.009)*turn_z(-.023),Ray{.005,-.004,.022},{.006,-.002}};
    auto pairs=sample(truth);
    std::ostringstream ledger;
    auto model=validate_factory_ring(pairs,ledger);
    require(model.has_value(),"An independently supported full ring was refused");
    FactoryCapture capture{};
    capture.camera={Rotation::eye(),turn_y(pi)};
    const auto unseen=cv::normalize(Ray{-.39,.9,.13});
    require(cv::norm(model->camera_ray(capture,0,unseen)-unseen)<1.e-12,"Anchor rays changed");
    require(cv::norm(model->camera_ray(capture,1,unseen)-capture.camera[1]*truth.second_bearing(unseen))<1.e-7,
            "The recovered projection confused sensor and world axes");
    for (auto &p:pairs) if(p.sector%2) p.second=turn_z(.15)*p.second;
    require(!validate_factory_ring(pairs,ledger),"Incompatible held-out sectors were accepted");
    pairs=sample(truth);
    std::erase_if(pairs,[](const auto &p){return p.sector>1;});
    require(!validate_factory_ring(pairs,ledger),"Concentrated support was extrapolated around the ring");
    require(!validate_factory_ring(sample({Rotation::eye(),{0,0,0}}),ledger),"A correct factory alignment was replaced");
    std::cout<<"Whole-ring, axial disparity and refusal controls passed\n";
} catch(const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
