#pragma once

#include "../fisheye_factory_geometry.hpp"
#include "panorama/codecs.hpp"
#include <opencv2/imgproc.hpp>
#include <stb_image.h>
#include <fstream>
#include <iomanip>
#include "../fisheye_mixed_calibration.hpp"
#include "../fisheye_mixed_export.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/resampling.hpp"

#include <sstream>
#include <iostream>

namespace {
namespace fs=std::filesystem;
using namespace panorama;
using namespace panorama::fisheye_cli;

struct Camera {
    MixedOpticsCamera model;
    FisheyeSensor sensor;
    FisheyeAcquiredAperture aperture;
};

std::vector<std::string> split(const std::string &line) {
    std::istringstream input(line);
    std::string cell;
    std::vector<std::string> row;
    while(std::getline(input,cell,','))row.push_back(cell);
    return row;
}
std::string source_path(std::string_view field) {
    if (field.size()<2 || field.front()!='"' || field.back()!='"')
        throw std::runtime_error("Missing quoted original path");
    field.remove_prefix(1);
    field.remove_suffix(1);
    std::string path;
    for (std::size_t i=0;i<field.size();++i) {
        const auto c=field[i];
        if (c=='"' && (++i==field.size() || field[i]!='"'))
            throw std::runtime_error("Invalid quoted original path");
        path.push_back(c);
    }
    return path;
}

struct Rig {
    RgbImage owners;
    std::vector<RgbImage> decoded;
    std::vector<cv::Mat> gray;
    std::vector<Camera> cameras;
    explicit Rig(const fs::path &run):owners(read_rgb8(run/"result/source-map.png")) {
    std::ifstream sources(run/"logs/sources.csv"),calibration(run/"logs/calibration/cameras.csv");
    if(!sources || !calibration)throw std::runtime_error("Source or camera ledger missing");
    std::string line;
    std::getline(sources,line);
    std::getline(calibration,line);
    const bool calibrated_quintic=line.ends_with(",quintic_coefficient_per_rad4");
    while(std::getline(calibration,line)) {
        const auto row=split(line);
        const auto frame=cameras.size();
        if(row.size()!=(calibrated_quintic?19U:18U) || std::stoull(row[0])!=frame || row[3]!="equidistant" || row[8]!="1")
            throw std::runtime_error("Unsupported diagnostic input camera");
        if(!std::getline(sources,line))throw std::runtime_error("Source list too short");
        const auto comma=line.find(',');
        const auto path_column=line.find(',',comma+1);
        if(comma==line.npos || path_column==line.npos || std::stoull(line.substr(0,comma))!=frame)
            throw std::runtime_error("Wrong source order");
        const auto path=source_path(std::string_view(line).substr(path_column+1));
        const auto previous=std::string_view(line).substr(comma+1,path_column-comma-1);
        if (file_sha256(path)!=previous) throw std::runtime_error("Original changed during local repair: "+path);
        decoded.push_back(read_rgb8(path,maximum_resampling_source_pixels));
        if (file_sha256(path)!=previous) throw std::runtime_error("Original changed while decoding: "+path);
        const auto &original=decoded.back();
        const auto proof=measure_fisheye_aperture(original,true,true);
        if(!proof.aperture)throw std::runtime_error("Diagnostic originally requires a measured circular aperture");
        Homography pose;
        for(std::size_t i=0;i<9;++i)
            pose[i]=std::stod(row[i+9]);
        MixedOpticsCamera model{{std::stoull(row[1]),std::stoull(row[2])},std::stod(row[4]),
            std::stod(row[5]),{std::stod(row[6]),std::stod(row[7])},pose};
        if(calibrated_quintic)model.quintic=std::stod(row[18]);
        cameras.push_back({model,model.sensor(),{original.width,original.height,proof.aperture}});
    }
    if(std::getline(sources,line) || cameras.size()<2)throw std::runtime_error("Incomplete exact optical rig");
    for(const auto &image:decoded) {
        cv::Mat rgb(int(image.height),int(image.width),CV_8UC3,const_cast<std::uint8_t*>(image.pixels.data()));
        cv::Mat gray_image; cv::cvtColor(rgb,gray_image,cv::COLOR_RGB2GRAY); gray.push_back(std::move(gray_image));
    }
    }
    std::optional<cv::Point2d> project(std::size_t f,capture_calibration::Ray ray) const {
        const auto &camera=cameras.at(f);
        const auto &m=*camera.model.optical_to_reference;
        const auto px=camera.sensor.coordinate({m[0]*ray[0]+m[3]*ray[1]+m[6]*ray[2],
             m[1]*ray[0]+m[4]*ray[1]+m[7]*ray[2],m[2]*ray[0]+m[5]*ray[1]+m[8]*ray[2]});
        if(!px)return {};
        const auto &original=decoded[f];
        const auto grid=camera.model.working;
        const Point2d native{(px->x+.5)*original.width/grid.width-.5,(px->y+.5)*original.height/grid.height-.5};
        if(!camera.aperture.contains_interpolation_taps(native))return {};
        return cv::Point2d(native.x,native.y);
    }
};
}

#include <numbers>
#include <map>

namespace {
using Ray=capture_calibration::Ray;
using Edge=std::pair<std::size_t,std::size_t>;
constexpr double chart_step=2.*std::numbers::pi/2048.;

struct EdgeEvidence {
    FactoryEdgeStatus state;
    std::pair<std::size_t,std::size_t> pair;
    bool primary;
};
FactoryEdgeStatus status(std::string_view s) {
    if(s=="aligned")return FactoryEdgeStatus::aligned;
    if(s=="displaced")return FactoryEdgeStatus::displaced;
    if(s=="unmeasured")return FactoryEdgeStatus::unmeasured;
    throw std::runtime_error("Unrecognized seam audit decision");
}
std::map<Edge,EdgeEvidence> evidence(const fs::path &dir) {
    std::ifstream main(dir/"seam-geometry.csv"),extra(dir/"seam-geometry-additional.csv");
    if(!main||!extra)throw std::runtime_error("Missing geometry audit");
    std::string line;
    std::map<Edge,EdgeEvidence> edges;
    std::getline(main,line);
    while(std::getline(main,line)){
        const auto fields=split(line);
        const Edge id{std::stoull(fields.at(0)),std::stoull(fields.at(1))};
        if(!edges.emplace(id,EdgeEvidence{status(fields.at(3)),{std::stoull(fields.at(7)),std::stoull(fields.at(8))},true}).second)
            throw std::runtime_error("Duplicate original edge");
    }
    std::getline(extra,line);
    while(std::getline(extra,line)) {
        const auto fields=split(line);
        const Edge id{std::stoull(fields.at(0)),std::stoull(fields.at(1))};
        auto &entry=edges.at(id);
        if(entry.state!=FactoryEdgeStatus::unmeasured)throw std::runtime_error("Oblique audit replaced measured evidence");
        entry.state=status(fields.at(5));entry.primary=false;
    }
    return edges;
}
Ray raster_ray(std::size_t w,std::size_t h,std::size_t p) {
    const auto d=equirectangular_direction({double(p%w),double(p/w)},w,h);
    return {d.x,d.y,d.z};
}
Ray edge_ray(std::size_t w,std::size_t h,const Edge &e) {
    return cv::normalize(raster_ray(w,h,e.first)+raster_ray(w,h,e.second));
}


double smooth(double value) {
    const auto t=std::clamp(value,0.,1.);
    return t*t*(3.-2.*t);
}

[[maybe_unused]] void compare(const std::map<Edge,EdgeEvidence> &before,
        const std::map<Edge,EdgeEvidence> &after,std::ostream &out) {
    using Status=FactoryEdgeStatus;
    std::size_t corrected=0,obscured=0,lost=0,primary_lost=0,newly_bad=0,unknown_aligned=0,stays_displaced=0;
    if(before.size()!=after.size())throw std::runtime_error("Frozen owner edges changed");
    for(const auto &[coord,old]:before) {
        const auto &test=after.at(coord);
        if(old.pair!=test.pair)throw std::runtime_error("Owner pairs changed");
        if(old.state==Status::displaced){
            corrected+=test.state==Status::aligned;
            obscured+=test.state==Status::unmeasured;
            stays_displaced+=test.state==Status::displaced;
        }
        lost+=old.state==Status::aligned&&test.state!=Status::aligned;
        primary_lost+=old.state==Status::aligned&&old.primary&&!(test.state==Status::aligned&&test.primary);
        newly_bad+=old.state!=Status::displaced&&test.state==Status::displaced;
        unknown_aligned+=old.state==Status::unmeasured&&test.state==Status::aligned;
    }
    out<<"{\"corrected_previously_displaced\":"<<corrected<<",\"unconfirmed_previously_displaced\":"<<obscured
       <<",\"remaining_previously_displaced\":"<<stays_displaced<<",\"lost_previous_alignment\":"<<lost
       <<",\"lost_primary_alignment\":"<<primary_lost<<",\"newly_displaced\":"<<newly_bad
       <<",\"newly_aligned\":"<<unknown_aligned<<"}\n";
}
}
