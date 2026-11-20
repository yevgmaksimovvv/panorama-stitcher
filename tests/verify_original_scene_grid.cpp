#include "native_probe_io.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <iterator>

using namespace verification::native_io;
using V = long double;
using Vec = std::array<V, 2>;
struct Grid { std::size_t original_w, original_h, working_w, working_h; };

Vec apply_grid(Vec point, const Grid &grid, bool lift) {
    const V sx = V(grid.original_w) / grid.working_w, sy = V(grid.original_h) / grid.working_h;
    return lift ? Vec{(point[0] + .5L) * sx - .5L, (point[1] + .5L) * sy - .5L}
                : Vec{(point[0] + .5L) / sx - .5L, (point[1] + .5L) / sy - .5L};
}
Vec map_point(const std::vector<std::string> &row, Vec point) {
    std::array<V, 3> result{};
    for (unsigned r = 0; r < 3; ++r)
        result[r] = std::stold(row[3*r+1])*point[0] + std::stold(row[3*r+2])*point[1] + std::stold(row[3*r+3]);
    return {result[0]/result[2],result[1]/result[2]};
}
int main(int argc, char **argv) try {
    require(argc >= 4, "Provide run folder, audit folder and all original JPEGs");
    const fs::path run=argv[1], audit=argv[2], validation=run/"scene-geometry/selection/camera-validation";
    const auto entries=csv(run/"source-grids.csv",10);
    const auto audited=csv(audit/"sources.csv",4);
    require(entries.size()==std::size_t(argc-3)&&entries.size()==audited.size(),"Original source count differs");
    std::vector<Grid> grids;
    std::size_t input_pixels=0;
    for (std::size_t i=0;i<entries.size();++i) {
        const auto &row=entries[i];
        const auto image=panorama::read_rgb8(argv[i+3]);
        const Grid grid{index(row[1]),index(row[2]),index(row[4]),index(row[5])};
        require(index(row[0])==i&&image.width==grid.original_w&&image.height==grid.original_h,"Original decoded dimensions differ");
        std::uint64_t fingerprint=14695981039346656037ULL;
        const auto append=[&](unsigned char byte){fingerprint=(fingerprint^byte)*1099511628211ULL;};
        for(std::uint64_t size:{image.width,image.height})
            for(unsigned byte=0;byte<8;++byte)append((size>>(byte*8))&255);
        for(auto byte:image.pixels)append(byte);
        require(row[3]==std::to_string(fingerprint)&&audited[i][3]==row[3]&&index(audited[i][0])==i&&
                    index(audited[i][1])==image.width&&index(audited[i][2])==image.height,
                "Audit was not bound to the decoded original RGB");
        const auto original_to_working=apply_grid({0,0},grid,false);
        require(std::abs(std::stold(row[6])-V(grid.working_w)/grid.original_w)<1e-15L&&
                std::abs(std::stold(row[7])-V(grid.working_h)/grid.original_h)<1e-15L&&
                std::abs(std::stold(row[8])-original_to_working[0])<1e-15L&&
                std::abs(std::stold(row[9])-original_to_working[1])<1e-15L,"Saved half-pixel map differs");
        grids.push_back(grid);
        input_pixels+=image.width*image.height;
    }
    const auto coarse=csv(run/"working-geometry/coarse-fitting.csv",7), native=csv(validation/"fitting-matches.csv",7);
    require(!coarse.empty()&&coarse.size()==native.size(),"Lost fitting rows when returning to originals");
    V max_point_error=0;
    for(std::size_t i=0;i<coarse.size();++i) {
        const auto &a=coarse[i],&b=native[i];
        require(a[0]==b[0]&&a[1]==b[1]&&a[6]==b[6],"Changed fitting provenance/weight");
        for(unsigned side=0;side<2;++side) {
            const auto column=2+2*side;
            const auto expected=apply_grid({std::stold(a[column]),std::stold(a[column+1])},grids.at(index(a[side])),true);
            max_point_error=std::max(max_point_error,std::hypot(expected[0]-std::stold(b[column]),expected[1]-std::stold(b[column+1])));
        }
    }
    std::ifstream stream(validation/"metrics.json");
    const std::string json{std::istreambuf_iterator<char>(stream),{}}, key="\"reference\":";
    const auto start=json.find(key);
    require(start!=std::string::npos,"Missing reference slot");
    const auto &reference=grids.at(std::stoul(json.substr(start+key.size())));
    const auto working_pose=csv(run/"working-geometry/diagnostic-poses.csv",10), sampling=csv(audit/"sampling-poses.csv",10);
    require(sampling.size()==working_pose.size()&&sampling.size()==grids.size(),"Lost original sampling poses");
    V max_pose_error=0;
    std::size_t pose_probes=0;
    for(std::size_t i=0;i<grids.size();++i) {
        require(index(sampling[i][0])==i&&index(working_pose[i][0])==i,"Reordered sampling poses");
        for(V v:{.1L,.5L,.9L}) for(V u:{.1L,.5L,.9L}) {
            const Vec p{u*grids[i].original_w-.5L,v*grids[i].original_h-.5L};
            const auto working=apply_grid(p,grids[i],false);
            const auto expected=apply_grid(map_point(working_pose[i],working),reference,true);
            const auto actual=map_point(sampling[i],p);
            max_pose_error=std::max(max_pose_error,std::hypot(expected[0]-actual[0],expected[1]-actual[1]));
            ++pose_probes;
        }
    }
    require(max_point_error<1e-8L&&max_pose_error<1e-7L,"Independent lifting error exceeds numerical tolerance");
    std::cout<<std::setprecision(17)<<"{\"verified\":true,\"original_images\":"<<grids.size()<<",\"original_pixels\":"<<input_pixels
             <<",\"fitting_rows_checked\":"<<coarse.size()<<",\"sampling_pose_probes\":"<<pose_probes
             <<",\"maximum_point_difference_px\":"<<max_point_error<<",\"maximum_pose_difference_px\":"<<max_pose_error<<"}\n";
} catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
