#include "panorama/codecs.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/resampling.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
#include <iomanip>
using namespace panorama;
int main(int argc, char **argv) {
    try {
        if (argc != 2 && argc!=3)
            throw std::invalid_argument("Usage: panorama_inspect_native_sampling REAL_PHOTO_DIRECTORY [NEW_OUTPUT]");
        std::filesystem::path root;std::ofstream table;
        if(argc==3){root=std::filesystem::weakly_canonical(argv[2]);if(std::filesystem::exists(root))throw std::invalid_argument("Sampling diagnostic output must be new");std::filesystem::create_directories(root);table.open(root/"controlled-scales.csv");}
        const std::string header="photo,scale,sampling,eligible,matched,match_fraction,median,p95,largest_unknown_or_bad_cluster,supported\n";
        std::cout<<header;if(table)table<<header<<std::setprecision(17);
        for (auto name : {"coffee", "camera", "astronaut"})
            for (double scale : {.5, .25})
                for (bool common : {false, true}) {
                    const auto original =
                        read_rgb8(std::filesystem::path(argv[1]) / (std::string(name) + ".png"));
                    const auto small = prepare_working_rgb(
                        original, std::size_t(original.width * original.height * scale * scale));
                    const auto sx = double(original.width) / small.image.width,
                               sy = double(original.height) / small.image.height;
                    const std::array<RgbImage, 2> images{original, small.image};
                    const std::array<Homography, 2> poses{
                        identity_homography, Homography{sx, 0, (sx - 1) / 2, 0, sy, (sy - 1) / 2, 0, 0, 1}};
                    const std::array<NativeGeometryPair, 1> pair{{{0, 1, true}}};
                    NativeImageGeometryConfig config;
                    if (common)
                        config.sampling = NativePatchSampling::common_footprint;
                    const auto result = audit_native_image_geometry(images, poses, pair, config);
                    const auto &r = result.pairs[0];
                    std::cout << name << ',' << scale << ',' << (common ? "common_footprint" : "point") << ','
                              << r.eligible << ',' << r.matched << ',' << r.match_fraction << ','
                              << r.median_drift << ',' << r.p95_drift << ',' <<r.largest_failure_cluster<<','<< r.supported << std::endl;
                    if(table)table<<name<<','<<scale<<','<<(common?"common_footprint_v2":"point")<<','<<r.eligible<<','<<r.matched<<','<<r.match_fraction<<','<<r.median_drift<<','<<r.p95_drift<<','<<r.largest_failure_cluster<<','<<r.supported<<'\n';
                    if(argc==3 && std::string_view(name)=="coffee" && scale==.25)
                        write_native_image_geometry(root/(common?"coffee-quarter-common":"coffee-quarter-point"),images,poses,result,config,true);
                }
        if(table){table.flush();if(!table)throw std::runtime_error("Cannot save controlled sampling evidence");}
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
