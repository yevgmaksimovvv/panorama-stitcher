#include "image_feature_fixture.hpp"
#include "mesh_fixture.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc >= 4 && argc <= 7, "Usage: panorama_audit_source_mesh IMAGE_FEATURE_RUN MESH_RUN "
                                        "NEW_OUTPUT [INITIAL_EDGES_CSV [common-footprint|harris-gaussian [FROZEN_SAMPLING_POSES]]]");
        const auto feature = fs::canonical(argv[1]), input = fs::canonical(argv[2]),
                   root = fs::weakly_canonical(argv[3]);
        require(!fs::exists(root), "Native source-mesh audit output must be new");
        const auto data = verification::image_feature_fixture(feature);
        require(csv(feature / "training-inputs.csv", 3) == csv(input / "training-inputs.csv", 3),
                "Native mesh audit original binding differs");
        const auto meshes = verification::source_mesh_fixture(input);
        std::vector<Homography> poses;
        for (const auto &f : data.frames)
            poses.push_back(f.pose);
        std::vector<NativeGeometryPair> pairs;
        if (argc >= 5 && std::string_view(argv[4]) != "--all-pairs")
            for (const auto &r : csv(fs::canonical(argv[4]), 12)) {
                require(index(r[0]) == pairs.size(), "Initial native audit edge order differs");
                pairs.push_back({index(r[1]), index(r[2]), index(r[5]) != 0});
            }
        else
            for (std::size_t s = 0; s < meshes.size(); ++s)
                for (std::size_t t = s + 1; t < meshes.size(); ++t)
                    pairs.push_back({s, t, true});
        NativeImageGeometryConfig gates;
        if (argc >= 6) {
            require(std::string_view(argv[5]) == "common-footprint" || std::string_view(argv[5]) == "harris-gaussian", "Unknown native sampling mode");
            gates.sampling = NativePatchSampling::common_footprint;
            if (std::string_view(argv[5]) == "harris-gaussian") {
                gates.descriptor = NativePatchDescriptor::gaussian_grid;
                gates.query_placement = NativeQueryPlacement::source_harris;
                gates.maximum_inverse_iterations = 256;
            }
        }
        std::vector<Homography> sampling_reference;
        if(argc==7) {
            for(const auto &r:csv(fs::canonical(argv[6]),10)) {
                require(index(r[0])==sampling_reference.size(),"Frozen mesh sampling pose order differs");
                Homography h{};for(unsigned k=0;k<9;++k)h[k]=number(r[k+1]);sampling_reference.push_back(h);
            }
            require(sampling_reference.size()==poses.size(),"Frozen mesh sampling source count differs");
        }
        const auto audit = audit_native_image_geometry(
            data.images, poses, pairs, gates,
            [](auto completed, auto total) {
                std::cout << "Original image / source-mesh audit " << completed << '/' << total << std::endl;
            },
            {}, meshes, sampling_reference);
        write_native_image_geometry(root, data.images, poses, audit, gates, true);
        fs::copy_file(feature / "training-inputs.csv", root / "inputs.csv");
        for (const auto &p : audit.pairs)
            std::cout << "F" << p.first << "-F" << p.second << " matched " << p.matched << '/' << p.eligible
                      << " median " << p.median_drift << " p95 " << p.p95_drift << " cluster "
                      << p.largest_failure_cluster << " supported " << p.supported << '\n';
        std::cout << "All native attempts " << audit.observations.size() << " image alignment supported "
                  << audit.image_alignment_supported << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
