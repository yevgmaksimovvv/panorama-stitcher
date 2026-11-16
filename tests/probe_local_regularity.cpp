#include "native_probe_io.hpp"
#include "panorama/local_regularity.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>
int main(int argc,char **argv) {
    using namespace panorama;using namespace verification::native_io;
    try {
        require(argc==4,"Usage: panorama_probe_local_regularity COEFFICIENTS_CSV RADIUS NEW_JSON");
        const fs::path input(argv[1]),output(argv[3]);require(!fs::exists(output),"Regularity proof output already exists");
        LocalDeformation d;d.radius=number(argv[2]);
        for(const auto &r:csv(input,5)) {
            require(index(r[0])==d.centres.size(),"Regularity proof control order changed");
            d.centres.push_back({number(r[1]),number(r[2])});d.coefficients.push_back({number(r[3]),number(r[4])});
        }
        const auto proof=certify_local_regularity(d);
        std::ofstream json(output);
        json<<std::setprecision(17)<<"{\"certified\":"<<(proof.certified?"true":"false")<<",\"status\":\""<<proof.status
            <<"\",\"minimum_singular_value\":"<<proof.minimum_singular_value<<",\"inverse_lipschitz_bound\":"<<proof.inverse_lipschitz_bound
            <<",\"visited_cells\":"<<proof.visited_cells<<",\"maximum_depth\":"<<proof.maximum_depth
            <<",\"parameter_sha256\":\""<<verification::file_sha256(input)<<"\",\"entire_plane_covered\":"<<(proof.certified?"true":"false")
            <<",\"unsampled_cell_remainders_used\":true,\"image_accuracy_certified\":false,\"candidate_adopted\":false}\n";finish(json);
        std::cout<<proof.status<<" sigma_min "<<proof.minimum_singular_value<<" cells "<<proof.visited_cells<<'\n';
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
