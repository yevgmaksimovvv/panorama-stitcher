#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "sha256.hpp"
#include "panorama/local_deformation.hpp"
#include "panorama/mesh_io.hpp"
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc,char **argv) {
    try {
        require(argc==3,"Usage: panorama_mesh_from_coupled FITTED_COUPLED_CONTEXT NEW_MESH");
        const auto input=fs::canonical(argv[1]),root=fs::weakly_canonical(argv[2]);
        require(!fs::exists(root),"Coupled mesh output must be new");
        const auto inputs=csv(input/"training-inputs.csv",3),poses=csv(input/"candidate-poses.csv",10),
                   frames=csv(input/"deformation-frames.csv",6),coefficients=csv(input/"deformation-coefficients.csv",6);
        require(inputs.size()>=2&&inputs.size()<=15&&poses.size()==inputs.size()&&frames.size()==inputs.size(),
            "Coupled source context slots differ");
        std::size_t expected_coefficients=0;
        for(const auto &frame:frames)expected_coefficients+=index(frame[1]);
        require(coefficients.size()==expected_coefficients,"Coupled coefficient count differs from declared fields");
        for(const auto &r:coefficients)
            require(index(r[0])<frames.size()&&index(r[1])<index(frames[index(r[0])][1]),
                    "Coupled coefficient has an unknown frame or control");
        std::vector<ForwardSourceMesh> meshes;std::size_t vertices=0;
        for(std::size_t f=0;f<inputs.size();++f) {
            require(index(inputs[f][0])==f&&index(poses[f][0])==f&&index(frames[f][0])==f&&
                verification::file_sha256(inputs[f][1])==inputs[f][2],"Coupled original identities changed");
            const fs::path path(inputs[f][1]);
            const auto image=path.extension()==".ppm"?verification::read_ppm(path):read_rgb8(path);
            Homography pose{};for(unsigned k=0;k<9;++k)pose[k]=number(poses[f][k+1]);
            require(bool(invert_homography(pose)),"Singular coupled source pose");
            std::optional<LocalDeformation> field;
            if(index(frames[f][1])) {
                LocalDeformation d;d.radius=number(frames[f][2]);
                for(const auto &r:coefficients)if(index(r[0])==f) {
                    require(index(r[1])==d.centres.size(),"Coupled coefficient order differs");
                    d.centres.push_back({number(r[2]),number(r[3])});d.coefficients.push_back({number(r[4]),number(r[5])});
                }
                require(d.centres.size()==index(frames[f][1])&&certify_local_deformation(d),"Coupled field has no recomputed whole-domain certificate");
                field=std::move(d);
            }
            const auto columns=(image.width+15)/16+1,rows=(image.height+15)/16+1;
            require(columns*rows<=8192&&vertices+columns*rows<=120000,"Coupled mesh declared vertex budget exceeded");
            std::vector<Point2d> points;
            for(std::size_t y=0;y<rows;++y)for(std::size_t x=0;x<columns;++x) {
                const Point2d p{-.5+double(image.width)*x/(columns-1),-.5+double(image.height)*y/(rows-1)};
                const auto deformed=deform_image_coordinate(field?&*field:nullptr,image.width,image.height,p);
                const auto q=project(pose,deformed);require(q.has_value(),"Coupled source vertex crossed a projective pole");
                points.push_back(*q);
            }
            meshes.emplace_back(image.width,image.height,columns,rows,points);
            require(meshes.back().certificate().injective,"Bilinear coupled mesh lost the whole-source injectivity proof");
            vertices+=points.size();
        }
        write_source_meshes(root,meshes);fs::copy_file(input/"training-inputs.csv",root/"training-inputs.csv");
        std::ofstream state(root/"coupled-mesh.json");
        state<<"{\"fitted_coupled_fields_sampled\":true,\"source_grid_step\":16,\"source_vertices\":"<<vertices
            <<",\"source_domains_complete\":true,\"mesh_certificates_recomputed\":true,\"exact_original_RBF_representation_claimed\":false,\"native_image_validation_required\":true,\"adopted\":false}\n";finish(state);
        std::cout<<"Constructed complete certified coupled source meshes: "<<meshes.size()<<" / vertices "<<vertices<<'\n';
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
