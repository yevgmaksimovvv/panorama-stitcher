#include "native_probe_io.hpp"
#include "sha256.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/native_refinement_guard.hpp"
#include "panorama/projective_local_refinement.hpp"
#include "panorama/projective_local_features.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <iomanip>
#include <iostream>
#include <iterator>

using namespace panorama;
using namespace verification::native_io;
namespace {
std::size_t reference_frame(const fs::path&p) {
    std::ifstream in(p);const std::string text{std::istreambuf_iterator<char>(in),{}};
    const std::string key="\"reference\":";const auto offset=text.find(key);
    require(offset!=std::string::npos&&text.find(key,offset+1)==std::string::npos,"Ambiguous stored reference frame");
    const auto begin=offset+key.size(),end=text.find_first_not_of("0123456789",begin);
    return index(text.substr(begin,end-begin));
}
void mesh_preview(const fs::path&root,std::span<const RgbImage> images,
                    std::span<const ForwardSourceMesh> meshes,bool supported) {
    double left=INFINITY,top=INFINITY,right=-INFINITY,bottom=-INFINITY;
    for(const auto&m:meshes)for(auto p:m.vertices()){left=std::min(left,p.x);top=std::min(top,p.y);right=std::max(right,p.x);bottom=std::max(bottom,p.y);}
    const auto scale=std::min({1.,1024/(right-left),768/(bottom-top)});
    const auto width=std::max<std::size_t>(1,std::size_t(std::ceil((right-left)*scale))),
        height=std::max<std::size_t>(1,std::size_t(std::ceil((bottom-top)*scale)));
    RgbImage rgb{width,height,std::vector<std::uint8_t>(3*width*height)};
    std::size_t covered=0;
    for(std::size_t y=0;y<height;++y)for(std::size_t x=0;x<width;++x) {
        const Point2d world{left+(x+.5)/scale,top+(y+.5)/scale};
        std::size_t chosen=images.size();Point2d native{};double best=INFINITY;
        for(std::size_t f=0;f<meshes.size();++f) {
            const auto q=source_mesh_original_coordinate(meshes[f],world,256);if(!q)continue;
            const auto score=std::pow((q->x-(images[f].width-1)/2.)/images[f].width,2)+
                std::pow((q->y-(images[f].height-1)/2.)/images[f].height,2);
            if(score<best){best=score;chosen=f;native=*q;}
        }
        if(chosen<images.size()) {
            ++covered;const auto&im=images[chosen];
            const auto px=std::size_t(std::clamp(std::llround(native.x),0LL,static_cast<long long>(im.width-1))),
                py=std::size_t(std::clamp(std::llround(native.y),0LL,static_cast<long long>(im.height-1)));
            for(unsigned c=0;c<3;++c)rgb.pixels[3*(y*width+x)+c]=im.pixels[3*(py*im.width+px)+c];
        }else for(unsigned c=0;c<3;++c)rgb.pixels[3*(y*width+x)+c]=std::uint8_t((x/12+y/12)%2?210:235);
    }
    write_rgb_png(root/"local-registration.png",rgb);
    detail::raster::Canvas figure(1100,900);
    figure.text(20,20,"LOCAL FIELD PLUS DIVISION LENS / ACTUAL SOURCE MESHES",2);
    figure.text(20,60,supported?"NATIVE LANDMARKS SUPPORTED / COLOUR AND SEAMS UNVERIFIED":"NATIVE RGB REFUSED / UNVERIFIED GEOMETRIC PROPOSAL",1);
    figure.fit(rgb,20,95,1060,720,true);
    figure.text(20,840,"NEAREST ORIGINAL PIXELS / NO BLENDING / FULL OBSERVED SOURCE UNION",1);
    figure.text(20,870,"DIAGNOSTIC ONLY / NOT A 360 CAMERA OR A FINAL PANORAMA",1);
    figure.save(root/"local-registration-review.png");
    std::ofstream state(root/"preview.json");state<<std::setprecision(17)<<"{\"width\":"<<width<<",\"height\":"<<height<<",\"covered_centres\":"<<covered<<",\"origin_x\":"<<left<<",\"origin_y\":"<<top<<",\"scale\":"<<scale<<",\"sampling\":\"nearest_original\",\"final_panorama\":false}\n";finish(state);
}
}
int main(int argc,char**argv){try{
    require(argc==3,"Supply ordinary scene geometry series and NEW local lens output");
    const auto input=fs::canonical(argv[1]),output=fs::weakly_canonical(argv[2]);require(!fs::exists(output),"Local lens output must be new");
    const auto audit_root=input/"scene-geometry/native-audit";
    const auto sources=csv(audit_root/"sources.csv",4),model=csv(audit_root/"source-projective-lenses.csv",19),
        sampling_rows=csv(audit_root/"sampling-poses.csv",10),pairs_rows=csv(audit_root/"pairs.csv",17),
        coarse=csv(input/"coarse-fitting.csv",7),edges=csv(input/"edges.csv",12),claims=csv(input/"common-claims.csv",8);
    const auto reference=reference_frame(input/"scene-geometry/selection/camera-validation/metrics.json");
    require(sources.size()==model.size()&&model.size()==sampling_rows.size()&&reference<model.size(),"Stored local source context differs");
    std::vector<RgbImage> images;std::vector<ProjectiveLensSource> global;std::vector<Homography> sampling,poses;
    for(std::size_t f=0;f<sources.size();++f) {
        auto image=read_rgb8(input/("F"+std::to_string(f)+".png"));
        require(index(sources[f][0])==f&&index(model[f][0])==f&&index(sampling_rows[f][0])==f&&
            image.width==index(sources[f][1])&&image.height==index(sources[f][2])&&rgb8_fingerprint(image)==std::stoull(sources[f][3]),"Local lens original RGB identity differs");
        Homography h{},s{};for(unsigned k=0;k<9;++k){h[k]=number(model[f][k+6]);s[k]=number(sampling_rows[f][k+1]);}
        global.emplace_back(SeriesFrame{image.width,image.height},h,number(model[f][4]));
        require(global.back().homography()==h&&projective_lens_fingerprint(global.back())==std::stoull(model[f][18]),"Local lens stored global map changed");
        sampling.push_back(s);poses.push_back(h);images.push_back(std::move(image));
    }
    std::vector<SeriesFitMatch> fitting;for(const auto&r:coarse)fitting.push_back({index(r[0]),index(r[1]),{{number(r[2]),number(r[3])},{number(r[4]),number(r[5])}},number(r[6])});
    std::vector<PlanarMotionPairDiscovery> motions(edges.size());
    for(std::size_t p=0;p<edges.size();++p){require(index(edges[p][0])==p,"Local raw edge index changed");motions[p].source=index(edges[p][1]);motions[p].target=index(edges[p][2]);}
    for(const auto&r:claims){const auto p=index(r[0]);require(p<motions.size()&&index(r[1])==motions[p].raw_matches.size(),"Local raw claim identity changed");motions[p].raw_matches.push_back({{number(r[2]),number(r[3])},{number(r[4]),number(r[5])}});}
    for(auto&m:motions){PlanarMotionDiscoveryConfig c;c.source_division_coefficient=global[m.source].division_coefficient();c.target_division_coefficient=global[m.target].division_coefficient();m.discovery=discover_planar_motions(m.raw_matches,images[m.source].width,images[m.source].height,images[m.target].width,images[m.target].height,c);}
    // Cohort construction and optimization precede loading/measuring RGB audit
    // outcomes. The fixed source grid and source-only queries are never fitted.
    std::cout<<"Local lens fit / all coarse "<<fitting.size()<<" / raw motion pairs "<<motions.size()<<" / no audit queries loaded"<<std::endl;
    const auto features=collect_projective_local_features(images,global,fitting,motions,sampling);
    std::cout<<"Original RGB fitting cohort / coarse kept "<<fitting.size()<<" / total "<<features.fitting.size()<<std::endl;
    const auto result=refine_projective_lens_local(global,features.fitting,{},reference);
    std::cout<<result.status<<" / fitting "<<result.fitting.size()<<" / unknowns "<<result.local.unknowns<<" / "<<result.local.initial_objective<<" -> "<<result.local.final_objective<<std::endl;
    fs::create_directories(output);
    std::ofstream image_attempts(output/"image-fitting-attempts.csv"),original(output/"original-coarse.csv");
    image_attempts<<std::setprecision(17)<<"coarse,pair,row,source,target,sx,sy,old_tx,old_ty,measured,used,matched_x,matched_y,roundtrip,best_distance,status\n";
    for(const auto&a:features.attempts)image_attempts<<a.coarse<<','<<a.pair<<','<<a.row<<','<<a.source<<','<<a.target<<','
        <<a.original.left.x<<','<<a.original.left.y<<','<<a.original.right.x<<','<<a.original.right.y<<','<<a.measured<<','<<a.used<<','
        <<a.measurement.matched.x<<','<<a.measurement.matched.y<<','<<a.measurement.roundtrip<<','<<a.measurement.best_distance<<','<<a.status<<'\n';
    original<<std::setprecision(17)<<"source,target,sx,sy,tx,ty,weight\n";for(const auto&m:features.original_coarse)original<<m.source<<','<<m.target<<','<<m.points.left.x<<','<<m.points.left.y<<','<<m.points.right.x<<','<<m.points.right.y<<','<<m.weight<<'\n';
    finish(image_attempts);finish(original);
    std::ofstream metrics(output/"fitting.json"),rows(output/"fitting.csv"),attempts(output/"raw-attempts.csv"),steps(output/"steps.csv"),fields(output/"fields.csv");
    const auto raw_attempts=std::count_if(features.attempts.begin(),features.attempts.end(),[](const auto&a){return !a.coarse;});
    const auto refined_coarse=std::count_if(features.attempts.begin(),features.attempts.end(),[](const auto&a){return a.coarse&&a.used;});
    metrics<<std::boolalpha<<std::setprecision(17)<<"{\"status\":\""<<result.status<<"\",\"mesh_proposal_available\":"<<result.mesh_proposal_available<<",\"coarse_rows\":"<<fitting.size()<<",\"image_refined_coarse_rows\":"<<refined_coarse<<",\"all_fitting_rows\":"<<result.fitting.size()<<",\"raw_attempts_retained\":"<<raw_attempts<<",\"unknowns\":"<<result.local.unknowns<<",\"accepted_steps\":"<<result.local.iterations<<",\"initial_objective\":"<<result.local.initial_objective<<",\"final_objective\":"<<result.local.final_objective<<",\"regularization\":"<<result.configuration.optimizer.regularization<<",\"kernel_radius\":"<<result.configuration.optimizer.new_field_radius<<",\"huber_native_threshold\":"<<result.configuration.optimizer.huber_native_threshold<<",\"global_maps_fixed\":true,\"reference_geometry_loaded\":false,\"rgb_audit_queries_used_for_fit\":false,\"rgb_thresholds_changed\":false,\"panorama_adopted\":false}\n";
    rows<<std::setprecision(17)<<"source,target,sx,sy,tx,ty,weight,normalized_fitting_residual\n";
    for(std::size_t i=0;i<result.fitting.size();++i){const auto&m=result.fitting[i];rows<<m.source<<','<<m.target<<','<<m.points.left.x<<','<<m.points.left.y<<','<<m.points.right.x<<','<<m.points.right.y<<','<<m.weight<<','<<(i<result.local.fitting_residuals.size()?result.local.fitting_residuals[i]:-1)<<'\n';}
    attempts<<"pair,cluster,row,included,status\n";for(const auto&a:result.raw_attempts)attempts<<a.pair<<','<<a.cluster<<','<<a.row<<','<<a.included<<','<<a.status<<'\n';
    steps<<std::setprecision(17)<<"sweep,amount,objective,squared_error,maximum_lipschitz,frozen_frames\n";for(const auto&s:result.local.steps)steps<<s.sweep<<','<<s.amount<<','<<s.objective<<','<<s.squared_error<<','<<s.maximum_lipschitz_bound<<','<<s.frozen_frames<<'\n';
    fields<<std::setprecision(17)<<"frame,kernel,radius,cx,cy,dx,dy\n";
    for(std::size_t f=0;f<result.local.proposed.size();++f)if(result.local.proposed[f]){const auto&d=*result.local.proposed[f];for(std::size_t k=0;k<d.centres.size();++k)fields<<f<<','<<k<<','<<d.radius<<','<<d.centres[k].x<<','<<d.centres[k].y<<','<<d.coefficients[k].x<<','<<d.coefficients[k].y<<'\n';}
    for(auto*s:{&metrics,&rows,&attempts,&steps,&fields})finish(*s);
    for(std::size_t f=0;f<images.size();++f)fs::create_symlink(fs::canonical(input/("F"+std::to_string(f)+".png")),output/("F"+std::to_string(f)+".png"));
    if(!result.mesh_proposal_available)return 0;
    write_source_meshes(output/"meshes",result.meshes);
    std::vector<NativeGeometryPair> obligations;for(const auto&r:pairs_rows)obligations.push_back({index(r[1]),index(r[2]),bool(index(r[3]))});
    const auto c=rotation_camera_native_config();
    const auto before=audit_native_image_geometry(images,poses,obligations,c,[&](auto n,auto total){std::cout<<"Baseline native "<<n<<'/'<<total<<std::endl;},{},{},sampling,{},global);
    write_native_image_geometry(output/"baseline",images,poses,before,c,false);
    require(verification::file_sha256(output/"baseline/observations.csv")==verification::file_sha256(audit_root/"observations.csv"),"Global baseline changed during local refinement");
    const auto after=audit_native_image_geometry(images,poses,obligations,c,[&](auto n,auto total){std::cout<<"Local lens native "<<n<<'/'<<total<<std::endl;},{},result.meshes,sampling);
    write_native_image_geometry(output/"native-audit",images,poses,after,c,false);
    const auto guard=assess_native_refinement(before,after);
    std::ofstream adoption(output/"decision.json"),frozen(output/"frozen-targets.csv");
    adoption<<std::boolalpha<<"{\"absolute_native_supported\":"<<after.image_alignment_supported<<",\"nonregressing\":"<<guard.nonregressing<<",\"frozen_targets_nonregressing\":"<<guard.frozen_targets_nonregressing<<",\"material_gain\":"<<guard.material_gain<<",\"missing_eligible\":"<<guard.missing_eligible<<",\"missing_matches\":"<<guard.missing_matches<<",\"regressed_pairs\":"<<guard.regressed_pairs<<",\"panorama_adopted\":false}\n";finish(adoption);
    frozen<<std::setprecision(17)<<"observation,error_before,error_after\n";for(const auto&p:guard.points)frozen<<p.observation<<','<<p.error_before<<','<<p.error_after<<'\n';finish(frozen);
    mesh_preview(output,images,result.meshes,after.image_alignment_supported);
    std::cout<<"Local source warp measured / absolute "<<after.image_alignment_supported<<" / nonregressing "<<guard.nonregressing<<" / no final panorama adoption\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
