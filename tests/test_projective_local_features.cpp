#include "panorama/projective_local_features.hpp"
#include "panorama/codecs.hpp"
#include "panorama/harris.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace panorama;
namespace {
void require(bool v,const char*m){if(!v)throw std::runtime_error(m);}
void photo(const char*path) {
    const auto image=read_rgb8(path);const std::vector<RgbImage> images{image,image};
    const auto harris=harris_response(to_grayscale(image));NmsConfig nms;nms.border=24;nms.maximum_points=40;
    const auto points=suppress_nonmaxima(harris.response,nms).points;
    require(points.size()>=32,"Photo fitting control has insufficient source-only corners");
    std::vector<ProjectiveLensSource> global;
    for(unsigned f=0;f<2;++f)global.emplace_back(SeriesFrame{image.width,image.height},identity_homography,.1);
    std::vector<SeriesFitMatch> coarse;PlanarMotionPairDiscovery raw;raw.source=0;raw.target=1;
    for(std::size_t i=0;i<points.size();++i) {
        const Point2d p{double(points[i].x),double(points[i].y)};raw.raw_matches.push_back({p,p});
        if(i<20)coarse.push_back({0,1,{p,{p.x+.3,p.y-.2}},.25});
    }
    PlanarMotionDiscoveryConfig policy;policy.source_division_coefficient=policy.target_division_coefficient=.1;
    raw.discovery=discover_planar_motions(raw.raw_matches,image.width,image.height,image.width,image.height,policy);
    const std::vector<Homography> sampling{identity_homography,identity_homography};
    const auto fitted=collect_projective_local_features(images,global,coarse,std::span(&raw,1),sampling);
    require(fitted.original_coarse.size()==coarse.size()&&fitted.fitting.size()>=coarse.size()&&
        fitted.attempts.size()==coarse.size()+raw.raw_matches.size(),"Image fitting lost original or raw attempts");
    std::size_t refined=0,additional=0;double error=0;
    for(std::size_t i=0;i<coarse.size();++i) {
        const auto&a=coarse[i],&b=fitted.fitting[i],&old=fitted.original_coarse[i];
        require(a.points.left.x==b.points.left.x&&a.points.left.y==b.points.left.y&&a.weight==b.weight&&
            a.points.right.x==old.points.right.x&&a.points.right.y==old.points.right.y,
            "Image fitting changed source coordinates/weights or erased original target estimates");
    }
    for(const auto&a:fitted.attempts)if(a.used) {
        a.coarse?++refined:++additional;
        error=std::max(error,std::hypot(a.measurement.matched.x-a.original.left.x,a.measurement.matched.y-a.original.left.y));
    }
    std::cout<<"Original-photo fitting: refined "<<refined<<" / additional "<<additional<<" / identity error "<<error<<" px\n";
    require(refined>=16&&additional>=8&&error<1e-5,"Original RGB did not recover precise fitting targets");
    auto flat=images;for(auto&im:flat)std::fill(im.pixels.begin(),im.pixels.end(),std::uint8_t(100));
    const auto unavailable=collect_projective_local_features(flat,global,coarse,{},sampling);
    require(unavailable.fitting.size()==coarse.size(),"Unavailable image fitting pruned original observations");
    for(std::size_t i=0;i<coarse.size();++i)require(unavailable.fitting[i].points.right.x==coarse[i].points.right.x&&
        unavailable.fitting[i].points.right.y==coarse[i].points.right.y&&unavailable.fitting[i].weight==coarse[i].weight,
        "Unavailable image refinement invented a target or changed its weight");
}
void cohort() {
    const std::vector<ProjectiveLensSource> global{{{64,64},identity_homography},{{64,64},{1,0,3,0,1,2,0,0,1}}};
    std::vector<SeriesFitMatch> coarse;PlanarMotionPairDiscovery raw;raw.source=0;raw.target=1;
    for(unsigned y=0;y<4;++y)for(unsigned x=0;x<4;++x) {
        const Point2d p{8.+12*x,8.+12*y};const PointPair pair{p,{p.x-3,p.y-2}};
        raw.raw_matches.push_back(pair);if(y<2)coarse.push_back({0,1,pair,.25});
    }
    raw.discovery=discover_planar_motions(raw.raw_matches,64,64,64,64);
    const auto result=refine_projective_lens_local(global,coarse,std::span(&raw,1),0);
    require(result.completed&&result.fitting.size()==16&&result.raw_attempts.size()==16,
        "Local geometric cohort lost rows or duplicated existing fitting tracks");
    for(std::size_t i=0;i<coarse.size();++i)require(result.fitting[i].weight==coarse[i].weight&&
        result.fitting[i].points.right.x==coarse[i].points.right.x,"Local cohort altered existing fitting targets/weights");
    auto corrupted=raw;corrupted.discovery.clusters[0].members.pop_back();bool rejected=false;
    try{(void)refine_projective_lens_local(global,coarse,std::span(&corrupted,1),0);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"Local cohort accepted mutated motion membership");
    const std::vector<SeriesFitMatch> oversized(4097,coarse.front());
    const auto limited=refine_projective_lens_local(global,oversized,{},0);
    require(limited.completed&&!limited.mesh_proposal_available&&limited.fitting.size()==oversized.size(),
        "Local fitting budget silently truncated the supplied cohort");
}
void adoption(const char*path) {
    const auto image=read_rgb8(path);const std::vector<RgbImage> images{image,image};
    const std::vector<Homography> poses{identity_homography,{1,0,3,0,1,0,0,0,1}};
    const std::vector<NativeGeometryPair> pairs{{0,1,true}};
    // Positive selector control: predeclared interior lattice has full search
    // support for BOTH maps. The ordinary border case is checked separately.
    auto config=rotation_camera_native_config();config.query_placement=NativeQueryPlacement::grid_centres;
    config.columns=16;config.rows=12;
    const auto before=audit_native_image_geometry(images,poses,pairs,config,{}, {},{},poses);
    const auto w=double(image.width),h=double(image.height);
    const std::vector<Point2d> identity{{-.5,-.5},{w-.5,-.5},{-.5,h-.5},{w-.5,h-.5}};
    std::vector<ForwardSourceMesh> meshes;
    for(unsigned f=0;f<2;++f)meshes.emplace_back(image.width,image.height,2,2,identity);
    const auto after=audit_native_image_geometry(images,poses,pairs,config,{}, {},meshes,poses);
    require(!before.image_alignment_supported&&after.image_alignment_supported,
        "Real-photograph map-selection control did not separate wrong and correct geometry");
    require(may_adopt_projective_local_mesh(before,after),
        "A fully supported nonregressing typed source mesh cannot enter the selected path");
    auto unsupported=after;unsupported.image_alignment_supported=false;
    require(!may_adopt_projective_local_mesh(before,unsupported),"Local mesh selection ignored absolute RGB refusal");
    auto stale=after;auto moved=identity;for(auto&p:moved)p.x+=20;
    stale.source_meshes[1]=ForwardSourceMesh(image.width,image.height,2,2,moved);
    require(!may_adopt_projective_local_mesh(before,stale),"Local mesh selection accepted a stale/worse geometric map");
    auto ordinary=rotation_camera_native_config();ordinary.search_support=NativeSearchSupport::full_window;
    const auto border_before=audit_native_image_geometry(images,poses,pairs,ordinary,{}, {},{},poses);
    const auto border_after=audit_native_image_geometry(images,poses,pairs,ordinary,{}, {},meshes,poses);
    const auto border_guard=assess_native_refinement(border_before,border_after);
    require(border_after.image_alignment_supported&&!may_adopt_projective_local_mesh(border_before,border_after)&&
        (border_guard.missing_eligible||border_guard.missing_matches),
        "A changed border search footprint silently bypassed original evidence protection");
    std::cout<<"Ordinary source-Harris border control / lost eligible "<<border_guard.missing_eligible
        <<" / lost matches "<<border_guard.missing_matches<<" / conservative selection refusal retained\n";
    auto acquired=ordinary;acquired.search_support=NativeSearchSupport::acquired_translations;
    const auto observed_before=audit_native_image_geometry(images,poses,pairs,acquired,{}, {},{},poses);
    const auto observed_after=audit_native_image_geometry(images,poses,pairs,acquired,{}, {},meshes,poses);
    const auto observed_guard=assess_native_refinement(observed_before,observed_after);
    std::cout<<"Acquired translation control / lost eligible "<<observed_guard.missing_eligible<<" / lost matches "
        <<observed_guard.missing_matches<<" / absolute "<<observed_after.image_alignment_supported<<" / guard "<<observed_guard.nonregressing<<'\n';
    require(observed_after.image_alignment_supported&&observed_guard.nonregressing&&
        may_adopt_projective_local_mesh(observed_before,observed_after),
        "Correct source-Harris geometry still loses complete border descriptors under acquired translation policy");
    std::cout<<"Real-photo local selection / 3px wrong map rejected / identity mesh selected / stale mesh rejected\n";
}
}
int main(int argc,char**argv){try{
    require(argc==2||argc==3,"Supply local feature case and optional photograph");
    const std::string_view mode=argv[1];if(mode=="photo"){require(argc==3,"Photo path missing");photo(argv[2]);}
    else if(mode=="adoption"){require(argc==3,"Photo path missing");adoption(argv[2]);}
    else if(mode=="cohort")cohort();else throw std::invalid_argument("Unknown local image fitting case");
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
