#include "fisheye_subject_seams.hpp"
#include "fisheye_subject_band.hpp"
#include "fisheye_subject_tone.hpp"
#include "fisheye_packed_seams.hpp"
#include "fisheye_duplicate_audit.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_mixed_export.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view_manifest.hpp"
#include "../tests/native_probe_io.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <stb_image.h>
#include <stb_image_write.h>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <set>
#include <sstream>

namespace panorama::fisheye_cli {
namespace {
namespace fs=std::filesystem;
using namespace subject;
using namespace verification::native_io;
using Json=nlohmann::json;
constexpr double colour_limit=NativeBlendConfig{}.maximum_colour_difference;
struct Scratch {
    fs::path path;
    ~Scratch(){std::error_code ec;fs::remove_all(path,ec);}
};
void ensure(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
Json read_json(const fs::path& path){std::ifstream in(path);return Json::parse(in);}
void write_json(const fs::path& path,const Json& value){
    std::ofstream out(path);out<<value.dump(2)<<'\n';out.close();ensure(bool(out),"Could not write seam evidence");
}
void write_rgba(const fs::path& path,const cv::Mat& rgba) {
    ensure(rgba.type()==CV_8UC4 && rgba.isContinuous() &&
        stbi_write_png(path.string().c_str(),rgba.cols,rgba.rows,4,rgba.data,int(rgba.step)),"Could not write seam raster");
}
cv::Mat decode(const std::vector<std::uint8_t>& bytes,int w,int h) {
    int width=0,height=0,channels=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load_from_memory(bytes.data(),int(bytes.size()),&width,&height,&channels,4),stbi_image_free);
    ensure(rgba&&channels==4&&w==width&&h==height,"Unexpected selected RGBA dimensions");
    return cv::Mat(h,w,CV_8UC4,rgba.get()).clone();
}
int palette_key(RGB c){return (int(c[0])<<16)|(int(c[1])<<8)|c[2];}

struct Sources {
    std::vector<RgbImage> images;
    std::vector<std::optional<DuplicateAuditCamera>> cameras;
    std::vector<RGB> palette;
    std::map<int,Label> labels;
    std::vector<std::array<double,3>> gains;
    std::array<double,256> linear=detail::native_fisheye::linear_table();

    Sources(const fs::path& run,std::span<const fs::path> inputs) {
        const auto logs=run/"logs",rig=logs/"selected-rig";
        const auto poses=read_duplicate_audit_cameras(rig,logs/(fs::is_regular_file(logs/"retained-apertures.csv")?
                                                              "retained-apertures.csv":"apertures.csv"));
        const auto gains_table=csv(rig/"gains.csv",4);
        std::set<fs::path> originals;
        for(const auto& file:inputs)originals.insert(fs::canonical(file));
        std::size_t loaded=0;
        for(const auto& row:csv(run/"result/sources.csv",5)){
            ensure(index(row[0])==images.size()&&images.size()<missing,"Unsupported source slots");
            RGB colour;
            for(int ch=0;ch<3;++ch){
                const auto value=index(row[ch+1]);ensure(value<=255,"Invalid source palette");colour[ch]=std::uint8_t(value);
            }
            ensure(labels.emplace(palette_key(colour),Label(images.size())).second,"Ambiguous source colours");
            palette.push_back(colour);
            const auto path=fs::canonical(row[4]);
            ensure(originals.contains(path),"Source ledger refers outside the input photographs");
            const auto budget=std::min(maximum_resampling_source_pixels,maximum_original_series_pixels-loaded);
            auto photo=read_rgb8(path,budget);
            loaded+=photo.width*photo.height;
            const auto hash=rgb8_fingerprint(photo,budget);
            const auto matches=[&](const auto& c){return c&&c->fingerprint==hash&&c->width==photo.width&&c->height==photo.height;};
            ensure(std::ranges::count_if(poses,matches)<=1,"Original matches more than one camera");
            const auto it=std::ranges::find_if(poses,matches);
            auto camera=it==poses.end()?std::optional<DuplicateAuditCamera>{}:*it;
            if(camera && !camera->certified_circle) {
                // Full-frame fisheyes may illuminate all four corners. Reuse
                // the same native support test as the duplicate-image audit.
                const auto measured=measure_fisheye_aperture(photo,true,false);
                if(measured.aperture)
                    camera->certified_circle=measured.aperture;
                else if(!measured.rectangular_corners)
                    camera.reset();
            }
            cameras.push_back(camera);
            std::array<double,3> gain{1,1,1};
            if(cameras.back()){
                const auto g=std::ranges::find_if(gains_table,[&](const auto& row){return index(row[0])==std::size_t(it-poses.begin());});
                ensure(g!=gains_table.end(),"Missing camera gain");
                for(int ch=0;ch<3;++ch){gain[ch]=number((*g)[ch+1]);ensure(gain[ch]>0,"Invalid camera gain");}
            }
            gains.push_back(gain);images.push_back(std::move(photo));
        }
    }
    std::optional<cv::Point2d> coordinate(std::size_t f,cv::Vec3d ray) const {
        if(f>=cameras.size() || !cameras[f])return {};
        const auto& camera=*cameras[f];
        const auto uv=camera.native_coordinate({ray[0],ray[1],ray[2]});
        if(!uv||!FisheyeAcquiredAperture{camera.width,camera.height,camera.certified_circle}.contains_interpolation_taps(*uv))return {};
        return cv::Point2d{uv->x,uv->y};
    }
    std::optional<RGB> sample(Label f,int p,int w) const {
        const auto d=equirectangular_direction({double(p%w),double(p/w)},w,w/2);
        const auto raw=linear_sample(f,{d.x,d.y,d.z});if(!raw)return {};
        RGB encoded;
        for(int ch=0;ch<3;++ch)encoded[ch]=std::lround(255*linear_to_srgb((*raw)[ch]));
        return encoded;
    }
    std::optional<cv::Vec3d> linear_sample(std::size_t f,cv::Vec3d ray) const {
        const auto q=coordinate(f,ray);if(!q)return {};
        const auto raw=detail::native_fisheye::native_rgb(images[f],{q->x,q->y},linear);
        cv::Vec3d value;
        for(int ch=0;ch<3;++ch)value[ch]=std::clamp(raw[ch]*gains[f][ch],0.,1.);
        return value;
    }
};

struct Edge {int p,q;Label a,b;FactoryEdgeStatus status;};
using Status=FactoryEdgeStatus;
using Edges=std::map<std::pair<int,int>,Edge>;
Edges native_edges(const fs::path& dir,const cv::Mat& raster,const Sources& sources,
                   std::span<const Label> owners,std::span<const Label> eligible){
    fs::create_directory(dir);
    const int w=raster.cols,h=raster.rows;auto subset=raster.clone();
    RgbImage labels{std::size_t(w),std::size_t(h),std::vector<std::uint8_t>(3*w*h)};
    for(int p=0;p<w*h;++p){
        if(!eligible[p])subset.ptr<RGBA>()[p][3]=0;
        else labels.pixels[3*p+1]=owners[p]+1;
    }
    const auto scope=dir/"scope.png";write_rgba(scope,subset);
    std::vector<const RgbImage*> originals;for(const auto& im:sources.images)originals.push_back(&im);
    ObliqueSeamEvidence oblique;
    review_mixed_seam_geometry(scope,labels,originals,[&](std::size_t f,cv::Vec3d d){return sources.coordinate(f,d);},oblique);
    Edges edges;
    const auto state=[](const std::string& value){
        if(value=="aligned")return Status::aligned;
        if(value=="displaced")return Status::displaced;
        ensure(value=="unmeasured","Malformed native seam status");return Status::unmeasured;
    };
    for(bool secondary:{false,true}){
        std::ifstream in(dir/(secondary?"seam-geometry-additional.csv":"seam-geometry.csv"));
        std::string line;ensure(bool(std::getline(in,line)),"Missing native seam ledger");
        while(std::getline(in,line)){
            const auto cells=row(line);const int p=int(index(cells.at(0))),q=int(index(cells.at(1)));
            ensure(p<w*h&&q<w*h,"Seam evidence escapes export");
            const auto pos=std::pair{p,q};
            if(secondary)edges.at(pos).status=state(cells.at(5));
            else edges.emplace(pos,Edge{p,q,owners[p],owners[q],state(cells.at(3))});
        }
        ensure(!in.bad(),"Could not read native seam ledger");
    }
    return edges;
}

bool similar_patch(const Edge& edge,const Sources& sources,int w,int h){
    const int step=std::max(1,int(std::lround(2.*w/2048.)));
    for(int centre:{edge.p,edge.q})for(int dy:{-step,0,step})for(int dx:{-step,0,step}){
        const int y=centre/w+dy;if(y<0||y>=h)return false;
        const int p=y*w+(centre%w+dx+w)%w;
        const auto a=sources.sample(edge.a,p,w),b=sources.sample(edge.b,p,w);if(!a||!b)return false;
        for(int c=0;c<3;++c)if(std::abs(int((*a)[c])-int((*b)[c]))/255.>colour_limit ||
            std::abs(sources.linear[(*a)[c]]-sources.linear[(*b)[c]])>colour_limit)return false;
    }
    return true;
}
struct GeometryCount {int aligned=0,displaced=0,unknown=0,ambiguous=0;};
struct Component {
    std::vector<int> pixels;
    GeometryCount prior,proposal;
    bool accepted=false;
    int missing_edges=0,clipped=0,regressed=0,detail_loss=0,unsupported_tone=0,strong_before=0,strong_after=0;
    double energy_before=0,energy_after=0;
};
std::vector<Component> components(int w,int h,std::span<const Label> old,std::span<const Label> next,std::vector<int>& ids){
    std::vector<Component> all;
    for(int start=0;start<w*h;++start){
        if(ids[start]>=0 || old[start]==next[start])continue;
        int id=int(all.size());auto& pixels=all.emplace_back().pixels;
        pixels.push_back(start);ids[start]=id;
        for(std::size_t i=0;i<pixels.size();++i){
            const int p=pixels[i];
            for(int y=std::max(0,p/w-1);y<=std::min(h-1,p/w+1);++y)for(int dx=-1;dx<=1;++dx){
                const int q=y*w+(p%w+dx+w)%w;
                if(ids[q]<0&&old[q]!=next[q]){ids[q]=id;pixels.push_back(q);}
            }
        }
    }
    return all;
}

struct EdgeCost {double excess=0,disagreement=0;};
std::optional<EdgeCost> edge_cost(int p,int q,const cv::Mat& raster,std::span<const Label> owners,const Sources& source){
    const int w=raster.cols;const auto a=owners[p],b=owners[q];
    const auto ap=source.sample(a,p,w),aq=source.sample(a,q,w),bp=source.sample(b,p,w),bq=source.sample(b,q,w);
    if(!ap||!aq||!bp||!bq)return {};
    EdgeCost cost;
    for(int k=0;k<3;++k){
        const auto& L=source.linear;
        const double grad=L[raster.ptr<RGBA>()[q][k]]-L[raster.ptr<RGBA>()[p][k]];
        const double g1=L[(*aq)[k]]-L[(*ap)[k]],g2=L[(*bq)[k]]-L[(*bp)[k]];
        cost.excess=std::max({cost.excess,grad-std::max({0.,g1,g2}),std::min({0.,g1,g2})-grad});
        cost.disagreement=std::max({cost.disagreement,std::abs(L[(*ap)[k]]-L[(*bp)[k]]),std::abs(L[(*aq)[k]]-L[(*bq)[k]])});
    }
    return cost;
}
void audit_component(Component& group,const cv::Mat& before,const cv::Mat& after,
                     std::span<const Label> old,std::span<const Label> next,const Sources& sources,
                     std::span<const int> ids,int id){
    const int w=before.cols,h=before.rows;
    for(const int p:group.pixels){
        const auto donor=sources.sample(next[p],p,w);
        if(!donor){++group.missing_edges;continue;}
        for(int ch=0;ch<3;++ch){
            const int a=before.ptr<RGBA>()[p][ch],b=after.ptr<RGBA>()[p][ch];
            group.clipped+=(a>0&&b==0)||(a<255&&b==255);
            group.unsupported_tone+=std::abs(b-int((*donor)[ch]))/255.>colour_limit ||
                std::abs(sources.linear[b]-sources.linear[(*donor)[ch]])>colour_limit;
        }
        neighbours(p,w,h,[&](int q){
            if(ids[q]==id && q<p)return;
            const auto a=edge_cost(p,q,before,old,sources),b=edge_cost(p,q,after,next,sources);
            if(!a||!b){++group.missing_edges;return;}
            group.energy_before+=a->disagreement*a->disagreement;
            group.energy_after+=b->disagreement*b->disagreement;
            group.strong_before+=a->disagreement>colour_limit;group.strong_after+=b->disagreement>colour_limit;
            group.regressed+=b->excess>colour_limit && b->excess>a->excess+1e-12;
            if(ids[q]==id && next[p]==next[q]){
                const auto u=sources.sample(next[p],p,w),v=sources.sample(next[p],q,w);
                for(int k=0;k<3;++k){
                    const int raw=int((*v)[k])-(*u)[k],encoded=int(after.ptr<RGBA>()[q][k])-after.ptr<RGBA>()[p][k];
                    if(std::abs(raw-encoded)>255.*colour_limit){++group.detail_loss;break;}
                }
            }
        });
    }
}

fs::path local_asset(const fs::path& dir,const std::string& name){
    ensure(!name.empty() && fs::path(name).filename()==name && name!="." && name!="..","Invalid export filename");
    const auto file=dir/name;ensure(fs::is_regular_file(fs::symlink_status(file)),"Missing export asset");return file;
}
void mask_pixels(const fs::path& path,int w,int h,std::vector<Label>& locked){
    const auto mask=read_rgb8(path);
    ensure(mask.width==std::size_t(w)&&mask.height==std::size_t(h),"Unexpected mask dimensions");
    for(int p=0;p<w*h;++p)if(mask.pixels[3*p]||mask.pixels[3*p+1]||mask.pixels[3*p+2])locked[p]=1;
}
const char* description(Status s){
    if(s==Status::aligned)return "aligned";
    if(s==Status::displaced)return "displaced";
    return "unmeasured";
}
void count_evidence(const Edges& edges,const Sources& sources,int w,int h,std::span<const int> ids,
                    std::vector<Component>& groups,bool prior){
    for(const auto& [pos,e]:edges){
        const int id=std::max(ids[e.p],ids[e.q]);if(id<0)continue;
        auto& counts=prior?groups[id].prior:groups[id].proposal;
        if(e.status==Status::aligned)++counts.aligned;
        else if(e.status==Status::displaced)++counts.displaced;
        else {++counts.unknown;counts.ambiguous+=!similar_patch(e,sources,w,h);}
    }
}
struct FloorBoundaryProof {
    std::string report;
    std::vector<std::string> files;
    std::vector<std::pair<std::size_t,std::size_t>> edges;
};

std::optional<FloorBoundaryProof> floor_boundary_proof(const fs::path& result,const Json& report,
                                                      const std::string& image,int w,int h) {
    if(!report.contains("registered_floor_boundary"))return {};
    FloorBoundaryProof proof;
    proof.report=report.at("registered_floor_boundary").get<std::string>();
    const auto boundary=read_json(local_asset(result,proof.report));
    ensure(boundary.at("image")==image,"Registered floor boundary refers to another PNG");
    if(boundary.contains("donor_original_frame")) {
        const auto provenance=report.at("floor_provenance");
        ensure(provenance.at("kind")=="registered_original"&&
            provenance.at("source_frame")==boundary.at("donor_original_frame"),"Registered floor donor differs from its boundary");
    }
    const auto ledger=boundary.at("edges").get<std::string>();
    proof.files={proof.report,ledger,boundary.at("mask").get<std::string>()};
    if(boundary.contains("reference_gradients"))
        proof.files.push_back(boundary.at("reference_gradients").get<std::string>());
    const auto area=std::size_t(w)*h;
    std::size_t wraps=0;
    for(const auto& edge:csv(local_asset(result,ledger),8)) {
        const auto p=index(edge[0]),q=index(edge[1]);
        const auto x=p%w;
        const bool horizontal=q==p-x+(x+1)%w;
        ensure(p<area&&q<area&&(horizontal||q==p+std::size_t(w)),
               "Registered floor edge leaves its spherical grid");
        wraps+=horizontal&&x==std::size_t(w-1);
        proof.edges.emplace_back(p,q);
    }
    ensure(proof.edges.size()==boundary.at("outer_edges").get<std::size_t>()+
            boundary.at("full_contribution_edges").get<std::size_t>()&&
            wraps==boundary.at("wrap_edges").get<std::size_t>(),"Registered floor boundary counts differ");
    return proof;
}

bool prepare(const fs::path& run,const fs::path& work,std::span<const fs::path> inputs,Json& decision){
    const auto result=run/"result",logs=run/"logs",stage=work/"selected";
    const auto report=read_json(result/"export-report.json");
    const std::string image=report.at("image");
    const auto prior_path=local_asset(result,image);
    decision["base_image"]=image;decision["base_sha256"]=file_sha256(prior_path);
    if(fs::is_directory(logs/"selected-floor")) {
        Json proof=Json::object();
        for(const auto* name:{"spherical-floor-plane.csv","spherical-floor-source.csv",
                              "native-floor-checks.csv","native-floor.json"})
            proof[name]=file_sha256(logs/"selected-floor"/name);
        decision["registered_floor_sha256"]=std::move(proof);
    }
    // The legacy separate-photo route exports a calibrated rig plus an RGB
    // palette for its measured raster. Other routes use different owner codes.
    if(!fs::is_regular_file(logs/"selected-rig/gains.csv") || !report.contains("source_map_for_measured_raster") ||
       report.contains("source_map_for_selected_image") || !fs::is_regular_file(result/"sources.csv")){
        decision["reason"]="no_supported_camera_rig_or_owner_palette";return false;
    }
    const auto bound=read_spherical_view_manifest(result);
    ensure(file_sha256(prior_path)==decision.at("base_sha256").get<std::string>(),"Selected PNG changed");
    std::ifstream selection(result/"spherical-view.txt");std::string magic,stem;selection>>magic>>stem;
    ensure(stem+".png"==image,"Report and selected image differ");
    const int w=report.at("width"),h=report.at("height");
    ensure(w==2*h&&h>0&&std::size_t(w)*h<=8'000'000,"Unsupported panorama dimensions");
    const int area=w*h;
    auto prior=decode(bound.image,w,h);
    const auto floor_boundary=floor_boundary_proof(result,report,image,w,h);
    const auto map=read_rgb8(local_asset(result,report.at("source_map_for_measured_raster").get<std::string>()));
    ensure(map.width==std::size_t(w)&&map.height==std::size_t(h),"Incorrect source map size");
    const auto mask=read_rgb8(local_asset(result,report.at("coverage_mask").get<std::string>()));
    ensure(mask.width==map.width&&mask.height==map.height,"Incorrect coverage size");
    Sources sources(run,inputs);
    std::vector<Label> old(area,missing),excluded(area),eligible(area);
    std::size_t available_sources=0;
    for(const auto& camera:sources.cameras) {
        available_sources+=bool(camera);
        decision["source_footprints"].push_back(!camera?"unverified":camera->certified_circle?"circular":"rectangular");
    }
    if(available_sources<2){decision["reason"]="fewer_than_two_verified_apertures";return false;}
    if(!bound.inferred_mask.empty()) mask_pixels(local_asset(result,stem+"-inferred.png"),w,h,excluded);
    for(const auto name:{"floor-mask.png","floor-donor-mask.png","observed-transition-mask.png","mixed-source-mask.png"})
        if(fs::is_regular_file(result/name))mask_pixels(result/name,w,h,excluded);
    if(fs::is_regular_file(result/"local-geometry-applied.csv")){
        for(const auto& pos:csv(result/"local-geometry-applied.csv",2,4'000'000)){
            const auto x=index(pos[0]),y=index(pos[1]);ensure(x<std::size_t(w)&&y<std::size_t(h),"Invalid prior local correction");
            excluded[y*w+x]=1;
        }
    }
    for(int p=0;p<area;++p){
        const auto alpha=prior.ptr<RGBA>()[p][3];
        for(int ch=0;ch<3;++ch)ensure(mask.pixels[3*p+ch]==alpha,"Coverage differs from the selected raster");
        RGB col{map.pixels[3*p],map.pixels[3*p+1],map.pixels[3*p+2]};
        const auto it=sources.labels.find(palette_key(col));
        if(it!=sources.labels.end())old[p]=it->second;
        eligible[p]=!excluded[p] && alpha==255 && old[p]!=missing && sources.cameras[old[p]].has_value();
    }
    std::vector<Label> locked(area);
    for(int p=0;p<area;++p)if(!eligible[p]) {
        locked[p]=1;neighbours(p,w,h,[&](int q){locked[q]=1;});
    }
    if(floor_boundary)
        for(const auto& [p,q]:floor_boundary->edges)locked[p]=locked[q]=1;
    const auto before=native_edges(work/"native-before",prior,sources,old,eligible);
    for(const auto& [pos,e]:before)if(e.status==Status::aligned)locked[e.p]=locked[e.q]=1;
    const NativeColour native=[&](Label f,int p){return sources.sample(f,p,w);};
    auto next=propose(w,h,old,locked,sources.linear,native);
    std::vector<int> ids(area,-1),index_map(area,-1);
    auto groups=components(w,h,old,next,ids);decision["proposed_components"]=groups.size();
    if(groups.empty()){decision["reason"]="no_lower_cost_native_seam";return false;}
    auto edited=prior.clone();
    const auto proposal=native_edges(work/"native-proposed",prior,sources,next,eligible);
    count_evidence(before,sources,w,h,ids,groups,true);
    count_evidence(proposal,sources,w,h,ids,groups,false);
    std::size_t accepted=0,pixel_count=0;double before_cost=0.,after_cost=0.;
    std::ofstream ledger(work/"subject-components.csv");
    ledger<<"component,pixels,aligned_before,aligned_proposal,displaced_before,displaced_proposal,unmeasured_before,unmeasured_proposal,ambiguous_before,ambiguous_proposal,tone_solved,clip,unchecked,regressions,lost_detail,unsupported_tone,old_strong,new_strong,old_energy,new_energy,accepted\n"<<std::setprecision(17);
    for(std::size_t i=0;i<groups.size();++i){
        auto& g=groups[i];const auto& a=g.prior;const auto& b=g.proposal;
        const bool geometry=b.aligned && !b.displaced && b.ambiguous<=a.ambiguous;
        const bool tone=geometry && colour_component(prior,edited,g.pixels,next,native,index_map);
        if(tone){
            audit_component(g,prior,edited,old,next,sources,ids,int(i));
            g.accepted=!g.missing_edges&&!g.clipped&&!g.regressed&&!g.detail_loss&&!g.unsupported_tone&&g.strong_before>g.strong_after&&
                       g.energy_after<g.energy_before;
        }
        ledger<<i<<','<<g.pixels.size()<<','<<a.aligned<<','<<b.aligned<<','<<a.displaced<<','<<b.displaced<<','
              <<a.unknown<<','<<b.unknown<<','<<a.ambiguous<<','<<b.ambiguous<<','<<tone<<','<<g.clipped<<','
              <<g.missing_edges<<','<<g.regressed<<','<<g.detail_loss<<','<<g.unsupported_tone<<','<<g.strong_before<<','<<g.strong_after<<','
              <<g.energy_before<<','<<g.energy_after<<','<<g.accepted<<'\n';
        if(!g.accepted){for(int p:g.pixels){next[p]=old[p];edited.ptr<RGBA>()[p]=prior.ptr<RGBA>()[p];}}
        else {++accepted;pixel_count+=g.pixels.size();before_cost+=g.energy_before;after_cost+=g.energy_after;}
    }
    ledger.close();ensure(bool(ledger),"Could not write component decisions");
    fs::copy_file(work/"subject-components.csv",logs/"subject-components.csv");
    decision["accepted_components"]=accepted;decision["reassigned_pixels"]=pixel_count;
    decision["old_native_disagreement_energy"]=before_cost;decision["new_native_disagreement_energy"]=after_cost;
    if(!accepted){decision["reason"]="no_component_preserved_geometry_colour_and_detail";return false;}

    fs::create_directory(stage);
    write_rgba(stage/image,edited);
    // Verify the exact encoded raster, including every untouched pixel and alpha byte.
    const auto loaded=[&]{
        int wi=0,he=0,ch=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> ptr(stbi_load((stage/image).string().c_str(),&wi,&he,&ch,4),stbi_image_free);
        ensure(ptr&&wi==w&&he==h&&ch==4,"Cannot reopen the selected subject image");
        return cv::Mat(he,wi,CV_8UC4,ptr.get()).clone();
    }();
    auto owners=map;RgbImage changes{map.width,map.height,std::vector<std::uint8_t>(3*area)};
    if(floor_boundary){
        const auto protected_end=[&](std::size_t p){
            return loaded.ptr<RGBA>()[p]==prior.ptr<RGBA>()[p]&&next[p]==old[p];
        };
        for(const auto& [p,q]:floor_boundary->edges)
            ensure(protected_end(p)&&protected_end(q),"Subject seam changed a verified floor boundary");
        decision["registered_floor_boundary_edges_preserved"]=floor_boundary->edges.size();
        decision["registered_floor_boundary_sha256"]=file_sha256(local_asset(result,floor_boundary->report));
    }
    auto review=read_rgb8(local_asset(result,report.at("review_mask").get<std::string>()));
    ensure(review.width==map.width&&review.height==map.height,"Invalid baseline review");
    for(int p=0;p<area;++p){
        const auto observed=loaded.ptr<RGBA>()[p],original=prior.ptr<RGBA>()[p];
        ensure(observed==edited.ptr<RGBA>()[p]&&observed[3]==original[3],"Encoded pixels differ");
        if(old[p]==next[p]){ensure(observed==original,"A neighbouring pixel changed");continue;}
        ensure(!locked[p]&&eligible[p]&&ids[p]>=0&&groups[ids[p]].accepted,"Edit crossed a protected region");
        std::fill_n(changes.pixels.data()+3*p,3,std::uint8_t(255));
        const auto col=sources.palette[next[p]];
        std::copy_n(col.val,3,owners.pixels.data()+3*p);
    }
    const auto verified=native_edges(work/"native-final",loaded,sources,next,eligible);
    std::ofstream edges(stage/"subject-selected-edges.csv");
    edges<<"from,to,first_source,second_source,geometry,native_colour_agreement_if_unmeasured\n";
    GeometryCount final;
    for(const auto& [pos,e]:verified){
        edges<<e.p<<','<<e.q<<','<<unsigned(e.a)<<','<<unsigned(e.b)<<','<<description(e.status)<<',';
        final.aligned+=e.status==Status::aligned;final.displaced+=e.status==Status::displaced;
        const bool unknown=e.status==Status::unmeasured;
        const bool agree=unknown&&similar_patch(e,sources,w,h);
        if(unknown){++final.unknown;final.ambiguous+=!agree;edges<<agree;}
        edges<<'\n';
        if(e.status==Status::displaced || (unknown&&!agree))
            review.pixels[3*e.p+1]=review.pixels[3*e.q+1]=255;
        const auto touched=[&](int p){return ids[p]>=0&&groups[ids[p]].accepted;};
        if(touched(e.p)||touched(e.q)){
            const auto found=proposal.find(pos);
            ensure(found!=proposal.end()&&found->second.status==e.status&&e.status!=Status::displaced,
                   "Final native seam review disagrees with component decision");
        }
    }
    edges.close();ensure(bool(edges),"Could not write selected seam coordinates");
    decision["selected_geometry"]={{"aligned",final.aligned},{"displaced",final.displaced},{"unmeasured",final.unknown},
                                   {"unmeasured_without_colour_agreement",final.ambiguous}};
    decision["selected_sha256"]=file_sha256(stage/image);
    decision["basis_report_sha256"]=file_sha256(result/"export-report.json");
    decision["reason"]="reduced_source_disagreement_with_verified_edges";
    decision["components"]="subject-components.csv";decision["selected_edges"]="subject-selected-edges.csv";
    decision["changed_mask"]="subject-changes.png";decision["changed_source_map"]="subject-sources.png";
    decision["tone"]="native_source_gradients_with_boundary_colour_offsets";
    write_rgb_png(stage/"subject-changes.png",changes);write_rgb_png(stage/"subject-sources.png",owners);
    write_rgb_png(stage/"export-review.png",review);
    fs::create_hard_link(work/"subject-components.csv",stage/"subject-components.csv");
    const auto carry=[&](std::string name){
        if(!fs::exists(stage/name))fs::create_hard_link(local_asset(result,name),stage/name);
    };
    fs::create_hard_link(local_asset(result,report.at("coverage_mask").get<std::string>()),stage/"export-coverage.png");
    carry("sources.csv");
    if(!bound.inferred_mask.empty())carry(stem+"-inferred.png");
    if(!bound.transition_mask.empty())carry("observed-transition-mask.png");
    if(fs::is_regular_file(result/"floor-donor-mask.png"))carry("floor-donor-mask.png");
    // All quantified seam decisions on the previous PNG live with that PNG.
    // Carry only measurements whose defining data have stayed identical.
    Json selected={{"image",image},{"status","review_required"},{"width",w},{"height",h},
        {"coverage_mask","export-coverage.png"},{"review_mask","export-review.png"},{"source_legend","sources.csv"},
        {"subject_seams","subject-seam.json"},{"basis_report","../subject-basis/export-report.json"},
        {"source_map_for_selected_observed_layer","subject-sources.png"},
        {"source_map_encoding","RGB palette from sources.csv; see floor_provenance for the floor layer"},
        {"review_mask_channels",{"coverage_gap","baseline_review_or_unresolved_native_transition","inference_annotation"}}};
    for(const auto* name:{"opaque_pixels","partial_pixels","transparent_pixels","inferred_mask_pixels","floor_mode",
        "floor_provenance","inferred_mask","observed_transition_mask","wrap_rows_missing_full_coverage","angular_coverage","horizon"})
        if(report.contains(name))selected[name]=report.at(name);
    if(selected.contains("horizon"))selected["horizon_basis"]="../subject-basis/export-report.json";
    if(report.contains("floor_source_record")){
        selected["floor_source_record"]=report["floor_source_record"];
        if(report["floor_source_record"].is_string())carry(report["floor_source_record"].get<std::string>());
    }
    if(floor_boundary){
        for(const auto& artifact:floor_boundary->files)carry(artifact);
        selected["registered_floor_boundary"]=floor_boundary->report;
    }
    if(report.contains("floor_provenance") && report["floor_provenance"].contains("mask") && report["floor_provenance"]["mask"].is_string())
        carry(report["floor_provenance"]["mask"].get<std::string>());
    if(report.contains("nadir_review")){
        selected["nadir_review"]=report["nadir_review"];
        if(report["nadir_review"].contains("mask"))carry(report["nadir_review"]["mask"].get<std::string>());
    }
    write_json(stage/"subject-seam.json",decision);write_json(stage/"export-report.json",selected);
    write_spherical_view_manifest(stage,stem);
    const auto published=read_spherical_view_manifest(stage);
    ensure(published.inferred_mask==bound.inferred_mask&&published.transition_mask==bound.transition_mask,
           "Selected floor or transition mask changed");
    return true;
}
} // namespace

std::string refine_subject_seams(const fs::path& run,std::span<const fs::path> originals){
    const auto work=run/".subject-seam-work";
    ensure(fs::create_directory(work),"Subject seam staging directory already exists");
    const Scratch cleanup{work};
    Json decision={{"stage","native_subject_seam"},{"status","basis_retained"}};
    bool take=false;
    try{
        decision["status"]="proposed";
        take=prepare(run,work,originals,decision);
    }catch(const std::exception& e){decision["reason"]=std::string("proposal_unavailable: ")+e.what();}
    decision["status"]=take?"selected":"basis_retained";
    if(!take){
        write_json(run/"result/subject-seam.json",decision);
        auto report=read_json(run/"result/export-report.json");
        report["subject_seams"]="subject-seam.json";write_json(work/"report.json",report);
        fs::rename(work/"report.json",run/"result/export-report.json");
        return report.at("status").get<std::string>();
    }
    write_json(work/"selected/subject-seam.json",decision);
    const auto basis=run/"subject-basis",result=run/"result";
    fs::rename(result,basis);
    try{fs::rename(work/"selected",result);}
    catch(...){fs::rename(basis,result);throw;}
    return "review_required";
}
namespace {
Json counts(const SeamNeighbourhoodReview& s) {
    return {{"confirmed",s.confirmed},{"crossing_displaced",s.crossing_displaced},{"export_displaced",s.export_displaced},
            {"export_unconfirmed",s.export_unconfirmed},{"native_displaced",s.native_displaced},
            {"native_unmeasured",s.native_unmeasured},{"seam_faces",s.seam_faces},{"unmeasured_faces",s.unmeasured_faces}};
}

Sources packed_sources(const fs::path& run,const fs::path& original) {
    const auto ledger=csv(run/"dual-fisheye-input.csv",9);
    ensure(ledger.size()==2,"Expected two acquired lens entries");
    std::array<fs::path,2> views;
    for(std::size_t i=0;i<views.size();++i) {
        const auto relative=fs::path(ledger[i][1]);
        ensure(index(ledger[i][0])==i&&fs::canonical(ledger[i][2])==fs::canonical(original)&&
               relative.parent_path()=="sensor-views"&&relative.has_filename(),"Unbound packed source manifest");
        views[i]=local_asset(run/"sensor-views",relative.filename().string());
    }
    Sources sources(run,views);
    ensure(sources.images.size()==2&&sources.cameras[0]&&sources.cameras[1]&&
           sources.cameras[0]->certified_circle&&sources.cameras[1]->certified_circle,
           "Packed seam repair requires two verified circular apertures");
    const auto captured=read_rgb8(original,maximum_resampling_source_pixels);
    const auto fingerprint=rgb8_fingerprint(captured,maximum_resampling_source_pixels);
    for(std::size_t i=0;i<views.size();++i) {
        const auto& row=ledger[i];
        const auto x=index(row[3]),y=index(row[4]),w=index(row[5]),h=index(row[6]);
        const auto& sensor=sources.images[i];
        ensure(sensor.width==w&&sensor.height==h&&x<=captured.width&&y<=captured.height&&
               w<=captured.width-x&&h<=captured.height-y&&std::stoull(row[7])==fingerprint&&
               std::stoull(row[8])==rgb8_fingerprint(sensor,maximum_resampling_source_pixels),
               "Packed split differs from its manifest");
        for(std::size_t v=0;v<h;++v)
            ensure(std::equal(sensor.pixels.data()+3*v*w,sensor.pixels.data()+3*(v+1)*w,
                              captured.pixels.data()+3*((v+y)*captured.width+x)),
                   "Packed split differs from its acquired JPEG pixels");
    }
    return sources;
}

cv::Mat seam_cohort(const RgbImage& before,const RgbImage& after) {
    const int w=int(before.width),h=int(before.height);
    const auto band=[&](const RgbImage& owner) {
        cv::Mat labels;
        cv::extractChannel(cv::Mat(h,w,CV_8UC3,const_cast<std::uint8_t*>(owner.pixels.data())),labels,1);
        cv::Mat a,b,first,second;
        const int radius=w/64,pad=radius+1;
        cv::copyMakeBorder(labels==1,a,0,0,pad,pad,cv::BORDER_WRAP);
        cv::copyMakeBorder(labels==2,b,0,0,pad,pad,cv::BORDER_WRAP);
        const auto kernel=cv::Mat::ones(3,3,CV_8U);
        cv::dilate(a,first,kernel);first&=b;
        cv::dilate(b,second,kernel);second&=a;
        first|=second;
        cv::dilate(first,first,cv::Mat::ones(2*radius+1,2*radius+1,CV_8U));
        return first(cv::Rect(pad,0,w,h)).clone();
    };
    return cv::Mat(band(before)|band(after));
}

Json compare_fixed_landmarks(std::span<const SeamLandmark> before,std::span<const SeamLandmark> after) {
    const auto key=[](const SeamLandmark& a){return std::tuple(a.yaw,a.pitch,a.first.x,a.first.y,a.second.x,a.second.y,a.source);};
    ensure(std::ranges::equal(before,after,{},key,key),"Fixed seam review used differing native witnesses");
    std::size_t lost=0,added=0,improved=0;
    for(std::size_t i=0;i<before.size();++i) {
        auto a=before[i].status,b=after[i].status;
        lost+=a==SeamLandmarkStatus::confirmed&&b!=SeamLandmarkStatus::confirmed;
        added+=(a!=SeamLandmarkStatus::crossing_displaced&&b==SeamLandmarkStatus::crossing_displaced)||
            (a!=SeamLandmarkStatus::export_displaced&&b==SeamLandmarkStatus::export_displaced);
        improved+=a==SeamLandmarkStatus::crossing_displaced&&b==SeamLandmarkStatus::single_source_displaced;
    }
    return {{"lost",lost},{"new_displacements",added},{"improved",improved},{"measured_windows",before.size()}};
}

bool prepare_packed(const fs::path& run,const fs::path& work,const fs::path& original,Json& decision) {
    const auto result=run/"result",stage=work/"selected";
    const auto report=read_json(result/"export-report.json");
    if(report.value("overlap_matcher","")!="opposing_fisheye_cross_sector_annular" ||
       !report.contains("geometry_review")||!report.at("geometry_review").contains("neighbourhood")||
       report.value("floor_mode","")!="no_insert") {
        decision["reason"]="no_supported_packed_source_geometry";return false;
    }
    if(!report.at("geometry_review").at("neighbourhood").value("crossing_displaced",std::size_t{})) {
        decision["reason"]="no_crossing_displacement";return false;
    }
    const auto image=report.at("image").get<std::string>(),stem=fs::path(image).stem().string();
    const auto path=local_asset(result,image);
    decision["base_image"]=image;decision["base_sha256"]=file_sha256(path);
    const auto bound=read_spherical_view_manifest(result);
    ensure(bound.inferred_mask.empty(),"Packed seam repair cannot mix inferred pixels");
    std::ifstream manifest(result/"spherical-view.txt");
    std::string version,selection;
    ensure(bool(manifest>>version>>selection)&&selection==stem,"Packed export report and manifest select different PNGs");
    const int w=report.at("width"),h=report.at("height");
    ensure(w==2*h&&h>0&&std::size_t(w)*h<=8'000'000,"Unsupported packed panorama dimensions");
    const auto prior=decode(bound.image,w,h);
    const auto prior_rgb_owners=read_rgb8(local_asset(result,report.at("geometry_review").at("owner_map").get<std::string>()));
    auto owners=prior_rgb_owners;
    ensure(owners.width==std::size_t(w)&&owners.height==std::size_t(h),"Packed owner map differs from its PNG");
    const auto coverage=read_rgb8(local_asset(result,report.at("coverage_mask").get<std::string>()));
    ensure(coverage.width==owners.width&&coverage.height==owners.height,"Packed coverage differs from its PNG");
    const auto sources=packed_sources(run,original);
    for(int p=0;p<w*h;++p) {
        const auto alpha=prior.ptr<RGBA>()[p][3];
        ensure(alpha==255&&std::all_of(coverage.pixels.begin()+3*p,coverage.pixels.begin()+3*p+3,
               [&](auto v){return v==alpha;}),"Packed export lacks fully acquired coverage");
        const RGB rgb{owners.pixels[3*p],owners.pixels[3*p+1],owners.pixels[3*p+2]};
        const auto slot=sources.labels.find(palette_key(rgb));
        ensure(slot!=sources.labels.end(),"Missing acquired owner for opaque pixel");
        owners.pixels[3*p+1]=slot->second+1;
    }
    const auto project=[&](std::size_t i,cv::Vec3d ray){return sources.coordinate(i,ray);};
    const PackedSeamSample sample=[&](std::size_t i,cv::Vec3d ray){return sources.linear_sample(i,ray);};
    const std::array<const RgbImage*,2> native{&sources.images[0],&sources.images[1]};
    const auto old_dir=work/"main-before";
    fs::create_directory(old_dir);
    std::vector<SeamLandmark> tagged;
    const auto old=review_seam_neighbourhood(old_dir,bound.image,owners,native,project,{},&tagged);
    decision["before"]=counts(old);
    auto trial=propose_packed_seams(prior,owners,tagged,sample);
    decision["proposed_pixels"]=trial.moved;
    decision["proposals"]=trial.proposals;
    decision["infeasible_proposals"]=trial.rejected;
    if(!trial.moved){decision["reason"]="no_colour_safe_ownership_change";return false;}

    fs::create_directory(stage);
    write_rgba(stage/image,trial.rgba);
    std::ifstream selected_bytes(stage/image,std::ios::binary);
    const std::vector<std::uint8_t> png{std::istreambuf_iterator<char>(selected_bytes),{}};
    trial.rgba=decode(png,w,h);
    const auto regressions=audit_packed_seam_colours(prior,trial,owners,sample);
    decision["new_colour_conflicts"]=regressions;
    if(regressions){decision["reason"]="new_encoded_colour_conflicts";return false;}
    const auto fresh=review_seam_neighbourhood(stage,png,trial.owners,native,project);
    decision["after"]=counts(fresh);
    if(fresh.crossing_displaced>=old.crossing_displaced||fresh.export_displaced>old.export_displaced||
       fresh.export_unconfirmed>old.export_unconfirmed) {
        decision["reason"]="selected_neighbourhood_did_not_improve";return false;
    }

    const auto cohort=seam_cohort(owners,trial.owners);
    // Rotate the sampling grid without changing the observation coordinates or
    // selecting different sets of native patches for the two output candidates.
    const SeamNeighbourhoodGrid fixed{33.,17.,{cohort.data,cohort.total()}};
    const auto held_base=work/"heldout-before",held_trial=work/"heldout-after";
    fs::create_directory(held_base);fs::create_directory(held_trial);
    std::vector<SeamLandmark> first,second;
    const auto fixed_before=review_seam_neighbourhood(held_base,bound.image,owners,native,project,fixed,&first);
    const auto fixed_after=review_seam_neighbourhood(held_trial,png,trial.owners,native,project,fixed,&second);
    const auto comparison=compare_fixed_landmarks(first,second);
    decision["fixed_review"]={{"before",counts(fixed_before)},{"after",counts(fixed_after)},{"landmarks",comparison}};
    if(comparison.at("lost")!=0||comparison.at("new_displacements")!=0||comparison.at("improved")==0||
        fixed_after.export_unconfirmed>fixed_before.export_unconfirmed) {
        decision["reason"]="fixed_neighbourhood_rejected";return false;
    }
    const auto edges=review_mixed_seam_geometry(stage/image,trial.owners,native,project);
    const auto previous_edges=report.at("geometry_review").value("displaced",std::size_t{});
    if(edges.displaced>previous_edges){decision["reason"]="new_native_seam_edge_displacement";return false;}
    const auto orientation=review_packed_orientation(stage,png,trial.owners,native,project);
    if(report.contains("horizon")) {
        const auto original=report.at("horizon");
        VerifiedHorizon basis{};
        basis.pitch=original.at("pitch");basis.roll=original.at("roll");
        const auto a=horizon_down(basis);
        const auto b=orientation.horizon?horizon_down(*orientation.horizon):Direction3d{};
        if(!orientation.horizon||a.x*b.x+a.y*b.y+a.z*b.z<std::cos(1.5*std::numbers::pi/180.)){
            decision["reason"]="verified_horizon_not_retained";return false;
        }
    }

    const auto geometry_mask=read_rgb8(stage/"seam-geometry.png");
    const auto neighbourhood_mask=read_rgb8(stage/"seam-neighbourhood.png");
    RgbImage published=prior_rgb_owners,changed{owners.width,owners.height,std::vector<std::uint8_t>(owners.pixels.size())};
    auto review=changed;
    for(int p=0;p<w*h;++p) {
        if(trial.changes[p]) {
            const auto rgb=sources.palette.at(trial.owners.pixels[3*p+1]-1);
            std::copy_n(rgb.val,3,published.pixels.begin()+3*p);
            std::fill_n(changed.pixels.begin()+3*p,3,255);
        }
        const auto land=neighbourhood_mask.pixels[3*p];
        const bool unproved=land==48||land==96||land==255||geometry_mask.pixels[3*p]!=0;
        if(unproved)review.pixels[3*p+1]=255;
    }
    write_rgb_png(stage/"source-map.png",published);
    write_rgb_png(stage/"packed-seam-repair-mask.png",changed);
    write_rgb_png(stage/"export-review.png",review);
    fs::create_hard_link(local_asset(result,report.at("coverage_mask").get<std::string>()),stage/"export-coverage.png");
    fs::create_hard_link(local_asset(result,"sources.csv"),stage/"sources.csv");
    // Previously mixed pixels are carried only when their original colour was
    // restored. A reassigned pixel is now solely from its recorded new lens.
    if(!bound.transition_mask.empty()) {
        auto transition=read_rgb8(local_asset(result,"observed-transition-mask.png"));
        ensure(transition.width==owners.width&&transition.height==owners.height,"Invalid transition mask size");
        for(int p=0;p<w*h;++p)if(trial.changes[p])std::fill_n(transition.pixels.begin()+3*p,3,0);
        write_rgb_png(stage/"observed-transition-mask.png",transition);
    }
    write_spherical_view_manifest(stage,stem);
    ensure(read_spherical_view_manifest(stage).image==png,"Packed report differs from the checked PNG");

    Json chosen={{"image",image},{"status","review_required"},{"width",w},{"height",h},
        {"coverage_mask","export-coverage.png"},{"review_mask","export-review.png"},
        {"review_mask_channels",{"coverage_gap","unresolved_native_transition","inference_annotation"}},
        {"source_legend","sources.csv"},{"source_map_for_selected_image","source-map.png"},
        {"basis_report","../packed-seam-basis/export-report.json"},{"packed_seam_repair","packed-seam-repair.json"},
        {"packed_orientation",{{"status",orientation.status},{"evidence","packed-orientation.json"}}}};
    for(const auto* name:{"opaque_pixels","partial_pixels","transparent_pixels","inferred_mask","inferred_mask_pixels",
          "angular_coverage","floor_mode","floor_provenance","wrap_rows_missing_full_coverage","dual_fisheye_input",
          "overlap_matcher","feature_provider"})
        if(report.contains(name))chosen[name]=report.at(name);
    if(!bound.transition_mask.empty())chosen["observed_transition_mask"]="observed-transition-mask.png";
    auto neighbourhood=counts(fresh);
    neighbourhood["status"]=fresh.supports_verification()?"verified":"review_required";
    neighbourhood["coordinates"]="seam-neighbourhood.csv";
    neighbourhood["mask"]="seam-neighbourhood.png";
    neighbourhood["angular_error_units"]="pixels_at_2048_circumference";
    chosen["geometry_review"]={{"status",edges.aligned&&!edges.displaced&&!edges.unmeasured&&fresh.supports_verification()?
                "verified":"review_required"},{"image",image},{"owner_map","source-map.png"},
        {"aligned",edges.aligned},{"displaced",edges.displaced},{"unmeasured",edges.unmeasured},{"wrap_edges",edges.wrap_edges},
        {"edges","seam-geometry.csv"},{"mask","seam-geometry.png"},{"neighbourhood",neighbourhood}};
    if(orientation.horizon)chosen["horizon"]={{"pitch",orientation.horizon->pitch},{"roll",orientation.horizon->roll},
        {"method","packed_source_daylight_and_vertical_lines"}};
    decision["reason"]="encoded_and_fixed_windows_agree";
    decision["selected_sha256"]=file_sha256(stage/image);
    decision["changed_mask"]="packed-seam-repair-mask.png";
    decision["heldout_before"]="packed-seam-heldout-before.csv";
    decision["heldout_after"]="packed-seam-heldout-after.csv";
    fs::create_hard_link(held_base/"seam-neighbourhood.csv",stage/"packed-seam-heldout-before.csv");
    fs::create_hard_link(held_trial/"seam-neighbourhood.csv",stage/"packed-seam-heldout-after.csv");
    write_json(stage/"export-report.json",chosen);
    return true;
}
}

std::string refine_packed_seams(const fs::path& run,const fs::path& original) {
    const auto work=run/".packed-seam-work",result=run/"result";
    ensure(fs::create_directory(work),"Packed seam staging directory already exists");
    const Scratch cleanup{work};
    Json decision={{"stage","packed_seam_repair"},{"status","basis_retained"}};
    bool take=false;
    try{take=prepare_packed(run,work,original,decision);}
    catch(const std::exception& e){decision["reason"]=std::string("proposal_unavailable: ")+e.what();}
    if(!take){
        write_json(result/"packed-seam-repair.json",decision);
        auto report=read_json(result/"export-report.json");
        report["packed_seam_repair"]="packed-seam-repair.json";
        write_json(work/"report.json",report);
        fs::rename(work/"report.json",result/"export-report.json");
        return report.at("status").get<std::string>();
    }
    decision["status"]="selected";
    write_json(work/"selected/packed-seam-repair.json",decision);
    const auto basis=run/"packed-seam-basis";
    fs::rename(result,basis);
    try{fs::rename(work/"selected",result);}
    catch(...){fs::rename(basis,result);throw;}
    return "review_required";
}

} // namespace panorama::fisheye_cli
