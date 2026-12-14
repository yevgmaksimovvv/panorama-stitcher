#include "fisheye_factory.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_mixed_export.hpp"
#include "fisheye_factory_export_review.hpp"
#include "fisheye_factory_ring.hpp"
#include "fisheye_packed_seams.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <nlohmann/json.hpp>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stb_image.h>
#include <stb_image_write.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>

namespace panorama::fisheye_cli {
namespace fs=std::filesystem;
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
SeamNeighbourhoodReview review_wide_factory_seams(const fs::path& directory,std::span<const std::uint8_t> png,
    const RgbImage& owners,std::span<const RgbImage* const> sources,const SeamSourceProjection& project,
    SeamNeighbourhoodGrid grid,std::vector<SeamLandmark>* landmarks);
PackedSeamCandidate propose_signed_factory_seams(const cv::Mat& rgba,const RgbImage& owners,
    std::span<const SeamLandmark> landmarks,const PackedSeamSample& sample,
    std::span<const std::uint8_t> protected_pixels);
std::size_t audit_signed_factory_seam_colours(const cv::Mat& before,const PackedSeamCandidate& candidate,
    const RgbImage& owners,const PackedSeamSample& sample);

namespace {
using Json=nlohmann::json;
using capture_calibration::Ray;
using detail::native_fisheye::linear_table;
using detail::native_fisheye::native_rgb;
void require(bool ready,const char* message) {
    if(!ready)throw std::runtime_error(message);
}
struct Scratch {
    fs::path directory;
    ~Scratch(){std::error_code error;fs::remove_all(directory,error);}
};
void write_json(const fs::path& path,const Json& value) {
    std::ofstream output(path);
    output<<value.dump(2)<<'\n';
    output.close();
    require(bool(output),"Cannot publish factory seam evidence");
}

std::vector<std::uint8_t> bytes(const fs::path& file) {
    std::ifstream in(file,std::ios::binary);
    if(!in) throw std::runtime_error("Missing export");
    return {std::istreambuf_iterator<char>(in),{}};
}

cv::Mat decode_rgba(std::span<const std::uint8_t> data) {
    require(data.size()<=std::size_t(std::numeric_limits<int>::max()),"Factory PNG too large");
    int w=0,h=0,channels=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> image(
        stbi_load_from_memory(data.data(),int(data.size()),&w,&h,&channels,4),stbi_image_free);
    require(image&&w>0&&h>0&&channels==4,"Cannot decode factory RGBA");
    return cv::Mat(h,w,CV_8UC4,image.get()).clone();
}
Json measured(const SeamNeighbourhoodReview& s) {
    return {{"confirmed",s.confirmed},{"crossing_displaced",s.crossing_displaced},{"export_displaced",s.export_displaced},
      {"export_unconfirmed",s.export_unconfirmed},{"native_displaced",s.native_displaced},
      {"native_unmeasured",s.native_unmeasured},{"seam_faces",s.seam_faces},{"unmeasured_faces",s.unmeasured_faces}};
}

cv::Mat domain(const RgbImage& before,const RgbImage& after) {
    const int w=int(before.width),h=int(before.height),radius=w/64,pad=radius+1;
    const auto band=[&](const RgbImage& owner) {
        cv::Mat labels;
        cv::extractChannel(cv::Mat(h,w,CV_8UC3,const_cast<std::uint8_t*>(owner.pixels.data())),labels,1);
        cv::Mat a,b,c,d;
        cv::copyMakeBorder(labels==1,a,0,0,pad,pad,cv::BORDER_WRAP);
        cv::copyMakeBorder(labels==2,b,0,0,pad,pad,cv::BORDER_WRAP);
        const auto k=cv::Mat::ones(3,3,CV_8U);
        cv::dilate(a,c,k);c&=b;
        cv::dilate(b,d,k);d&=a;
        c|=d;
        cv::dilate(c,c,cv::Mat::ones(2*radius+1,2*radius+1,CV_8U));
        return c(cv::Rect(pad,0,w,h)).clone();
    };
    return cv::Mat(band(before)|band(after));
}

Json fixed_deltas(std::span<const SeamLandmark> before,std::span<const SeamLandmark> after) {
    using S=SeamLandmarkStatus;
    const auto key=[](const SeamLandmark& a){return std::tuple(a.yaw,a.pitch,a.first.x,a.first.y,a.second.x,a.second.y,a.source);};
    if(!std::ranges::equal(before,after,{},key,key))throw std::runtime_error("Changed independent witness set");
    std::size_t lost=0,added=0,improved=0;
    for(std::size_t i=0;i<before.size();++i) {
        const auto a=before[i].status,b=after[i].status;
        lost+=a==S::confirmed&&b!=S::confirmed;
        added+=(a!=S::crossing_displaced&&b==S::crossing_displaced)||(a!=S::export_displaced&&b==S::export_displaced);
        improved+=a==S::crossing_displaced&&b==S::single_source_displaced;
    }
    return {{"lost",lost},{"new_displacements",added},{"improved",improved},{"measured_windows",before.size()}};
}

struct ColourGate {
    std::size_t touched=0,before=0,after=0,missing=0;
    std::vector<std::pair<std::size_t,std::size_t>> regressions;
};

ColourGate audit_all_incident_colours(const cv::Mat& original,const PackedSeamCandidate& output,
                                     const std::array<cv::Mat,2>& sources) {
    ColourGate result;
    const auto linear=detail::native_fisheye::linear_table();
    const auto w=std::size_t(original.cols),h=std::size_t(original.rows);
    using Pixel=cv::Vec4b;
    constexpr double limit=NativeBlendConfig{}.maximum_colour_difference;
    for(std::size_t p=0;p<original.total();++p){
        for(const auto q:{p-p%w+(p+1)%w,p+w}){
            if(q>=w*h||(!output.changes[p]&&!output.changes[q]))continue;
            ++result.touched;
            std::array<bool,2> common{};
            for(int i=0;i<2;++i) common[i]=sources[i].ptr<Pixel>()[p][3]&&sources[i].ptr<Pixel>()[q][3];
            if(!common[0]&&!common[1]){
                ++result.missing;
                result.regressions.emplace_back(p,q);
                continue;
            }
            double old=0.,next=0.;
            for(int c=0;c<3;++c){
                const auto slope=[&](const cv::Mat& bgra){
                    return linear[bgra.ptr<Pixel>()[p][2-c]]-linear[bgra.ptr<Pixel>()[q][2-c]];
                };
                const auto a=slope(sources[common[0]?0:1]),b=slope(sources[common[1]?1:0]);
                const auto low=std::min(a,b),high=std::max(a,b);
                const auto excess=[&](const cv::Mat& rgba){
                    const auto d=linear[rgba.ptr<Pixel>()[p][c]]-linear[rgba.ptr<Pixel>()[q][c]];
                    return std::max({0.,low-d,d-high});
                };
                old=std::max(old,excess(original));
                next=std::max(next,excess(output.rgba));
            }
            result.before+=old>limit;
            result.after+=next>limit;
            if(next>limit&&next>old+1e-12)result.regressions.emplace_back(p,q);
        }
    }
    return result;
}

Json colour_summary(const ColourGate& gate) {
    return {{"affected_edges",gate.touched},{"before",gate.before},{"after",gate.after},
        {"unmeasured",gate.missing},{"regressions",gate.regressions}};
}

struct GeometryWindow {
    SeamChart view;
    cv::Point2d minimum,maximum;
    bool touches(cv::Vec3d ray) const {
        if(ray.dot(view.forward)<=.35)return false;
        const auto p=view.coordinate(ray);
        return p.x>=minimum.x&&p.x<=maximum.x&&p.y>=minimum.y&&p.y<=maximum.y;
    }
};

std::vector<GeometryWindow> failed_windows(std::span<const SeamLandmark> original,
                                           std::span<const SeamLandmark> trial,
                                           const SeamNeighbourhoodGrid& rule) {
    using S=SeamLandmarkStatus;
    fixed_deltas(original,trial);
    std::vector<GeometryWindow> windows;
    constexpr int radius=seam_template_radius+1;
    for(std::size_t i=0;i<original.size();++i){
        const auto a=original[i].status,b=trial[i].status;
        const bool regression=(a==S::confirmed&&b!=S::confirmed)||
            (a!=S::crossing_displaced&&b==S::crossing_displaced)||
            (a!=S::export_displaced&&b==S::export_displaced)||
            (a!=S::export_unconfirmed&&b==S::export_unconfirmed);
        if(!regression)continue;
        const auto& p=trial[i];
        windows.push_back({seam_chart(p.yaw,p.pitch,rule.yaw_offset,rule.pitch_offset),
            {double(std::min(p.first.x,p.second.x)-radius),double(std::min(p.first.y,p.second.y)-radius)},
            {double(std::max(p.first.x,p.second.x)+radius),double(std::max(p.first.y,p.second.y)+radius)}});
    }
    return windows;
}

Json retain_components(const cv::Mat& original,const RgbImage& before,
                       const std::vector<GeometryWindow>& windows,const ColourGate& chroma,PackedSeamCandidate& output) {
    const int w=original.cols,h=original.rows;
    cv::Mat mask(h,w,CV_8U,output.changes.data()),label;
    const auto count=cv::connectedComponents(mask,label,8,CV_32S,cv::CCL_GRANA);
    std::vector<int> parent(count);
    std::iota(parent.begin(),parent.end(),0);
    const auto find=[&](int k){
        while(parent[k]!=k){parent[k]=parent[parent[k]];k=parent[k];}
        return k;
    };
    for(int y=0;y<h;++y)for(int row=std::max(0,y-1);row<=std::min(h-1,y+1);++row){
        const int a=label.at<int>(y,0),b=label.at<int>(row,w-1);
        if(a&&b)parent[find(a)]=find(b);
    }
    std::vector<std::uint8_t> drop(count);
    std::vector<std::size_t> sizes(count);
    for(std::size_t p=0;p<original.total();++p){
        if(!output.changes[p])continue;
        const auto component=find(label.ptr<int>()[p]);
        ++sizes[component];
        const auto d=equirectangular_direction({double(p%w),double(p/w)},w,h);
        for(const auto& region:windows)if(region.touches({d.x,d.y,d.z})){
            drop[component]=1;
            break;
        }
    }
    for(const auto& [p,q]:chroma.regressions)for(const auto centre:{p,q})
        if(output.changes[centre])drop[find(label.ptr<int>()[centre])]=1;
    Json kept=Json::array(),rejected=Json::array();
    for(int i=1;i<count;++i)if(sizes[i]) (drop[i]?rejected:kept).push_back(sizes[i]);
    std::size_t restored=0;
    for(std::size_t p=0;p<original.total();++p){
        if(!output.changes[p]||!drop[find(label.ptr<int>()[p])])continue;
        output.rgba.ptr<cv::Vec4b>()[p]=original.ptr<cv::Vec4b>()[p];
        std::copy_n(before.pixels.data()+3*p,3,output.owners.pixels.data()+3*p);
        output.changes[p]=0;
        ++restored;
    }
    output.moved-=restored;
    return {{"failed_windows",windows.size()},{"restored_pixels",restored},
        {"retained_pixels",output.moved},{"retained_group_sizes",kept},{"discarded_group_sizes",rejected}};
}

std::vector<std::uint8_t> store_candidate(const fs::path& dir,const PackedSeamCandidate& move){
    fs::create_directories(dir);
    const auto& encoded=move.rgba;
    require(stbi_write_png((dir/"panorama.png").string().c_str(),encoded.cols,encoded.rows,4,encoded.data,int(encoded.step)),
            "Cannot encode factory proposal");
    write_rgb_png(dir/"source-map.png",move.owners);
    const auto data=bytes(dir/"panorama.png");
    if(cv::norm(decode_rgba(data),encoded,cv::NORM_INF))
        throw std::runtime_error("Encoded RGBA differs");
    return data;
}


bool acceptable_grid(const Json& check) {
    return check.at("landmarks").at("lost")==0 && check.at("landmarks").at("new_displacements")==0 &&
        check.at("after").at("export_unconfirmed").get<std::size_t>()<=check.at("before").at("export_unconfirmed").get<std::size_t>();
}

bool prepare(const fs::path& run,const fs::path& work,const FactoryCapture& capture,
             const FactoryRingAlignment* alignment,std::span<const std::array<double,3>> gains,
             bool preserve_nadir,Json& decision) {
    const auto basis=run/"result",stage=work/"selected";
    const auto report=Json::parse(std::ifstream(basis/"export-report.json"));
    require(report.at("image")=="panorama.png" && report.at("floor_mode")=="no_insert",
            "Expected an original two-lens factory export");
    const auto& previous=report.at("geometry_review").at("seams");
    const auto original=read_spherical_view_manifest(basis);
    decision["base_sha256"]=file_sha256(basis/"panorama.png");
    const auto owners=read_rgb8(basis/report.at("source_map_for_selected_image").get<std::string>());
    const auto rgba=decode_rgba(original.image);
    require(rgba.type()==CV_8UC4 && rgba.cols==rgba.rows*2 &&
            rgba.cols==int(owners.width) && rgba.rows==int(owners.height) && gains.size()==2,
            "Factory pixels and ownership differ");
    const auto w=owners.width,h=owners.height;
    std::vector<std::uint8_t> protected_pixels;
    if(preserve_nadir){
        if(!report.contains("nadir_review")){
            decision["reason"]="protected_nadir_unavailable";
            return false;
        }
        const auto mask=read_rgb8(basis/report.at("nadir_review").at("mask").get<std::string>());
        require(mask.width==w&&mask.height==h,"Nadir protection differs from selected PNG");
        protected_pixels.resize(w*h);
        for(std::size_t p=0;p<protected_pixels.size();++p)protected_pixels[p]=mask.pixels[3*p];
        const auto count=std::ranges::count_if(protected_pixels,[](auto p){return p!=0;});
        require(count>0,"Nadir protection mask is empty");
        decision["protected_nadir_pixels"]=count;
    }
    const auto project=[&](std::size_t i,Ray ray)->std::optional<cv::Point2d> {
        const auto v=alignment?alignment->camera_ray(capture,i,ray):capture.camera[i]*ray;
        const auto q=capture_calibration::project(capture.calibration.lenses[i],v);
        if(!q||!capture.aperture[i].contains_interpolation_taps({q->x,q->y}))return {};
        return q;
    };
    const auto linear=linear_table();
    const auto coverage=read_rgb8(basis/report.at("coverage_mask").get<std::string>());
    const auto aperture=read_rgb8(basis/report.at("aperture_count").get<std::string>());
    require(coverage.width==w&&coverage.height==h&&aperture.width==w&&aperture.height==h,
            "Factory mask differs from its export");
    std::array projected{
        cv::Mat(int(h),int(w),CV_8UC4,cv::Scalar(0,0,0,0)),
        cv::Mat(int(h),int(w),CV_8UC4,cv::Scalar(0,0,0,0))};
    for(std::size_t p=0;p<w*h;++p) {
        const auto d=equirectangular_direction({double(p%w),double(p/w)},w,h);
        std::size_t found=0;
        for(std::size_t i=0;i<2;++i)if(const auto q=project(i,{d.x,d.y,d.z})){
            const auto v=native_rgb(capture.image[i],{q->x,q->y},linear);
            auto& c=projected[i].ptr<cv::Vec4b>()[p];
            for(int k=0;k<3;++k)c[2-k]=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(v[k]*gains[i][k],0.,1.))));
            c[3]=255;++found;
        }
        const auto owner=owners.pixels[3*p+1];
        require(found && 127*found==aperture.pixels[3*p] && coverage.pixels[3*p]==255 &&
                rgba.ptr<cv::Vec4b>()[p][3]==255&&owner>0&&owner<=2&&projected[owner-1].ptr<cv::Vec4b>()[p][3]==255,
                "Factory projections do not reproduce the acquired coverage");
    }
    const auto sample=[&](std::size_t i,Ray ray)->std::optional<cv::Vec3d>{
        const auto q=equirectangular_coordinate({ray[0],ray[1],ray[2]},w,h);
        const int x=(int(std::lround(q.x))+int(w))%int(w),y=std::clamp(int(std::lround(q.y)),0,int(h)-1);
        const auto c=projected[i].at<cv::Vec4b>(y,x);
        if(!c[3])return {};
        return cv::Vec3d{linear[c[2]],linear[c[1]],linear[c[0]]};
    };
    const std::array<const RgbImage*,2> native{&capture.image[0],&capture.image[1]};
    fs::create_directory(work/"before");
    std::vector<SeamLandmark> tagged;
    const auto old=review_wide_factory_seams(work/"before",original.image,owners,native,project,{},&tagged);
    decision["before"]=measured(old);
    if(!old.crossing_displaced){decision["reason"]="no_measured_crossing_displacement";return false;}
    auto trial=propose_signed_factory_seams(rgba,owners,tagged,sample,protected_pixels);
    decision["proposed_pixels"]=trial.moved;
    if(!trial.moved){decision["reason"]="no_safe_source_move";return false;}
    for(std::size_t p=0;p<protected_pixels.size();++p)
        require(!protected_pixels[p]||!trial.changes[p],"Automatic transfer changed protected nadir pixels");

    const auto cohort=domain(owners,trial.owners);
    const auto check=[&](std::string name,SeamNeighbourhoodGrid grid,std::span<const std::uint8_t> revised,
                         std::vector<SeamLandmark>& a,std::vector<SeamLandmark>& b){
        const auto first=work/(name+"-before"),second=work/(name+"-after");
        fs::create_directory(first);fs::create_directory(second);
        auto before=review_wide_factory_seams(first,original.image,owners,native,project,grid,&a);
        auto after=review_wide_factory_seams(second,revised,trial.owners,native,project,grid,&b);
        return Json{{"before",measured(before)},{"after",measured(after)},{"landmarks",fixed_deltas(a,b)}};
    };
    const auto draft=store_candidate(work/"proposal",trial);
    const SeamNeighbourhoodGrid guard{33.,17.,{cohort.data,cohort.total()}};
    std::vector<SeamLandmark> a,b;
    decision["isolation_grid"]=check("isolation",guard,draft,a,b);
    const auto colour=audit_all_incident_colours(rgba,trial,projected);
    decision["components"]=retain_components(rgba,owners,failed_windows(a,b,guard),colour,trial);
    if(!trial.moved){decision["reason"]="all_source_moves_failed_local_checks";return false;}
    const auto selected=store_candidate(stage,trial);
    const auto signed_audit=audit_all_incident_colours(rgba,trial,projected);
    decision["signed_colour"]=colour_summary(signed_audit);
    if(!signed_audit.regressions.empty()||audit_signed_factory_seam_colours(rgba,trial,owners,sample)){
        decision["reason"]="new_colour_exceedance";return false;
    }
    std::size_t improved=0;
    for(const auto& [label,yaw,pitch]:std::array<std::tuple<std::string,double,double>,2>{{
            {"fold-a",-33.,17.},{"fold-b",17.,-33.}}}){
        a.clear();b.clear();
        const auto evidence=check(label,{yaw,pitch,{cohort.data,cohort.total()}},selected,a,b);
        decision[label]=evidence;
        if(!acceptable_grid(evidence)){decision["reason"]="heldout_source_move_regressed";return false;}
        improved+=evidence.at("landmarks").at("improved").get<std::size_t>();
    }
    if(!improved){decision["reason"]="no_heldout_geometry_improvement";return false;}
    const auto updated=review_wide_factory_seams(stage,selected,trial.owners,native,project,{},nullptr);
    decision["after"]=measured(updated);
    if(updated.crossing_displaced>=old.crossing_displaced||updated.export_displaced>old.export_displaced||
       updated.export_unconfirmed>old.export_unconfirmed){
        decision["reason"]="selected_neighbourhood_regressed";return false;
    }
    const FactoryRayMap camera=[&](std::size_t i,Ray d){
        return alignment?alignment->camera_ray(capture,i,d):capture.camera[i]*d;
    };
    if(preserve_nadir) {
        const auto novel=inspect_new_factory_seams(capture,owners,trial.owners,camera);
        auto& new_boundaries=decision["new_native_boundaries"];
        new_boundaries={{"aligned",novel.aligned},{"displaced",novel.displaced},{"unmeasured",novel.unmeasured}};
        if(novel.first_displaced) {
            const auto& first=*novel.first_displaced;
            new_boundaries["first_displaced"]={{"from",{first.from%w,first.from/w}},{"to",{first.to%w,first.to/w}}};
            decision["reason"]="new_native_displacement";
            return false;
        }
    }
    const auto edges=review_factory_seam_geometry(capture,stage/"panorama.png",trial.owners,&camera);
    if(edges.displaced>previous.at("displaced").get<std::size_t>() ||
       edges.aligned<previous.at("aligned").get<std::size_t>()){
        decision["reason"]="selected_native_edges_regressed";return false;
    }

    auto updated_report=report;
    for(const auto* name:{"selected_seam_review","encoded_landmark_review","heldout_sector_evidence","ring_selection_evidence"})
        updated_report.erase(name);
    updated_report["basis_report"]="../factory-seam-basis/export-report.json";
    updated_report["factory_seam_transfer"]="factory-seam-transfer.json";
    updated_report["geometry_review"]["neighbourhood"]={{"coordinates","seam-neighbourhood.csv"},
        {"mask","seam-neighbourhood.png"},{"counts",decision["after"]}};
    auto& seam_report=updated_report["geometry_review"]["seams"];
    seam_report["displaced"]=edges.displaced;seam_report["unmeasured"]=edges.unmeasured;
    seam_report["aligned"]=edges.aligned;seam_report["wrap_edges"]=edges.wrap_edges;
    updated_report["seam_edges"]=edges.aligned+edges.displaced+edges.unmeasured;
    updated_report["wrap_seam_edges"]=edges.wrap_edges;
    auto review=read_rgb8(stage/"seam-geometry.png");
    const auto neighbourhood=read_rgb8(stage/"seam-neighbourhood.png");
    for(std::size_t p=0;p<w*h;++p){
        const bool uncertain=review.pixels[3*p]!=0 || neighbourhood.pixels[3*p]>=48;
        review.pixels[3*p]=0;review.pixels[3*p+1]=uncertain?255:0;review.pixels[3*p+2]=0;
    }
    write_rgb_png(stage/"export-review.png",review);
    RgbImage changes{w,h,std::vector<std::uint8_t>(3*w*h)};
    for(std::size_t p=0;p<w*h;++p)if(trial.changes[p])std::fill_n(changes.pixels.data()+3*p,3,255);
    write_rgb_png(stage/"factory-seam-transfer-mask.png",changes);
    for(const char* name:{"export-coverage.png","sources.csv","aperture-count.png","nadir-review.png",
                         "factory-inner-aperture.json","factory-ring-selection.json"})
        if(fs::is_regular_file(basis/name))fs::create_hard_link(basis/name,stage/name);
    write_factory_export_landmarks(stage,capture,alignment);
    updated_report["encoded_landmark_review"]="export-landmarks.json";
    write_spherical_view_manifest(stage,"panorama");
    require(read_spherical_view_manifest(stage).image==selected,"Selected factory PNG differs from checked evidence");
    for(const char* role:{"fold-a","fold-b"})for(const char* side:{"before","after"}){
        const auto label=std::string(role)+'-'+side;
        const auto filename="factory-seam-"+label+".csv";
        fs::create_hard_link(work/label/"seam-neighbourhood.csv",stage/filename);
        decision[role][std::string("witnesses_")+side]=filename;
    }
    write_json(stage/"export-report.json",updated_report);
    decision["selected_sha256"]=file_sha256(stage/"panorama.png");
    decision["reason"]="colour_and_independent_geometry_agree";
    decision["changed_mask"]="factory-seam-transfer-mask.png";
    decision["retained_pixels"]=trial.moved;
    return true;
}
}

void refine_factory_seams(const fs::path& output,const FactoryCapture& capture,const FactoryRingAlignment* alignment,
                          std::span<const std::array<double,3>> gains,bool preserve_nadir) {
    const auto work=output/".factory-seam-repair";
    require(fs::create_directory(work),"Factory transfer working directory already exists");
    const Scratch cleanup{work};
    Json decision={{"status","basis_retained"}};
    bool take=false;
    try{take=prepare(output,work,capture,alignment,gains,preserve_nadir,decision);}
    catch(const std::exception& e){decision["reason"]=std::string("proposal_unavailable: ")+e.what();}
    const auto basis=output/"result";
    if(!take){
        const auto report_path=basis/"export-report.json";
        auto report=Json::parse(std::ifstream(report_path));
        report["factory_seam_transfer"]="factory-seam-transfer.json";
        write_json(work/"decision.json",decision);
        write_json(work/"basis-report.json",report);
        fs::rename(work/"decision.json",basis/"factory-seam-transfer.json");
        fs::rename(work/"basis-report.json",report_path);
        return;
    }
    decision["status"]="selected";
    write_json(work/"selected/factory-seam-transfer.json",decision);
    const auto previous=output/"factory-seam-basis";
    fs::rename(basis,previous);
    try{fs::rename(work/"selected",basis);}
    catch(...){fs::rename(previous,basis);throw;}
}
#endif


} // namespace panorama::fisheye_cli
