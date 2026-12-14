#include "rim_review.hpp"
#include "../fisheye_mixed_export.hpp"
#include "panorama/rotation_camera.hpp"
#include <array>
#include <stdexcept>
#include <fstream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>
#include <queue>
#include <filesystem>
namespace panorama::fisheye_cli {
namespace {
namespace fs=std::filesystem;
using J=nlohmann::json;
void check(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Grow only within actual owner changes. A longitude seam wraps, while
// a step through either pole comes back half a revolution away.
cv::Mat attach(const cv::Mat& eligible,const cv::Mat& starts) {
    auto output=starts.clone();
    const int w=eligible.cols,h=eligible.rows;
    std::queue<int> queue;
    for (int p=0;p<w*h;++p) if (starts.data[p]) queue.push(p);
    while (!queue.empty()) {
        const auto p=queue.front();
        queue.pop();
        const int x=p%w,y=p/w;
        const int opposite=(x+w/2)%w;
        std::array<int,4> around={p-x+(x+w-1)%w,p-x+(x+1)%w,y?p-w:opposite,y<h-1?p+w:p-x+opposite};
        for (int q:around) if (eligible.data[q] && !output.data[q]) {
            output.data[q]=255;
            queue.push(q);
        }
    }
    return output;
}
cv::Mat read(fs::path p,int mode) {
    auto a=cv::imread(p.string(),mode);
    check(!a.empty()&&a.cols==a.rows*2&&a.isContinuous(),"Invalid input");
    return a;
}
cv::Mat channel(const cv::Mat& a,int c) {
    cv::Mat v;
    cv::extractChannel(a,v,c);
    return v;
}
void write(const fs::path& path,const cv::Mat& a) {
    check(cv::imwrite(path.string(),a),"PNG error");
    check(cv::norm(read(path,-1),a,cv::NORM_INF)==0.,"PNG validation error");
}

struct EdgeSummary {
    std::size_t aligned{},displaced{},unmeasured{};
    J json() const { return {{"aligned",aligned},{"displaced",displaced},{"unmeasured",unmeasured}}; }
};

EdgeSummary measure(const fs::path& directory,const fs::path& image,const cv::Mat& owners,
                   const cv::Mat& footprint,std::span<const RgbImage *const> sources,
                   const SeamSourceProjection& project) {
    check(fs::create_directory(directory),"Cannot create rim seam audit");
    const auto linked=directory/"image.png";
    fs::create_hard_link(image,linked);
    cv::Mat rgb;
    cv::cvtColor(owners,rgb,cv::COLOR_BGR2RGB);
    RgbImage ids{std::size_t(rgb.cols),std::size_t(rgb.rows),
        std::vector<std::uint8_t>(rgb.data,rgb.data+3*rgb.total())};
    std::vector<NativeSeamObservation> edges;
    ObliqueSeamEvidence extra;
    review_mixed_seam_geometry_with_records(linked,ids,sources,project,edges,&extra);
    fs::remove(linked);
    EdgeSummary summary;
    for (const auto& entry:edges) {
        const auto& edge=entry.edge;
        if (!footprint.data[edge.from] && !footprint.data[edge.to]) continue;
        summary.displaced+=edge.measured==FactoryEdgeStatus::displaced;
        summary.aligned+=edge.measured==FactoryEdgeStatus::aligned;
        summary.unmeasured+=edge.measured==FactoryEdgeStatus::unmeasured;
    }
    return summary;
}
} // namespace

void write_rim_review(const fs::path& old,const fs::path& now,const fs::path& out,
                      std::span<const RgbImage *const> sources,const SeamSourceProjection& project) {
    check(fs::create_directory(out),"Cannot stage optical review");
    const auto original=read(old/"panorama.png",-1);
    const auto candidate=read(now/"panorama.png",-1);
    const auto alpha=channel(original,3),after=channel(candidate,3);
    const auto owners=read(old/"source-map.png",1);
    const auto labels=read(now/"source-map.png",1);

    const auto diagnosis=read(old/"coverage-diagnosis.png",1);
    check(original.type()==CV_8UC4 && original.size()==candidate.size() && original.type()==candidate.type() &&
          original.size()==owners.size() && original.size()==labels.size() && original.size()==diagnosis.size(),
          "Optical review image and visibility grids do not match");
    cv::Mat uncertain;
    cv::inRange(diagnosis,cv::Scalar(0,161,235),cv::Scalar(0,161,235),uncertain);
    const auto beforeId=channel(owners,1),afterId=channel(labels,1);
    check(!cv::countNonZero((alpha==255)&(after!=255)),"Optical review lost prior observations");
    check(!cv::countNonZero(((beforeId>0)!=(alpha==255))|((afterId>0)!=(after==255))),"Unmapped observation");
    const cv::Mat gain=(alpha==0)&(after==255);
    check(cv::countNonZero(gain)>0 && !cv::countNonZero(gain&~uncertain),"Only uncertain rays may gain coverage");
    const auto domain=attach(beforeId!=afterId,gain);
    for (int p=0;p<domain.rows*domain.cols;++p) {
        if (!domain.data[p]) continue;
        const auto id=afterId.data[p];
        check(id && id<=sources.size(),"Invalid supplementary sensor");
        const auto ray=equirectangular_direction({double(p%domain.cols),double(p/domain.cols)},domain.cols,domain.rows);
        check(project(id-1,{ray.x,ray.y,ray.z}).has_value(),"Supplementary source lost its optical support");
    }
    const cv::Mat replacement=domain&~gain;
    const auto before=measure(out/"before",old/"panorama.png",owners,domain,sources,project);
    const auto publish=[&](const cv::Mat& mask,const fs::path& target) {
        auto img=original.clone(),selected=owners.clone();
        candidate.copyTo(img,mask);
        labels.copyTo(selected,mask);
        check(cv::norm(original,img,cv::NORM_INF,~mask)==0. && cv::norm(owners,selected,cv::NORM_INF,~mask)==0.,
              "Optical review changed protected RGB or provenance");
        write(target/"proposal.png",img);
        write(target/"owners.png",selected);
        write(target/"applied.png",mask);
        return measure(target/"seams",target/"proposal.png",selected,domain,sources,project);
    };
    check(fs::create_directory(out/"only"),"Cannot stage locked rim review");
    const auto locked=publish(gain,out/"only");
    const auto reassembled=publish(domain,out);
    write(out/"reassigned.png",replacement);
    const bool worse=reassembled.displaced>before.displaced || reassembled.unmeasured>before.unmeasured;
    J result{{"schema","panorama-rim-observations-v1"},{"strict_sha256",file_sha256(old/"panorama.png")},
             {"owner_sha256",file_sha256(old/"source-map.png")},{"new_centres",cv::countNonZero(gain)},
             {"reassigned_existing",cv::countNonZero(replacement)},{"unfilled",cv::countNonZero(after==0)},
             {"before_contacts",before.json()},{"hole_only_contacts",locked.json()},
             {"reassembled_contacts",reassembled.json()},{"automatic_verified_publication",false},
             {"status",worse?"rejected_seam_regression":"review_only"},{"synthetic_pixels",0}};
    for (const auto *name:{"proposal.png","owners.png","applied.png","reassigned.png",
                          "only/proposal.png","only/owners.png","only/applied.png"})
        result["files"][name]=file_sha256(out/name);
    std::ofstream record(out/"review.json");
    record<<result.dump(2)<<'\n';
    record.close();
    check(bool(record),"Cannot write rim review evidence");
}
} // namespace panorama::fisheye_cli
