#include "auto_calibration.hpp"

#include "panorama/fisheye_device_aperture.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace missing {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Features {
    std::vector<cv::KeyPoint> keys;
    cv::Mat descriptors;
};

Features features(const cv::Mat& rgb) {
    Features result;
    cv::Mat gray;
    cv::cvtColor(rgb,gray,cv::COLOR_BGR2GRAY);
    cv::SIFT::create(3400)->detectAndCompute(gray,cv::noArray(),result.keys,result.descriptors);
    return result;
}

void pairControls(std::vector<panorama::SeriesFitMatch>& out, std::size_t first, std::size_t second,
                  const Features& a, const Features& b, cv::Size size, std::size_t budget) {
    if (a.descriptors.rows < 2 || b.descriptors.rows < 2) return;
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> forward,backward;
    matcher.knnMatch(a.descriptors,b.descriptors,forward,2);
    matcher.knnMatch(b.descriptors,a.descriptors,backward,2);
    const auto unique=[](const auto& pair) { return pair.size()==2 && pair[0].distance<.75f*pair[1].distance; };
    constexpr int bins=8;
    struct Ranked {
        double ambiguity;
        panorama::SeriesFitMatch claim;
    };
    std::array<std::vector<Ranked>,bins*bins> groups;
    for (const auto& item:forward) {
        if (!unique(item)) continue;
        const auto match=item.front();
        const auto& reverse=backward[match.trainIdx];
        if (!unique(reverse) || reverse.front().trainIdx!=match.queryIdx) continue;
        const auto from=a.keys[match.queryIdx].pt,to=b.keys[match.trainIdx].pt;
        const int x=std::clamp(int(bins*from.x/size.width),0,bins-1);
        const int y=std::clamp(int(bins*from.y/size.height),0,bins-1);
        groups[y*bins+x].push_back({match.distance/item[1].distance,{first,second,{{from.x,from.y},{to.x,to.y}}}});
    }
    for (auto& cell:groups) std::ranges::stable_sort(cell,{},&Ranked::ambiguity);
    for (std::size_t rank=0;budget;++rank) {
        bool contributed=false;
        for (const auto& cell:groups) {
            if (rank>=cell.size()) continue;
            out.push_back(cell[rank].claim);
            contributed=true;
            if (--budget==0) break;
        }
        if (!contributed) break;
    }
}

std::string projectionName(panorama::FisheyeProjection kind) {
    if (kind==panorama::FisheyeProjection::equisolid) return "equisolid";
    if (kind==panorama::FisheyeProjection::rectilinear) return "rectilinear";
    return "equidistant";
}

bool orderedTimestamps(const std::vector<Survivor>& views, int ringSlots) {
    std::string last;
    for (const auto& view:views) {
        if (view.slot>=ringSlots || !view.captured) continue;
        if (*view.captured<last) return false;
        last=*view.captured;
    }
    return true;
}
}

Calibration calibrate(const Json& manifest,const fs::path& directory) {
    const auto ring=manifest.at("ring_slots").get<int>();
    std::vector<Survivor> views;
    for (const auto& entry:manifest.at("survivors")) {
        const auto slot=entry.at("slot").get<int>()-1;
        if (slot<0 || slot>=255 || std::ranges::any_of(views,[&](const auto& view){return view.slot==slot;}))
            throw std::runtime_error("Invalid or duplicate survivor slot");
        const auto file=directory/entry.at("jpeg").get<std::string>();
        if (panorama::jpeg_declares_equirectangular(file))
            throw std::runtime_error("Expected a sensor JPEG, not an already stitched sphere");
        const auto mode=file.extension()==".png"?cv::IMREAD_COLOR:cv::IMREAD_REDUCED_COLOR_2;
        auto decoded=cv::imread(file.string(),mode | cv::IMREAD_IGNORE_ORIENTATION);
        if (decoded.empty()) throw std::runtime_error("Cannot decode survivor: "+file.string());
        const auto scale=std::min(1.,1200./std::max(decoded.cols,decoded.rows));
        if (scale<1.) cv::resize(decoded,decoded,cv::Size(),scale,scale,cv::INTER_AREA);
        views.push_back({slot,file,std::move(decoded),panorama::jpeg_datetime_hint(file),{}});
    }
    std::ranges::sort(views,{},&Survivor::slot);
    const auto metadataOrder=orderedTimestamps(views,ring);
    if (views.empty()) throw std::runtime_error("No surviving JPEGs");

    std::vector<panorama::SeriesFrame> frames;
    std::vector<Features> extracted;
    for (const auto& view:views) {
        frames.push_back({std::size_t(view.rgb.cols),std::size_t(view.rgb.rows)});
        extracted.push_back(features(view.rgb));
    }
    std::vector<panorama::SeriesFitMatch> matches;
    const auto pairs=views.size()*(views.size()-1)/2;
    const auto budget=4096/std::max(pairs,std::size_t{1});
    for (std::size_t i=0;i<views.size();++i)
        for (std::size_t j=i+1;j<views.size();++j)
            pairControls(matches,i,j,extracted[i],extracted[j],views[i].rgb.size(),budget);
    if (views.size()<2 || matches.empty())
        return {std::move(views),panorama::FisheyeProjection::equidistant,0.,0,{},metadataOrder};

    const auto result=panorama::review_fisheye_rotations(frames,matches);
    if (result.optical_to_reference.size()!=views.size() || result.reference_sensor>=views.size())
        throw std::runtime_error("Malformed rotation review");

    // A fitted pose is useful only inside the component supported by held-out controls.
    std::vector<std::size_t> parents(views.size());
    std::iota(parents.begin(),parents.end(),0);
    const auto root=[&](std::size_t i){while(i!=parents[i]) i=parents[i]; return i;};
    for (const auto& pair:result.pairs)
        if (pair.global_holdout_supported) parents[root(pair.second)]=root(pair.first);
    const auto component=root(result.reference_sensor);
    std::size_t componentSize=0;
    for (std::size_t i=0;i<views.size();++i) componentSize+=root(i)==component;
    if (componentSize>=2) {
        for (std::size_t i=0;i<views.size();++i)
            if (root(i)==component && result.optical_to_reference[i])
                views[i].cameraToWorld=cv::Matx33d(result.optical_to_reference[i]->data());
    }
    return {std::move(views),result.projection,result.focal_per_short_side,result.reference_sensor,result.pairs,metadataOrder};
}

nlohmann::json calibrationEvidence(const Calibration& calibration) {
    Json views=Json::array(),pairs=Json::array();
    for (const auto& view:calibration.views) {
        Json pose=nullptr;
        if (view.cameraToWorld) pose=std::vector<double>(std::begin(view.cameraToWorld->val),std::end(view.cameraToWorld->val));
        views.push_back({{"slot",view.slot+1},{"jpeg",view.jpeg.filename().string()},
            {"exif_time",view.captured ? Json(*view.captured):Json(nullptr)},
            {"camera_to_world",pose},{"supported",view.cameraToWorld.has_value()}});
    }
    for (const auto& pair:calibration.controls)
        pairs.push_back({{"first_slot",calibration.views.at(pair.first).slot+1},
            {"second_slot",calibration.views.at(pair.second).slot+1},{"training",pair.training},
            {"training_inliers",pair.training_inliers},{"held_out",pair.held_out},
            {"independent_inliers",pair.global_holdout_inliers},{"supported",pair.global_holdout_supported}});
    return {{"projection",projectionName(calibration.projection)},{"focal_per_short_side",calibration.focalPerShortSide},
        {"reference_slot",calibration.views.at(calibration.reference).slot+1},
        {"input","surviving_sensor_jpegs_only"},{"exif_timestamps_agree_with_slot_order",calibration.consistentCaptureOrder},
        {"views",views},{"pairs",pairs}};
}

} // namespace missing
