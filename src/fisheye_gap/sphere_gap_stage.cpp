#include "sphere_gap.hpp"
#include "sphere_gap_appearance.hpp"
#include "colour_strips.hpp"
#include "sphere_gap_stage.hpp"
#include "sphere_gap_validation.hpp"
#include "opencv_inpaint.hpp"
#include "panorama/rotation_camera.hpp"
#include "panorama/spherical_view_manifest.hpp"
#include "panorama/detail/fisheye_pair_fit.hpp"
#include "panorama/detail/match_groups.hpp"
#include "../fisheye_duplicate_audit.hpp"
#ifndef PANORAMA_EMBEDDED_SPHERE_LAYER
#include "preview_fill.hpp"
#include "sphere_bridge.hpp"
#include "sphere_rim_audit.hpp"
#endif
#ifdef PANORAMA_LOCAL_LAMA
#include "lama_runtime.hpp"
#include "rim_shape.hpp"
#ifdef PANORAMA_EMBEDDED_SPHERE_LAYER
#include "planar_repeat.hpp"
#include "loss_policy.hpp"
#include "loss_graph.hpp"
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
namespace fs=std::filesystem;
using Json=nlohmann::json;
constexpr double degrees=180./std::numbers::pi;

void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Json readJson(const fs::path& path) {
    std::ifstream input(path);
    return Json::parse(input);
}

void jsonFile(const fs::path& path,const Json& value) {
    std::ofstream out(path);
    out << value.dump(2) << '\n';
    require(bool(out),"Cannot write sphere gap report");
}

cv::Mat readRaster(const fs::path& path,int mode=cv::IMREAD_UNCHANGED) {
    auto image=cv::imread(path.string(),mode);
    if (image.empty()) throw std::runtime_error("Cannot read "+path.string());
    return image;
}

void writeRaster(const fs::path& path,const cv::Mat& image) {
    require(cv::imwrite(path.string(),image),"Cannot write spherical preview raster");
}

cv::Mat alphaOf(const cv::Mat& rgba) {
    require(rgba.type()==CV_8UC4 && rgba.cols==2*rgba.rows,"Expected straight-alpha equirectangular PNG");
    cv::Mat alpha;
    cv::extractChannel(rgba,alpha,3);
    return alpha;
}

double solidAngleCoverage(const cv::Mat& coverage) {
    const double height=coverage.rows,width=coverage.cols;
    double weighted=0.;
    for (int y=0;y<coverage.rows;++y) {
        const auto upper=std::numbers::pi*(.5-y/height);
        const auto lower=std::numbers::pi*(.5-(y+1.)/height);
        weighted+=cv::sum(coverage.row(y))[0]/255.*(std::sin(upper)-std::sin(lower));
    }
    return std::clamp(100.*weighted/(2.*width),0.,100.);
}

Json describe(const missing::SphereHole& hole,cv::Size size) {
    const auto d=hole.direction;
    const auto angles=panorama::direction_angles({d[0],d[1],d[2]});
    const auto centreYaw=angles.x*degrees;
    std::vector<bool> occupied(size.width);
    double weighted=0.;
    for (const auto p:hole.pixels) {
        occupied[p.x]=true;
        weighted+=std::cos(std::numbers::pi*(.5-(p.y+.5)/size.height));
    }
    // The complement of the longest empty arc is the shortest interval
    // containing the whole component, even if it straddles the wrap or a pole.
    const int first=int(std::ranges::find(occupied,true)-occupied.begin());
    int start=0,previous=0,emptyArc=0;
    for (int step=1;step<=size.width;++step) {
        const int column=(first+step)%size.width;
        if (!occupied[column]) continue;
        const int empty=step-previous-1;
        if (empty>emptyArc) {
            emptyArc=empty;
            start=column;
        }
        previous=step;
    }
    const auto longitude=[&](int edge){return 360.*edge/size.width-180.;};
    const int end=start+size.width-emptyArc;
    const double area=100.*weighted*std::sin(std::numbers::pi/(2.*size.height))/size.width;
    return {{"pixels",hole.pixels.size()},{"centre_yaw_deg",centreYaw},
            {"yaw_from_deg",longitude(start)},
            {"yaw_to_deg",longitude(end>size.width?end-size.width:end)},
            {"yaw_span_deg",360.*(size.width-emptyArc)/size.width},
            {"yaw_interval_crosses_antimeridian",end>size.width},
            {"solid_angle_pct",std::min(area,100.)},
            {"pitch_from_deg",hole.minimumPitch},{"pitch_to_deg",hole.maximumPitch},
            {"angular_radius_deg",hole.radiusDegrees},{"crosses_antimeridian",hole.wraps},
            {"touches_zenith_row",hole.zenith},{"touches_nadir_row",hole.nadir}};
}

Json describeReshootBands(const std::vector<missing::SphereHole>& holes,cv::Size size) {
    // Guidance only. Fixed latitude bands keep a polar cap from expanding a
    // connected gap's azimuth to 360° at every height. Do not use for admission.
    constexpr int bandCount=6;
    struct Column {
        int pixels=0;
        int north=0,south=0;
        double solidAnglePct=0.;
    };
    std::array<std::vector<Column>,bandCount> bands;
    for (auto& band:bands) band.resize(size.width);
    std::vector<double> pixelArea(size.height);
    for (int y=0;y<size.height;++y) {
        const double upper=std::numbers::pi*(.5-double(y)/size.height);
        const double lower=std::numbers::pi*(.5-(y+1.)/size.height);
        pixelArea[y]=50.*(std::sin(upper)-std::sin(lower))/size.width;
    }
    for (const auto& hole:holes)
        for (const auto p:hole.pixels) {
            auto& col=bands[((2*p.y+1)*bandCount)/(2*size.height)][p.x];
            col.north=col.pixels?std::min(col.north,p.y):p.y;
            col.south=col.pixels?std::max(col.south,p.y):p.y;
            ++col.pixels;
            col.solidAnglePct+=pixelArea[p.y];
        }

    Json sectors=Json::array();
    const auto longitude=[&](int edge){return 360.*edge/size.width-180.;};
    const auto latitude=[&](int edge){return 90.-180.*edge/size.height;};
    for (const auto& band:bands) {
        const auto empty=std::ranges::find_if(band,[](const Column& c){return !c.pixels;});
        const int offset=empty==band.end()?0:(int(empty-band.begin())+1)%size.width;
        for (int step=0;step<size.width;) {
            const int start=(offset+step)%size.width;
            if (!band[start].pixels) {
                ++step;
                continue;
            }
            int north=size.height,south=0,pixels=0,span=0;
            double area=0.;
            for (;step<size.width;++step) {
                const auto& col=band[(offset+step)%size.width];
                if (!col.pixels) break;
                north=std::min(north,col.north);
                south=std::max(south,col.south);
                pixels+=col.pixels;
                area+=col.solidAnglePct;
                ++span;
            }
            const int end=start+span;
            const bool wraps=end>size.width;
            sectors.push_back({{"pixels",pixels},{"solid_angle_pct",area},
                {"yaw_from_deg",longitude(start)},{"yaw_to_deg",longitude(wraps?end-size.width:end)},
                {"yaw_span_deg",360.*span/size.width},{"yaw_interval_crosses_antimeridian",wraps},
                {"pitch_from_deg",latitude(south+1)},{"pitch_to_deg",latitude(north)}});
        }
    }
    std::stable_sort(sectors.begin(),sectors.end(),[](const Json& left,const Json& right) {
        return left.at("solid_angle_pct").get<double>()>right.at("solid_angle_pct").get<double>();
    });
    return sectors;
}

void previews(const fs::path& path,const cv::Mat& rgba) {
    constexpr std::array views{
        std::pair{"west-wrap",std::pair{-179.,0.}},std::pair{"east-wrap",std::pair{179.,0.}},
        std::pair{"zenith",std::pair{0.,90.}},std::pair{"nadir",std::pair{0.,-90.}}};
    for (const auto& [label,angles]:views)
        writeRaster(path/(std::string(label)+".jpg"),missing::makePerspectiveView(rgba,angles.first,angles.second,72.));
}

struct Evidence {
    cv::Mat strict;
    cv::Mat missingWithCertifiedRig, uncertain, donorNotExported;
    cv::Mat inheritedInference;
    Json context;
    bool fixture=false;
    cv::Mat reprojectedOriginalLabels{};
};

Json orientationContext(Json context,const Json& native) {
    if (native.contains("ring_horizon"))
        context["ring_orientation_status"]=native.at("ring_horizon");
    if (native.contains("geometry_seam_review"))
        context["native_geometry_seam_review"]=native.at("geometry_seam_review");
    if (const auto audit=native.value("geometry_review",Json::object());
        audit.is_object() && audit.value("image",std::string{})==native.at("image").get<std::string>() &&
        (audit.value("gate",std::string{})=="opt_in_gap_ring_measured_displacement" ||
         audit.value("scope",std::string{})=="source_ownership_boundaries"))
        context["native_seam_displacement_review"]=audit;
    const auto horizon=native.value("horizon",Json(nullptr));
    if (!horizon.is_object()) return context;
    const auto pitch=horizon.value("pitch",181.),roll=horizon.value("roll",91.);
    const bool heldOut=horizon.value("refinement_heldout_after",0)>horizon.value("refinement_heldout_before",0);
    const bool depthAndLines=native.value("ring_horizon",std::string())=="verified" &&
        horizon.value("improved_directions",0)>=3;
    if (!std::isfinite(pitch) || !std::isfinite(roll) || std::abs(pitch)>180. ||
        std::abs(roll)>90. || (!heldOut && !depthAndLines))
        return context;
    context["verified_physical_up"]=true;
    context["measured_horizon"]={{"pitch",pitch},{"roll",roll},
        {"evidence",depthAndLines?"native_polar_depth_and_verticals":"native_heldout_verticals"}};
    return context;
}

std::pair<double,double> directionAngles(panorama::Direction3d direction) {
    const auto uv=panorama::direction_angles(direction);
    return {uv.x*degrees,uv.y*degrees};
}

Json physicalPoleCoverage(const Evidence& input,const cv::Mat& opaque,const fs::path& out) {
    if (!input.context.value("verified_physical_up",false)) return nullptr;
    const auto& horizon=input.context.at("measured_horizon");
    const auto p=horizon.at("pitch").get<double>()/degrees,r=horizon.at("roll").get<double>()/degrees;
    const panorama::Direction3d down{std::sin(r),std::cos(r)*std::cos(p),-std::cos(r)*std::sin(p)};
    constexpr double radius=5.;
    Json poles=Json::object();
    for (const auto& [name,sign]:std::array{std::pair{"zenith",-1.},std::pair{"nadir",1.}}) {
        const auto [yaw,pitch]=directionAngles({sign*down.x,sign*down.y,sign*down.z});
        const auto cap=missing::angularDisk(opaque.size(),yaw,pitch,radius);
        const auto samples=cv::countNonZero(cap);
        const auto observed=cv::countNonZero(cap&opaque);
        const auto unsupported=cv::countNonZero(cap&input.missingWithCertifiedRig);
        const auto unknown=cv::countNonZero(cap&input.uncertain);
        const auto view="physical-"+std::string(name)+".jpg";
        poles[name]={{"encoded_yaw_deg",yaw},{"encoded_pitch_deg",pitch},{"sample_centres",samples},
            {"observed_centres",observed},{"certified_no_donor_centres",unsupported},
            {"unknown_visibility_centres",unknown},{"view",view}};
        writeRaster(out/view,missing::makePerspectiveView(input.strict,yaw,pitch,65.));
    }
    return {{"angular_radius_deg",radius},{"poles",poles}};
}

cv::Mat inheritedMask(const fs::path& result,const Json& report,cv::Size size) {
    if (report.contains("inferred_mask") && report.at("inferred_mask").is_string()) {
        const auto mask=readRaster(result/report.at("inferred_mask").get<std::string>(),cv::IMREAD_GRAYSCALE);
        require(mask.size()==size,"Inherited synthesis mask is not registered");
        const auto count=cv::countNonZero(mask);
        require(report.value("inferred_mask_pixels",count)==count,
                "Inherited synthesis count and mask disagree");
        return mask;
    }
    require(report.value("inferred_mask_pixels",0)==0,"The selected native composition has no provenance mask for known synthesis");
    return cv::Mat::zeros(size,CV_8U);
}

int countLedgerRows(const fs::path& file,std::string_view header) {
    std::ifstream input(file);
    std::string line;
    require(bool(std::getline(input,line)) && line.starts_with(header),"Cannot verify selected sphere source ledger");
    int rows=0;
    while (std::getline(input,line)) rows+=!line.empty();
    require(input.eof() && !input.bad(),"Could not read all selected sphere source rows");
    return rows;
}

std::string sha256(const fs::path& file) {
    std::ifstream input(file,std::ios::binary);
    require(bool(input),"Cannot open the native composition for hash check");
    const std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    require(digest && EVP_DigestInit_ex(digest.get(),EVP_sha256(),nullptr)==1,"Cannot initialize SHA-256");
    std::array<char,65536> bytes;
    while (input.read(bytes.data(),bytes.size()) || input.gcount())
        require(EVP_DigestUpdate(digest.get(),bytes.data(),std::size_t(input.gcount()))==1,"Cannot hash native composition");
    require(input.eof() && !input.bad(),"Native composition hash read failed");
    std::array<unsigned char,32> checksum;
    unsigned length=0;
    require(EVP_DigestFinal_ex(digest.get(),checksum.data(),&length)==1 && length==checksum.size(),"Invalid native composition checksum");
    std::ostringstream result;
    result << std::hex << std::setfill('0');
    for (const auto b:checksum) result << std::setw(2) << unsigned(b);
    return result.str();
}

Evidence fromMixed(const fs::path& result,const Json& report) {
    const auto image=report.at("image").get<std::string>();
    const auto strict=readRaster(result/image);
    const auto alpha=alphaOf(strict);
    const auto diagnosis=readJson(result/report.at("coverage_diagnosis").get<std::string>());
    require(diagnosis.at("image")==image && diagnosis.at("image_sha256")==sha256(result/image),
            "Mixed visibility diagnosis is not bound to this PNG");
    const auto mask=readRaster(result/diagnosis.at("mask").get<std::string>(),cv::IMREAD_COLOR);
    require(mask.size()==strict.size(),"Mixed coverage mask and composition grids are different");
    const bool profileRelative=report.contains("pair_profile_evidence");
    if(profileRelative){
        require(report.at("pair_profile_evidence")=="../logs/profile-pair/report.json" &&
                report.at("pair_profile_receipt_sha256")==sha256(result/"../logs/profile-pair/report.json"),
                "Profile pose evidence is not bound to this run");
    }
    const bool fullProof=diagnosis.at("unlocated_sources").empty() &&
        diagnosis.at("located_sources_without_confirmed_aperture").empty() &&
        report.at("located_cameras")==report.at("source_count") &&
        report.at("supported_apertures")==report.at("source_count");
    cv::Mat noDonor=cv::Mat::zeros(alpha.size(),CV_8U), uncertain=noDonor.clone(), notRendered=noDonor.clone();
    cv::Mat seen=noDonor.clone();
    int nominalOnly=0;
    for (const auto& region:diagnosis.at("regions")) {
        const auto rgb=region.at("mask_rgb").get<std::array<unsigned,3>>();
        require(std::ranges::all_of(rgb,[](auto code){return code<=255;}),
                "Unknown native coverage mask colour");
        const cv::Scalar bgr(rgb[2],rgb[1],rgb[0]);
        cv::Mat pixels;
        cv::inRange(mask,bgr,bgr,pixels);
        require(cv::countNonZero(pixels)==region.at("pixels").get<int>() &&
            cv::countNonZero(seen&pixels)==0,"Mixed coverage regions do not uniquely identify their pixels");
        seen|=pixels;
        const auto reason=region.at("reason");
        if (reason=="inside_sensor_without_verified_aperture_sample") nominalOnly+=cv::countNonZero(pixels);
        if (reason=="outside_located_sensor_footprints" && fullProof && !profileRelative) noDonor|=pixels;
        else if (reason=="verified_sample_missing_from_export") notRendered|=pixels;
        else uncertain|=pixels;
    }
    require(cv::countNonZero(seen!=(alpha==0))==0,"Mixed coverage diagnosis and actual alpha disagree");
    const auto inherited=inheritedMask(result,report,alpha.size());
    auto context=orientationContext(
        {{"source",fs::absolute(result/image).string()},{"stitch_status",report.at("status")},
         {"inputs",report.at("source_count")},{"localized",report.at("located_cameras")},
         {"certified_apertures",report.at("supported_apertures")},{"every_surviving_original_accounted_for",fullProof},
         {"unlocated_originals",diagnosis.at("unlocated_sources")},
         {"originals_without_certified_aperture",diagnosis.at("located_sources_without_confirmed_aperture")},
         {"inside_sensor_without_verified_aperture_pixels",nominalOnly},
         {"absence_scope",profileRelative?"not_certified_from_relative_pair_alone":"fitted_sensor_footprints"},
         {"geometry_basis","SHA-256 bound per-ray mixed-camera visibility diagnosis"},
         {"verified_physical_up",false},{"direction_basis","encoded panorama axes, not a physical compass"}},report);
    if (report.contains("loop_closure")) {
        const auto& proof=report.at("loop_closure");
        const auto path=result/"loop-closure.json";
        require(proof.at("report")=="loop-closure.json" && proof.at("sha256")==sha256(path),
                "Loop closure evidence has changed");
        const auto data=readJson(path);
        require(data.at("schema")=="panorama-cycle-v1" && data.at("image_sha256")==sha256(result/image) &&
                data.at("source_legend_sha256")==sha256(result/"../logs/sources.csv") &&
                data.at("cameras_sha256")==sha256(result/"../logs/calibration/cameras.csv"),
                "Loop closure evidence does not describe the selected rig");
        if (data.contains("disagreement")) {
            const auto& disputed=data.at("disagreement");
            require(data.at("ambiguous")==true && disputed.at("mask")=="loop-disagreement.png" &&
                    disputed.at("sha256")==sha256(result/"loop-disagreement.png"),
                    "Loop disagreement mask is not bound to this run");
            const auto risk=readRaster(result/"loop-disagreement.png",cv::IMREAD_GRAYSCALE);
            require(risk.size()==alpha.size() && cv::countNonZero((risk!=0)&(alpha!=255))==0 &&
                    cv::countNonZero(risk)==disputed.at("pixels").get<int>(),
                    "Loop disagreement map includes a missing ray");
        }
        context["loop_closure"]=data;
    }
    return {strict,noDonor,uncertain,notRendered,inherited,std::move(context)};
}

std::vector<std::string> inputNames(const fs::path& result) {
    std::ifstream sources(result/"sources.csv");
    std::string line;
    require(bool(std::getline(sources,line)) && line=="source,red,green,blue,original","Unexpected source ledger");
    std::vector<std::string> paths;
    while (std::getline(sources,line)) {
        const auto opening=line.find('"');
        const auto closing=line.rfind('"');
        require(opening!=std::string::npos && closing>opening,"No original path in source ledger");
        paths.push_back(fs::path(line.substr(opening+1,closing-opening-1)).filename().string());
    }
    return paths;
}

std::vector<std::size_t> projectionSlots(const fs::path& projection,int inputs) {
    std::vector<std::size_t> slots;
    std::ifstream input(projection);
    std::string line;
    require(bool(std::getline(input,line)) && line.starts_with("projection_label,source,"),"Invalid selected view mapping");
    std::vector<bool> used(inputs);
    while (std::getline(input,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream parser(line);
        std::size_t label=0,source=0;
        require(bool(parser>>label>>source) && label==slots.size()+1 &&
                    source<used.size() && !used[source],"Invalid source index in selected view mapping");
        used[source]=true;
        slots.push_back(source);
    }
    return slots;
}

Evidence fromFactory(const fs::path& result,const Json& report) {
    const auto image=report.at("image").get<std::string>();
    const auto strict=readRaster(result/image);
    const auto alpha=alphaOf(strict);
    const auto coverage=readRaster(result/report.at("coverage_mask").get<std::string>(),cv::IMREAD_GRAYSCALE);
    const auto apertures=readRaster(result/report.at("aperture_count").get<std::string>(),cv::IMREAD_GRAYSCALE);
    require(coverage.size()==strict.size() && apertures.size()==strict.size(),
            "Factory coverage and composition grids are different");
    require(cv::countNonZero((apertures!=0)&(apertures!=127)&(apertures!=254))==0 &&
            cv::countNonZero(coverage!=(apertures>0))==0 && cv::countNonZero(coverage!=alpha)==0,
            "Factory coverage and aperture count do not describe the selected raster");
    const auto inventory=result/report.at("source_inventory").get<std::string>();
    const auto captures=countLedgerRows(inventory,"original,packed_width,packed_height,rgb_fingerprint");
    const auto lenses=countLedgerRows(result/report.at("source_legend").get<std::string>(),
                                     "owner_green_code,source_sensor,x,y,width,height");
    require(captures==1 && lenses==2,"Invalid source ledger for a factory dual-lens export");
    const auto inherited=inheritedMask(result,report,alpha.size());
    const auto empty=cv::Mat::zeros(alpha.size(),CV_8U);
    // These maps prove positive support only. No nominal footprint is recorded
    // separately from the sampling limits: a transparent ray is still unknown.
    auto context=orientationContext({{"source",fs::absolute(result/image).string()},
        {"stitch_status",report.at("status")},{"source_kind","factory_calibrated_lens_views"},
        {"source_inventory_sha256",sha256(inventory)},{"capture_inputs",captures},{"inputs",lenses},
        {"localized",lenses},{"projected_sources",lenses},{"certified_apertures",0},
        {"every_surviving_original_accounted_for",false},
        {"geometry_basis","factory sampling support; no independent nominal footprint ledger"},
        {"verified_physical_up",false},{"direction_basis","encoded panorama axes, not a physical compass"}},report);
    if (const auto geometry=report.value("geometry_review",Json::object());
        geometry.is_object() && geometry.contains("seams") && geometry.at("seams").at("image")==image)
        context["factory_selected_geometry_seams"]=geometry.at("seams");
    return {strict,empty,alpha==0,empty,inherited,std::move(context)};
}

Evidence fromCapturedReprojection(const fs::path& result,const Json& report) {
    const auto image=report.at("image").get<std::string>();
    const auto& provenance=report.at("floor_provenance");
    require(report.at("status")=="raster_and_seams_verified" && provenance.at("kind")=="reprojected_originals" &&
            provenance.at("mask_green_code")=="original_index_plus_one","Unverified captured reprojection");
    const auto binding=readJson(result/"export-evidence.json");
    require(binding.at("schema")=="panorama-export-evidence-v1" && binding.at("image")==image,
            "Captured reprojection evidence names a different PNG");
    const auto boundFile=[&](std::string name) {
        const auto& files=binding.at("files");
        const auto entry=std::ranges::find_if(files,[&](const Json& file){return file.at("name")==name;});
        if (entry==files.end() || entry->at("sha256")!=sha256(result/name))
            throw std::runtime_error("Captured reprojection artifact is missing or changed: "+name);
        return result/name;
    };
    (void)boundFile("export-report.json");
    const auto imagePath=boundFile(image);
    const auto strict=readRaster(imagePath);
    const auto alpha=alphaOf(strict);
    const auto coverage=readRaster(boundFile(report.at("coverage_mask").get<std::string>()),cv::IMREAD_GRAYSCALE);
    const auto ownerMap=readRaster(boundFile(report.at("source_map_for_measured_raster").get<std::string>()),cv::IMREAD_COLOR);
    const auto warped=readRaster(boundFile(provenance.at("mask").get<std::string>()),cv::IMREAD_COLOR);
    require(coverage.size()==strict.size() && ownerMap.size()==strict.size() && warped.size()==strict.size() &&
            cv::countNonZero(alpha!=255)==0 && cv::countNonZero(coverage!=alpha)==0 &&
            report.at("opaque_pixels")==alpha.total(),"Incomplete or inconsistent captured reprojection raster");
    require(report.at("inferred_mask").is_null() && report.at("inferred_mask_pixels")==0,
            "Captured reprojection contains inferred pixels");
    const auto seam=readJson(boundFile(report.at("selected_seam_audit").get<std::string>()));
    require(seam.at("measured_edges")==report.at("selected_seam_edges") && seam.at("conflicts")==0 &&
            seam.at("unmeasured")==0 && seam.at("worsened_internal")==0,
            "Captured reprojection has unresolved seam evidence");
    const auto geometry=boundFile(report.at("original_geometry").get<std::string>());
    const auto windows=countLedgerRows(geometry,"from,to,x,y,independent,prior_pass,seed_pass,candidate_pass,status,drift_px");
    const auto sourceFile=boundFile(report.at("source_legend").get<std::string>());
    std::ifstream sources(sourceFile);
    std::string row;
    require(bool(std::getline(sources,row)) && row=="source,red,green,blue,original","Unexpected captured source legend");
    const auto colourCode=[](unsigned r,unsigned g,unsigned b){return std::uint32_t((r<<16)|(g<<8)|b);};
    std::map<std::uint32_t,std::size_t> codes;
    while (std::getline(sources,row)) {
        std::ranges::replace(row,',',' ');
        std::istringstream parser(row);
        std::size_t index{};
        unsigned r{},g{},b{};
        require(bool(parser>>index>>r>>g>>b) && index==codes.size() && r<=255 && g<=255 && b<=255 &&
                (r||g||b) && codes.emplace(colourCode(r,g,b),index+1).second,
                "Invalid or repeated captured source legend code");
    }
    require(sources.eof() && !sources.bad() && codes.size()==binding.at("inputs").size(),
            "Captured reprojection source legend and original inventory disagree");
    std::vector<std::size_t> reprojected(codes.size());
    for (int y=0;y<strict.rows;++y) for (int x=0;x<strict.cols;++x) {
        const auto code=warped.at<cv::Vec3b>(y,x);
        const auto bgr=ownerMap.at<cv::Vec3b>(y,x);
        const auto owner=codes.find(colourCode(bgr[2],bgr[1],bgr[0]));
        require(owner!=codes.end() && !code[0] && !code[2] && (!code[1] || code[1]==owner->second),
                "Captured reprojection map and selected owners disagree");
        if (code[1]) ++reprojected[owner->second-1];
    }
    const auto empty=cv::Mat::zeros(alpha.size(),CV_8U);
    cv::Mat labels;
    cv::extractChannel(warped,labels,1);
    auto context=orientationContext({{"source",fs::absolute(imagePath).string()},
        {"stitch_status",report.at("status")},{"source_kind","captured_reprojection"},{"inputs",codes.size()},
        {"original_geometry_test_windows",windows},{"original_geometry_ledger",fs::absolute(geometry).string()},
        {"source_legend",fs::absolute(sourceFile).string()},{"reprojected_pixels_by_source",reprojected},
        {"observed_rgb_complete",true},{"every_surviving_original_accounted_for",false},
        {"geometry_basis","complete encoded coverage with verified original reprojection; not a nominal visibility replay"},
        {"verified_physical_up",false},{"direction_basis","encoded panorama axes, not a physical compass"}},report);
    return {strict,empty,empty,empty,empty,std::move(context),false,std::move(labels)};
}

// The descriptor graph logged during initialization can differ from the lens
// model and rotations ultimately used for rendering. Re-evaluate the original
// holdout split; neither the training observations nor the final RGB enter it.
Json selectedPoseGraph(const fs::path& rig,const fs::path& pairInventory,
                       const std::vector<std::string>& names,const std::vector<std::size_t>& slots) {
    const auto cameras=panorama::fisheye_cli::read_duplicate_audit_cameras(rig);
    require(cameras.size()==slots.size() && cameras.size()>=2,
            "Selected pose graph does not match the projected source list");
    struct Pair {
        std::size_t tested=0;
        bool checked=false;
        std::vector<panorama::PointPair> inliers;
    };
    std::map<std::pair<std::size_t,std::size_t>,Pair> pairs;
    const auto claims=rig/"claims.csv";
    std::ifstream stream(claims);
    std::string line;
    require(bool(std::getline(stream,line)) &&
            line=="claim,source,target,ax,ay,bx,by,held_out,pair_error_px,joint_error_px",
            "Unexpected pose validation ledger");
    std::size_t index=0;
    while (std::getline(stream,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t id=0,a=0,b=0;
        panorama::PointPair pixels{};
        int held=0;
        double initialPairError=0.,initialJointError=0.;
        require(bool(row>>id>>a>>b>>pixels.left.x>>pixels.left.y>>pixels.right.x>>pixels.right.y
                       >>held>>initialPairError>>initialJointError) &&
                id==index++ && a<cameras.size() && b<cameras.size() && a!=b &&
                (held==0 || held==1),"Malformed selected-pose correspondence");
        if (!held) continue;
        auto& pair=pairs[{a,b}];
        ++pair.tested;
        const auto& left=cameras.at(a).value();
        const auto& right=cameras.at(b).value();
        const auto relative=cv::Matx33d(right.world_to_camera.data())*cv::Matx33d(left.world_to_camera.data()).t();
        const auto inverse=relative.t();
        panorama::Homography forward{},backward{};
        std::copy_n(relative.val,forward.size(),forward.begin());
        std::copy_n(inverse.val,backward.size(),backward.begin());
        const auto error=panorama::detail::symmetric_fisheye_pair_error(
            forward,backward,pixels,left.sensor,right.sensor);
        if (error<=panorama::GeometryConfig{}.inlier_threshold) pair.inliers.push_back(pixels);
    }
    require(stream.eof() && !stream.bad(),"Could not read pose validation ledger");

    // Check the denominator independently. A truncated holdout table must
    // not turn a few surviving matches into a qualified camera pair.
    std::ifstream inventory(pairInventory);
    require(bool(std::getline(inventory,line)) &&
            line.starts_with("source,target,training,training_inliers,held_out,"),
            "Missing original held-out pair counts");
    std::size_t checkedPairs=0;
    while (std::getline(inventory,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t a=0,b=0,training=0,inliers=0,held=0;
        require(bool(row>>a>>b>>training>>inliers>>held) && a<cameras.size() && b<cameras.size(),
                "Invalid original pose pair counts");
        if (!held) continue;
        const auto entry=pairs.find({a,b});
        require(entry!=pairs.end() && entry->second.tested==held && !entry->second.checked,
                "Selected pose validation is missing original holdouts");
        entry->second.checked=true;
        ++checkedPairs;
    }
    require(inventory.eof() && !inventory.bad() && checkedPairs==pairs.size(),
            "Selected pose validation and original pair inventory disagree");
    panorama::detail::DisjointSets graph(cameras.size());
    Json evidence=Json::array();
    std::size_t supported=0;
    for (const auto& [key,pair]:pairs) {
        const auto [a,b]=key;
        const auto support=panorama::detail::measure_fisheye_pair_support(
            pair.inliers,pair.tested,cameras[a]->working_grid,cameras[b]->working_grid);
        if (support.accepted()) {
            graph.join(a,b);
            ++supported;
        }
        evidence.push_back({{"first_source",slots[a]},{"second_source",slots[b]},
            {"held_out",pair.tested},{"inliers",support.inliers},{"status",support.status},
            {"first_hull_fraction",support.first_hull_fraction},
            {"second_hull_fraction",support.second_hull_fraction}});
    }
    std::map<std::size_t,std::vector<std::string>> groups;
    for (std::size_t i=0;i<slots.size();++i)
        groups[graph.root(i)].push_back(names.at(slots[i]));
    Json components=Json::array();
    for (const auto& [root,files]:groups) components.push_back(files);
    Json result={{"connected",groups.size()==1},{"supported_pairs",supported},
        {"components",std::move(components)},{"pairs",std::move(evidence)},
        {"claims_sha256",sha256(claims)},{"poses_sha256",sha256(rig/"poses.csv")},
        {"optics_sha256",sha256(rig/"metrics.json")},{"grid","working_sensor_pixels"},
        {"source_dimensions_sha256",sha256(rig/"sources.csv")},
        {"pair_inventory_sha256",sha256(pairInventory)}};
    if (fs::is_regular_file(rig/"radial-profile.csv"))
        result["radial_profile_sha256"]=sha256(rig/"radial-profile.csv");
    return result;
}

Evidence fromStaged(const fs::path& result,const fs::path& logs) {
    const auto report=readJson(result/"export-report.json");
    if (report.contains("coverage_diagnosis")) return fromMixed(result,report);
    if (report.value("floor_mode",std::string())=="captured_reprojection")
        return fromCapturedReprojection(result,report);
    if (report.contains("source_inventory") && report.contains("aperture_count"))
        return fromFactory(result,report);
    const auto image=report.at("image").get<std::string>();
    auto strict=readRaster(result/image);
    const auto alpha=alphaOf(strict);
    const auto& diagnostic=report.at("coverage_diagnostic");
    require(diagnostic.at("image")==image,"Visibility ledger describes a different composition");
    const auto field=readRaster(result/diagnostic.at("projection").get<std::string>(),cv::IMREAD_COLOR);
    require(field.size()==strict.size(),"Visibility and composition grids are different");
    const auto inputCameras=readJson(logs/"rotation-metrics.json");
    const bool retained=fs::is_regular_file(logs/"retained-rotation-metrics.json");
    const auto cameras=retained?readJson(logs/"retained-rotation-metrics.json"):inputCameras;
    const auto optics=readJson(logs/(retained?"retained-optical-coverage.json":"optical-coverage.json"));
    const auto names=inputNames(result);
    const int count=int(names.size());
    const int localized=countLedgerRows(logs/"selected-rig"/"poses.csv","sensor,r00,r01,r02,r10,r11,r12,r20,r21,r22");
    const auto projectedSlots=projectionSlots(result/diagnostic.at("projection_labels").get<std::string>(),count);
    const int projected=int(projectedSlots.size());
    Json unprojected=Json::array();
    for (std::size_t i=0;i<names.size();++i)
        if (std::ranges::find(projectedSlots,i)==projectedSlots.end()) unprojected.push_back(names[i]);
    const auto certified=optics.at("located_circles_confirmed").get<int>()+
        optics.at("located_rectangles_confirmed").get<int>();
    const auto rig=logs/"selected-rig";
    const bool initialConnected=cameras.value("heldout_graph_connected",false);
    Json selectedGraph=nullptr;
    if (projected==localized && projected>=2 && fs::is_regular_file(rig/"claims.csv")) {
        const auto pairInventory=logs/(retained?"retained-rotation-pairs.csv":"rotation-pairs.csv");
        selectedGraph=selectedPoseGraph(rig,pairInventory,names,projectedSlots);
    }
    const bool connected=selectedGraph.is_object()?selectedGraph.at("connected").get<bool>():initialConnected;
    const bool fullProof=count==inputCameras.at("input_frames").get<int>() && count==localized &&
        count==projected && count==certified && connected;
    cv::Mat nominal,aperture;
    cv::extractChannel(field,nominal,2); // Red: some fitted camera reaches the nominal sensor.
    cv::extractChannel(field,aperture,1); // Green: some certified camera sees the centre.
    const cv::Mat transparent=alpha==0,observed=alpha>0;
    const cv::Mat confirmedDonor=transparent & (aperture>0);
    const cv::Mat nominalOnly=transparent & (aperture==0) & (nominal>0);
    // Contracted, usable apertures prove the presence of a donor, not
    // its absence. An unverified margin on the sensor remains unknown.
    const cv::Mat noDonor=fullProof?cv::Mat(transparent & (nominal==0) & (aperture==0)):
        cv::Mat::zeros(alpha.size(),CV_8U);
    const cv::Mat uncertain=transparent & ~(confirmedDonor|noDonor);
    const auto inherited=inheritedMask(result,report,alpha.size());
    require(cv::countNonZero(observed)+cv::countNonZero(noDonor)+cv::countNonZero(uncertain)
                +cv::countNonZero(confirmedDonor)==alpha.size().area(),
            "The measured visibility classes do not partition the image");
    Json context={{"source",fs::absolute(result/image).string()},{"stitch_status",report.at("status")},
         {"inputs",count},{"localized",localized},{"certified_apertures",certified},
         {"projected_sources",projected},{"selected_subgraph_retained",retained},
         {"originals_outside_selected_projection",unprojected},
         {"every_surviving_original_accounted_for",fullProof},
         {"heldout_pose_graph_connected",connected},
         {"initial_heldout_graph_connected",initialConnected},
         {"initial_supported_descriptor_edges",cameras.at("descriptor_links_supported")},
         {"supported_descriptor_edges",selectedGraph.is_object()?selectedGraph.at("supported_pairs"):
             cameras.at("descriptor_links_supported")},
         {"selected_pose_graph",std::move(selectedGraph)},
         {"inside_sensor_without_verified_aperture_pixels",cv::countNonZero(nominalOnly)},
         {"geometry_basis","centre visibility: nominal sensor projection and verified aperture are distinct"},
         {"verified_physical_up",false},{"direction_basis","encoded panorama axes, not a physical compass"}};
    if (report.contains("dual_fisheye_input")) {
        const auto& dual=report.at("dual_fisheye_input");
        const auto ledger=result/dual.at("manifest").get<std::string>();
        require(dual.at("views")==count && fs::is_regular_file(ledger),
                "Missing decoded-lens source ledger or unexpected view count");
        context["source_kind"]="decoded_lens_views";
        context["capture_inputs"]=dual.value("captures",1);
        context["decoded_view_ledger"]=fs::absolute(ledger).lexically_normal().string();
        context["decoded_view_ledger_sha256"]=sha256(ledger);
    }
    return {strict,noDonor,uncertain,confirmedDonor,inherited,orientationContext(std::move(context),report)};
}

Evidence controlled(const fs::path& original) {
    auto strict=readRaster(original);
    const auto alpha=alphaOf(strict);
    constexpr std::array centres{std::pair{179.8,0.},std::pair{0.,89.5},std::pair{0.,-89.5}};
    cv::Mat holes=cv::Mat::zeros(strict.size(),CV_8U);
    for (const auto& [yaw,pitch]:centres)
        holes|=missing::angularDisk(strict.size(),yaw,pitch,1.3);
    require(!cv::countNonZero(holes & (alpha<255)) && cv::countNonZero(alpha<255)==0,
            "Controlled wrap and pole test needs an opaque measured reference");
    strict.setTo(cv::Scalar::all(0),holes);
    auto empty=cv::Mat::zeros(strict.size(),CV_8U);
    return {strict,holes,empty,empty,empty,
        {{"source",fs::absolute(original).string()},{"direction_basis","encoded panorama axes"},
         {"geometry_basis","predeclared artificial 1.3-degree holes for antimeridian and both poles"}},true};
}

#ifndef PANORAMA_EMBEDDED_SPHERE_LAYER
Json scorePerspective(const cv::Mat& original,const cv::Mat& candidate,const cv::Mat& hole,
                      double yaw,double pitch) {
    const auto reference=missing::makePerspectiveView(original,yaw,pitch,38.);
    const auto estimate=missing::makePerspectiveView(candidate,yaw,pitch,38.);
    cv::Mat maskColour,maskGray;
    cv::cvtColor(hole,maskColour,cv::COLOR_GRAY2BGRA);
    cv::cvtColor(missing::makePerspectiveView(maskColour,yaw,pitch,38.),maskGray,cv::COLOR_BGR2GRAY);
    const cv::Mat mask=maskGray>=128;
    const auto pixels=cv::countNonZero(mask);
    require(pixels>0,"Perspective did not include the held-out gap");
    const auto edge=[&](const cv::Mat& image) {
        cv::Mat gray,canny;
        cv::cvtColor(image,gray,cv::COLOR_BGR2GRAY);
        cv::Canny(gray,canny,45.,120.,3,true);
        return cv::Mat(canny & mask);
    };
    const auto truth=edge(reference),test=edge(estimate);
    cv::Mat nearTruth,nearTest;
    const auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    cv::dilate(truth,nearTruth,kernel);
    cv::dilate(test,nearTest,kernel);
    const int truthEdges=cv::countNonZero(truth),testEdges=cv::countNonZero(test);
    const double r=truthEdges?double(cv::countNonZero(truth&nearTest))/truthEdges:0.;
    const double p=testEdges?double(cv::countNonZero(test&nearTruth))/testEdges:0.;
    return {{"masked_perspective_pixels",pixels},{"mae_rgb",cv::norm(reference,estimate,cv::NORM_L1,mask)/(3.*pixels)},
        {"reference_edge_pixels",truthEdges},{"candidate_edge_pixels",testEdges},
        {"edge_f1_2px",truthEdges&&testEdges?Json(p+r>0.?2.*p*r/(p+r):0.):Json(nullptr)}};
}

std::map<std::string,cv::Matx33d> originalPoses(const fs::path& run) {
    const auto paths=inputNames(run/"result");
    std::ifstream poses(run/"logs"/"selected-rig"/"poses.csv");
    std::string line;
    std::vector<std::size_t> sourceSlots;
    const auto projection=run/"result"/"coverage-source-review.csv";
    if (fs::is_regular_file(projection)) {
        sourceSlots=projectionSlots(projection,int(paths.size()));
    } else {
        for (std::size_t i=0;i<paths.size();++i) sourceSlots.push_back(i);
    }
    require(bool(std::getline(poses,line)) && line=="sensor,r00,r01,r02,r10,r11,r12,r20,r21,r22","Unexpected rig pose ledger");
    std::map<std::string,cv::Matx33d> output;
    while (std::getline(poses,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream parser(line);
        std::size_t slot;
        require(bool(parser>>slot) && slot<sourceSlots.size(),"Unknown source pose slot");
        cv::Matx33d matrix;
        for (auto& coefficient:matrix.val) require(bool(parser>>coefficient),"Invalid rotation matrix coefficient");
        require(output.emplace(paths[sourceSlots[slot]],matrix).second,"A source name is not unique");
    }
    return output;
}

double rotationDeviation(const cv::Matx33d& a,const cv::Matx33d& b) {
    const auto delta=a*b.t();
    return degrees*std::acos(std::clamp(.5*(cv::trace(delta)-1.),-1.,1.));
}

std::map<std::string,cv::Matx33d> referencePoses(const fs::path& reference) {
    if (fs::is_directory(reference)) return originalPoses(reference);
    std::map<std::string,cv::Matx33d> output;
    const auto truth=readJson(reference);
    for (const auto& frame:truth.at("full")) {
        const auto image=fs::path(frame.at("jpeg").get<std::string>()).filename().string();
        const auto coefficients=frame.at("camera_to_world").get<std::array<double,9>>();
        output.emplace(image,cv::Matx33d(coefficients.data()));
    }
    return output;
}

std::map<std::string,cv::Matx33d> colmapPoses(const fs::path& path) {
    std::map<std::string,cv::Matx33d> output;
    if (!fs::is_regular_file(path)) return output;
    std::ifstream input(path);
    std::string line;
    while (std::getline(input,line)) {
        if (line.empty() || line[0]=='#') continue;
        std::istringstream row(line);
        std::size_t id;
        double w,x,y,z;
        std::string tx,ty,tz; // Rotation-only COLMAP writes NaN translations.
        std::size_t camera;
        require(bool(row>>id>>w>>x>>y>>z>>tx>>ty>>tz>>camera),"Invalid COLMAP image pose");
        std::string name;
        std::getline(row>>std::ws,name);
        const cv::Matx33d worldToSensor(
            1.-2.*(y*y+z*z),2.*(x*y-z*w),2.*(x*z+y*w),
            2.*(x*y+z*w),1.-2.*(x*x+z*z),2.*(y*z-x*w),
            2.*(x*z-y*w),2.*(y*z+x*w),1.-2.*(x*x+y*y));
        output.emplace(fs::path(name).filename().string(),worldToSensor.t());
        std::getline(input,line); // The second line contains 2-D observations.
    }
    return output;
}

Json comparePairs(const std::map<std::string,cv::Matx33d>& poses,
                  const std::map<std::string,cv::Matx33d>& reference) {
    Json pairs=Json::array();
    std::vector<double> errors;
    for (auto a=poses.begin();a!=poses.end();++a) {
        if (!reference.contains(a->first)) continue;
        for (auto b=std::next(a);b!=poses.end();++b) {
            if (!reference.contains(b->first)) continue;
            const auto estimated=a->second.t()*b->second;
            const auto trueRelative=reference.at(a->first).t()*reference.at(b->first);
            const auto error=rotationDeviation(estimated,trueRelative);
            pairs.push_back({{"first",a->first},{"second",b->first},{"difference_deg",error}});
            errors.push_back(error);
        }
    }
    std::ranges::sort(errors);
    return {{"located_cameras",poses.size()},{"compared_pairs",errors.size()},
        {"reference_pair_angle_median_deg",errors.empty()?Json(nullptr):Json(.5*(errors[(errors.size()-1)/2]+errors[errors.size()/2]))},
        {"reference_pair_angle_max_deg",errors.empty()?Json(nullptr):Json(errors.back())},{"pairs",pairs}};
}

int compareColmap(const fs::path& full,const fs::path& incomplete,const fs::path& colmap,const fs::path& output) {
    const auto reference=referencePoses(full);
    const auto native=fs::is_regular_file(incomplete/"result"/"sources.csv")?
        originalPoses(incomplete):std::map<std::string,cv::Matx33d>{};
    jsonFile(output,{{"scope","relative rotations vs withheld full-run calibration, not absolute ground truth or coverage"},
        {"native",comparePairs(native,reference)},
        {"colmap_rotation_averager",comparePairs(colmapPoses(colmap),reference)}});
    return 0;
}

struct ReferenceGauge {
    cv::Matx33d referenceFromTarget;
    std::size_t commonCameras;
    double worstDifference;
    double worstLeaveOneOutDifference;

    bool consistent(double tolerance) const {
        return std::max(worstDifference,worstLeaveOneOutDifference)<=tolerance;
    }
};

cv::Matx33d nearestRotation(const cv::Matx33d& axes) {
    cv::Mat singular,u,vt;
    cv::SVD::compute(cv::Mat(axes),singular,u,vt);
    auto oriented=u*vt;
    if (cv::determinant(oriented)<0.) {
        u.col(2)*=-1.;
        oriented=u*vt;
    }
    return cv::Matx33d(cv::Mat(oriented));
}

ReferenceGauge referenceGauge(const fs::path& full,const fs::path& incomplete) {
    const auto fullPoses=originalPoses(full);
    const auto incompletePoses=originalPoses(incomplete);
    std::vector<cv::Matx33d> gauges;
    for (const auto& [name,pose]:incompletePoses)
        if (fullPoses.contains(name)) gauges.push_back(fullPoses.at(name)*pose.t());
    require(gauges.size()>=3,"Need three shared original cameras to check the reference orientation");
    cv::Matx33d sum=cv::Matx33d::zeros();
    for (const auto& candidate:gauges) sum+=candidate;
    const auto gauge=nearestRotation(sum);
    double maximum=0.,leaveOut=0.;
    for (const auto& candidate:gauges) {
        maximum=std::max(maximum,rotationDeviation(gauge,candidate));
        leaveOut=std::max(leaveOut,rotationDeviation(nearestRotation(sum-candidate),candidate));
    }
    return {gauge,gauges.size(),maximum,leaveOut};
}

int evaluateAlignedSphere(const fs::path& full,const fs::path& incomplete,const fs::path& trial) {
    const auto gauge=referenceGauge(full,incomplete);
    Json report{{"shared_original_camera_rotations",gauge.commonCameras},{"gauge_max_disagreement_deg",gauge.worstDifference},
        {"gauge_max_leave_one_out_disagreement_deg",gauge.worstLeaveOneOutDifference},
        {"reference_scope","same scene and originals, full-series run withheld from synthetic composition"}};
    if (!gauge.consistent(.7)) {
        report["status"]="reference_registration_not_independently_consistent";
        jsonFile(trial/"aligned-score.json",report);
        return 0;
    }
    const auto strict=readRaster(trial/"strict.png");
    const auto referenceReport=readJson(full/"result"/"export-report.json");
    require(referenceReport.value("inferred_mask_pixels",-1)==0,"Full-series reference already contains inferred pixels");
    const auto fullSelected=referenceReport.at("image").get<std::string>();
    const auto reference=missing::rotateObservedSphere(readRaster(full/"result"/fullSelected),gauge.referenceFromTarget,strict.size());
    const auto hole=readRaster(trial/"synthetic-mask.png");
    const cv::Mat evaluable=hole & (alphaOf(reference)==255);
    const int pixels=cv::countNonZero(evaluable);
    require(pixels>0,"No withheld original RGB exists in the mask");
    report["scored_pct_of_synthetic_mask"]=100.*pixels/cv::countNonZero(hole);
    writeRaster(trial/"aligned-reference.png",reference);
    Json methods=Json::object();
    for (const auto* name:{"shiftmap","lama","guided-shiftmap","contour","bridge"}) {
        const auto image=trial/(std::string(name)+"-preview.png");
        if (!fs::is_regular_file(image)) continue;
        const auto candidate=readRaster(image);
        require(cv::norm(candidate,strict,cv::NORM_INF,255-hole)==0.,"Preview altered surviving data");
        cv::Mat wanted,got;
        cv::cvtColor(reference,wanted,cv::COLOR_BGRA2BGR);
        cv::cvtColor(candidate,got,cv::COLOR_BGRA2BGR);
        Json views=Json::array();
        for (const auto& component:missing::sphereHoles(evaluable)) {
            const auto v=component.direction;
            const auto angles=panorama::direction_angles({v[0],v[1],v[2]});
            views.push_back(scorePerspective(reference,candidate,evaluable,angles.x*degrees,angles.y*degrees));
            const std::string prefix=std::string(name)+"-gap-"+std::to_string(views.size());
            writeRaster(trial/(prefix+"-ref.jpg"),missing::makePerspectiveView(reference,angles.x*degrees,angles.y*degrees,38.));
            writeRaster(trial/(prefix+"-input.jpg"),missing::makePerspectiveView(strict,angles.x*degrees,angles.y*degrees,38.));
            writeRaster(trial/(prefix+".jpg"),missing::makePerspectiveView(candidate,angles.x*degrees,angles.y*degrees,38.));
        }
        methods[name]={{"mae_rgb",cv::norm(wanted,got,cv::NORM_L1,evaluable)/(3.*pixels)},{"views",views}};
    }
    report["status"]="measured_with_residual_pose_and_exposure_uncertainty";
    report["methods"]=methods;
    jsonFile(trial/"aligned-score.json",report);
    return 0;
}

int compareMeasuredSubstitution(const fs::path& full,const fs::path& incomplete,const fs::path& output) {
    const auto gauge=referenceGauge(full,incomplete);
    require(fs::create_directory(output),"Choose a new captured-sphere comparison directory");
    Json report{{"scope","full reference retained only for evaluating coverage by different acquired JPEGs"},
        {"shared_original_camera_rotations",gauge.commonCameras},{"gauge_max_disagreement_deg",gauge.worstDifference},
        {"gauge_max_leave_one_out_disagreement_deg",gauge.worstLeaveOneOutDifference}};
    if (!gauge.consistent(.7)) {
        report["status"]="reference_registration_not_independently_consistent";
        jsonFile(output/"measured-comparison.json",report);
        return 0;
    }
    const auto fullReport=readJson(full/"result"/"export-report.json");
    const auto lossReport=readJson(incomplete/"result"/"export-report.json");
    require(fullReport.value("inferred_mask_pixels",-1)==0 && lossReport.value("inferred_mask_pixels",-1)==0,
            "The substitution audit only compares native observed images");
    const auto original=readRaster(full/"result"/fullReport.at("image").get<std::string>());
    const auto estimate=readRaster(incomplete/"result"/lossReport.at("image").get<std::string>());
    const auto received=inputNames(incomplete/"result");
    const auto fullNames=inputNames(full/"result");
    const auto owners=readRaster(full/"result"/"source-map.png",cv::IMREAD_COLOR);
    require(owners.size()==original.size(),"Source-owner map does not match the reference sphere");
    cv::Mat removedOwnerArea=cv::Mat::zeros(original.size(),CV_8U);
    Json removedOriginals=Json::array();
    std::ifstream sources(full/"result"/"sources.csv");
    std::string line;
    std::getline(sources,line);
    while (std::getline(sources,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream parser(line);
        std::size_t slot{};
        int r{},g{},b{};
        require(bool(parser>>slot>>r>>g>>b) && slot<fullNames.size(),"Invalid native owner code");
        if (std::ranges::find(received,fullNames[slot])!=received.end()) continue;
        const cv::Scalar bgr(b,g,r);
        cv::Mat fromThisSource;
        cv::inRange(owners,bgr,bgr,fromThisSource);
        removedOwnerArea|=fromThisSource;
        removedOriginals.push_back(fullNames[slot]);
    }
    cv::Mat ownerColour;
    cv::cvtColor(removedOwnerArea,ownerColour,cv::COLOR_GRAY2BGRA);
    const auto alignedOwner=missing::rotateObservedSphere(ownerColour,gauge.referenceFromTarget,estimate.size());
    cv::Mat ownerGray;
    cv::extractChannel(alignedOwner,ownerGray,0);
    const auto reference=missing::rotateObservedSphere(original,gauge.referenceFromTarget,estimate.size());
    const cv::Mat mask=(ownerGray==255) & (alphaOf(reference)==255);
    const cv::Mat replacement=mask & (alphaOf(estimate)==255);
    const auto lost=cv::countNonZero(mask),covered=cv::countNonZero(replacement);
    report["status"]="compared_observed_surviving_JPEGs";
    report["heldout_originals"]=removedOriginals;
    report["pixels_formerly_owned_by_heldout_JPEGs"]=lost;
    report["pixels_still_covered_by_surviving_JPEGs"]=covered;
    report["remaining_transparent_pixels"]=cv::countNonZero(alphaOf(estimate)==0);
    report["reference_status"]=fullReport.at("status");
    report["surviving_export_status"]=lossReport.at("status");
    if (covered) {
        cv::Mat referenceBgr,estimateBgr;
        cv::cvtColor(reference,referenceBgr,cv::COLOR_BGRA2BGR);
        cv::cvtColor(estimate,estimateBgr,cv::COLOR_BGRA2BGR);
        report["substitution_mae_rgb"]=cv::norm(referenceBgr,estimateBgr,cv::NORM_L1,replacement)/(3.*covered);
        writeRaster(output/"substitution-mask.png",replacement);
    }
    jsonFile(output/"measured-comparison.json",report);
    return 0;
}

int auditReferenceHorizon(const fs::path& full,const fs::path& incomplete,const fs::path& output) {
    const auto gauge=referenceGauge(full,incomplete);
    Json report{{"scope","viewer audit only; withheld full capture was not used for stitching"},
        {"shared_original_camera_rotations",gauge.commonCameras},{"gauge_max_disagreement_deg",gauge.worstDifference},
        {"gauge_max_leave_one_out_disagreement_deg",gauge.worstLeaveOneOutDifference}};
    if (!gauge.consistent(.7)) {
        report["status"]="reference_registration_not_independently_consistent";
        jsonFile(output,report);
        return 0;
    }
    const auto fullReport=readJson(full/"result"/"export-report.json");
    const auto& horizon=fullReport.at("horizon");
    require(horizon.value("refinement_heldout_after",0)>horizon.value("refinement_heldout_before",0),
            "The reference image has no independently verified physical vertical");
    const auto pitch=horizon.at("pitch").get<double>()/degrees,roll=horizon.at("roll").get<double>()/degrees;
    const cv::Vec3d referenceUp(-std::sin(roll),std::cos(pitch)*std::cos(roll),std::sin(pitch)*std::cos(roll));
    const auto up=gauge.referenceFromTarget.t()*referenceUp;
    const auto image=readJson(incomplete/"result"/"export-report.json").at("image").get<std::string>();
    report["status"]="verified_for_external_visual_audit_only";
    report["image"]=fs::absolute(incomplete/"result"/image).string();
    report["horizon"]={{"pitch",degrees*std::atan2(up[2],up[1])},
                        {"roll",degrees*std::asin(std::clamp(-up[0],-1.,1.))}};
    jsonFile(output,report);
    return 0;
}

int evaluateSphere(const fs::path& referencePath,const fs::path& trial) {
    const auto reference=readRaster(referencePath);
    const auto strict=readRaster(trial/"strict.png");
    const auto holes=readRaster(trial/"synthetic-mask.png");
    require(reference.size()==strict.size() && reference.type()==strict.type() &&
                holes.size()==strict.size() && cv::countNonZero(holes)>0,"Expected matching holdout sphere");
    require(cv::norm(reference,strict,cv::NORM_INF,255-holes)==0.,
            "The controlled fixture changed the measured image outside its mask");
    Json methods=Json::object();
    for (const auto* name:{"shiftmap","lama","contour","bridge"}) {
        const auto image=trial/(std::string(name)+"-preview.png");
        if (!fs::is_regular_file(image)) continue;
        const auto candidate=readRaster(image);
        require(cv::norm(candidate,reference,cv::NORM_INF,255-holes)==0. &&
                    !cv::countNonZero(alphaOf(candidate)==0),"Invalid spherical preview");
        cv::Mat truthBgr,renderBgr,delta;
        cv::cvtColor(reference,truthBgr,cv::COLOR_BGRA2BGR);
        cv::cvtColor(candidate,renderBgr,cv::COLOR_BGRA2BGR);
        cv::absdiff(truthBgr,renderBgr,delta);
        double weighted=0.,total=0.;
        for (int y=0;y<holes.rows;++y) {
            const double weight=std::sin((y+.5)*std::numbers::pi/holes.rows);
            total+=weight*cv::countNonZero(holes.row(y));
            weighted+=weight*cv::norm(delta.row(y),cv::NORM_L1,holes.row(y));
        }
        methods[name]={{"solid_angle_weighted_mae_rgb",weighted/(3.*total)},
            {"antimeridian",scorePerspective(reference,candidate,holes,180.,0.)},
            {"zenith",scorePerspective(reference,candidate,holes,0.,90.)},
            {"nadir",scorePerspective(reference,candidate,holes,0.,-90.)}};
    }
    jsonFile(trial/"holdout-score.json",{{"scope","separate evaluation after construction"},{"methods",methods}});
    return 0;
}

int auditBoundary(const fs::path& run,const fs::path& referencePath,const fs::path& output) {
    const auto evidence=fromStaged(run/"result",run/"logs");
    const auto native=readRaster(run/"result"/"panorama.png");
    const auto reference=readRaster(referencePath);
    require(evidence.strict.size()==native.size() && native.size()==reference.size(),
            "Boundary audit requires the same equirectangular pixel grid");
    const cv::Mat sampleMask=(alphaOf(evidence.strict)==255) & (alphaOf(native)==255) &
        (alphaOf(reference)==255) & (evidence.inheritedInference==0);
    cv::Mat nativeRGB,selectedRGB,referenceRGB;
    cv::cvtColor(native,nativeRGB,cv::COLOR_BGRA2BGR);
    cv::cvtColor(evidence.strict,selectedRGB,cv::COLOR_BGRA2BGR);
    cv::cvtColor(reference,referenceRGB,cv::COLOR_BGRA2BGR);
    require(fs::create_directory(output),"Choose a new boundary audit directory");
    Json regions=Json::array();
    for (const auto& hole:missing::sphereHoles(evidence.missingWithCertifiedRig)) {
        const auto first=missing::makeGapChart(hole,nativeRGB,sampleMask);
        const auto selected=missing::makeGapChart(hole,selectedRGB,sampleMask);
        const auto heldOut=missing::makeGapChart(hole,referenceRGB,sampleMask);
        if (!first || !selected || !heldOut) continue;
        auto detail=describe(hole,native.size());
        detail["near_context_chroma_shift_lab8"]={{"native_before_display_blend",first->nearContextChromaDeviation},
            {"selected_display",selected->nearContextChromaDeviation},
            {"aligned_full_capture",heldOut->nearContextChromaDeviation}};
        const auto serial=std::to_string(regions.size()+1);
        const auto perspective=[&](const cv::Mat& rgba,const char* label) {
            writeRaster(output/(serial+"-"+label+".png"),missing::makePerspectiveView(rgba,
                detail.at("centre_yaw_deg").get<double>(),
                (hole.minimumPitch+hole.maximumPitch)*.5,35.));
        };
        perspective(native,"native");
        perspective(evidence.strict,"selected");
        perspective(reference,"reference");
        regions.push_back(std::move(detail));
    }
    jsonFile(output/"boundary-audit.json",{{"scope","same rays and common observed aperture, no changes to native input"},
        {"reference_scope","externally aligned withheld full capture; no reference used during stitching"},
        {"regions",regions}});
    jsonFile(output/"original-donor-audit.json",missing::auditOriginalRimDonors(run,
        originalPoses(run),native,reference,evidence.missingWithCertifiedRig));
    return 0;
}
#endif

Json writeProvenanceReview(const Evidence& input,const cv::Mat& observed,const cv::Mat& synthetic,
                           const fs::path& destination) {
    struct Mark {std::string_view name; cv::Scalar bgr; cv::Mat mask;};
    // More specific statuses replace the generic incomplete-opacity class.
    const cv::Mat reprojected=input.reprojectedOriginalLabels.empty()?cv::Mat{}:cv::Mat(input.reprojectedOriginalLabels!=0);
    const std::array marks{
        Mark{"reprojected_original",{210,180,66},reprojected},
        Mark{"unconfirmed_opacity",{90,220,240},observed==0},
        Mark{"certified_no_donor",{64,170,255},input.missingWithCertifiedRig},
        Mark{"unknown_visibility",{250,168,76},input.uncertain},
        Mark{"donor_not_exported",{98,83,239},input.donorNotExported},
        Mark{"prior_inferred_excluded",{222,110,209},input.inheritedInference},
        Mark{"admitted_synthesis",{135,197,45},synthetic}};
    cv::Mat classes=cv::Mat::zeros(observed.size(),CV_8U),gray,review;
    for (std::size_t i=0;i<marks.size();++i)
        if (!marks[i].mask.empty()) classes.setTo(cv::Scalar(double(i+1)),marks[i].mask);
    cv::cvtColor(input.strict,gray,cv::COLOR_BGRA2GRAY);
    cv::cvtColor(gray,review,cv::COLOR_GRAY2BGR);
    Json legend=Json::array();
    for (std::size_t i=0;i<marks.size();++i) {
        const cv::Mat category=classes==int(i+1);
        const auto count=cv::countNonZero(category);
        if (!count) continue;
        const auto& mark=marks[i];
        review.setTo(mark.bgr,category);
        legend.push_back({{"class",mark.name},{"pixels",count},
            {"rgb",{int(mark.bgr[2]),int(mark.bgr[1]),int(mark.bgr[0])}}});
    }
    constexpr auto image="provenance-review.png";
    writeRaster(destination/image,review);
    return {{"image",image},{"scope","diagnostic sphere, not an export or a coverage proof"},
        {"background","retained observation in grayscale"},{"legend",legend}};
}

// A predictor may exclude optical rims from its context. It must not write
// through a shallow Mat alias into the shared map of acquired observations.
cv::Mat recordedContext(const Evidence& input,const cv::Mat& observed,Json& optical) {
    if(input.fixture || !input.context.contains("source"))return observed;
    const fs::path image=input.context.at("source").get<std::string>();
    const auto receiptPath=image.parent_path()/"export-report.json";
    if(!fs::is_regular_file(receiptPath))return observed;
    const auto receipt=readJson(receiptPath);
    if(!receipt.contains("component_inference_context"))return observed;
    const auto& source=receipt.at("component_inference_context");
    const auto path=image.parent_path()/"component-rim-context.png";
    require(source.at("scope")=="predictor_input_only" && source.at("excluded_mask")==path.filename().string() &&
            source.at("source_sha256")==sha256(image) && source.at("mask_sha256")==sha256(path),
            "Optical prediction context does not belong to this sphere");
    const auto mask=readRaster(path,cv::IMREAD_GRAYSCALE);
    require(mask.size()==observed.size() && !cv::countNonZero((mask!=0)&(mask!=255)) &&
            !cv::countNonZero(mask&~observed) && source.at("excluded_pixels").get<int>()==cv::countNonZero(mask),
            "Invalid optical prediction context");
    optical=source;
    return observed & ~mask;
}

Json publishColourStrips(const Evidence &input, const cv::Mat &colour, const cv::Mat &observed,
                         const fs::path &directory, const std::string &strictHash, const Json &decision) {
    Json summary = {{"method", "verified_colour_strips"},
                    {"strict_sha256", strictHash},
                    {"scope", "optional synthetic estimate, never acquired RGB or camera evidence"}};
    if(cv::countNonZero(input.inheritedInference)){
        summary["status"]="withheld_inherited_inference";
        return summary;
    }
    if (!input.fixture && !input.context.value("every_surviving_original_accounted_for", false)) {
        summary["status"] = "withheld_unlocated_camera_or_optical_footprint";
        return summary;
    }
    const cv::Mat gaps = input.missingWithCertifiedRig | input.uncertain;
    if (!cv::countNonZero(gaps)) {
        summary["status"] = "no_gap";
        return summary;
    }
    Json optical;
    const auto context=recordedContext(input,observed,optical);
    if(!optical.is_null())summary["context_sha256"]=optical.at("mask_sha256");
    cv::Mat exterior=cv::Mat::zeros(observed.size(),CV_8U);
    if (!input.fixture && input.context.contains("source")) {
        fs::path image = input.context.at("source").get<std::string>();
        auto base = image.parent_path();
        auto proof = base / "outer-signal-evidence.json";
        if (fs::is_regular_file(proof)) {
            auto r = readJson(proof);
            auto p = base / "outer-signal-exclusion.png";
            require(r.at("scope") == "conditional_on_fitted_cameras_not_a_calibration_guarantee" &&
                        r.at("mask") == p.filename().string() && r.at("strict_sha256") == strictHash &&
                        r.at("diagnosis_sha256") == sha256(base / "coverage-diagnosis.png") &&
                        r.at("mask_sha256") == sha256(p),
                    "Detached native outer-sensor evidence");
            exterior = readRaster(p, cv::IMREAD_GRAYSCALE);
            require(exterior.size() == observed.size() &&
                        !cv::countNonZero((exterior != 0) & (exterior != 255)) &&
                        !cv::countNonZero(exterior & ~input.uncertain) &&
                        cv::countNonZero(exterior) == r.at("guarded_pixels").get<int>(),
                    "Invalid optical exterior mask");
            summary["optical_exterior"] = {{"receipt_sha256", sha256(proof)},
                                           {"guarded_samples", cv::countNonZero(exterior)},
                                           {"scope", r.at("scope")},
                                           {"receipt", "outer-signal-evidence.json"}};
        }
    }
    cv::Mat layer = cv::Mat::zeros(input.strict.size(), CV_8UC4),
            unconfirmed = cv::Mat::zeros(observed.size(), CV_8U);
    cv::Mat allowed = input.missingWithCertifiedRig | exterior;
    const auto holes = missing::sphereHoles(gaps);
    const auto solidMass=[&](const auto& hole){
        double mass=0.;for(auto p:hole.pixels)mass+=std::sin(std::numbers::pi*(p.y+.5)/observed.rows);
        return mass;
    };
    const auto focus=std::ranges::max_element(holes,{},solidMass);
    cv::Mat inspection,inspectionMask;
    int hypotheticalInView=0;
    for (const auto &hole : holes) {
        const bool inspect=focus!=holes.end() && &hole==&*focus;
        if(inspect){inspection=input.strict.clone();inspectionMask=cv::Mat::zeros(observed.size(),CV_8U);}
        auto chart = missing::makeComponentCompletionChart(hole, colour, context);
        if (!chart)
            continue;
        auto field = missing::verifiedColourStrips(chart->pixels, chart->observed);
        for (std::size_t i = 0; i < hole.pixels.size(); ++i) {
            auto p = hole.pixels[i];
            const auto at = chart->targets[i];
            const int x = int(std::floor(at.x)), y = int(std::floor(at.y));
            if (x < 0 || y < 0 || x + 1 >= field.support.cols || y + 1 >= field.support.rows ||
                cv::countNonZero(field.support(cv::Rect(x, y, 2, 2))) != 4)
                continue;
            const float dx = at.x - x, dy = at.y - y;
            cv::Vec3f rgb{};
            for (int j = 0; j < 2; ++j)
                for (int k = 0; k < 2; ++k)
                    rgb += (j ? dy : 1.f - dy) * (k ? dx : 1.f - dx) *
                           cv::Vec3f(field.bgr.at<cv::Vec3b>(y + j, x + k));
            const cv::Vec4b proposed = {cv::saturate_cast<uchar>(rgb[0]), cv::saturate_cast<uchar>(rgb[1]),
                                      cv::saturate_cast<uchar>(rgb[2]), 255};
            if(inspect)inspection.at<cv::Vec4b>(p)=proposed;
            if(allowed.at<uchar>(p))layer.at<cv::Vec4b>(p)=proposed;
            else{
                unconfirmed.at<uchar>(p)=255;
                if(inspect){inspectionMask.at<uchar>(p)=255;++hypotheticalInView;}
            }
        }
    }
    const auto used = alphaOf(layer);
    require(!cv::countNonZero(used & ~allowed) && !cv::countNonZero(used & (alphaOf(input.strict) != 0)),
            "Colour inference outside permitted gap");
    summary["calibrated_no_donor_synthetic"] = cv::countNonZero(used & input.missingWithCertifiedRig);
    summary["dark_exterior_synthetic"] = cv::countNonZero(used & exterior);
    summary["withheld_unknown_visibility"] = cv::countNonZero(unconfirmed);
    summary["remaining_without_image"] = cv::countNonZero((alphaOf(input.strict) == 0) & ~used);
    summary["synthetic_pixels"] = cv::countNonZero(used);
    summary["status"] =
        cv::countNonZero(used) ? "locally_supported_approximation" : "no_publishable_prediction";
    const auto dir = directory / "colour-strips";
    require(fs::create_directory(dir), "Colour-strip output already exists");
    const auto save = [&](const char *name, const cv::Mat &m) {
        writeRaster(dir / name, m);
        const auto decoded = readRaster(dir / name);
        require(decoded.type() == m.type() && decoded.size() == m.size() &&
                    !cv::norm(decoded, m, cv::NORM_INF),
                "Encoded strip differs from memory");
        summary["files"][name] = sha256(dir / name);
    };
    if(hypotheticalInView){
        // A bounded inspection crop only: unknown optical coverage is never
        // assigned synthetic ownership in the exported equirectangular image.
        const auto axis=focus->direction;constexpr double degrees=180./std::numbers::pi;
        double yaw=degrees*std::atan2(axis[0],axis[2]),pitch=degrees*std::atan2(-axis[1],std::hypot(axis[0],axis[2]));
        double hfov=std::clamp(2.6*focus->radiusDegrees,55.,125.);
        cv::Mat rgbaMask;
        cv::cvtColor(inspectionMask,rgbaMask,cv::COLOR_GRAY2BGRA);
        save("visibility-hypothesis-view.png",missing::makePerspectiveView(inspection,yaw,pitch,hfov));
        cv::Mat maskView;
        cv::extractChannel(missing::makePerspectiveView(rgbaMask,yaw,pitch,hfov),maskView,0);
        save("visibility-hypothesis-view-mask.png",maskView);
        summary["counterfactual_view"]={{"kind","if_no_usable_original_local_crop_only"},
                {"image","visibility-hypothesis-view.png"},{"mask","visibility-hypothesis-view-mask.png"},
                {"yaw",yaw},{"pitch",pitch},{"hfov",hfov},{"component_hypothetical_pixels",hypotheticalInView},
                {"included_in_panorama",false}};
    }
    if (cv::countNonZero(unconfirmed))
        save("withheld-visibility-mask.png", unconfirmed);
    if (cv::countNonZero(used)) {
        save("synthetic-mask.png", used);
        save("layer.png", layer);
        if (cv::countNonZero(used & exterior))
            save("conditional-exterior-mask.png", used & exterior);
        // Never manufacture a full 360 view after the main geometry/coverage gate refused.
        if (summary.at("remaining_without_image").get<int>() > 0 || decision != "refused") {
            auto composite = input.strict.clone();
            layer.copyTo(composite, used);
            require(cv::norm(composite, input.strict, cv::NORM_INF, ~used) == 0.,
                    "Colour strip touched protected RGBA");
            save("approximation.png", composite);
        }
    }
    if (!summary.contains("files"))
        summary["files"] = Json::object();
    summary["geometry_decision_unchanged"] = true;
    jsonFile(dir / "review.json", summary);
    return summary;
}

#if defined(PANORAMA_EMBEDDED_SPHERE_LAYER) && defined(PANORAMA_LOCAL_LAMA)
void savePreviewRaster(const fs::path& dir,const char* name,const cv::Mat& raster,Json& files) {
    writeRaster(dir/name,raster);
    const auto decoded=readRaster(dir/name);
    require(decoded.type()==raster.type() && decoded.size()==raster.size() &&
            cv::norm(decoded,raster,cv::NORM_INF)==0.,"Diagnostic raster changed during encoding");
    files[name]=sha256(dir/name);
}

#include "loss_graph.inc"
#include "loss_review.inc"

// The rim map identifies measured pixels with no better interior source; it
// alone is not permission to change them. The caller must request this extra
// diagnostic explicitly. Neither output feeds coverage or camera estimation.
Json publishOpticalPreview(const Evidence& input,const cv::Mat& observed,const cv::Mat& bgr,
                           const missing::GapPredictor& predictor,const fs::path& destination,
                           const std::string& strictHash,const std::string& modelHash,bool rimShape) {
    Json summary={{"status","no_eligible_optical_gap"},{"strict_sha256",strictHash},
                  {"method","component_lama_optical_review"},{"included_in_final_composite",false},
                  {"scope","Conditional appearance only. An uncertain ray is not proof of missing source material. Retouch replaces measured lens-margin samples in the optional view only."},
                  {"synthetic_pixels",0},{"components",Json::array()}};
    const int unknown=cv::countNonZero(input.uncertain);
    if(!input.context.value("every_surviving_original_accounted_for",false) ||
       input.context.value("absence_scope",std::string{})!="fitted_sensor_footprints" ||
       input.context.value("inside_sensor_without_verified_aperture_pixels",-1)!=unknown ||
       cv::countNonZero(input.donorNotExported) || cv::countNonZero(input.inheritedInference)) {
        summary["status"]="withheld_unverified_camera_or_unused_observations";
        return summary;
    }
    const cv::Mat gaps=input.missingWithCertifiedRig | input.uncertain;
    if(!cv::countNonZero(gaps))return summary;
    Json optical;
    const auto context=recordedContext(input,observed,optical);
    const cv::Mat rim=observed & ~context;
    if(optical.is_null() || !cv::countNonZero(rim))return summary;
    require(bool(predictor) && !modelHash.empty(),"No verified LaMa predictor for optical review");
    require(!cv::countNonZero(gaps & (alphaOf(input.strict)!=0)),"Optical gap includes acquired pixels");
    summary["model_sha256"]=modelHash;
    summary["conditioning"]=optical;
    auto preview=input.strict.clone();
    cv::Mat marked=cv::Mat::zeros(observed.size(),CV_8U);
    cv::Mat shape,shapeChanges;
    const bool ambiguous=input.context.value("loop_closure",Json::object()).value("ambiguous",false);
    for(const auto& hole:missing::sphereHoles(gaps | rim)) {
        const auto missingCount=std::count_if(hole.pixels.begin(),hole.pixels.end(),
            [&](const auto p){return bool(gaps.at<uchar>(p));});
        if(!missingCount || size_t(missingCount)==hole.pixels.size())continue;
        Json candidate={{"gap_pixels",missingCount},{"rim_pixels",hole.pixels.size()-missingCount},
                        {"radius_deg",hole.radiusDegrees},{"crosses_antimeridian",hole.wraps},
                        {"touches_zenith",hole.zenith},{"touches_nadir",hole.nadir}};
        const auto reject=[&](const char* reason) {
            candidate["status"]=reason;
            summary["components"].push_back(candidate);
        };
        // Require a compact component and reserve the vast majority of its
        // stereographic chart for real context. Do not blanket-fill a lost sector.
        if(hole.radiusDegrees>2.*missing::tangentChartRadiusLimitDegrees) {
            reject("sector_exceeds_context");
            continue;
        }
        auto chart=missing::makeComponentCompletionChart(hole,bgr,context);
        if(!chart || cv::countNonZero(chart->observed)<missing::minimumSurroundingSupport*chart->observed.total()) {
            reject("insufficient_measured_context");
            continue;
        }
        cv::Mat reduced;
        cv::erode(chart->observed,reduced,cv::getStructuringElement(cv::MORPH_ELLIPSE,{13,13}));
        const cv::Mat holdout=chart->observed & ~reduced;
        if(!cv::countNonZero(holdout) || !cv::countNonZero(reduced)) {
            reject("no_measured_collar");
            continue;
        }
        const auto prediction=predictor(chart->pixels,chart->observed);
        auto erased=chart->pixels.clone();
        erased.setTo(cv::Scalar::all(0),holdout);
        const auto challenged=predictor(erased,reduced);
        require(cv::norm(prediction,chart->pixels,cv::NORM_INF,chart->observed)==0.,
                "LaMa modified measured pixels in the optical challenge");
        // Use the same inner prediction on the observed side for the edge
        // operator. A zero-filled target would create an artificial contour.
        const auto border=missing::reviewOpticalPrediction(prediction,challenged,holdout);
        const auto stability=missing::reviewOpticalPrediction(prediction,challenged,255-chart->observed);
        candidate["measured_collar"]=border;
        candidate["sensitivity_to_collar_removal"]=stability;
        // A typical-colour test is enough only to *show* a diagnostic.
        // Never relax passesLocalQuality (p90) or its publication policy.
        const auto usable=[](const Json& check) {
            return check.at("median_delta_e_lab8").get<double>()<=missing::maximumContextChromaShiftLab8 &&
                (check.at("edge_f1_2px").is_number() ?
                    check.at("edge_f1_2px").get<double>()>=missing::minimumLocalEdgeF1 :
                    check.at("estimated_edge_pixels").get<int>()==0);
        };
        candidate["passes_strict_local_checks"]=missing::passesLocalQuality(border) && missing::passesLocalQuality(stability);
        if(!usable(border)||!usable(stability)) {
            reject("unstable_prediction_or_inconsistent_measured_collar");
            continue;
        }
        for(const auto p:hole.pixels) {
            marked.at<uchar>(p)=255;
            preview.at<cv::Vec4b>(p)={};
        }
        missing::compositeGap(hole,*chart,[&](const cv::Mat&,const cv::Mat&){return prediction;},preview);
        if (rimShape && ambiguous) candidate["shape"]={{"status","conflicting_camera_loop"}};
        if (rimShape && !ambiguous) {
            Json decision=Json::object();
            try {
                auto alternate=preview.clone();
                cv::Mat region=cv::Mat::zeros(observed.size(),CV_8U);
                for (auto p:hole.pixels) {
                    region.at<uchar>(p)=255;
                    alternate.at<cv::Vec4b>(p)={};
                }
                // The second inference was already computed for the measured
                // collar challenge. Do not query another model or the original.
                missing::compositeGap(hole,*chart,[&](const cv::Mat&,const cv::Mat&){return challenged;},alternate);
                const auto noise=missing::measuredPeakNoise(prediction,challenged,holdout);
                auto result=missing::proposeRimShape(input.strict,preview,alternate,region,noise,decision);
                if (!result.preview.empty()) {
                    if (shape.empty()) {
                        shape=cv::Mat::zeros(preview.size(),CV_8UC4);
                        shapeChanges=cv::Mat::zeros(observed.size(),CV_8U);
                    }
                    result.preview.copyTo(shape,result.changed);
                    shapeChanges|=result.changed;
                }
            } catch (const std::exception& e) {
                decision={{"status","shape_probe_failed"},{"reason",e.what()}};
            }
            candidate["shape"]=std::move(decision);
        }
        candidate["status"]="unverified_appearance_only";
        summary["components"].push_back(std::move(candidate));
    }
    const auto count=cv::countNonZero(marked);
    if(!count) {
        if(!summary.at("components").empty())summary["status"]="withheld_insufficient_context_or_unstable_prediction";
        return summary;
    }
    const cv::Mat gapMask=marked & input.missingWithCertifiedRig;
    const cv::Mat uncertainMask=marked & input.uncertain;
    const cv::Mat retouchMask=marked & rim;
    auto protectedView=input.strict.clone();
    preview.copyTo(protectedView,marked & gaps);
    require(!cv::countNonZero((alphaOf(preview)!=255)&marked) &&
            cv::norm(preview,input.strict,cv::NORM_INF,~marked)==0. &&
            cv::norm(protectedView,input.strict,cv::NORM_INF,observed)==0. &&
            count==cv::countNonZero(gapMask)+cv::countNonZero(uncertainMask)+cv::countNonZero(retouchMask),
            "Optical preview mask does not match the candidate");
    const auto dir=destination/"optical-preview";
    require(fs::create_directory(dir),"Optical review directory already exists");
    cv::Mat layer=cv::Mat::zeros(preview.size(),CV_8UC4);
    preview.copyTo(layer,marked);
    Json files=Json::object();
    savePreviewRaster(dir,"preview.png",preview,files);
    savePreviewRaster(dir,"protected.png",protectedView,files);
    savePreviewRaster(dir,"layer.png",layer,files);
    savePreviewRaster(dir,"synthetic-mask.png",marked,files);
    savePreviewRaster(dir,"model-gap-mask.png",gapMask,files);
    savePreviewRaster(dir,"uncertain-mask.png",uncertainMask,files);
    savePreviewRaster(dir,"retouched-rim-mask.png",retouchMask,files);
    if (!shape.empty() && cv::countNonZero(shapeChanges)) {
        // The entire optical mark remains synthetic, including pixels
        // identical to the earlier hypothesis. The delta is not a donor mask.
        cv::Mat composed=preview.clone();
        shape.copyTo(composed,shapeChanges);
        cv::Mat delta;
        cv::compare(composed,preview,delta,cv::CMP_NE);
        std::vector<cv::Mat> channels;
        cv::split(delta,channels);
        const cv::Mat actual=channels[0]|channels[1]|channels[2]|channels[3];
        require(cv::countNonZero(actual!=shapeChanges)==0 &&
                cv::countNonZero(shapeChanges&~marked)==0 &&
                cv::norm(composed,input.strict,cv::NORM_INF,~marked)==0. &&
                cv::countNonZero((alphaOf(composed)!=255)&marked)==0,
                "Invalid rim shape composition");
        cv::Mat inferred=cv::Mat::zeros(preview.size(),CV_8UC4);
        composed.copyTo(inferred,marked);
        auto protectedShape=input.strict.clone();
        composed.copyTo(protectedShape,marked & gaps);
        require(cv::norm(protectedShape,input.strict,cv::NORM_INF,observed)==0.,
                "Protected shape changed a measured pixel");
        savePreviewRaster(dir,"shape.png",composed,files);
        savePreviewRaster(dir,"shape-protected.png",protectedShape,files);
        savePreviewRaster(dir,"shape-layer.png",inferred,files);
        savePreviewRaster(dir,"shape-delta.png",shapeChanges,files);
        summary["shape_preview"]={{"status","synthetic_review_only"},{"observed",false},
            {"included_in_final_composite",false},{"changed_vs_preview",cv::countNonZero(shapeChanges)},
            {"scope","Same synthetic mask; delta is relative to the optical prediction, not to the photo."}};
    }
    summary.update({{"status","synthetic_review_only"},{"files",files},{"synthetic_pixels",count},
        {"model_gap_pixels",cv::countNonZero(gapMask)},{"uncertain_pixels",cv::countNonZero(uncertainMask)},
        {"retouched_rim_pixels",cv::countNonZero(retouchMask)},{"remaining_nonopaque",cv::countNonZero(alphaOf(preview)!=255)}});
    jsonFile(dir/"review.json",summary);
    return summary;
}

// A scene analogy is not another observation. It is generated only after all
// geometric decisions and never enters the ordinary approximation mask.
Json publishRepeatPreview(const Evidence& input,const cv::Mat& observed,
                          const std::vector<missing::SphereHole>& holes,const Json& review,
                          const fs::path& destination,const std::string& strictHash,bool refine) {
    Json summary={{"status","no_missing_component"},{"strict_sha256",strictHash},
                  {"method","rectified_reflection_with_component_lama_boundary"},
                  {"included_in_final_composite",false},{"synthetic_pixels",0},
                  {"scope","Unverified local analogy, not a photographed surface or a full-sphere decision."}};
    if(holes.empty())return summary;
    if(!input.context.value("every_surviving_original_accounted_for",false) ||
       cv::countNonZero(input.uncertain) || cv::countNonZero(input.donorNotExported) ||
       cv::countNonZero(input.inheritedInference)) {
        summary["status"]="withheld_unverified_visibility_or_unused_observations";
        return summary;
    }
    const auto& prior=review.at("component_preview");
    if(!prior.contains("image")) {
        summary["status"]="component_prediction_unavailable";
        return summary;
    }
    const auto baselinePath=destination/"component-preview/preview.png";
    require(prior.at("strict_sha256")==strictHash && prior.at("preview_sha256")==sha256(baselinePath),
            "Detached structural baseline");
    Json optical;
    auto context=recordedContext(input,observed,optical);
    const auto result=missing::proposePlanarRepeats(input.strict,context,readRaster(baselinePath),holes,refine);
    summary["components"]=result.components;
    const auto count=cv::countNonZero(result.synthetic);
    if(!count) {
        summary["status"]="no_supported_structural_repeat";
        return summary;
    }
    const auto dir=destination/"structural-preview";
    require(fs::create_directory(dir),"Structural review directory already exists");
    cv::Mat layer=cv::Mat::zeros(input.strict.size(),CV_8UC4);
    result.rgba.copyTo(layer,result.synthetic);
    Json files=Json::object();
    savePreviewRaster(dir,"layer.png",layer,files);
    savePreviewRaster(dir,"synthetic-mask.png",result.synthetic,files);
    savePreviewRaster(dir,"analogy-pixels.png",result.sourcePixels,files);
    savePreviewRaster(dir,"analogy-weight.png",result.weights,files);
    if(!result.aligned.empty()){
        const auto& mask=result.alignedMask;
        require(!cv::countNonZero(mask&~result.synthetic) &&
                !cv::countNonZero(mask&(alphaOf(result.aligned)!=255)) &&
                !cv::norm(input.strict,result.aligned,cv::NORM_INF,~mask),
                "Aligned analogy changed a protected pixel");
        const auto boundary=mask&(result.weights==0);
        require(!cv::norm(result.rgba,result.aligned,cv::NORM_INF,boundary),
                "Analogy refinement changed the inner boundary");
        cv::Mat isolated=cv::Mat::zeros(input.strict.size(),CV_8UC4);
        result.aligned.copyTo(isolated,mask);
        savePreviewRaster(dir,"affine-layer.png",isolated,files);
        savePreviewRaster(dir,"affine-mask.png",mask,files);
        savePreviewRaster(dir,"affine-taps.png",result.taps,files);
        savePreviewRaster(dir,"affine.png",result.aligned,files);
        const auto confirmations=std::count_if(result.components.begin(),result.components.end(),[](const auto& c){
            return c.contains("affine") && c.at("affine").value("recommended",false);
        });
        const auto estimates=std::count_if(result.components.begin(),result.components.end(),[](const auto& c){
            return c.contains("affine") && c.at("affine").contains("max_displacement_atlas_px");
        });
        summary["affine"]={{"method","opencv_ecc_affine_on_rectified_repeat"},
            {"status","synthetic_review_only"},{"observed",false},{"included_in_final_composite",false},
            {"all_collars_supported",confirmations==estimates && estimates>0},
            {"pixels",cv::countNonZero(mask)},{"locked_first_ring",cv::countNonZero(boundary)},
            {"scope","Does not identify hidden objects. A failed collar test keeps this out of automatic selection."},
            {"mapping","affine-taps.png: RGBA16 x0+1,y0+1,u,v; fractions /65535. Wrap x, reflect y with half-turn. "
                       "Blend with the component estimate using analogy-weight.png. No physical donor implied."}};
    }
    auto composite=input.strict.clone();
    const auto saved=readRaster(dir/"layer.png");
    require(!cv::countNonZero(alphaOf(saved)!=result.synthetic) &&
            !cv::countNonZero(result.synthetic & ~input.missingWithCertifiedRig),
            "Structural layer is not confined to the missing component");
    saved.copyTo(composite,result.synthetic);
    savePreviewRaster(dir,"preview.png",composite,files);
    require(!cv::countNonZero(result.synthetic & (alphaOf(composite)!=255)) &&
            cv::norm(composite,input.strict,cv::NORM_INF,result.synthetic==0)==0.,
            "Structural preview overwrote observations");
    summary.update({{"status","synthetic_review_only"},{"files",files},{"synthetic_pixels",count},
        {"baseline_sha256",prior.at("preview_sha256")},{"model_sha256",prior.at("model_sha256")},
        {"remaining_nonopaque",cv::countNonZero(alphaOf(composite)!=255)},
        {"transition_degrees",missing::repeatBlendDegrees},
        {"pixel_encoding","PNG RGB: 65536*R+256*G+B is 1+row*width+column in strict.png, or zero outside the mask. Analogy only; not a donor."},
        {"weight_encoding","16-bit linear weight / 65535 on analogy RGB codes; complement on component-preview. Entire layer is synthetic."}});
    jsonFile(dir/"review.json",summary);
    return summary;
}

#endif

Json publishComponentPreview(const Evidence& input,const cv::Mat& bgr,const cv::Mat& observed,
    const std::vector<missing::SphereHole>& holes,const missing::GapPredictor& predictor,
    const fs::path& destination,const std::string& strictHash,const std::string& modelHash) {
    Json details{{"status","not_generated_no_certified_gap"},
        {"scope","optional synthetic preview, never a coverage or seam decision"},
        {"strict_sha256",strictHash},{"method","lama_component_stereographic"},
        {"charts",Json::array()}};
    if (holes.empty()) return details;
    Json optical;
    const auto modelContext=recordedContext(input,observed,optical);
    if(!optical.is_null()){
        details["method"]="lama_component_stereographic_rim_context";
        details["conditioning"]=std::move(optical);
    }
    auto output=input.strict.clone();
    for (const auto& hole:holes) {
        const auto chart=missing::makeComponentCompletionChart(hole,bgr,modelContext);
        details["charts"].push_back({{"angular_radius_deg",hole.radiusDegrees},{"rays",hole.pixels.size()},
            {"recorded_chart_pixels",chart?cv::countNonZero(chart->observed):0},{"predicted",bool(chart)}});
        if (chart) missing::compositeGap(hole,*chart,predictor,output);
    }
    const cv::Mat outputAlpha=alphaOf(output);
    const cv::Mat synthesized=input.missingWithCertifiedRig & (outputAlpha==255);
    const auto count=cv::countNonZero(synthesized);
    if (!count) {
        details["status"]="not_generated_no_recorded_chart_context";
        return details;
    }
    require(cv::norm(output,input.strict,cv::NORM_INF,synthesized==0)==0.,
        "Component preview changed pixels outside its synthetic mask");
    const auto dir=destination/"component-preview";
    require(fs::create_directory(dir),"Component preview directory already exists");
    writeRaster(dir/"preview.png",output);
    writeRaster(dir/"synthetic-mask.png",synthesized);
    const auto decoded=readRaster(dir/"preview.png");
    require(cv::norm(decoded,input.strict,cv::NORM_INF,synthesized==0)==0. &&
            cv::countNonZero(synthesized & (alphaOf(decoded)!=255))==0,
            "Encoded component preview does not match synthesis mask");
    details.update({{"status","diagnostic_synthetic_preview_not_a_verified_sphere"},
        {"image","component-preview/preview.png"},{"synthetic_mask","component-preview/synthetic-mask.png"},
        {"model_sha256",modelHash},{"preview_sha256",sha256(dir/"preview.png")},
        {"synthetic_mask_sha256",sha256(dir/"synthetic-mask.png")},
        {"certified_mask_sha256",sha256(destination/"certified-hole-mask.png")},
        {"synthetic_rays",count},{"remaining_nonopaque_rays",cv::countNonZero(outputAlpha!=255)},
        {"rgba_difference_outside_synthesis",0}});
    return details;
}

// The mixed route already selected its final native PNG. A diagnostic layer
// can only describe the same RGBA and only previously unresolved directions.
std::optional<Json> publishDonorCandidate(const Evidence& input,const fs::path& destination,
                                               const std::string& strictHash,bool aperture) {
    if (input.fixture || !input.context.contains("source")) return {};
    const auto parent=fs::path(input.context.at("source").get<std::string>()).parent_path();
    const std::string kind=aperture?"aperture":"planar";
    const auto stem=kind+"-donor-";
    const auto ledger=parent/(stem+"review.json");
    if (!fs::is_regular_file(ledger)) return {};
    try {
        auto proof=readJson(ledger);
        require(proof.at("schema")=="panorama-"+kind+"-original-candidate-v1" &&
            proof.at("strict_sha256")==strictHash && proof.at("automatic_verified_publication")==false,
            "Original donor candidate does not bind to the selected strict image");
        const int count=proof.at("candidate_pixels");
        if (!count) return proof;
        const auto image=parent/(stem+"preview.png"),mask=parent/(stem+"labels.png");
        require(proof.at("image_sha256")==sha256(image) && proof.at("labels_sha256")==sha256(mask),
            "Original donor PNG or source labels changed after measurement");
        const auto proposed=readRaster(image),labels=readRaster(mask,cv::IMREAD_GRAYSCALE);
        require(proposed.size()==input.strict.size() && proposed.type()==input.strict.type() &&
            labels.size()==input.strict.size() && labels.type()==CV_8U,
            "Original donor preview or source labels have a different grid");
        const cv::Mat active=labels!=0;
        require(cv::countNonZero(active)==count && cv::countNonZero(active&~input.uncertain)==0 &&
            cv::countNonZero(active&(alphaOf(proposed)!=255))==0 &&
            cv::norm(proposed,input.strict,cv::NORM_INF,~active)==0.,
            "Donor candidate touched protected RGB or was not in the unresolved mask");
        if (aperture) {
            require(cv::countNonZero(alphaOf(proposed)==0)>0 && proof.at("synthetic_pixels")==0,
                    "Unverified sensor proposal must remain a partial original layer");
            proof["candidate_solid_angle_pct"]=solidAngleCoverage(active);
            proof["partial_preview_opaque_solid_angle_pct"]=solidAngleCoverage(alphaOf(proposed)==255);
        }
        cv::Mat known=cv::Mat::zeros(labels.size(),CV_8U);
        for (const auto& source:proof.at("sources")) {
            const auto code=source.at("code").get<int>();
            require(code>0 && code<255 &&
                source.at("sha256")==sha256(source.at("original").get<std::string>()),
                "Original donor source changed or uses an invalid code");
            known|=labels==code;
        }
        require(cv::countNonZero(known!=active)==0,"Donor candidate contains unbound source labels");
        fs::copy_file(image,destination/image.filename());
        fs::copy_file(mask,destination/mask.filename());
        proof["image"]=image.filename().string();
        proof["source_map"]=mask.filename().string();
        proof["scope"]=aperture?"original RGB; inner optical field and seams unverified, not measured coverage":
            "geometry-supported original RGB candidate; obscuration and seams not certified";
        return proof;
    } catch (const std::exception &error) {
        for (const auto &name:{stem+"preview.png",stem+"labels.png"}) {
            std::error_code ignored;
            fs::remove(destination/name,ignored);
        }
        return Json{{"status",kind+"_donor_preview_rejected"},{"reason",error.what()}};
    }
}

// The only pixels allowed into the synthetic layer are the locally admitted
// ones. A whole-hole diagnostic (or a proposed, unverified donor) is never an
// input to final composition.
void writeReviewedLayers(const fs::path& out,const fs::path& gapPending,const Evidence& input,
                         const cv::Mat& localComposite,const cv::Mat& admitted,const Json& review) {
    const auto& measured=input.strict;
    const auto alpha=alphaOf(measured);
    const auto decision=review.at("full_sphere_decision").get<std::string>();
    const bool fullApproximation=decision=="approximate_preview_only";
    require(!input.fixture && measured.type()==CV_8UC4 && measured.cols==2*measured.rows &&
            admitted.type()==CV_8U && admitted.size()==measured.size() &&
            !cv::countNonZero((admitted!=0)&(admitted!=255)) &&
            !cv::countNonZero(admitted & ((alpha!=0) | ~input.missingWithCertifiedRig)),
            "Final inference would replace a measured or unverified ray");
    const int count=cv::countNonZero(admitted);
    require(localComposite.empty()==(count==0) && (!fullApproximation || count>0),
            "Final inference mask and selected reconstruction disagree");

    fs::copy_file(gapPending/"strict.png",out/"panorama.png");
    require(review.at("strict_sha256")==sha256(out/"panorama.png") &&
            cv::norm(readRaster(out/"panorama.png"),measured,cv::NORM_INF)==0.,
            "Final observed layer differs from the verified intermediate raster");
    writeRaster(out/"observation-alpha.png",alpha);
    writeRaster(out/"synthetic-mask.png",admitted);
    writeRaster(out/"unknown-visibility.png",input.uncertain);
    writeRaster(out/"model-gap.png",input.missingWithCertifiedRig);
    writeRaster(out/"unexported-donor.png",input.donorNotExported);
    Json files=Json::object();
    const auto bind=[&](const std::string& name){files[name]=sha256(out/name);};
    for(const auto* name:{"panorama.png","observation-alpha.png","synthetic-mask.png",
                          "unknown-visibility.png","model-gap.png","unexported-donor.png"}) bind(name);
    Json approximation=nullptr;
    if(count) {
        require(localComposite.size()==measured.size() && localComposite.type()==measured.type() &&
                !cv::countNonZero(admitted&(alphaOf(localComposite)!=255)) &&
                cv::norm(localComposite,measured,cv::NORM_INF,~admitted)==0.,
                "Unmasked output from local reconstruction");
        const auto candidate=fullApproximation?"approximation.png":"partial-approximation.png";
        cv::Mat layer=cv::Mat::zeros(measured.size(),CV_8UC4);
        localComposite.copyTo(layer,admitted);
        writeRaster(out/"inferred-layer.png",layer);
        const auto saved=readRaster(out/"inferred-layer.png");
        require(cv::norm(saved,layer,cv::NORM_INF)==0. && !cv::countNonZero(alphaOf(saved)!=admitted),
                "Encoded synthetic layer changed its RGB or alpha");
        auto result=measured.clone();
        saved.copyTo(result,admitted);
        writeRaster(out/candidate,result);
        const auto decoded=readRaster(out/candidate);
        const int remaining=cv::countNonZero(alphaOf(decoded)!=255);
        require(cv::norm(decoded,result,cv::NORM_INF)==0. && (!fullApproximation || remaining==0) &&
                (decision!="refused" || remaining>0),"Refused or incomplete composite cannot be a full sphere");
        bind(candidate);bind("inferred-layer.png");
        approximation={{"image",candidate},{"layer","inferred-layer.png"},{"mask","synthetic-mask.png"},
            {"pixels",count},{"remaining_nonopaque_pixels",remaining},{"observed",false}};
    }
    // Default viewing always opens the acquired layer. A separately named
    // approximation is never implicitly promoted to a complete surveyed scene.
    panorama::write_spherical_view_manifest(out,"panorama");
    bind("spherical-view.txt");
    const fs::path source=review.at("input").at("source").get<std::string>();
    const fs::path native=source.parent_path();
    const auto& original=review.at("input");
    require(original.at("source_sha256")==sha256(source),"Source changed before final publication");
    const auto relative=[&](const fs::path& path) {
        return fs::absolute(path).lexically_normal().lexically_relative(fs::absolute(out).lexically_normal()).generic_string();
    };
    // stageSphereGap appends ".pending" to the caller's actual directory
    // name, which need not be "sphere-gap" when using the library directly.
    auto publishedGap=gapPending;
    require(publishedGap.extension()==".pending","Final composition has no staged gap directory");
    publishedGap.replace_extension();
    const auto stage=publishedGap/"report.json";
    Json report={{"schema","panorama-layered-export-v1"},{"image","panorama.png"},{"status",review.at("status")},
        {"full_sphere_decision",decision},{"primary_kind","measured_only"},{"approximation",approximation},
        {"automatic_verified_publication",false},{"synthetic_is_observed",false},{"files",files},
        {"message",review.at("message")},{"restoration_reasons",review.at("restoration_reasons")},
        {"confirmed_opaque_solid_angle_pct",review.at("confirmed_opaque_solid_angle_pct")},
        {"direction_basis",review.at("reshoot_direction_basis")},{"reshoot_direction_bands",review.at("reshoot_direction_bands")},
        {"width",measured.cols},{"height",measured.rows},{"source",relative(source)},
        {"source_sha256",original.at("source_sha256")},{"input_report",relative(native/"export-report.json")},
        {"input_report_sha256",sha256(native/"export-report.json")},{"gap_report",relative(stage)},
        {"gap_report_sha256",sha256(gapPending/"report.json")}};
    if (input.context.contains("loop_closure")) {
        const auto loop=native/"loop-closure.json";
        const auto& data=input.context.at("loop_closure");
        report["loop_closure"]={{"report",relative(loop)},{"sha256",sha256(loop)},
            {"selected",data.at("selected")},{"status",data.at("status")},{"ambiguous",data.at("ambiguous")}};
    }
    const auto shifted=native/"shifted-donor-review"/"report.json";
    if(fs::is_regular_file(shifted)) {
        const auto candidate=readJson(shifted);
        require(candidate.at("strict_hash")==sha256(source),"Detached shifted donor review");
        report["shifted_donor_review"]={{"report",relative(shifted)},{"sha256",sha256(shifted)},
                                        {"included_in_primary",false}};
    }
    if(fs::is_regular_file(native/"../logs/profile-pair/report.json") && readJson(native/"export-report.json").contains("pair_profile_evidence")){
        const auto evidence=native/"../logs/profile-pair/report.json";
        report["pair_profile_geometry"]={{"receipt",relative(evidence)},{"sha256",sha256(evidence)},
          {"scope","partial relative camera frame; per-source alternatives and stable area in receipt"}};
    }
    if(review.contains("colour_strips")){
        const auto& s=review.at("colour_strips");
        Json evidence={{"status",s.at("status")},{"included_in_measured_raster",false}};
        if(s.contains("files")){
            const auto directory=publishedGap/"colour-strips",pending=gapPending/"colour-strips";
            require(readJson(pending/"review.json")==s && s.at("strict_sha256")==sha256(source),"Detached colour-strip receipt");
            for(const auto& [name,hash]:s.at("files").items())
                require(fs::path(name).filename()==name && sha256(pending/name)==hash.get<std::string>(),"Colour-strip layer changed before publication");
            evidence["report"]=relative(directory/"review.json");
            evidence["sha256"]=sha256(pending/"review.json");
            if(s.at("files").contains("approximation.png")) evidence["approximation"]=relative(directory/"approximation.png");
            evidence["synthetic_pixels"]=s.at("synthetic_pixels");
            evidence["withheld_unknown_visibility"]=s.at("withheld_unknown_visibility");
        }
        report["colour_strips"]=std::move(evidence);
    }
    report["observation_alpha"]="observation-alpha.png";
    report["synthetic_mask"]="synthetic-mask.png";
    report["unknown_visibility_mask"]="unknown-visibility.png";
    // Preserve the actual owner's map and its legend for the measured
    // intermediate. No new owner is assigned to an inferred pixel.
    const auto originalReport=readJson(native/"export-report.json");
    Json owners={{"scope","intermediate original-source attribution; use only on the measured layer"}};
    const auto bindSource=[&](const char* key,const char* name) {
        if (!originalReport.contains(key) || !originalReport.at(key).is_string()) return false;
        const auto asset=(native/originalReport.at(key).get<std::string>()).lexically_normal();
        require(fs::is_regular_file(asset),"Native ownership evidence missing before final export");
        owners[name]={{"path",relative(asset)},{"sha256",sha256(asset)}};
        return true;
    };
    if (bindSource("source_map_for_measured_raster","map") || bindSource("source_map","map")) {
        if (!bindSource("source_legend","legend")) bindSource("source_manifest","legend");
        report["original_ownership"]=std::move(owners);
    }
    if(fs::is_regular_file(native/"export-evidence.json")) {
        report["source_receipt"]=relative(native/"export-evidence.json");
        report["source_receipt_sha256"]=sha256(native/"export-evidence.json");
    }
    const bool showComponent=!review.contains("loss_review") || review.at("loss_review").value("show_component",false);
    if(showComponent && review.contains("component_preview") && review.at("component_preview").contains("image")) {
        const auto& proof=review.at("component_preview");
        const auto rel=proof.at("image").get<std::string>();
        require(rel=="component-preview/preview.png" && proof.at("preview_sha256")==sha256(gapPending/rel),
                "Unbound diagnostic preview");
        report["diagnostic_only"]={{"image",relative(stage.parent_path()/rel)},
            {"sha256",proof.at("preview_sha256")},{"included_in_final_composite",false}};
    }
    const auto bindPreview=[&](const char* key,const char* subdir) {
        if(!review.contains(key))return;
        const auto& proof=review.at(key);
        Json item={{"status",proof.at("status")},{"included_in_final_composite",false},
                   {"synthetic_pixels",proof.value("synthetic_pixels",0)}};
        if(proof.contains("files")) {
            const auto directory=gapPending/subdir;
            require(readJson(directory/"review.json")==proof && proof.at("strict_sha256")==sha256(source),
                    "Detached diagnostic preview");
            for(const auto& [name,hash]:proof.at("files").items())
                require(fs::path(name).filename()==name && sha256(directory/name)==hash.get<std::string>(),
                        "Diagnostic preview changed before export");
            const auto relativeDir=publishedGap/subdir;
            item["report"]=relative(relativeDir/"review.json");
            item["sha256"]=sha256(directory/"review.json");
            item["preview"]=relative(relativeDir/"preview.png");
            item["mask"]=relative(relativeDir/"synthetic-mask.png");
            item["observed"]=false;
            if(proof.contains("affine")) {
                item["affine"]=proof.at("affine");
                for(const auto* name:{"affine.png","affine-layer.png","affine-mask.png","affine-taps.png"}){
                    require(proof.at("files").contains(name),"Incomplete affine repeat evidence");
                    item["affine"][name]=relative(relativeDir/name);
                }
            }
            if(proof.contains("retouched_rim_pixels")) {
                item["protected"]=relative(relativeDir/"protected.png");
                item["retouched_rim_pixels"]=proof.at("retouched_rim_pixels");
                item["uncertain_pixels"]=proof.at("uncertain_pixels");
                item["model_gap_pixels"]=proof.at("model_gap_pixels");
                if (proof.contains("shape_preview")) {
                    item["shape_preview"]=proof.at("shape_preview");
                    for (const auto* name:{"shape.png","shape-protected.png","shape-delta.png","shape-layer.png"}) {
                        require(proof.at("files").contains(name),"Incomplete rim shape evidence");
                        item["shape_preview"][name]=relative(relativeDir/name);
                    }
                }
            }
        }
        report[key]=std::move(item);
    };
    if(review.contains("loss_review")) {
        bindPreview("loss_review","loss-preview");
        report["loss_review"]["show_component"]=showComponent;
        report["loss_review"]["basis"]="synthetic_visualization_only";
        if(review.at("loss_review").contains("files")) {
            const auto& proof=review.at("loss_review");
            const auto directory=gapPending/"loss-preview";
            const auto mask=readRaster(directory/"synthetic-mask.png",cv::IMREAD_GRAYSCALE);
            const auto layer=readRaster(directory/"layer.png");
            const auto visual=readRaster(directory/"preview.png");
            require(!cv::countNonZero(mask!=(alpha==0)) && !cv::countNonZero(alphaOf(layer)!=mask) &&
                    !cv::countNonZero(alphaOf(visual)!=255) && !cv::norm(visual,measured,cv::NORM_INF,~mask) &&
                    !cv::norm(visual,layer,cv::NORM_INF,mask) && cv::countNonZero(mask)==proof.at("synthetic_pixels"),
                    "Inspection layer is not the measured image plus the recorded mask");
            report["loss_review"]["layer"]=relative(publishedGap/"loss-preview/layer.png");
            report["loss_review"]["method_map"]=relative(publishedGap/"loss-preview/method.png");
        }
    }
    bindPreview("structural_preview","structural-preview");
    bindPreview("optical_preview","optical-preview");
    jsonFile(out/"export-report.json",report);
    require(readJson(out/"export-report.json")==report,"Could not verify final export report");
}

void publish(Evidence input,const fs::path& destination,const fs::path& model,bool probeLocal=false,
             missing::SphereLamaMode lamaMode=missing::SphereLamaMode::LocalAdmission,const fs::path& finalPending={},bool reviewColourStrips=false,bool opticalPreview=false,bool rimShape=false,bool lossPreview=false) {
    require(!rimShape || opticalPreview,"Rim shape requires an optical preview");
    require(!lossPreview || (lamaMode==missing::SphereLamaMode::StructuralPreview && !finalPending.empty() &&
            !model.empty() && !input.fixture),"Loss review requires a real layered composition and component model");
#if defined(PANORAMA_EMBEDDED_SPHERE_LAYER) && defined(PANORAMA_LOCAL_LAMA)
    if(lossPreview)checkLossGraph(input);
#endif
    require(fs::create_directory(destination),"Choose a new composition output directory");
    const auto inherited=cv::countNonZero(input.inheritedInference);
    if (inherited) {
        // The native export is preserved; only the separate observed layer is stripped.
        input.strict=input.strict.clone();
        input.strict.setTo(cv::Scalar::all(0),input.inheritedInference);
        writeRaster(destination/"prior-inferred-mask.png",input.inheritedInference>0);
    }
    const auto alpha=alphaOf(input.strict);
    const cv::Mat genuinelyOpaque=alpha==255;
    const cv::Mat noObservation=alpha==0;
    const auto strictPath=destination/"strict.png";
    if (input.fixture) writeRaster(strictPath,input.strict);
    else {
        const auto source=input.context.at("source").get<std::string>();
        input.context["source_sha256"]=sha256(source);
        if (inherited) writeRaster(strictPath,input.strict);
        else fs::copy_file(source,strictPath);
    }
    const auto strictHash=sha256(strictPath);
    if (!input.fixture && !inherited)
        require(input.context.at("source_sha256")==strictHash,"Published composition changed while binding the strict sphere");
    writeRaster(destination/"opaque-original-mask.png",genuinelyOpaque);
    writeRaster(destination/"no-observation-mask.png",noObservation);
    writeRaster(destination/"uncertainty-mask.png",input.uncertain);
    writeRaster(destination/"unexported-donor-mask.png",input.donorNotExported);
    writeRaster(destination/"certified-hole-mask.png",input.missingWithCertifiedRig);
    cv::Mat bgr;
    cv::cvtColor(input.strict,bgr,cv::COLOR_BGRA2BGR);
    const auto holes=missing::sphereHoles(input.missingWithCertifiedRig);
#if !defined(PANORAMA_EMBEDDED_SPHERE_LAYER) || !defined(PANORAMA_LOCAL_LAMA)
    require(!opticalPreview && !rimShape && !lossPreview,"Optical preview requires an embedded ONNX build");
#endif
    const bool componentPreview=lamaMode!=missing::SphereLamaMode::LocalAdmission;
    Json components=Json::array();
    struct Candidate {std::size_t hole; missing::GapChart chart; bool fusion; cv::Mat neuralPatch;};
    std::vector<Candidate> charts;
    const auto unlocated=cv::countNonZero(input.uncertain);
    const auto internal=cv::countNonZero(input.donorNotExported);
    const bool completeRig=input.fixture || input.context.value("every_surviving_original_accounted_for",false);
    const cv::Mat uncertainContext=unlocated && completeRig?input.uncertain:cv::Mat{};
    missing::GapPredictor neuralPredictor;
    std::string modelHash;
#ifdef PANORAMA_LOCAL_LAMA
    std::unique_ptr<missing::LamaRuntime> lama;
#endif
    const auto configureModel=[&] {
#ifdef PANORAMA_LOCAL_LAMA
        modelHash=sha256(model);
        require(modelHash=="1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
                "Unexpected LaMa model digest; this model has not been validated");
        neuralPredictor=[&](const cv::Mat& pixels,const cv::Mat& observed) {
            if (!lama) lama=std::make_unique<missing::LamaRuntime>(model);
            return lama->inpaint(pixels,255-observed);
        };
#else
        require(model.empty(),"The spherical gap stage was built without ONNX Runtime");
#endif
    };
    if (!componentPreview && !model.empty()) configureModel();
    bool anyRejected=false,boundaryRejected=false,replicatesRejected=false,structureRejected=false,toneRejected=false;
    bool qualityRejected=false;
    for (const auto& hole:holes) {
        auto detail=describe(hole,alpha.size());
        auto chart=missing::makeGapChart(hole,bgr,genuinelyOpaque,uncertainContext);
        const auto probeDirections=chart?missing::localHoldoutDirections(*chart).size():0;
        if (chart) {
            detail["interior_depth_deg"]=chart->maxMissingDepthDegrees;
            detail["context_sectors_supported_fraction"]=chart->boundaryObservedFraction;
            detail["near_context_chroma_shift_lab8"]=chart->nearContextChromaDeviation>=0.?
                Json(chart->nearContextChromaDeviation):Json(nullptr);
            detail["independent_local_same_shape_directions"]=probeDirections;
        }
        const bool contextSufficient=chart && chart->nearContextChromaDeviation>=0. &&
            chart->nearContextChromaDeviation<=missing::maximumContextChromaShiftLab8;
        const bool boundedShape=chart && chart->maxMissingDepthDegrees<=missing::supportedInteriorDepthDegrees &&
            chart->boundaryObservedFraction>=missing::minimumSurroundingSupport && contextSufficient;
        bool locallySupported=false;
        if (boundedShape && probeDirections>=missing::minimumLocalHoldoutDirections) {
            const auto structure=missing::measureStructureSupport(*chart);
            const auto tone=missing::measureToneSupport(*chart);
            detail["recorded_entering_contour_samples"]=structure.enteringContourSamples;
            detail["independent_local_contour_controls"]=structure.representativeControls;
            detail["recorded_collar_lab8_lightness_contrast"]=tone.observedContrast;
            detail["holdout_collar_lab8_lightness_contrasts"]=tone.controlContrasts;
            detail["independent_contrast_controls"]=tone.representativeControls;
            locallySupported=structure.sufficient() && tone.sufficient();
            if (locallySupported) detail["status"]="local_synthesis_candidate";
            else {
                anyRejected=true;
                structureRejected|=!structure.sufficient();
                toneRejected|=!tone.sufficient();
                detail["status"]=!structure.sufficient()?"insufficient_contour_controls_for_visible_structure":
                    "insufficient_controls_for_visible_lightness_contrast";
            }
        } else if (boundedShape) {
            anyRejected=true;
            replicatesRejected=true;
            detail["status"]="insufficient_independent_local_same_shape_context";
        } else {
            anyRejected=true;
            if (chart && chart->nearContextChromaDeviation>missing::maximumContextChromaShiftLab8) {
                boundaryRejected=true;
                detail["status"]="visible_boundary_colour_conflict";
            } else {
                detail["status"]=hole.radiusDegrees>missing::tangentChartRadiusLimitDegrees?"blind_sector_not_a_local_patch":
                    "too_little_surrounding_support_for_local_synthesis";
            }
        }
        if (locallySupported || (boundedShape && probeLocal)) {
            Json selection;
            const bool fusion=missing::chooseGapFusion(*chart,selection);
            cv::Mat neuralPatch;
            if (locallySupported) {
                const auto& checks=selection.at(fusion?"texture_colour_fusion":"shiftmap").at("checks");
                const auto passed=std::ranges::count_if(checks,missing::passesLocalQuality);
                bool valid=std::size_t(passed)==probeDirections;
                detail["absolute_quality_holdouts"]={{"tested",probeDirections},{"passed",passed},
                    {"minimum_f1",missing::minimumLocalEdgeF1},{"maximum_p90_delta_e_lab8",missing::maximumContextChromaShiftLab8}};
                if (!valid && !componentPreview && neuralPredictor && !internal && !inherited) {
                    if (unlocated && (!completeRig || chart->touchesUncertainContext)) {
                        detail["lama_fallback"]={{"passed",false},{"status",!completeRig?
                            "camera_coverage_not_verified":"unknown_visibility_in_prediction_context"}};
                    } else {
                        auto hypothesis=neuralPredictor(chart->pixels,chart->observed);
                        auto evidence=missing::probeGapCollar(*chart,neuralPredictor,hypothesis);
                        valid=evidence.at("passed").get<bool>();
                        detail["lama_fallback"]=std::move(evidence);
                        if (valid) {
                            neuralPatch=std::move(hypothesis);
                            selection["classical_method"]=selection.at("method");
                            selection["method"]="lama";
                            selection["reason"]="passed_recorded_collar_and_stability_controls";
                        }
                    }
                }
                if (!valid) {
                    locallySupported=false;
                    anyRejected=qualityRejected=true;
                    detail["status"]="predictor_failed_observed_holdout_quality";
                }
            }
            detail["appearance_selection"]=std::move(selection);
            if (locallySupported || probeLocal)
                charts.push_back({components.size(),std::move(*chart),fusion,std::move(neuralPatch)});
        }
        components.push_back(std::move(detail));
    }
    const bool disconnected=input.context.contains("heldout_pose_graph_connected") &&
        !input.context.at("heldout_pose_graph_connected").get<bool>();
    const bool inconsistentLoop=input.context.value("loop_closure",Json::object()).value("ambiguous",false);
    const bool admissible=!inconsistentLoop && !anyRejected && !unlocated && !internal && !inherited && !disconnected;
    // A refused whole sphere does not suppress independently accepted
    // components. A partial composite stays separate from the full preview.
    const bool partialPreview=!inconsistentLoop && !admissible && !probeLocal && !internal && !inherited && !charts.empty() && completeRig;
    const bool nativeVerified=input.context.value("stitch_status",std::string())=="raster_and_seams_verified";
    Json reshootSectors=components;
    std::stable_sort(reshootSectors.begin(),reshootSectors.end(),[](const Json& left,const Json& right) {
        return left.at("solid_angle_pct").get<double>()>right.at("solid_angle_pct").get<double>();
    });
    const auto reshootBands=input.fixture?Json::array():describeReshootBands(holes,alpha.size());
    Json reasons=Json::array();
    const bool fittedFootprints=input.context.value("absence_scope",std::string{})=="fitted_sensor_footprints";
    if (!holes.empty()) reasons.push_back(fittedFootprints ? "outside_all_fitted_sensors" : "certified_no_original_observes_sector");
    if (anyRejected) reasons.push_back("one_or_more_sectors_unsuitable_for_local_approximation");
    if (unlocated) reasons.push_back("camera_pose_or_aperture_not_confirmed");
    if (internal) reasons.push_back("observing_camera_missing_from_rgb_export");
    if (inherited) reasons.push_back("input_contains_inferred_pixels");
    if (!input.fixture && !nativeVerified) reasons.push_back("native_export_requires_review");
    if (disconnected) reasons.push_back("disconnected_heldout_pose_graph");
    if (inconsistentLoop) reasons.push_back("conflicting_camera_loop");
    const auto unconfirmedSeams=input.context.value("native_geometry_seam_review",Json::object())
        .value("unconfirmed_edges",std::size_t{});
    if (unconfirmedSeams) reasons.push_back("native_geometric_seams_unconfirmed");
    const auto seamDisplacement=input.context.value("native_seam_displacement_review",Json::object());
    const auto factorySeams=input.context.value("factory_selected_geometry_seams",Json::object());
    const auto factoryDisplaced=factorySeams.value("displaced",std::size_t{});
    const auto factoryUnmeasured=factorySeams.value("unmeasured",std::size_t{});
    if (seamDisplacement.value("reason",std::string{})=="displaced_source_boundaries" || factoryDisplaced)
        reasons.push_back("native_geometric_seam_displacement_measured");
    if (factoryUnmeasured && !unconfirmedSeams)
        reasons.push_back("native_geometric_seams_unconfirmed");
    cv::Mat synthetic=cv::Mat::zeros(alpha.size(),CV_8U);
    if (admissible || probeLocal || partialPreview)
        for (const auto& candidate:charts)
            for (const auto p:holes[candidate.hole].pixels) synthetic.at<std::uint8_t>(p)=255;
    Json report{{"stage","after_native_visibility_before_optional_synthetic_composition"},
        {"input",input.context},{"fixture_only",input.fixture},
        {"confirmed_opaque_solid_angle_pct",solidAngleCoverage(genuinelyOpaque)},
        {"confirmed_opaque_pixels",cv::countNonZero(genuinelyOpaque)},
        {"opaque_coverage_basis",(disconnected || inconsistentLoop)?"recorded_rgb_on_unverified_camera_layout":"recorded_rgb_on_export_grid"},
        {"opaque_original_mask","opaque-original-mask.png"},{"no_observation_mask","no-observation-mask.png"},
        {"outer_rows",{{"zenith_measured_columns",cv::countNonZero(genuinelyOpaque.row(0))},
            {"nadir_measured_columns",cv::countNonZero(genuinelyOpaque.row(alpha.rows-1))},
            {"row_width",alpha.cols}}},
        {"strict_partial_alpha_pixels",cv::countNonZero((alpha>0)&(alpha<255))},
        {"certified_no_donor_pixels",cv::countNonZero(input.missingWithCertifiedRig)},
        {"unknown_visibility_pixels",unlocated},{"geometry_visible_but_no_rgb_pixels",internal},
        {"prior_inferred_excluded_pixels",inherited},{"holes",components},
        {"full_sphere_decision",!admissible?"refused":!holes.empty()?"approximate_preview_only":
            nativeVerified?"native_raster_and_seams_verified":"review_required"},
        {"restoration_reasons",reasons},
        {"certified_no_donor_solid_angle_pct",solidAngleCoverage(input.missingWithCertifiedRig)},
        {"unknown_visibility_solid_angle_pct",solidAngleCoverage(input.uncertain)},
        {"reshoot_sectors",input.fixture?Json::array():reshootSectors},
        {"reshoot_direction_bands",reshootBands},
        {"admitted_synthesis_pixels",partialPreview?0:cv::countNonZero(synthetic)},
        {"complete_measured_sphere",cv::countNonZero(genuinelyOpaque)==alpha.size().area()},
        {"local_admission",{{"chart_max_angular_radius_deg",missing::tangentChartRadiusLimitDegrees},
            {"minimum_independent_local_same_shape_directions",missing::minimumLocalHoldoutDirections},
            {"max_depth_from_observation_deg",missing::supportedInteriorDepthDegrees},
            {"min_surrounding_context_fraction",missing::minimumSurroundingSupport},
            {"max_near_context_chroma_shift_lab8",missing::maximumContextChromaShiftLab8}}},
        {"synthetic_is_observed",false},{"automatic_verified_publication",false}};
    std::string message;
    const auto appendDiagnostic=[&](std::string_view diagnostic) {
        if (!message.empty()) message+='\n';
        message+=diagnostic;
    };
    if (!holes.empty()) {
        if (fittedFootprints)
            appendDiagnostic("При рассчитанной калибровке ни один уцелевший кадр не покрывает этот участок. "
                "Не удалось подтвердить, снят ли он: граница проекции зависит от модели объектива. "
                "Перед досъёмкой проверьте указанный сектор на исходниках.");
        else
            appendDiagnostic("Надёжно восстановить этот участок нельзя. Не хватает исходных кадров, в которых он виден.");
    }
    if (disconnected) {
        appendDiagnostic("Не удалось надёжно совместить кадры. Отложенные совпадения не связывают все ракурсы.");
        const auto graph=input.context.value("selected_pose_graph",Json(nullptr));
        if (graph.is_object() && graph.value("status",std::string{})=="holdout_check_unavailable") {
            message+=" Проверить связность по журналу камер не удалось. Это не доказывает нехватку кадров.";
        } else if (graph.is_object()) {
            message+=" Группы кадров:";
            for (const auto& group:graph.at("components")) {
                message+=" [";
                for (std::size_t i=0;i<group.size();++i) {
                    if (i) message+=", ";
                    message+=group.at(i).get<std::string>();
                }
                message+="]";
            }
        }
        message+=" Покрытие растра не подтверждает правильность положения камер.";
    }
    if (unlocated) {
        const auto count=input.context.at("inputs").get<int>();
        const auto localized=input.context.at("localized").get<int>();
        const auto aperture=input.context.at("certified_apertures").get<int>();
        const auto projected=input.context.value("projected_sources",localized);
        Json limitations=Json::array();
        if (!holes.empty())
            appendDiagnostic("Отдельная зона неопределённости: "+std::to_string(unlocated)+
                             " пикселей, карта uncertainty-mask.png.");
        appendDiagnostic("Не удалось подтвердить, снят ли этот участок.");
        const auto describeLimit=[&](const char* code,const char* text) {
            limitations.push_back(code);
            message+=' ';
            message+=text;
        };
        if (localized<count)
            describeLimit("unlocalized_camera_poses","Не все исходные кадры привязаны.");
        if (aperture<localized)
            describeLimit("uncertified_aperture_on_localized_camera","Не для всех привязанных кадров подтверждено поле объектива.");
        if (projected<localized)
            describeLimit("localized_camera_not_in_selected_projection","Не все привязанные кадры вошли в выбранную развёртку.");
        if (disconnected) limitations.push_back("disconnected_heldout_pose_graph");
        if (input.context.value("inside_sensor_without_verified_aperture_pixels",0)>0)
            describeLimit("nominal_projection_without_verified_aperture","Луч попадает в расчётное поле датчика, но достоверный отсчёт на кромке объектива не подтверждён.");
        if (input.context.value("source_kind",std::string{})=="factory_calibrated_lens_views")
            describeLimit("factory_nominal_footprint_unavailable","Заводская развёртка сохраняет маску фактических отсчётов, но не подтверждает, была ли сцена видна за её границей.");
        if (limitations.empty())
            describeLimit("incomplete_visibility_proof","Не хватило проверенных данных о видимости.");
        report["visibility_limitations"]=std::move(limitations);
    }
    if (internal)
        appendDiagnostic("Не удалось надёжно составить участок: проекция донора есть, но вклад RGB в строгом экспорте не подтверждён.");
    if (inherited) {
        appendDiagnostic("Часть входной сферы уже дорисована; в строгом PNG эти пиксели оставлены прозрачными.");
        report["prior_inferred_mask"]="prior-inferred-mask.png";
    }
    const auto ringOrientation=input.context.value("ring_orientation_status",std::string{});
    if (!input.fixture && !nativeVerified && !ringOrientation.empty() && ringOrientation!="verified") {
        appendDiagnostic("Не удалось подтвердить вертикаль панорамы.");
        if (ringOrientation=="partial_depth_axis_only")
            message+=" Ось по глубине найдена, но отложенная проверка вертикалей её не подтвердила.";
        else if (ringOrientation=="polar_depth_order_unconfirmed")
            message+=" По уцелевшим перекрытиям не удалось надёжно различить верх и низ.";
        else if (ringOrientation=="vertical_lines_unconfirmed")
            message+=" Положение полюсов оценено, но проверка по линиям не прошла.";
    }
    if (unconfirmedSeams)
        appendDiagnostic("У части стыков нет подтверждения по исходным кадрам: "+std::to_string(unconfirmedSeams)+
                         " переходов. Карта: result/geometry-review.png.");
    if (seamDisplacement.value("reason",std::string{})=="displaced_source_boundaries") {
        appendDiagnostic("На стыках измерены геометрические смещения по исходным кадрам. "
                         "Основная проверка: "+std::to_string(seamDisplacement.value("displaced",std::size_t{}))+
                         " рёбер со смещением. Карта: result/seam-geometry.png.");
        if (seamDisplacement.contains("oblique_edges"))
            message+=" Дополнительно на косых окнах: "+
                std::to_string(seamDisplacement.value("oblique_displaced",std::size_t{}))+
                ". Координаты: result/seam-geometry-additional.csv.";
    }
    if (factoryDisplaced || factoryUnmeasured)
        appendDiagnostic("На стыках заводской развёртки: измеренных смещений — "+std::to_string(factoryDisplaced)+
                         ", переходов без подтверждения — "+std::to_string(factoryUnmeasured)+".");
    if (message.empty())
        message=!input.fixture && !nativeVerified?
            "Дыр в развёртке нет, но надёжная склейка полной сферы не подтверждена. Проверьте геометрию и швы.":
            "Ненаблюдаемых участков в переданной развёртке нет.";
    if (input.context.contains("loop_closure")) {
        const auto& cycle=input.context.at("loop_closure");
        if (inconsistentLoop) {
            message="Прямое совмещение расходится с цепочкой камер. Исправление не прошло проверку. "
                    "Площадь по JPEG не подтверждает точность их положения. "+message;
            if (cycle.contains("disagreement"))
                appendDiagnostic("Белым на intermediate/result/loop-disagreement.png отмечены снятые пиксели с разными оценками направления: "+
                                 std::to_string(cycle.at("disagreement").at("pixels").get<int>())+".");
        } else if (cycle.value("selected",false)) {
            appendDiagnostic("Замыкание камер подтверждено дополнительными точками и проверкой итоговых швов.");
        } else if (cycle.value("status",std::string{})=="loop_check_failed") {
            appendDiagnostic("Дополнительная проверка замыкания не выполнена. Сохранена прежняя геометрия.");
        }
    }
    report["message"]=message;
    report["strict_sha256"]=strictHash;
    if (!modelHash.empty()) report["optional_lama_model_sha256"]=modelHash;
    report["physical_pole_caps"]=physicalPoleCoverage(input,genuinelyOpaque,destination);
    report["experimental_local_probe_only"]=probeLocal && !admissible;
    if (boundaryRejected)
        report["boundary_quality_warning"]="Ненадёжное цветовое окружение у дыры. Заполнение продолжило бы существующий дефект на краю.";
    if (replicatesRejected)
        report["context_quality_warning"]="Геометрию части дыры нельзя проверить минимум в трёх направлениях на близких наблюдаемых участках той же формы.";
    if (structureRejected)
        report["structure_quality_warning"]="В пропуск входит видимая кромка, но соседние контрольные области не подтверждают её продолжение.";
    if (toneRejected)
        report["tone_quality_warning"]="Перепад яркости у пропуска не подтверждён независимыми сопоставимыми контрольными областями.";
    if (qualityRejected)
        report["prediction_quality_warning"]="Даже на снятых контрольных участках выбранный метод не сохранил цвет или кромки.";
    report["status"]=!admissible?"refused_full_sphere":holes.empty()?"no_synthesis_needed":"unverified_synthetic_preview";
    report["reshoot_direction_basis"]="reshoot_direction_bands делит ненаблюдаемую зону на пояса по высоте. "
        "Границы приблизительны; точные лучи см. в certified-hole-mask.png. "
        "При непроверенной ориентации yaw/pitch относятся к развёртке, а не физическим зениту и надиру.";
    if (fittedFootprints && !holes.empty()) {
        report["no_donor_mask_basis"]="outside_selected_fitted_sensor_footprints_not_independent_proof_of_missing_JPEGs";
        report["reshoot_direction_basis"]="Пояса рассчитаны по выбранной калибровке, а не по независимому измерению "
            "поля каждого объектива. Сначала проверьте эти направления по исходным JPEG.";
    }
    if (partialPreview) {
        writeRaster(destination/"synthetic-mask.png",cv::Mat::zeros(alpha.size(),CV_8U));
        writeRaster(destination/"partial-synthetic-mask.png",synthetic);
        writeRaster(destination/"partial-unfilled-mask.png",(alpha==0)&~synthetic);
    } else writeRaster(destination/"synthetic-mask.png",synthetic);
    previews(destination,input.strict);
    cv::Mat finalLocalComposite;
    if (cv::countNonZero(synthetic)>0) {
        const auto exportPreview=[&](std::string_view algorithm,const cv::Mat& image) {
            const auto path=destination/(partialPreview?"partial-approximation.png":std::string(algorithm)+"-preview.png");
            writeRaster(path,image);
            const auto decoded=readRaster(path);
            const double outside=cv::norm(decoded,input.strict,cv::NORM_INF,255-synthetic);
            const auto unresolved=cv::countNonZero(alphaOf(decoded)==0);
            require(outside==0. && cv::countNonZero((alphaOf(decoded)==0)&synthetic)==0 &&
                (!admissible || unresolved==0),"Preview did not preserve the measured layer or close its admitted holes");
            if (partialPreview) {
                require(unresolved>0 && cv::countNonZero(synthetic&~input.missingWithCertifiedRig)==0,
                        "Partial preview hid a refused region or touched uncertified source pixels");
                report["partial_preview"]={{"kind","incomplete_synthetic_composite"},
                    {"image",path.filename().string()},{"synthetic_mask","partial-synthetic-mask.png"},
                    {"remaining_hole_mask","partial-unfilled-mask.png"},{"synthetic_pixels",cv::countNonZero(synthetic)},
                    {"outside_mask_max_rgba_difference",outside},{"remaining_zero_alpha",unresolved}};
                return;
            }
            report[admissible?"visual_previews":"local_probe_not_full_sphere"][std::string(algorithm)]={{"image",path.filename().string()},
                {"outside_mask_max_rgba_difference",outside},{"remaining_zero_alpha",unresolved}};
        };
        const auto render=[&](std::string_view algorithm,const auto& makePatch) {
            auto image=input.strict.clone();
            for (const auto& item:charts)
                missing::compositeGap(holes[item.hole],item.chart,
                    [&](const cv::Mat&,const cv::Mat&){return makePatch(item.chart);},image);
            exportPreview(algorithm,image);
        };
        const missing::GapPredictor shiftMap=missing::predictGapTexture;
        const bool usesLama=std::ranges::any_of(charts,[](const Candidate& item){return !item.neuralPatch.empty();});
        if (!usesLama && !partialPreview) render("shiftmap",[&](const missing::GapChart& chart){return shiftMap(chart.pixels,chart.observed);});
        cv::Mat methodMask=cv::Mat::zeros(alpha.size(),CV_8U),adaptive=input.strict.clone();
        for (const auto& item:charts) {
            Json selection=components.at(item.hole).at("appearance_selection");
            const bool fusion=item.fusion;
            selection["hole"]=item.hole;
            report["appearance_selection"].push_back(std::move(selection));
            const auto& hole=holes[item.hole];
            missing::compositeGap(hole,item.chart,[&](const cv::Mat& pixels,const cv::Mat& observed) {
                if (!item.neuralPatch.empty()) return item.neuralPatch;
                return fusion?missing::predictGapTextureColourFusion(pixels,observed):missing::predictGapTexture(pixels,observed);
            },adaptive);
            const std::uint8_t method=!item.neuralPatch.empty()?3:fusion?2:1;
            for (const auto pixel:hole.pixels) methodMask.at<std::uint8_t>(pixel)=method;
        }
        const auto methodMaskName=partialPreview?"partial-appearance-method-mask.png":"appearance-method-mask.png";
        writeRaster(destination/methodMaskName,methodMask);
        report["appearance_method_mask"]={{"image",methodMaskName},
            {"codes",{{"outside_synthesis",0},{"shiftmap",1},{"texture_colour_fusion",2}}}};
        if (usesLama) report["appearance_method_mask"]["codes"]["lama"]=3;
        exportPreview("adaptive",adaptive);
        if (!finalPending.empty()) finalLocalComposite=adaptive;
        if (admissible) report["preferred_synthetic_preview"]="adaptive";
#ifndef PANORAMA_EMBEDDED_SPHERE_LAYER
        if (!partialPreview && (input.fixture || probeLocal)) {
            const missing::GapPredictor contour=[](const cv::Mat& pixels,const cv::Mat& known) {
                cv::Mat result;
                preview::opencv_port::inpaint(pixels,255-known,result,3.,preview::opencv_port::INPAINT_NS);
                return result;
            };
            render("contour",[&](const missing::GapChart& chart){return contour(chart.pixels,chart.observed);});
            for (const auto& item:charts)
                report["local_generalization"].push_back({{"hole",item.hole},
                    {"shiftmap",missing::probeLocalGeneralization(item.chart,shiftMap)},
                    {"contour",missing::probeLocalGeneralization(item.chart,contour)}});
            std::size_t paired=0,needed=0;
            render("bridge",[&](const missing::GapChart& chart) {
                auto result=missing::bridgeChart(chart);
                paired+=result.pairedTexels;
                needed+=result.neededTexels;
                return result.pixels;
            });
            report["bridge_lab_only"]={{"chart_texels_with_two_observed_lips",paired},{"needed_chart_texels",needed}};
        }
        if (probeLocal) {
            std::size_t guides=0;
            render("guided-shiftmap",[&](const missing::GapChart& chart) {
                auto result=shiftMap(chart.pixels,chart.observed);
                cv::Mat guided,guide;
                guides+=preview::continueVisibleContours(chart.pixels,chart.observed,guided,guide);
                guided.copyTo(result,guide);
                return result;
            });
            report["local_probe_linked_contours"]=guides;
        }
#endif
    }
    if (!input.reprojectedOriginalLabels.empty()) {
        const auto label="reprojected-original-labels.png";
        writeRaster(destination/label,input.reprojectedOriginalLabels);
        report["reprojected_originals"]={{"mask",label},{"code","original_index_plus_one; 0 means no local reprojection"},
            {"pixels",cv::countNonZero(input.reprojectedOriginalLabels)},
            {"scope","measured RGB, not synthesized; legend is the bound native source ledger"}};
    }
    if (!input.reprojectedOriginalLabels.empty() || cv::countNonZero(genuinelyOpaque)!=alpha.size().area())
        report["provenance_review"]=writeProvenanceReview(input,genuinelyOpaque,probeLocal?cv::Mat{}:synthetic,destination);
    bool blockedLoss=false;
#if defined(PANORAMA_EMBEDDED_SPHERE_LAYER) && defined(PANORAMA_LOCAL_LAMA)
    if(lossPreview){
        const auto guard=lossBlock(input,report);
        // Extremely wide blind sectors have neither a local perspective
        // chart nor a bounded structural hypothesis. Do not generate a
        // blanket whole-sphere completion, even as the default viewer layer.
        const bool tooWide=std::ranges::any_of(holes,[](const auto& h){
            return h.radiusDegrees>2.*missing::tangentChartRadiusLimitDegrees;
        });
        blockedLoss=!guard.empty() || tooWide;
        if(blockedLoss)report["component_preview"]={
            {"status",guard.empty()?"blind_sector_exceeds_context":std::string(guard)},{"strict_sha256",strictHash}};
    }
#endif
    if (componentPreview && !blockedLoss) {
        try {
            if (!holes.empty()) configureModel();
            report["component_preview"]=publishComponentPreview(input,bgr,genuinelyOpaque,holes,
                neuralPredictor,destination,strictHash,modelHash);
        } catch (const std::exception& error) {
            std::error_code cleanup;
            fs::remove_all(destination/"component-preview",cleanup);
            report["component_preview"]={{"status","preview_processing_failed"},{"reason",error.what()},
                {"strict_sha256",strictHash}};
        }
    }
    if (!input.fixture && input.context.contains("source") && !inherited) {
        const auto source=fs::path(input.context.at("source").get<std::string>());
        const auto dir=source.parent_path().parent_path()/"logs"/"rim-review";
        if (fs::is_regular_file(dir/"review.json")) try {
            auto summary=readJson(dir/"review.json");
            require(summary.at("schema")=="panorama-rim-observations-v1" &&
                    summary.at("strict_sha256")==strictHash &&
                    summary.at("owner_sha256")==sha256(source.parent_path()/"source-map.png") &&
                    summary.at("automatic_verified_publication")==false,
                    "Unbound sensor-rim review");
            for (const auto* name:{"proposal.png","owners.png","applied.png","reassigned.png",
                                   "only/proposal.png","only/owners.png","only/applied.png"})
                require(summary.at("files").at(name)==sha256(dir/name),"Sensor-rim review changed");
            const auto recovered=readRaster(dir/"only/applied.png",cv::IMREAD_GRAYSCALE);
            const auto replaced=readRaster(dir/"reassigned.png",cv::IMREAD_GRAYSCALE);
            const auto applied=readRaster(dir/"applied.png",cv::IMREAD_GRAYSCALE);
            require(cv::countNonZero(recovered)==summary.at("new_centres").get<int>() &&
                cv::countNonZero(recovered&~input.uncertain)==0 &&
                cv::countNonZero(replaced)==summary.at("reassigned_existing").get<int>() &&
                cv::countNonZero(replaced&~genuinelyOpaque)==0 &&
                cv::countNonZero(applied!=(recovered|replaced))==0,"Invalid optical review mask");
            for (const auto* sub:{"","only"}) {
                const auto candidate=readRaster(dir/sub/"proposal.png");
                const auto &allowed=*sub?recovered:applied;
                require(cv::norm(candidate,input.strict,cv::NORM_INF,~allowed)==0. &&
                    cv::countNonZero((alphaOf(candidate)==255)!=(genuinelyOpaque|recovered))==0,
                    "Optical proposal changed protected pixels or coverage");
            }
            summary["ledger"]=fs::absolute(dir/"review.json").string();
            summary["additional_solid_angle_pct"]=solidAngleCoverage(recovered);
            summary["scope"]="Separate sensor-edge experiment, not part of measured coverage or synthesis";
            const bool rejected=summary.at("status")=="rejected_seam_regression";
            report["rim_observations"]=summary;
            std::cout<<"На кромках объективов найдены дополнительные отсчёты: "<<cv::countNonZero(recovered)
                     <<" пикселей. "<<(rejected?"Повторная сборка отклонена по швам.":
                         "Дополнительная сборка требует проверки.")<<" Основной экспорт не изменён.\n";
        } catch (const std::exception& e) {
            report["rim_observations"]={{"status","invalid_evidence"},{"reason",e.what()}};
        }
    }
    if (const auto aperture=publishDonorCandidate(input,destination,strictHash,true)) {
        report["aperture_donor_candidate"]=*aperture;
        if (aperture->contains("image"))
            std::cout << "Отдельный частичный слой из JPEG: " << aperture->at("candidate_pixels").get<int>()
                      << " пикселей. Поле объектива и швы не подтверждены. В измеренное покрытие не включён.\n";
    }
    if (const auto planar=publishDonorCandidate(input,destination,strictHash,false)) {
        report["planar_donor_candidate"]=*planar;
        if (planar->contains("image"))
            std::cout << "Найден отдельный донорский слой из исходного JPEG. "
                         "Геометрия вставки проверена; препятствия и стыки требуют проверки.\n";
    }
#if defined(PANORAMA_EMBEDDED_SPHERE_LAYER) && defined(PANORAMA_LOCAL_LAMA)
    if(opticalPreview && !blockedLoss) {
        try {
            if(!neuralPredictor)configureModel();
            report["optical_preview"]=publishOpticalPreview(input,genuinelyOpaque,bgr,neuralPredictor,
                                                           destination,strictHash,modelHash,rimShape);
        } catch(const std::exception& e) {
            std::error_code cleanup;
            fs::remove_all(destination/"optical-preview",cleanup);
            report["optical_preview"]={{"status","preview_processing_failed"},{"reason",e.what()},
                {"strict_sha256",strictHash},{"included_in_final_composite",false}};
        }
        const auto& item=report.at("optical_preview");
        if (item.contains("shape_preview"))
            std::cout<<"Отдельная гипотеза контура: optical-preview/shape.png. Это синтетика, не исходное покрытие.\n";
        if(item.contains("files"))
            std::cout<<"Оптический предпросмотр: ретушь "<<item.at("retouched_rim_pixels")
                     <<" пикс. кромки, неизвестная видимость "<<item.at("uncertain_pixels")
                     <<" пикс. Это не исходное покрытие.\n";
        else
            std::cout<<"Оптический предпросмотр не создан: "<<item.at("status").get<std::string>()<<"\n";
    }
    if(lamaMode==missing::SphereLamaMode::StructuralPreview && !blockedLoss) {
        try {
            report["structural_preview"]=publishRepeatPreview(input,genuinelyOpaque,holes,report,destination,strictHash,lossPreview);
        } catch(const std::exception& e) {
            std::error_code cleanup;
            fs::remove_all(destination/"structural-preview",cleanup);
            report["structural_preview"]={{"status","preview_processing_failed"},{"reason",e.what()},
                {"strict_sha256",strictHash},{"included_in_final_composite",false}};
        }
        const auto& hypothesis=report.at("structural_preview");
        if(hypothesis.contains("files"))
            std::cout<<"Синтетический вариант по повторяющейся структуре: "
                     <<hypothesis.at("synthetic_pixels")<<" пикс. Только для проверки, не исходное покрытие.\n";
        else
            std::cout<<"Структурный предпросмотр не создан: "<<hypothesis.at("status").get<std::string>()<<"\n";
    }
#endif

    if(reviewColourStrips && !blockedLoss) {
        report["colour_strips"]=publishColourStrips(input,bgr,genuinelyOpaque,destination,strictHash,report.at("full_sphere_decision"));
        const auto& strips=report.at("colour_strips");
        if(strips.contains("optical_exterior"))
            std::cout<<"За внешней оптической кромкой всех уцелевших JPEG при рассчитанных ракурсах: "
                     <<strips.at("optical_exterior").at("guarded_samples")<<" пикс. Это не независимая проверка поз камер.\n";
        if(strips.contains("synthetic_pixels"))
            std::cout<<"Цветовой предпросмотр: дорисовано "<<strips.at("synthetic_pixels")
                     <<" пикс.; не включено из-за неподтверждённой видимости: "<<strips.at("withheld_unknown_visibility")<<".\n";
    }
    if(input.context.value("absence_scope",std::string{})=="not_certified_from_relative_pair_alone" && unlocated){
        report["message"]="Взаимный ракурс двух JPEG подтверждён только в пределах проверенной области. Полная сфера не подтверждена. Неизвестные направления — не доказательство недосъёмки; проверьте перекрытие или добавьте связующий кадр.";
        report["restoration_reasons"].push_back("relative_profile_field_not_certified_everywhere");
    }
#if defined(PANORAMA_EMBEDDED_SPHERE_LAYER) && defined(PANORAMA_LOCAL_LAMA)
    if(lossPreview)message=report.at("message").get<std::string>();
    if(lossPreview) {
        try {
            if(!neuralPredictor && !model.empty() && !blockedLoss)configureModel();
            report["loss_review"]=prepareLossReview(input,genuinelyOpaque,bgr,neuralPredictor,destination,
                                                    strictHash,modelHash,report);
        } catch(const std::exception& e) {
            std::error_code cleanup;
            fs::remove_all(destination/"loss-preview",cleanup);
            report["loss_review"]={{"status","preview_processing_failed"},{"reason",e.what()},
                {"strict_sha256",strictHash},{"synthetic_pixels",0},{"show_component",false},
                {"observed",false},{"included_in_measured_raster",false}};
        }
        const auto& loss=report.at("loss_review");
        const auto status=loss.at("status").get<std::string>();
        if(!holes.empty() && fittedFootprints && !disconnected && !inconsistentLoop && completeRig)
            appendDiagnostic("В рассчитанном поле этот участок надёжно не восстановить. Карта: result/model-gap.png.");
        if(status=="synthetic_review_only"){
            appendDiagnostic("Отдельный предпросмотр без дыр: дорисовано "+
                std::to_string(loss.at("synthetic_pixels").get<int>())+
                " пикс. Это предположение, а не наблюдение. Маска: intermediate/sphere-gap/loss-preview/synthetic-mask.png.");
        }else if(status=="insufficient_support_for_full_preview"){
            appendDiagnostic("Слишком протяжённый пропуск или недостаточная опора на его границе. "
                             "Полная дорисовка не предлагается. Сохранены снятая часть и карта пропусков.");
        }else if(status=="preview_processing_failed"){
            appendDiagnostic("Сбой построения предпросмотра. Он не означает отсутствия исходных фотографий.");
        }
        if(!input.fixture && input.context.contains("source")){
            const auto directory=fs::path(input.context.at("source").get<std::string>()).parent_path();
            const auto native=readJson(directory/"export-report.json");
            if(native.contains("spatial_camera_recovery") &&
               native.at("spatial_camera_recovery").value("method",std::string{})=="equal_area_sift"){
                const auto& recovered=native.at("spatial_camera_recovery");
                const auto refs=directory/recovered.at("cameras").get<std::string>();
                require(sha256(refs)==recovered.at("sha256").get<std::string>(),"Projection recovery camera table changed");
                appendDiagnostic("Повторная привязка вернула потерянные при первом совмещении ракурсы. "
                                 "Это был сбой первичной привязки, не отсутствие снимков.");
                report["recovered_camera_component"]=true;
            }
        }
        report["message"]=message;
    }
#endif
    jsonFile(destination/"report.json",report);
    if (!finalPending.empty()) writeReviewedLayers(finalPending,destination,input,finalLocalComposite,synthetic,report);
    std::cout << report.at("message").get<std::string>() << '\n';
    std::cout << ((disconnected || inconsistentLoop)?"Растр заполнен исходными пикселями на ":"Подтверждённое исходное покрытие: ")
              << report.at("confirmed_opaque_solid_angle_pct").get<double>()
              << ((disconnected || inconsistentLoop)?"%. Геометрия полной сферы не подтверждена.\n":"% сферы.\n");
    if (anyRejected) {
        std::cout << (boundaryRejected?
            "Полная сфера отклонена: видимая окрестность у дыры имеет сильный цветовой переход.\n":
            structureRejected?"Полная сфера отклонена: видимая кромка входит в пропуск без сопоставимых контрольных участков.\n":
            toneRejected?"Полная сфера отклонена: видимый перепад яркости не подтверждён контрольными участками.\n":
            qualityRejected?"Полная сфера отклонена: заполнение не сохранило цвет или кромки на снятых контрольных участках.\n":
            replicatesRejected?"Полная сфера отклонена: локальный контекст для проверки формы недостаточен.\n":
            "Полная сфера отклонена: крупная или плохо окружённая наблюдениями зона.\n");
    } else if (!admissible) {
        std::cout << "Полная сфера отклонена: нельзя подтвердить её по исходным пикселям.\n";
    }
    if (partialPreview)
        std::cout << "Частичный предпросмотр: partial-approximation.png. "
                     "Подходящие зоны дорисованы, остальные пропуски оставлены.\n";
    if (!reshootBands.empty()) {
        const auto& directions=reshootBands.front();
        std::cout << (fittedFootprints?"Зон вне расчётных проекций: ":"Зон без исходных наблюдений: ") << reshootSectors.size()
                  << ". Карта: certified-hole-mask.png. "
                  << (fittedFootprints?"Пояс для проверки по JPEG: ":"Приоритетный пояс для досъёмки: ");
        if (directions.at("yaw_span_deg").get<double>()==360.)
            std::cout << "весь круг по азимуту, ";
        else {
            std::cout << "yaw " << directions.at("yaw_from_deg").get<double>() << "…"
                      << directions.at("yaw_to_deg").get<double>() << "°";
            if (directions.at("yaw_interval_crosses_antimeridian").get<bool>()) std::cout << " через ±180°";
            std::cout << ", ";
        }
        std::cout << "pitch " << directions.at("pitch_from_deg").get<double>() << "…"
                  << directions.at("pitch_to_deg").get<double>() << "° (координаты развёртки).\n";
        if (reshootBands.size()>1)
            std::cout << (fittedFootprints?"Все пояса для проверки: ":"Все пояса досъёмки: ")
                      << "reshoot_direction_bands в report.json.\n";
    }
    if (report.at("physical_pole_caps").is_object()) {
        const auto& poles=report.at("physical_pole_caps").at("poles");
        if (poles.at("nadir").at("certified_no_donor_centres").get<int>()>0)
            std::cout << (fittedFootprints?"Часть области под камерой вне расчётных проекций.\n":
                "Проверенная ориентация: отсутствует часть наблюдений под камерой.\n");
        if (poles.at("zenith").at("certified_no_donor_centres").get<int>()>0)
            std::cout << (fittedFootprints?"Часть области над камерой вне расчётных проекций.\n":
                "Проверенная ориентация: отсутствует часть наблюдений над камерой.\n");
    }
}
} // namespace

missing::SphereRouteProof missing::measureSphereRoute(const std::filesystem::path& measuredComposition,
                                                      const std::filesystem::path& nativeEvidence) {
    const auto evidence=fromStaged(measuredComposition,nativeEvidence);
    const cv::Mat observed=(alphaOf(evidence.strict)==255)&(evidence.inheritedInference==0);
    return {solidAngleCoverage(observed),evidence.context.value("every_surviving_original_accounted_for",false) &&
        evidence.context.value("absence_scope",std::string{})!="not_certified_from_relative_pair_alone" &&
        cv::countNonZero(evidence.inheritedInference)==0};
}

void missing::stageSphereGap(const std::filesystem::path& measuredComposition,
                             const std::filesystem::path& nativeEvidence,
                             const std::filesystem::path& destination,
                             const std::filesystem::path& verifiedLamaModel,
                             SphereLamaMode lamaMode,const std::filesystem::path& finalExport,bool reviewColourStrips,bool opticalPreview,bool rimShape,bool lossPreview) {
    const auto pending=destination.parent_path()/(destination.filename().string()+".pending");
    require(!fs::exists(destination) && !fs::exists(pending),"Sphere stage output already exists");
    fs::path finalPending;
    if (!finalExport.empty()) {
        finalPending=finalExport.parent_path()/(finalExport.filename().string()+".pending");
        require(!fs::exists(fs::symlink_status(finalExport)) && fs::create_directory(finalPending),"Final export output already exists");
    }
    try {
        publish(fromStaged(measuredComposition,nativeEvidence),pending,verifiedLamaModel,false,lamaMode,finalPending,reviewColourStrips,opticalPreview,rimShape,lossPreview);
        fs::rename(pending,destination);
        if (!finalExport.empty()) fs::rename(finalPending,finalExport);
    } catch (...) {
        std::error_code cleanup;
        fs::remove_all(pending,cleanup);
        if (!finalPending.empty()) fs::remove_all(finalPending,cleanup);
        throw;
    }
}

#ifndef PANORAMA_EMBEDDED_SPHERE_LAYER
int main(int argc,char** argv) try {
    cv::setNumThreads(3);
    cv::setRNGSeed(0);
    const std::string_view mode=argc>1?argv[1]:"";
    if (mode=="--compare-colmap" && argc==6) return compareColmap(argv[2],argv[3],argv[4],argv[5]);
    if (mode=="--compare-measured" && argc==5) return compareMeasuredSubstitution(argv[2],argv[3],argv[4]);
    if (mode=="--audit-reference-horizon" && argc==5) return auditReferenceHorizon(argv[2],argv[3],argv[4]);
    require(argc==4 || argc==5,"usage: panorama_sphere_gap --staged STITCH_RUN NEW_OUTPUT [MODEL.onnx] | --fixture OPAQUE360 NEW_OUTPUT [MODEL.onnx]");
    if (mode=="--score" && argc==4) return evaluateSphere(argv[2],argv[3]);
    if (mode=="--score-aligned" && argc==5) return evaluateAlignedSphere(argv[2],argv[3],argv[4]);
    if (mode=="--audit-boundary" && argc==5) return auditBoundary(argv[2],argv[3],argv[4]);
    const bool localProbe=mode=="--probe-local";
    require(mode=="--staged" || mode=="--fixture" || localProbe,"Unknown sphere gap mode");
    const fs::path input=argv[2],output=argv[3],model=argc==5?fs::path(argv[4]):fs::path{};
    if (mode!="--fixture" && !fs::exists(input/"result"/"export-report.json")) {
        require(fs::is_regular_file(input/"failure.json") && fs::create_directory(output),"No measured staging result or failure record");
        const auto failure=readJson(input/"failure.json");
        const std::string message="Нет достоверного экспорта. По сохранённому отчёту причина отказа не классифицирована.";
        auto report=fs::is_regular_file(input/"sphere-gap-error.json")?readJson(input/"sphere-gap-error.json"):
            Json{{"status","refused_processing_failed"},{"message",message},{"cause",failure}};
        report["full_sphere_decision"]="refused";
        report["confirmed_opaque_solid_angle_pct"]=nullptr;
        report["reshoot_sectors"]=Json::array();
        report["automatic_verified_publication"]=false;
        jsonFile(output/"report.json",report);
        std::cout << report.at("message").get<std::string>() << '\n';
        return 0;
    }
    publish(mode=="--fixture"?controlled(input):fromStaged(input/"result",input/"logs"),output,model,localProbe);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
