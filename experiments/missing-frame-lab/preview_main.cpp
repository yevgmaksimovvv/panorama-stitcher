#include "preview_fill.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "opencv_inpaint.hpp"

namespace {
namespace fs=std::filesystem;
using Json=nlohmann::json;
const std::array names{"boundary","contour","texture"};

void require(bool valid,std::string_view message) {
    if (!valid) throw std::runtime_error(std::string(message));
}

Json readJson(const fs::path& path) {
    std::ifstream input(path);
    return Json::parse(input);
}

void writeJson(const fs::path& path,const Json& value) {
    std::ofstream output(path);
    output << value.dump(2) << '\n';
    require(bool(output),"Cannot write JSON report");
}

cv::Mat readRaster(const fs::path& path,int mode=cv::IMREAD_UNCHANGED) {
    const auto image=cv::imread(path.string(),mode);
    require(!image.empty(),"Cannot read "+path.string());
    return image;
}

void writeRaster(const fs::path& path,const cv::Mat& image) {
    require(cv::imwrite(path.string(),image),"Cannot write "+path.string());
}

struct Input {
    fs::path strictPath;
    cv::Mat rgba,domain;
    std::optional<panorama::FisheyeSensor> lens;
    Json provenance;
};

std::optional<panorama::FisheyeSensor> readLens(cv::Size size,const Json& metadata) {
    const auto focal=metadata.value("focal_per_short_side",0.);
    if (focal<=0.) return {};
    const auto projection=metadata.at("projection").get<std::string>();
    require(projection=="equisolid" || projection=="equidistant","Unsupported lens projection");
    const auto model=projection=="equisolid"?panorama::FisheyeProjection::equisolid:
                                             panorama::FisheyeProjection::equidistant;
    return panorama::FisheyeSensor({std::size_t(size.width),std::size_t(size.height)},
        focal*std::min(size.width,size.height),model);
}

Input fromRecovery(const fs::path& run,int slot) {
    const auto report=readJson(run/"reconstruction.json");
    for (const auto& frame:report.at("frames")) {
        if (frame.at("slot")!=slot) continue;
        require(frame.contains("image"),"The recovery did not produce a target pose or raster");
        const auto strict=run/frame.at("image").get<std::string>();
        const auto rgba=readRaster(strict);
        require(rgba.type()==CV_8UC4,"Expected a strict BGRA raster");
        const auto domain=readRaster(run/report.at("target_domain_mask").get<std::string>());
        const auto support=readRaster(run/frame.at("support_count").get<std::string>());
        const auto owners=readRaster(run/frame.at("owners").get<std::string>());
        const auto uncertainty=readRaster(run/frame.at("uncertainty").get<std::string>());
        cv::Mat alpha;
        cv::extractChannel(rgba,alpha,3);
        for (const auto& mask:{support,owners,uncertainty})
            require(mask.type()==CV_8UC1 && mask.size()==rgba.size() &&
                cv::countNonZero((alpha>0)!=(mask>0))==0,"Strict coverage, RGB alpha and donor ledger disagree");
        require(cv::countNonZero(alpha)>0 && cv::countNonZero(alpha)==frame.at("photo_samples").get<int>(),
                "Strict report and decoded support disagree");
        Json excluded=Json::array();
        for (const auto& source:report.at("source_apertures"))
            if (source.at("aperture").is_null() || !source.at("supported_pose").get<bool>()) excluded.push_back(source.at("slot"));
        return {strict,rgba,domain,readLens(rgba.size(),report),
            {{"mode","recovered_camera_frame"},{"slot",slot},{"strict_pose_status",frame.at("status")},
             {"source_reconstruction",fs::absolute(run/"reconstruction.json").string()},
             {"sources_without_certified_projection",excluded},
             {"scope","no sample from certified source projections; excluded sources are not evidence of physical absence"}}};
    }
    throw std::runtime_error("No recovery report for requested slot");
}

cv::Mat flatten(const cv::Mat& rgba) {
    cv::Mat bgr,alpha;
    cv::cvtColor(rgba,bgr,cv::COLOR_BGRA2BGR);
    cv::extractChannel(rgba,alpha,3);
    for (int y=0;y<bgr.rows;++y) for (int x=0;x<bgr.cols;++x) if (!alpha.at<std::uint8_t>(y,x))
        bgr.at<cv::Vec3b>(y,x)=cv::Vec3b::all(((x/9+y/9)&1)?29:43);
    return bgr;
}

void comparison(const fs::path& path,const std::vector<std::pair<std::string_view,cv::Mat>>& panels,
                const cv::Mat& mask,bool detail) {
    cv::Rect crop({},mask.size());
    if (detail && cv::countNonZero(mask)) {
        const auto region=cv::boundingRect(mask);
        const int pad=std::max(24,std::max(region.width,region.height)/2);
        crop=(region+cv::Size(2*pad,2*pad)-cv::Point(pad,pad))&crop;
    }
    const auto scale=std::min(325./crop.width,407./crop.height);
    const int width=cvRound(scale*crop.width),height=cvRound(scale*crop.height);
    constexpr int gap=12,top=39;
    cv::Mat result(height+top+gap, int(panels.size())*(width+gap)+gap,CV_8UC3,cv::Scalar(29,25,22));
    for (std::size_t i=0;i<panels.size();++i) {
        const auto [label,pixels]=panels[i];
        const int x=gap+int(i)*(width+gap);
        cv::resize(pixels(crop),result(cv::Rect(x,top,width,height)),{width,height},0.,0.,
                   scale<1.?cv::INTER_AREA:cv::INTER_LINEAR);
        cv::putText(result,std::string(label),{x,24},cv::FONT_HERSHEY_SIMPLEX,.45,{240,230,220},1,cv::LINE_AA);
    }
    writeRaster(path,result);
}

cv::Mat evidencePicture(const cv::Mat& strict,const cv::Mat& levels,const cv::Mat& guide) {
    auto visual=flatten(strict);
    visual.setTo(cv::Scalar(142,178,224),levels==1);
    visual.setTo(cv::Scalar(57,133,226),levels==2);
    visual.setTo(cv::Scalar(83,83,205),levels==3);
    visual.setTo(cv::Scalar(176,199,70),guide>0);
    return visual;
}

Json verifyComposite(const cv::Mat& strict,const cv::Mat& output,const cv::Mat& domain,const cv::Mat& holes) {
    require(output.type()==CV_8UC4 && strict.size()==output.size(),"Invalid preview size or type");
    cv::Mat alpha;
    cv::extractChannel(output,alpha,3);
    const int transparent=cv::countNonZero((alpha==0)&domain);
    const double outside=cv::norm(strict,output,cv::NORM_INF,255-holes);
    require(transparent==0 && outside==0.,"Preview has an open hole or altered strict pixels");
    return {{"zero_alpha_inside_domain",transparent},{"outside_mask_max_rgba_difference",outside}};
}

int makePreview(const Input& input,const fs::path& output) {
    require(input.rgba.type()==CV_8UC4 && input.domain.type()==CV_8UC1 &&
        input.rgba.size()==input.domain.size(),"Expected matching RGBA image and gray domain mask");
    const auto domain=input.domain>0;
    require(cv::countNonZero(domain)>0,"Empty target domain");
    cv::Mat alpha,bgr;
    cv::extractChannel(input.rgba,alpha,3);
    cv::cvtColor(input.rgba,bgr,cv::COLOR_BGRA2BGR);
    require(cv::countNonZero((alpha>0)&(alpha<255))==0 &&
        cv::countNonZero((alpha>0)&(255-domain))==0,"Strict raster is not binary or exceeds the domain");
    const cv::Mat holes=(alpha==0)&domain;
    const cv::Mat observed=alpha>0;
    require(fs::create_directory(output),"Choose a new preview output directory");
    const auto started=std::chrono::steady_clock::now();
    const auto result=preview::fill(bgr,observed,holes,input.lens);
    const auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-started).count();
    fs::copy_file(input.strictPath,output/"strict.png");
    writeRaster(output/"target-domain.png",domain);
    writeRaster(output/"synthetic-mask.png",holes);
    writeRaster(output/"uncertainty.png",result.uncertainty);
    writeRaster(output/"contour-guide.png",result.guide);
    const std::array colours{result.boundary,result.contour,result.texture};
    Json checks=Json::object();
    std::vector<std::pair<std::string_view,cv::Mat>> panels{{"STRICT / OBSERVED",flatten(input.rgba)}};
    for (std::size_t i=0;i<names.size();++i) {
        const auto path=output/(std::string(names[i])+"-preview.png");
        cv::Mat layer;
        cv::cvtColor(colours[i],layer,cv::COLOR_BGR2BGRA);
        auto composite=input.rgba.clone();
        layer.copyTo(composite,holes);
        writeRaster(path,composite);
        checks[names[i]]=verifyComposite(input.rgba,readRaster(path),domain,holes);
        panels.emplace_back(names[i],flatten(composite));
    }
    panels.emplace_back("SYNTHETIC / DEPTH",evidencePicture(input.rgba,result.uncertainty,result.guide));
    comparison(output/"comparison.jpg",panels,holes,false);
    const int filled=cv::countNonZero(holes);
    writeJson(output/"preview.json",{{"status",!filled?"no_holes":"synthetic_preview_unverified"},
        {"input",input.provenance},{"domain_pixels",cv::countNonZero(domain)},
        {"observed_pixels",cv::countNonZero(observed)},{"synthetic_pixels",filled},
        {"synthetic_area_pct",100.*filled/cv::countNonZero(domain)},
        {"deep_inference_pixels",cv::countNonZero(result.uncertainty==3)},
        {"uncertainty_codes","0 not synthesized; 1 within 12px of observed data; 2 12–40px; 3 beyond 40px or no observed context; bands are not probabilities"},
        {"reason",!filled?"no_unobserved_pixels":cv::countNonZero(observed)?
            "colour and form inside the mask are inferred, not photographs of that area":"no recorded context, neutral placeholder only"},
        {"linked_contours",result.linkedContours},{"guide_pixels",cv::countNonZero(result.guide)},
        {"perspective_chart_count",result.tangentCharts},{"flat_chart_count",result.flatTextureCharts},
        {"shiftmap_fallback_count",result.textureFallbacks},
        {"default_visual_preview","texture-preview.png"},{"elapsed_ms",ms},{"checks",checks}});
    return 0;
}

int prepareControl(const fs::path& jpeg,const fs::path& domainPath,const fs::path& output) {
    const auto domain=readRaster(domainPath);
    require(fs::create_directory(output),"Choose a new control directory");
    cv::Mat photo;
    cv::resize(readRaster(jpeg,cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION),photo,domain.size(),0.,0.,cv::INTER_AREA);
    writeRaster(output/"heldout.png",photo);
    for (const auto* name:{"small-texture","crossing-edge","short-window-edge"}) {
        const bool small=std::string_view(name)=="small-texture";
        const bool window=std::string_view(name)=="short-window-edge";
        const cv::Point center(cvRound((small?.32:window?.29:.408)*photo.cols),
                               cvRound((small?.86:window?.452:.505)*photo.rows));
        const cv::Size radius(small?14:window?16:33,small?11:window?14:53);
        cv::Mat mask=cv::Mat::zeros(photo.size(),CV_8U), rgba,alpha;
        cv::ellipse(mask,center,radius,0.,0.,360.,255,cv::FILLED);
        require(cv::countNonZero(mask & (domain==0))==0,"Control mask leaves the declared optical aperture");
        cv::cvtColor(photo,rgba,cv::COLOR_BGR2BGRA);
        alpha=(domain>0)&~mask;
        cv::insertChannel(alpha,rgba,3);
        rgba.setTo(cv::Scalar::all(0),alpha==0);
        const auto dir=output/name;
        fs::create_directory(dir);
        writeRaster(dir/"strict.png",rgba);
        writeRaster(dir/"target-domain.png",domain);
        writeJson(dir/"test-region.json",{{"center",{center.x,center.y}},{"radii",{radius.width,radius.height}}});
    }
    return 0;
}

cv::Mat edges(const cv::Mat& image) {
    cv::Mat gray,edge;
    cv::cvtColor(image,gray,cv::COLOR_BGR2GRAY);
    cv::Canny(gray,edge,45.,120.,3,true);
    return edge;
}

int evaluate(const fs::path& truthPath,const fs::path& previewDir,
             const fs::path& extra={},const fs::path& output={},bool boundaryTrial=false,
             std::string_view extraName="LaMa",const fs::path& lamaBaseline={}) {
    auto truth=readRaster(truthPath,cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    const auto strict=readRaster(previewDir/"strict.png");
    const auto mask=readRaster(previewDir/"synthetic-mask.png");
    const auto domain=readRaster(previewDir/"target-domain.png");
    const int pixels=cv::countNonZero(mask);
    require(pixels>0 && std::abs(double(truth.cols)/truth.rows-double(strict.cols)/strict.rows)<.002,
            "Reference image or evaluation mask invalid");
    if (truth.size()!=strict.size()) cv::resize(truth,truth,strict.size(),0.,0.,cv::INTER_AREA);
    const cv::Mat truthEdges=edges(truth)&mask;
    const auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    cv::Mat truthNear;
    cv::dilate(truthEdges,truthNear,kernel);
    std::vector<std::pair<std::string_view,cv::Mat>> panels{{"WITHHELD ORIGINAL",truth},{"INPUT / MISSING",flatten(strict)}};
    Json table=Json::object();
    std::vector<std::pair<std::string_view,fs::path>> alternatives;
    if (boundaryTrial) {
        for (const auto* name:{"unguided","straight","matched-chord","hermite"})
            alternatives.emplace_back(name,extra/(std::string(name)+".png"));
        if (fs::is_regular_file(extra/"shared-quadratic.png"))
            alternatives.emplace_back("shared-quadratic",extra/"shared-quadratic.png");
    } else {
        for (const auto& name:names) alternatives.emplace_back(name,previewDir/(std::string(name)+"-preview.png"));
        if (!lamaBaseline.empty()) alternatives.emplace_back("LaMa",lamaBaseline);
        if (!extra.empty()) alternatives.emplace_back(extraName,extra);
    }
    for (const auto& [name,path]:alternatives) {
        const auto rgba=readRaster(path);
        verifyComposite(strict,rgba,domain,mask);
        cv::Mat image;
        cv::cvtColor(rgba,image,cv::COLOR_BGRA2BGR);
        const auto predicted=edges(image)&mask;
        cv::Mat predictedNear;
        cv::dilate(predicted,predictedNear,kernel);
        const int expected=cv::countNonZero(truthEdges), found=cv::countNonZero(predicted);
        const double recall=expected?double(cv::countNonZero(predictedNear&truthEdges))/expected:0.;
        const double precision=found?double(cv::countNonZero(truthNear&predicted))/found:0.;
        const auto mse=cv::norm(image,truth,cv::NORM_L2SQR,mask)/(3.*pixels);
        table[std::string(name)]={{"mae_rgb",cv::norm(image,truth,cv::NORM_L1,mask)/(3.*pixels)},
                     {"psnr_db",mse>0.?Json(10.*std::log10(255.*255./mse)):Json(nullptr)},
                     {"true_edge_pixels",expected},{"predicted_edge_pixels",found},
                     {"edge_precision_2px",precision},{"edge_recall_2px",recall},
                     {"edge_f1_2px",precision+recall>0.?2.*precision*recall/(precision+recall):0.}};
        panels.emplace_back(name,image);
    }
    if (!output.empty()) require(fs::create_directory(output),"Choose a new comparison output directory");
    const auto reportDirectory=boundaryTrial?extra:output.empty()?previewDir:output;
    comparison(reportDirectory/"heldout-comparison.jpg",panels,mask,true);
    writeJson(reportDirectory/"evaluation.json",{{"masked_pixels",pixels},{"methods",table}});
    return 0;
}

int boundaryTrial(const fs::path& previewDir,const fs::path& output) {
    const auto strict=readRaster(previewDir/"strict.png");
    const auto holes=readRaster(previewDir/"synthetic-mask.png");
    require(strict.type()==CV_8UC4 && holes.type()==CV_8U && strict.size()==holes.size(),
            "The contour trial requires the strict image and its original mask");
    cv::Mat alpha,bgr;
    cv::extractChannel(strict,alpha,3);
    cv::cvtColor(strict,bgr,cv::COLOR_BGRA2BGR);
    const cv::Mat observed=alpha==255;
    require(!cv::countNonZero(holes&observed) && cv::countNonZero(holes)>0,"Invalid contour trial mask");
    require(fs::create_directory(output),"Choose a new contour trial directory");
    const auto render=[&](const std::string& label,const cv::Mat& guided,const cv::Mat& guide) {
        const cv::Mat certifiedGuide=guide&holes;
        cv::Mat filled,packed;
        preview::opencv_port::inpaint(guided,255-(observed|certifiedGuide),filled,3.,preview::opencv_port::INPAINT_NS);
        cv::cvtColor(filled,packed,cv::COLOR_BGR2BGRA);
        auto image=strict.clone();
        packed.copyTo(image,holes);
        writeRaster(output/(label+".png"),image);
        return cv::countNonZero(certifiedGuide);
    };
    const cv::Mat noGuide=cv::Mat::zeros(holes.size(),CV_8U);
    render("unguided",bgr,noGuide);
    cv::Mat guided,guide;
    const auto linearCurves=preview::continueVisibleContours(bgr,observed,guided,guide);
    const auto linearTexels=render("straight",guided,guide);
    const auto chordCurves=preview::continueBoundaryTangents(bgr,observed,guided,guide,preview::BoundaryInterpolation::Chord);
    const auto chordTexels=render("matched-chord",guided,guide);
    const auto hermiteCurves=preview::continueBoundaryTangents(bgr,observed,guided,guide);
    const auto hermiteTexels=render("hermite",guided,guide);
    writeRaster(output/"synthetic-guide.png",guide&holes);
    const auto quadraticCurves=preview::continueBoundaryTangents(bgr,observed,guided,guide,
        preview::BoundaryInterpolation::SharedQuadratic);
    const auto quadraticTexels=render("shared-quadratic",guided,guide);
    writeRaster(output/"synthetic-guide-quadratic.png",guide&holes);
    writeJson(output/"boundary-evidence.json",{{"scope","same input, mask and inpaint; chord, Hermite and quadratic consider the same pairs"},
        {"straight_curves",linearCurves},{"straight_guide_texels",linearTexels},
        {"matched_chord_curves",chordCurves},{"matched_chord_guide_texels",chordTexels},
        {"hermite_curves",hermiteCurves},{"hermite_guide_texels",hermiteTexels},
        {"shared_quadratic_curves",quadraticCurves},{"shared_quadratic_guide_texels",quadraticTexels}});
    return 0;
}
} // namespace

int main(int argc,char** argv) try {
    cv::setNumThreads(2);
    cv::setRNGSeed(0);
    const std::string_view route=argc>1?argv[1]:"";
    if (route=="--recovered" && argc==5) return makePreview(fromRecovery(argv[2],std::stoi(argv[3])),argv[4]);
    if (route=="--fixture" && argc==5) {
        const fs::path fixture(argv[2]);
        const auto strict=fixture/"strict.png";
        const auto rgba=readRaster(strict);
        return makePreview({strict,rgba,readRaster(fixture/"target-domain.png"),
            readLens(rgba.size(),readJson(argv[3])),{{"mode","masked_control"}}},argv[4]);
    }
    if (route=="--prepare-controls" && argc==5) return prepareControl(argv[2],argv[3],argv[4]);
    if (route=="--evaluate" && argc==4) return evaluate(argv[2],argv[3]);
    if (route=="--evaluate-extra" && argc==6) return evaluate(argv[2],argv[3],argv[4],argv[5]);
    if (route=="--evaluate-external" && argc==8)
        return evaluate(argv[2],argv[3],argv[6],argv[7],false,argv[5],argv[4]);
    if (route=="--boundary-derivatives" && argc==4) return boundaryTrial(argv[2],argv[3]);
    if (route=="--evaluate-boundary-derivatives" && argc==5) return evaluate(argv[2],argv[3],argv[4],{},true);
    throw std::runtime_error("usage: missing_frame_preview --recovered RUN SLOT OUTPUT | --prepare-controls JPEG DOMAIN FIXTURE | --fixture FIXTURE_CASE LENS_JSON OUTPUT | --evaluate HELDOUT PREVIEW");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
