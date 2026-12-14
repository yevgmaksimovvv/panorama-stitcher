#include "sphere_gap_appearance.hpp"
#include "sphere_gap_validation.hpp"
#include "opencv_inpaint.hpp"

#include <stdexcept>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace missing {

cv::Mat predictGapTexture(const cv::Mat& pixels,const cv::Mat& observed) {
    cv::Mat lab,result;
    cv::cvtColor(pixels,lab,cv::COLOR_BGR2Lab);
    preview::opencv_port::shiftMap(lab,observed,result);
    cv::cvtColor(result,result,cv::COLOR_Lab2BGR);
    return result;
}

cv::Mat predictGapContour(const cv::Mat& pixels,const cv::Mat& observed) {
    cv::Mat result;
    preview::opencv_port::inpaint(pixels,255-observed,result,3.,preview::opencv_port::INPAINT_NS);
    return result;
}

cv::Mat predictGapTextureColourFusion(const cv::Mat& pixels,const cv::Mat& observed) {
    const auto texture=predictGapTexture(pixels,observed);
    const auto smooth=predictGapContour(pixels,observed);
    cv::Mat correction,result;
    cv::subtract(smooth,texture,correction,cv::noArray(),CV_32F);
    // Keep the high frequencies from texture transfer. The signed, low-pass
    // colour correction tapers to zero at the recorded collar.
    correction.setTo(cv::Scalar::all(0),observed);
    cv::GaussianBlur(correction,correction,{},3.);
    cv::add(texture,correction,result,cv::noArray(),CV_8U);
    pixels.copyTo(result,observed);
    return result;
}

bool chooseGapFusion(const GapChart& chart,nlohmann::json& evidence) {
    const auto directions=localHoldoutDirections(chart).size();
    evidence={{"method","shiftmap"},{"rule","no_colour_or_edge_regression_in_independent_same_shape_holdouts"},
        {"independent_holdouts",directions}};
    if (directions<minimumLocalHoldoutDirections) {
        evidence["reason"]="insufficient_independent_local_context";
        return false;
    }

    evidence["shiftmap"]=probeLocalGeneralization(chart,predictGapTexture);
    evidence["texture_colour_fusion"]=probeLocalGeneralization(chart,predictGapTextureColourFusion);
    const auto& base=evidence.at("shiftmap").at("checks");
    const auto& fused=evidence.at("texture_colour_fusion").at("checks");
    bool improvesColour=false,regresses=false;
    for (std::size_t i=0;i<directions;++i) {
        const auto& a=base.at(i);
        const auto& b=fused.at(i);
        if (a.at("offset_xy")!=b.at("offset_xy") ||
            a.at("reference_edge_pixels")!=b.at("reference_edge_pixels"))
            throw std::logic_error("Appearance comparison did not use the same held-out observations");
        const auto colourBefore=a.at("mae_rgb").get<double>(),colourAfter=b.at("mae_rgb").get<double>();
        const bool worseEdges=a.at("edge_f1_2px").is_number()?
            b.at("edge_f1_2px").get<double>()<a.at("edge_f1_2px").get<double>():
            b.at("estimated_edge_pixels").get<int>()>a.at("estimated_edge_pixels").get<int>();
        improvesColour|=colourAfter<colourBefore;
        regresses|=colourAfter>colourBefore || worseEdges;
    }
    const bool choose=improvesColour && !regresses;
    evidence["method"]=choose?"texture_colour_fusion":"shiftmap";
    evidence["reason"]=choose?"improved_colour_without_local_regression":
        regresses?"local_comparison_detected_regression":"no_colour_improvement";
    return choose;
}

} // namespace missing
