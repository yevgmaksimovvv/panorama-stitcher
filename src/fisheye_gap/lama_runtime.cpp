#include "lama_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace missing {
namespace {
constexpr int side=512;
constexpr std::array<std::int64_t,4> imageShape{1,3,side,side};
constexpr std::array<std::int64_t,4> maskShape{1,1,side,side};
constexpr std::size_t plane=side*side;

Ort::SessionOptions options() {
    Ort::SessionOptions result;
    result.SetIntraOpNumThreads(3);
    result.SetInterOpNumThreads(1);
    result.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    return result;
}

bool matches(Ort::Session& session,std::size_t index,std::span<const std::int64_t> expected,bool input) {
    const auto type=input?session.GetInputTypeInfo(index):session.GetOutputTypeInfo(index);
    const auto tensor=type.GetTensorTypeAndShapeInfo();
    const auto shape=tensor.GetShape();
    return shape.size()==expected.size() && (shape[0]==1 || shape[0]<0)
        && std::equal(shape.begin()+1,shape.end(),expected.begin()+1)
        && tensor.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
}

struct LamaRuntime::Session {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"missing-sphere-lama"};
    Ort::Session model;
    std::array<std::string,2> inputs;
    std::string output;

    explicit Session(const std::filesystem::path& modelPath) : model(env,modelPath.c_str(),options()) {
        if (model.GetInputCount()!=2 || model.GetOutputCount()!=1 || !matches(model,0,imageShape,false))
            throw std::runtime_error("Unexpected big-LaMa ONNX interface");
        Ort::AllocatorWithDefaultOptions allocator;
        const auto firstImage=matches(model,0,imageShape,true);
        const std::size_t imageIndex=firstImage?0:1, maskIndex=1-imageIndex;
        if (!matches(model,imageIndex,imageShape,true) || !matches(model,maskIndex,maskShape,true))
            throw std::runtime_error("Big-LaMa expects float32 RGB and mask tensors at 512x512");
        inputs={model.GetInputNameAllocated(imageIndex,allocator).get(),model.GetInputNameAllocated(maskIndex,allocator).get()};
        output=model.GetOutputNameAllocated(0,allocator).get();
    }
};

LamaRuntime::LamaRuntime(const std::filesystem::path& model) : session_(std::make_unique<Session>(model)) {}
LamaRuntime::~LamaRuntime()=default;

cv::Mat LamaRuntime::inpaint(const cv::Mat& image,const cv::Mat& mask) const {
    if (image.type()!=CV_8UC3 || mask.type()!=CV_8UC1 || image.size()!=mask.size())
        throw std::runtime_error("Big-LaMa needs matching BGR pixels and an 8-bit hole mask");
    const cv::Mat known=mask==0;
    if (!cv::countNonZero(mask) || !cv::countNonZero(known))
        throw std::runtime_error("Big-LaMa needs both a nonempty mask and known image context");
    const double scale=double(side)/std::max(image.cols,image.rows);
    const cv::Size content(std::clamp(cvRound(image.cols*scale),1,side),std::clamp(cvRound(image.rows*scale),1,side));
    const cv::Rect tile((side-content.width)/2,(side-content.height)/2,content.width,content.height);
    cv::Mat colours, holes, observedFloat, support;
    known.convertTo(observedFloat,CV_32F,1./255.);
    cv::resize(observedFloat,support,content,0.,0.,scale<1.?cv::INTER_AREA:cv::INTER_LINEAR);
    holes=support<1.-1.e-6;
    auto strict=image.clone();
    strict.setTo(cv::Scalar::all(0),mask);
    cv::resize(strict,colours,content,0.,0.,scale<1.?cv::INTER_AREA:cv::INTER_LINEAR);
    cv::copyMakeBorder(colours,colours,tile.y,side-tile.br().y,tile.x,side-tile.br().x,cv::BORDER_REFLECT);
    cv::copyMakeBorder(holes,holes,tile.y,side-tile.br().y,tile.x,side-tile.br().x,cv::BORDER_REFLECT);

    std::vector<float> rgb(3*plane), missing(plane);
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto p=std::size_t(y)*side+x;
        const bool unknown=holes.at<std::uint8_t>(y,x)!=0;
        missing[p]=unknown?1.f:0.f;
        if (!unknown) {
            const auto v=colours.at<cv::Vec3b>(y,x);
            for (std::size_t channel=0;channel<3;++channel) rgb[channel*plane+p]=v[2-channel]/255.f;
        }
    }
    const auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::array<Ort::Value,2> values{
        Ort::Value::CreateTensor<float>(memory,rgb.data(),rgb.size(),imageShape.data(),imageShape.size()),
        Ort::Value::CreateTensor<float>(memory,missing.data(),missing.size(),maskShape.data(),maskShape.size())};
    const std::array inputs{session_->inputs[0].c_str(),session_->inputs[1].c_str()};
    const auto output=session_->output.c_str();
    const auto predictions=session_->model.Run(Ort::RunOptions{nullptr},inputs.data(),values.data(),2,&output,1);
    const auto data=predictions[0].GetTensorData<float>();
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto p=std::size_t(y)*side+x;
        auto& v=colours.at<cv::Vec3b>(y,x);
        for (std::size_t channel=0;channel<3;++channel) {
            const auto value=data[channel*plane+p];
            if (!std::isfinite(value)) throw std::runtime_error("Big-LaMa returned non-finite colour");
            v[2-channel]=cv::saturate_cast<std::uint8_t>(value);
        }
    }
    cv::Mat proposed;
    cv::resize(colours(tile),proposed,image.size(),0.,0.,cv::INTER_LINEAR);
    auto composite=image.clone();
    proposed.copyTo(composite,mask);
    return composite;
}
} // namespace missing
