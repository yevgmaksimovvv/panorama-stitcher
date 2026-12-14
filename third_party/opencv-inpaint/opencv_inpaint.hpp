#pragma once

#include <opencv2/core.hpp>

namespace preview::opencv_port {

enum { INPAINT_NS=0, INPAINT_TELEA=1 };
void inpaint(cv::InputArray src,cv::InputArray holes,cv::OutputArray dst,double radius,int flags);
void shiftMap(const cv::Mat& perceptualSrc,const cv::Mat& observed,cv::Mat& dst);

} // namespace preview::opencv_port
