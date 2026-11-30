/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                          License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "seam_pair.hpp"
#include "gcgraph.hpp"
#include <cmath>

namespace panorama::vendor::opencv_seams {

cv::Mat propose_colour_seam(const cv::Mat &original,const cv::Mat &donor,
                            const cv::Mat &original_support,const cv::Mat &donor_support) {
    CV_Assert(original.type()==CV_8UC3 && donor.type()==CV_8UC3 &&
              original_support.type()==CV_8UC1 && donor_support.type()==CV_8UC1 &&
              original.size()==donor.size() && original.size()==original_support.size() &&
              original.size()==donor_support.size() && !original.empty() && original.total()<=1'000'000);
    // Adapted from GraphCutSeamFinder::Impl::findInPair and setGraphWeightsColor
    // in OpenCV 4.12.0. The aligned inputs share the same origin and extent.
    constexpr int gap=10;
    constexpr float terminal_cost=10000.f,bad_region_penalty=1000.f,weight_epsilon=1.f;
    cv::Mat img1,img2,mask1,mask2;
    original.convertTo(img1,CV_32FC3);
    donor.convertTo(img2,CV_32FC3);
    cv::copyMakeBorder(img1,img1,gap,gap,gap,gap,cv::BORDER_CONSTANT);
    cv::copyMakeBorder(img2,img2,gap,gap,gap,gap,cv::BORDER_CONSTANT);
    cv::copyMakeBorder(original_support,mask1,gap,gap,gap,gap,cv::BORDER_CONSTANT);
    cv::copyMakeBorder(donor_support,mask2,gap,gap,gap,gap,cv::BORDER_CONSTANT);
    const auto width=img1.cols,height=img1.rows;
    cv::detail::GCGraph<float> graph(width*height,(height-1)*width+(width-1)*height);
    for (int y=0;y<height;++y)
        for (int x=0;x<width;++x) {
            const int node=graph.addVtx();
            graph.addTermWeights(node,mask1.at<std::uint8_t>(y,x) ? terminal_cost : 0.f,
                                mask2.at<std::uint8_t>(y,x) ? terminal_cost : 0.f);
        }
    const auto mismatch=[&](cv::Point p) {
        const auto delta=img1.at<cv::Vec3f>(p)-img2.at<cv::Vec3f>(p);
        return delta.dot(delta);
    };
    const auto incomplete=[&](cv::Point p) {
        return !mask1.at<std::uint8_t>(p) || !mask2.at<std::uint8_t>(p);
    };
    for (int y=0;y<height;++y)
        for (int x=0;x<width;++x) {
            const cv::Point p(x,y);
            for(const auto step:{cv::Point(1,0),cv::Point(0,1)}) {
                const auto q=p+step;
                if (q.x>=width || q.y>=height)
                    continue;
                float weight=mismatch(p)+mismatch(q)+weight_epsilon;
                if (incomplete(p) || incomplete(q))
                    weight+=bad_region_penalty;
                graph.addEdges(y*width+x,q.y*width+q.x,weight,weight);
            }
        }
    graph.maxFlow();
    cv::Mat owner(original.size(),CV_8UC1,cv::Scalar(0));
    for(int y=0;y<original.rows;++y)
        for(int x=0;x<original.cols;++x)
            if (donor_support.at<std::uint8_t>(y,x) &&
                (!original_support.at<std::uint8_t>(y,x) || !graph.inSourceSegment((y+gap)*width+x+gap)))
                owner.at<std::uint8_t>(y,x)=255;
    return owner;
}

} // namespace panorama::vendor::opencv_seams
