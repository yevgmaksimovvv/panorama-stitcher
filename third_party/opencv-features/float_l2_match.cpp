// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "features.hpp"

#include <cmath>
#include <limits>

namespace panorama::vendor::opencv_features {

// CPU float L2 specialization of batchDistL2_ and BatchDistInvoker,
// used by BFMatcher::knnMatchImpl with one training set, K=2 and no mask.
std::vector<std::array<Neighbour,2>> two_neighbours(const cv::Mat &queries,const cv::Mat &training)
{
    CV_Assert(queries.type()==CV_32FC1 && training.type()==CV_32FC1 &&
              queries.cols==training.cols && training.rows>=2);
    std::vector<std::array<Neighbour,2>> matches(queries.rows);
    cv::parallel_for_(cv::Range(0,queries.rows),[&](const cv::Range &range) {
        for (int i=range.start;i<range.end;++i) {
            const auto *source=queries.ptr<float>(i);
            auto &nearest=matches[i];
            nearest.fill(Neighbour{-1,std::numeric_limits<float>::max()});
            for (int j=0;j<training.rows;++j) {
                const float distance=std::sqrt(cv::normL2Sqr<float,float>(source,training.ptr<float>(j),queries.cols));
                if (distance < nearest[1].distance) {
                    int k=0;
                    if (nearest[k].distance > distance) {
                        nearest[k+1]=nearest[k];
                        --k;
                    }
                    nearest[k+1]={j,distance};
                }
            }
        }
    });
    return matches;
}
} // namespace panorama::vendor::opencv_features
