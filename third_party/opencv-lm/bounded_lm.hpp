#pragma once

#include <opencv2/calib3d.hpp>

namespace panorama::vendor::opencv_lm {

struct SolveResult {
    int iterations = 0;
    int rejectedDomainSteps = 0;
    bool converged = false;
};

// A failed residual-only evaluation means the proposed optical model is
// outside its physical domain. The starting point and all accepted states
// must provide finite residuals and a Jacobian.
SolveResult retryBounded(const cv::LMSolver::Callback &objective, cv::Mat &parameters, int maxIterations,
                         double epsilon);

} // namespace panorama::vendor::opencv_lm
