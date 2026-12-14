#pragma once

#include <opencv2/video/tracking.hpp>

namespace cv {

Ptr<DISOpticalFlow> createPanoramaDisCpu(int preset);
Ptr<VariationalRefinement> createPanoramaVariationalRefinementCpu();

}
