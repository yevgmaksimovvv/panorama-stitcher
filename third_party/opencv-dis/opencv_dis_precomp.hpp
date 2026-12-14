#pragma once

#include "opencv_dis_cpu.hpp"

#include <opencv2/core/utility.hpp>
#include <opencv2/core/utils/trace.hpp>
#include <opencv2/imgproc.hpp>

// The project passes CPU Mat images. OpenCL kernels and private build
// instrumentation are not part of this source port.
#ifdef HAVE_OPENCL
#undef HAVE_OPENCL
#endif
#define CV_INSTRUMENT_REGION() CV_TRACE_FUNCTION()
