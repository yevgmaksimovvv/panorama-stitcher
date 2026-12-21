// Controlled separation of contrast, smoothing, additive noise and saturation.
#include "panorama/quality.hpp"
#include "panorama/filters.hpp"
#include "panorama/harris.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <random>
#include <vector>

using namespace panorama;
constexpr int width = 256, height = 128, pitch = 16;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size()/2] + v[(v.size()-1)/2])/2.;
}

void measure(const char *scene, double low, double high, double blur, double noise) {
    FloatImage grid(width, height);
    for (int y=0; y<height; ++y)
        for (int x=0; x<width; ++x)
            grid.at(x,y)=((x/pitch + y/pitch)%2 ? high : low);
    if (blur>0) grid=gaussian_blur(grid,blur);
    RgbImage rgb{width,height,{}};
    std::mt19937 gen(2026);
    for (double v:grid.pixels()) {
        double u=double(gen()) / gen.max();
        auto code=std::lround(255*linear_to_srgb(std::clamp(v + noise*(2*u-1),0.,1.)));
        rgb.pixels.insert(rgb.pixels.end(),3,static_cast<std::uint8_t>(code));
    }
    const auto quality=analyze_quality(rgb);
    const auto points=suppress_nonmaxima(harris_response(to_grayscale(rgb)).response).points;
    int hits=0;
    std::vector<double> distances;
    if (high>low && !points.empty())
        for (int i=1;i<16;++i)
            for (int j=1;j<8;++j) {
                double d=width+height;
                for (auto &q:points)
                    d=std::min(d,std::hypot(q.x-(i*pitch-0.5), q.y-(j*pitch-0.5)));
                distances.push_back(d);
                hits += (d<=3.);
            }
    std::vector<double> focus, contrast, rms;
    for (std::size_t k=0;k<width*height;++k) {
        if (quality.focus_valid.pixels()[k]) focus.push_back(quality.focus_response.pixels()[k]);
        contrast.push_back(quality.local_contrast.pixels()[k]);
        rms.push_back(quality.high_frequency_rms.pixels()[k]);
    }
    std::cout << scene << ',' << low << ',' << high << ',' << blur << ',' << noise << ','
              << 100.*focus.size()/(width*height) << ',' << median(contrast) << ',';
    if (!focus.empty()) std::cout << median(focus);
    std::cout << ',' << median(rms) << ',' << points.size() << ',';
    if (high>low) std::cout << hits;
    std::cout << ',';
    if (!distances.empty()) std::cout << median(distances);
    std::cout << '\n';
}
int main() {
    std::cout << std::setprecision(8)
              << "scene,low,high,sigma,amplitude,valid_pct,contrast,focus_valid_median,rms,points,hits,median_distance\n";
    measure("flat",.5,.5,0,0);
    measure("noise_only",.5,.5,0,.06);
    measure("grid",.1,.9,0,0);
    measure("blur1",.1,.9,1,0);
    measure("blur2",.1,.9,2,0);
    measure("blur3",.1,.9,3,0);
    measure("blur2_noise",.1,.9,2,.06);
    measure("faint",.49,.51,0,0);
    measure("clipped",0,1,0,0);
}
