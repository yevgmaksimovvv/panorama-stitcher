#include "fisheye_gap/rim_visibility.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    using namespace panorama;
    using namespace panorama::fisheye_cli;
    const auto check=[](bool pass){ if (!pass) throw std::runtime_error("Invalid local optical path"); };
    RgbImage img{263,179,std::vector<std::uint8_t>(263*179*3,130)};
    FisheyeApertureReview review;
    review.step=1.;
    review.aperture=CircularFisheyeAperture{{131.25,85.75},135.,74.};
    review.border_black_level=5;
    check(optical_path_field(img,review).support.empty());
    review.used_sensor_border_profile=true;
    const auto direct=optical_path_field(img,review);
    check(direct.contains({223,87}));
    check(!direct.contains({243,87}) && direct.contains({243,87},RimVisibility::Use::witness));
    check(!direct.contains({std::numeric_limits<double>::quiet_NaN(),1.}));
    check(!direct.contains({std::numeric_limits<double>::max(),1.}));
    img.pixels[(86*img.width+218)*3+2]=13;
    check(!optical_path_field(img,review).contains({223,87}));
    for (std::size_t p=0;p<img.width*img.height;p+=59)
        img.pixels[p*3+(p%3)]=10;
    for (Point2d centre:std::array<Point2d,3>{{{131.25,85.75},{130.5,89.5},{134,83}}}) {
        review.aperture->centre=centre;
        for (double step:{1.,1.5}) {
            review.step=step;
            const auto field=optical_path_field(img,review);
            for (int y=-1;y<181;++y) for (int x=-1;x<265;++x) {
                const Point2d p{x+.25,y+.75};
                const auto expected=review.aperture->observed_rim_contains_taps(img,p,step,review.border_black_level);
                check(field.contains(p,RimVisibility::Use::witness)==expected);
                check(field.contains(p)==(expected && field.bound.contains_interpolation_taps(p)));
            }
        }
    }
    review.aperture->measured_radius=100.;
    check(optical_path_field(img,review).support.empty());
    return 0;
}
