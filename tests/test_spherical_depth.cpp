#include "panorama/spherical_depth_composition.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
constexpr PinholeIntrinsics k{241,201,100,100,120,100};
const RotationCamera front(k,identity_homography), back(k,{-1,0,0,0,1,0,0,0,-1});
constexpr Direction3d origin{0,0,0}, a{-.25,0,0}, b{.25,0,0};
constexpr std::size_t width = 128, mid = (width/4)*width+width/2;
void require(bool ok,const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
SceneDepthSurface layer(double z) {
    const auto &camera = z > 0 ? front : back;
    // Keep angular coverage fixed, so both planes satisfy the same native
    // facet-span budget even when one is closer to the viewer.
    const auto scale = std::abs(z)/4;
    const std::array points{Direction3d{-.7*scale,-.6*scale,z},Direction3d{.7*scale,-.6*scale,z},
                            Direction3d{-.7*scale,.6*scale,z},Direction3d{.7*scale,.6*scale,z}};
    return SceneDepthSurface(camera,camera,a,b,points,8,8);
}
RgbImage solid(std::array<std::uint8_t,3> colour) {
    RgbImage image{k.width,k.height,std::vector<std::uint8_t>(3*k.width*k.height)};
    for (std::size_t i = 0; i < image.pixels.size(); i += colour.size())
        std::copy(colour.begin(),colour.end(),image.pixels.begin()+i);
    return image;
}
std::vector<SceneDepthWitness> witnesses(const SceneDepthSurface &surface) {
    std::vector<SceneDepthWitness> out;
    for (const auto &t : surface.triangles()) {
        const auto p = surface.camera(0).original_coordinate({
            (t[0].x+t[1].x+t[2].x)/3-a.x,(t[0].y+t[1].y+t[2].y)/3-a.y,(t[0].z+t[1].z+t[2].z)/3-a.z});
        require(p.has_value(),"Analytical surface witness projects outside the source");
        out.push_back({0,*p});
    }
    return out;
}
void seam() {
    const auto near_side = layer(4), opposite = layer(-4);
    const auto first = solid({220,17,26}), second = solid({38,220,68});
    SphericalDepthCanvas canvas(width,origin);
    canvas.append(near_side,nullptr,first,first,{0,1},witnesses(near_side));
    canvas.append(opposite,nullptr,second,second,{2,3},witnesses(opposite));
    const auto r = canvas.finish();
    require(r.rgb.width == width && r.rgb.height == width/2 && r.accepted_witnesses == 4,
            "Depth render does not retain the 2:1 ray grid or its evidence");
    require(r.status[mid] == SphericalDepthPixel::corroborated && r.corroborating_sources[mid] == 3 &&
                r.rgb.pixels[3*mid] == 220,"Front surface colour did not come from the acquired sensor");
    const auto l = mid-mid%width, rr = l+width-1;
    for (const auto x : {l,rr})
        require(r.status[x] == SphericalDepthPixel::corroborated && r.corroborating_sources[x] == 12 &&
                    r.rgb.pixels[3*x+1] == 220,"The world surface stopped at the equirectangular wrap");
    require(std::all_of(r.status.begin(),r.status.begin()+width,[](auto status) {
                return status == SphericalDepthPixel::unobserved;
            }),"An unobserved pole was filled");
}
void occlusion() {
    const auto foreground = layer(2), background = layer(4);
    require(foreground.facet_count() && background.facet_count(),"Occlusion test needs two bounded surfaces");
    const auto good = solid({60,147,238});
    const auto check = [&](bool near_first) {
        SphericalDepthCanvas canvas(width,origin);
        if (near_first)
            canvas.append(foreground,nullptr,good,good,{2,3},{});
        canvas.append(background,nullptr,good,good,{0,1},witnesses(background));
        if (!near_first)
            canvas.append(foreground,nullptr,good,good,{2,3},{});
        const auto r = canvas.finish();
        require(r.status[mid] == SphericalDepthPixel::no_rgb_witness && r.owner[mid] == 255 &&
                    !r.corroborating_sources[mid] && !r.rgb.pixels[3*mid+2],
                "A farther corroborated surface coloured an unwitnessed foreground ray");
        return r;
    };
    const auto a = check(false), b = check(true);
    require(a.status == b.status && a.rgb.pixels == b.rgb.pixels,
            "Pair arrival order changed nearest-surface occlusion");
}
void colour() {
    const auto plane = layer(4);
    const auto first = solid({221,38,41}), other = solid({30,158,170});
    SphericalDepthCanvas canvas(width,origin);
    canvas.append(plane,nullptr,first,other,{0,1},witnesses(plane));
    const auto immediate = canvas.finish();
    require(immediate.status[mid] == SphericalDepthPixel::colour_disagreement &&
                immediate.owner[mid] == 255 && !immediate.rgb.pixels[3*mid],
            "Incompatible raw samples were composited anyway");
    SphericalDepthCanvas both(width,origin);
    both.append(plane,nullptr,first,first,{0,1},witnesses(plane));
    both.append(plane,nullptr,other,other,{2,3},witnesses(plane));
    const auto joined = both.finish();
    require(joined.status[mid] == SphericalDepthPixel::colour_disagreement &&
                joined.owner[mid] == 255 && !joined.corroborating_sources[mid] && !joined.rgb.pixels[3*mid],
            "Two conflicting pairs at the same surface produced an arbitrary owner");
}
} // namespace
int main(int argc,char **argv) try {
    require(argc == 2,"Supply spherical-depth case");
    const std::string_view mode(argv[1]);
    if (mode == "seam")
        seam();
    else if (mode == "occlusion")
        occlusion();
    else if (mode == "colour")
        colour();
    else
        throw std::invalid_argument("Unknown spherical-depth case");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
