#include "panorama/spherical_direction_layer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
constexpr PinholeIntrinsics k{241,201,100,100,120,100};
const RotationCamera front(k,identity_homography), back(k,{-1,0,0,0,1,0,0,0,-1});
constexpr std::size_t width = 128, height = width/2, mid = (height/2)*width+width/2;
void require(bool ok,const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
RgbImage texture(double level) {
    RgbImage image{k.width,k.height,std::vector<std::uint8_t>(3*k.width*k.height)};
    for (std::size_t y = 0; y < k.height; ++y)
        for (std::size_t x = 0; x < k.width; ++x) {
            const double v = level+.20*std::sin(.37*x-.52*y)+.11*std::cos(.19*x+.44*y)+.07*std::sin(.07*x*y);
            const auto c = std::uint8_t(std::lround(255*std::clamp(v,0.,1.)));
            std::fill_n(image.pixels.data()+3*(y*k.width+x),3,c);
        }
    return image;
}
NativeImageGeometryConfig config() {
    NativeImageGeometryConfig c;
    c.sampling = NativePatchSampling::common_footprint;
    c.descriptor = NativePatchDescriptor::gaussian_grid;
    return c;
}
SphericalDepthResult baseline() {
    const auto n = width*height;
    SphericalDepthResult result{{width,height,std::vector<std::uint8_t>(3*n)},
        std::vector<SphericalDepthPixel>(n,SphericalDepthPixel::unobserved),
        std::vector<std::uint8_t>(n,255),std::vector<std::uint16_t>(n),{},0};
    result.status[mid] = SphericalDepthPixel::corroborated;
    result.owner[mid] = 2;
    result.corroborating_sources[mid] = 12;
    result.rgb.pixels[3*mid] = 219;
    result.samples.push_back({mid,{120,100},{119,101},3});
    result.status[mid+1] = SphericalDepthPixel::no_rgb_witness;
    result.status[mid+width] = SphericalDepthPixel::reciprocal_not_proved;
    return result;
}
void protected_depth() {
    const auto image = texture(.5);
    SphericalDirectionLayer layer(baseline());
    const auto pair = layer.append(image,image,front,front,{0,1},identity_homography,config());
    const auto output = std::move(layer).finish();
    require(pair.confirmed > 0 && std::ranges::count(output.sample_kind,2) > 0,"No original direction passed on exact identity");
    require(output.sample_kind[mid] == 1 && output.image.rgb.pixels[3*mid] == 219 &&
                output.image.owner[mid] == 2 && output.image.corroborating_sources[mid] == 12,
            "Directional completion overwrote a confirmed near surface");
    require(output.sample_kind[mid+1] == 0 && output.image.status[mid+1] == SphericalDepthPixel::no_rgb_witness &&
                output.sample_kind[mid+width] == 0 &&
                output.image.status[mid+width] == SphericalDepthPixel::reciprocal_not_proved,
            "Directional completion coloured a modelled but unsupported near surface");
    for (const auto &row : pair.audit)
        if (row.confirmed)
            require(row.rgb.match_valid && row.rgb.symmetric_drift <= config().maximum_p95_drift,
                    "Directional renderer bypassed the original RGB match");
}
void colour() {
    const auto first = texture(.39), other = texture(.66);
    SphericalDirectionLayer layer(baseline());
    const auto a = layer.append(first,first,front,front,{0,1},identity_homography,config());
    const auto b = layer.append(other,other,front,front,{4,5},identity_homography,config());
    const auto result = std::move(layer).finish();
    require(a.confirmed && b.confirmed && result.direction_conflicts > 0,
            "Two conflicting angular RGB observations selected an arbitrary colour");
    for (std::size_t i = 0; i < result.image.status.size(); ++i)
        if (result.image.status[i] == SphericalDepthPixel::colour_disagreement)
            require(!result.sample_kind[i] && !result.image.corroborating_sources[i] &&
                        result.image.owner[i] == 255 && !result.image.rgb.pixels[3*i],
                    "Conflicting direction retained a visible RGB owner");
}
void wrap() {
    const auto image = texture(.5);
    SphericalDirectionLayer layer(baseline());
    const auto a = layer.append(image,image,back,back,{0,1},identity_homography,config());
    require(a.confirmed && std::ranges::any_of(a.audit,[](const auto &r) { return r.pixel%width == 0 && r.confirmed; }) &&
                std::ranges::any_of(a.audit,[](const auto &r) { return r.pixel%width == width-1 && r.confirmed; }),
            "Fixed angular lattice dropped one edge of the periodic cut");
}
void context() {
    constexpr auto pixel = mid+3;
    const auto d = equirectangular_direction({double(pixel%width),double(pixel/width)},width,height);
    const auto centre = front.original_coordinate(d);
    require(centre.has_value(),"Native context control has no sensor centre");
    auto image = texture(.51);
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < image.width; ++x)
            if (std::abs(double(x)-centre->x) <= 8 && std::abs(double(y)-centre->y) <= 8)
                std::fill_n(image.pixels.data()+3*(y*image.width+x),3,134);
    auto moved = image;
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 3; x < image.width; ++x)
            std::copy_n(image.pixels.data()+3*(y*image.width+x-3),3,
                        moved.pixels.data()+3*(y*image.width+x));
    const auto check = [&](const RgbImage &target,bool correct) {
        auto depth = baseline();
        std::ranges::fill(depth.status,SphericalDepthPixel::no_rgb_witness);
        depth.samples.clear();
        depth.status[pixel] = SphericalDepthPixel::unobserved;
        SphericalDirectionLayer layer(std::move(depth));
        const auto pair = layer.append(image,target,front,front,{0,1},identity_homography,config(),true);
        require(pair.audit.size() == 1 && pair.context_patch_radius == 10 &&
                    pair.audit.front().fine_status == "source_low_texture",
                "Fine-scale texture failure did not open exactly one wider observation");
        const auto &row = pair.audit.front();
        require(row.confirmed == correct && row.rgb.match_valid &&
                    (row.rgb.symmetric_drift <= config().maximum_p95_drift) == correct,
                "Wider native patch bypassed the unchanged pixel error gate or failed to recover exact geometry");
        const auto output = std::move(layer).finish();
        require(std::ranges::count(output.sample_kind,2) == int(correct),
                "Wider context coloured an unverified direction or its neighbours");
    };
    check(image,true);
    check(moved,false);
}
} // namespace
int main(int argc,char **argv) try {
    require(argc == 2,"Supply a spherical direction test");
    const std::string_view mode(argv[1]);
    if (mode == "protected_depth")
        protected_depth();
    else if (mode == "colour")
        colour();
    else if (mode == "wrap")
        wrap();
    else if (mode == "context")
        context();
    else
        throw std::invalid_argument("Unknown spherical direction test");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
