#include "panorama/detail/native_search_domain.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/harris.hpp"
#include "panorama/native_footprint.hpp"
#include "panorama/native_image_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace panorama;
namespace {
void require(bool v,const char*m){if(!v)throw std::runtime_error(m);}
RgbImage texture(std::size_t w=96,std::size_t h=96) {
    RgbImage image{w,h,std::vector<std::uint8_t>(3*w*h)};std::uint64_t state=0xa71c5e239ULL;
    for(auto &v:image.pixels){state^=state<<13;state^=state>>7;state^=state<<17;v=std::uint8_t(24+state%208);}
    return image;
}
NativeImageGeometryConfig config(NativeSearchSupport policy) {
    NativeImageGeometryConfig c;c.sampling=NativePatchSampling::common_footprint;
    c.descriptor=NativePatchDescriptor::gaussian_grid;c.search_support=policy;return c;
}
void bounds() {
    const std::array<Point2d,2> points{{{3,4},{18,19}}};
    const auto d=detail::native_acquired_translation_domain(points,21,23,4);
    require(d.left==-3&&d.right==2&&d.top==-4&&d.bottom==3&&d.acquisition_sides==15,
        "Acquired search domain differs from independent inequalities for all sample centres");
    const auto axis=detail::native_translation_axis(-.02,.08,4,true,true);
    require(axis.front()==-.02&&axis.back()==.08&&std::find(axis.begin(),axis.end(),0)!=axis.end()&&axis.size()>=5,
        "Sub-quarter-pixel observed interval lost its limits/interior seeds");
    std::vector<double> values;for(double y:{-.1,0.,.1})for(auto x:axis)values.push_back((x-.04)*(x-.04)+y*y);
    const auto minima=detail::native_rectangular_minimum_indices(values,axis.size(),3);
    require(minima.size()==1&&axis[minima[0]%axis.size()]==.04&&minima[0]/axis.size()==1,
        "Constrained correlation lattice missed an interior sub-quarter-pixel basin");
    auto mirrored=points;for(auto&p:mirrored)p.x=20-p.x;
    const auto m=detail::native_acquired_translation_domain(mirrored,21,23,4);
    require(m.left==-d.right&&m.right==-d.left,"Acquired search limits break horizontal reflection");
    const auto kernel=make_native_footprints({1,0,0,1}).source;
    FloatImage plane(64,64);for(std::size_t y=0;y<64;++y)for(std::size_t x=0;x<64;++x)plane.at(x,y)=float(.1+.003*x+.004*y);
    const auto exact=filter_native_region(plane,kernel,{10,10},{62,62});
    require(exact.region&&exact.region->image.width()==53&&exact.region->image.height()==53,
        "An exactly observed last filtered centre demanded an unused outside integer neighbour");
    require(!filter_native_region(plane,kernel,{10,10},{62.0001,62}).region,
        "A fractional outside filter tap was padded or discarded");
}
void interior() {
    const auto source=texture();auto target=source;
    for(std::size_t y=0;y<source.height;++y)for(std::size_t x=0;x<source.width;++x)for(unsigned c=0;c<3;++c)
        target.pixels[3*(y*source.width+x)+c]=source.pixels[3*(y*source.width+(x+source.width-1)%source.width)+c];
    const std::array<Point2d,1> p{{{32,32}}};
    const auto full=measure_native_pair_points(source,target,identity_homography,p,config(NativeSearchSupport::full_window));
    const auto observed=measure_native_pair_points(source,target,identity_homography,p,config(NativeSearchSupport::acquired_translations));
    const auto &a=full[0],&b=observed[0];
    require(a.match_valid&&b.match_valid&&a.source_stddev==b.source_stddev&&a.corner_fraction==b.corner_fraction&&
        a.predicted_distance==b.predicted_distance&&a.best_distance==b.best_distance&&a.backward_distance==b.backward_distance&&
        a.matched.x==b.matched.x&&a.matched.y==b.matched.y&&a.roundtrip==b.roundtrip&&a.status==b.status,
        "Fully observed interior search changed existing patch costs/results");
    require(std::hypot(b.matched.x-33,b.matched.y-32)<1e-7,"Known acquired interior translation was not recovered");
}
void border() {
    const auto image=texture();const std::array<Point2d,4> p{{{10,32},{85,32},{32,10},{32,85}}};
    const auto full=measure_native_pair_points(image,image,identity_homography,p,config(NativeSearchSupport::full_window));
    const auto observed=measure_native_pair_points(image,image,identity_homography,p,config(NativeSearchSupport::acquired_translations));
    for(std::size_t i=0;i<p.size();++i) {
        require(!full[i].eligible&&observed[i].eligible&&observed[i].match_valid,
            "Correct complete border descriptor was lost solely because unavailable search translations exist");
        require(observed[i].forward_search_domain&&observed[i].forward_search_domain->acquisition_sides&&
            std::hypot(observed[i].matched.x-p[i].x,observed[i].matched.y-p[i].y)<1e-7,
            "Acquired border match lost its geometry domain or known identity position");
    }
    // The nominal reverse lattice is inside the raw sensor, but its filter
    // halo extends below x=0. The actual match lies inside a strictly
    // positive interval of complete reciprocal translations.
    auto shifted = identity_homography;
    shifted[2] = 1.5;
    const std::array<Point2d, 1> near_left{{{10,32}}};
    const auto recovered = measure_native_pair_points(image, image, shifted, near_left,
        config(NativeSearchSupport::acquired_translations)).front();
    require(recovered.match_valid && recovered.backward_search_domain &&
                recovered.backward_search_domain->left > 0 &&
                std::hypot(recovered.matched.x - 10, recovered.matched.y - 32) < 1e-7 &&
                recovered.roundtrip < 1e-7,
            "A complete reverse patch was lost solely because zero shift had no acquired filter halo");
}
void boundary_and_mismatch() {
    const auto source=texture(64,64);RgbImage cropped{42,64,std::vector<std::uint8_t>(42*64*3)};
    for(std::size_t y=0;y<64;++y)for(std::size_t x=0;x<42;++x)for(unsigned c=0;c<3;++c)
        cropped.pixels[3*(y*42+x)+c]=source.pixels[3*(y*64+x)+c];
    const std::array<Point2d,1> p{{{32,32}}};const auto c=config(NativeSearchSupport::acquired_translations);
    const auto edge=measure_native_pair_points(source,cropped,identity_homography,p,c)[0];
    require(edge.eligible&&!edge.match_valid&&edge.best_distance<1e-7&&edge.status=="native_acquired_search_boundary"&&
        edge.forward_search_domain&&(edge.forward_search_domain->acquisition_sides&2),
        "Minimum on the acquisition boundary was silently accepted as confirmed geometry");
    std::fill(cropped.pixels.begin(),cropped.pixels.end(),std::uint8_t(100));
    const auto mismatch=measure_native_pair_points(source,cropped,identity_homography,p,c)[0];
    require(mismatch.eligible&&!mismatch.match_valid&&mismatch.status=="patch_mismatch_or_low_target_texture",
        "Observed low-texture mismatch was hidden as an unavailable border");
}
void tiled_harris() {
    auto rgb = texture(1133, 1073);
    // A weakly textured quadrant catches per-tile peak normalization.
    for (std::size_t y = 0; y < rgb.height / 2; ++y)
        for (std::size_t x = 0; x < rgb.width / 2; ++x)
            for (std::size_t channel = 0; channel < 3; ++channel) {
                auto &v = rgb.pixels[3 * (y * rgb.width + x) + channel];
                v = std::uint8_t(124 + v / 32);
            }
    auto c = config(NativeSearchSupport::acquired_translations);
    for (auto channel : {std::optional<std::size_t>{}, std::optional<std::size_t>{1}}) {
        c.channel = channel;
        FloatImage gray(rgb.width, rgb.height);
        if (channel) {
            for (std::size_t p = 0; p < gray.pixels().size(); ++p)
                gray.pixels()[p] = float(srgb_to_linear(rgb.pixels[3 * p + *channel] / 255.));
        } else {
            gray = to_grayscale(rgb);
        }
        const auto maps = harris_response(gray);
        for (auto placement : {NativeQueryPlacement::source_harris, NativeQueryPlacement::source_harris_positive}) {
            c.query_placement = placement;
            NmsConfig nms;
            if (placement == NativeQueryPlacement::source_harris_positive)
                nms.relative_threshold = 0;
            nms.border = std::max(nms.border, harris_support_border({}));
            const auto maxima = suppress_nonmaxima(maps.response, nms);
            std::vector<std::optional<Keypoint>> expected(c.columns * c.rows);
            for (std::size_t y = 0; y < rgb.height; ++y)
                for (std::size_t x = 0; x < rgb.width; ++x) {
                    if (!maxima.local_maxima.at(x, y))
                        continue;
                    const auto cell = y * c.rows / rgb.height * c.columns + x * c.columns / rgb.width;
                    const auto value = maps.response.at(x, y);
                    if (!expected[cell] || value > expected[cell]->response)
                        expected[cell] = Keypoint{x, y, value};
                }
            const auto actual = detail::native_harris_queries(rgb, c);
            for (std::size_t i = 0; i < actual.size(); ++i)
                require(bool(actual[i]) == bool(expected[i]) &&
                            (!actual[i] || (actual[i]->x == expected[i]->x && actual[i]->y == expected[i]->y)),
                        "Tiled Harris changed full-frame audit point selection");
        }
    }
}
}
int main(int argc,char**argv){try{
    require(argc==2,"Supply acquired-search test case");const std::string_view name=argv[1];
    if(name=="bounds")bounds();else if(name=="interior")interior();else if(name=="border")border();
    else if(name=="boundary")boundary_and_mismatch();else if(name=="tiled_harris")tiled_harris();
    else throw std::invalid_argument("Unknown acquired-search case");
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
