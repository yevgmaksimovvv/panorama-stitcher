#include "panorama/area_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
using code=std::uint8_t;
constexpr std::array<code,8> base{255,0,0,128, 0,0,255,128};
constexpr std::array<code,32> fine{
    255,0,0,255, 0,255,0,0, 0,255,0,0, 0,0,255,255,
    255,0,0,255, 0,255,0,0, 0,255,0,0, 0,0,255,255};
const std::array detail{AreaViewTile{0,1,2,fine}};

void require(bool condition,const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void magnified() {
    const auto view=render_area_view(2,1,base,detail,{4,2,.5,0,2});
    require(view.coverage==std::vector<double>{1,0,0,1,1,0,0,1},
            "Zoom did not place the two captured pieces in their native subcells");
    const std::vector<code> expected{255,0,0, 0,0,0, 0,0,0, 0,0,255,
                                    255,0,0, 0,0,0, 0,0,0, 0,0,255};
    require(view.rgb.pixels==expected,"An unobserved part of the tile donated colour");
}

void coverage() {
    const auto native=render_area_view(2,1,base,detail,{2,1,.5,0,1});
    require(native.coverage==std::vector<double>{128./255,128./255} &&
                native.rgb.pixels==std::vector<code>{255,0,0,0,0,255},
            "A full parent pixel lost its original encoded area or colour");
    const auto zoomed_out=render_area_view(2,1,base,detail,{1,1,.5,0,.5});
    require(std::abs(zoomed_out.coverage.front()-64./255)<1e-12 &&
                zoomed_out.rgb.pixels==std::vector<code>{188,0,188},
            "Viewport area integration tinted transparent regions or changed opacity");
    const auto cropped=render_area_view(2,1,base,detail,{1,1,.25,0,2});
    require(cropped.coverage.front()==0,"An unobserved area in a fractional viewport was filled");
}

void overlapping() {
    const std::array<code,16> coarse{};
    const std::array<code,32> low{};
    std::array<code,128> high{};
    for (std::size_t p=0;p<16;++p) {
        high[4*p]=255;
        high[4*p+3]=255;
    }
    const std::array tiles{AreaViewTile{0,1,2,low},AreaViewTile{0,2,4,high}};
    const auto view=render_area_view(2,2,coarse,tiles,{1,1,0,0,2});
    require(view.coverage.front()==1 && view.rgb.pixels==std::vector<code>{255,0,0},
            "A coarser overlapping tile displaced a more detailed original");
}

void invalid() {
    const std::array<code,16> image{};
    const std::array<code,32> blank{};
    const auto rejects=[&](auto tiles,double zoom) {
        try {
            (void)render_area_view(2,2,image,tiles,{1,1,0,0,zoom});
            return false;
        } catch (const std::invalid_argument &) {
            return true;
        }
    };
    require(rejects(std::array{AreaViewTile{1,2,2,fine}},2),
            "An invalid tile spanning the end of one row was accepted");
    require(rejects(std::array{AreaViewTile{0,1,2,std::span(fine).first(31)}},2),
            "A truncated detail tile was accepted");
    require(rejects(std::array{AreaViewTile{0,1,2,fine},AreaViewTile{0,2,2,blank}},2),
            "Conflicting details at one resolution were accepted");
    require(rejects(std::array<AreaViewTile,0>{},-2),"A negative viewport zoom was accepted");
}
} // namespace

int main(int argc,char **argv) try {
    if (argc!=2)
        return 2;
    const std::string_view test(argv[1]);
    if (test=="magnified")
        magnified();
    else if (test=="coverage")
        coverage();
    else if (test=="overlapping")
        overlapping();
    else if (test=="invalid")
        invalid();
    else
        return 2;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
