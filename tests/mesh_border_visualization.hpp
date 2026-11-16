#pragma once
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/series_composition.hpp"
#include <iomanip>
#include <sstream>
namespace verification {
inline void write_mesh_border_proof(const std::filesystem::path &path,const panorama::SeriesComposition &result,
                                     std::span<const panorama::RgbImage> images) {
    using namespace panorama;using namespace detail::raster;
    if(result.forced_native_border_conflicts.empty())return;
    const auto&join=result.forced_native_border_conflicts.front();
    Canvas sheet(1230,600);sheet.rectangle(0,0,1230,66,ink);
    sheet.text(18,20,"ONE RETAINED NATIVE BORDER CONFLICT / ORIGINAL PIXELS",2,white);
    const auto panel=[&](const RgbImage&image,Point2d point,std::size_t left,std::string title) {
        const auto side=std::min<std::size_t>({64,image.width,image.height});
        const auto x0=std::clamp(std::llround(point.x)-static_cast<long long>(side/2),0LL,static_cast<long long>(image.width-side)),
                   y0=std::clamp(std::llround(point.y)-static_cast<long long>(side/2),0LL,static_cast<long long>(image.height-side));
        RgbImage crop{side,side,std::vector<std::uint8_t>(3*side*side)};
        for(std::size_t y=0;y<side;++y)for(std::size_t x=0;x<side;++x)for(unsigned c=0;c<3;++c)
            crop.pixels[3*(y*side+x)+c]=image.pixels[3*((y0+y)*image.width+x0+x)+c];
        sheet.text(left,92,title,1);sheet.fit(crop,left,116,320,320,true);
        const auto mx=std::llround(left+(point.x-x0+.5)*320/side),my=std::llround(116+(point.y-y0+.5)*320/side);
        const Colour marker{255,90,20};
        if(mx>=10 && my>=10 && mx+10<1230 && my+10<600) {
            sheet.rectangle(std::size_t(mx-8),std::size_t(my),17,2,marker);
            sheet.rectangle(std::size_t(mx),std::size_t(my-8),2,17,marker);
        }
        std::ostringstream label;label<<std::fixed<<std::setprecision(3)<<"X "<<point.x<<" / Y "<<point.y;
        sheet.text(left,452,label.str(),1);
    };
    panel(images[join.first_source],join.first_original,18,"F"+std::to_string(join.first_source)+" ORIGINAL / PIXEL CELLS");
    panel(images[join.second_source],join.second_original,422,"F"+std::to_string(join.second_source)+" ORIGINAL / PIXEL CELLS");
    panel(result.panorama,{double(join.first%result.panorama.width)+.5,double(join.first/result.panorama.width)},826,"PANORAMA REVIEW / MARKED TRANSITION");
    std::ostringstream text;text<<std::fixed<<std::setprecision(6)<<"CALIBRATED SEAM EXCESS "<<join.excess<<" / UNCHANGED LIMIT "<<SeriesCompositionConfig{}.conflict_threshold<<" / STRICT CHECK FAILS";
    sheet.text(18,500,text.str(),1);
    sheet.text(18,528,"CROPS ARE FOR DIAGNOSIS / ALL ORIGINAL DOMAINS AND THE FULL PANORAMA UNION ARE RETAINED",1);
    sheet.text(18,554,"NO PIXELS REPAINTED / THE CONFLICT IS KEPT IN THE RISK MAP AND BLOCKS STRICT PANORAMA EXPORT",1);
    sheet.save(path);
}
}
