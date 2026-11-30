#include "panorama/area_view.hpp"
#include "panorama/codecs.hpp"
#include "panorama/spherical_view.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <stb_image.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {
namespace fs=std::filesystem;
double number(std::string_view value,const char *invalid) {
    const auto text=std::string(value);
    std::size_t used=0;
    const auto parsed=std::stod(text,&used);
    if (used!=text.size() || !std::isfinite(parsed))
        throw std::invalid_argument(invalid);
    return parsed;
}
double angle(std::string_view text) {
    return number(text,"Expected a finite angle in degrees")*(std::numbers::pi/180.);
}
std::size_t integer(std::string_view text) {
    std::size_t value=0;
    const auto result=std::from_chars(text.data(),text.data()+text.size(),value);
    if (result.ec!=std::errc{} || result.ptr!=text.end())
        throw std::invalid_argument("Expected an unsigned integer");
    return value;
}
struct Raster {
    std::size_t width,height;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels;
    std::span<const std::uint8_t> rgba() const {return {pixels.get(),4*width*height};}
};
bool valid_raster(int w,int h,std::size_t limit,bool spherical) {
    return h>0 && w>0 && std::size_t(w)<=limit/std::size_t(h) &&
        (!spherical || (h>=2 && w%2==0 && w/2==h));
}
Raster read_raster(const fs::path &path,std::size_t limit,bool spherical=false) {
    int w=0,h=0,channels=0;
    const auto name=path.string();
    if (!stbi_info(name.c_str(),&w,&h,&channels) || !valid_raster(w,h,limit,spherical))
        throw std::invalid_argument(spherical ? "Expected a readable 2:1 panorama within the image size limit"
                                              : "Expected a readable area raster within the image size limit");
    const auto width=w,height=h;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(stbi_load(name.c_str(),&w,&h,&channels,4),stbi_image_free);
    if (!pixels || width!=w || height!=h)
        throw std::runtime_error("Could not decode the panorama");
    return {std::size_t(w),std::size_t(h),std::move(pixels)};
}

Raster decode_bound_raster(std::span<const std::uint8_t> encoded,std::size_t limit,bool spherical) {
    if (encoded.empty() || encoded.size()>std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid encoded spherical asset size");
    const auto bytes=static_cast<int>(encoded.size());
    int w=0,h=0,channels=0;
    if (!stbi_info_from_memory(encoded.data(),bytes,&w,&h,&channels) || !valid_raster(w,h,limit,spherical))
        throw std::invalid_argument("Invalid raster in verified spherical result");
    const auto width=w,height=h;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(encoded.data(),bytes,&w,&h,&channels,4),stbi_image_free);
    if (!pixels || width!=w || height!=h)
        throw std::runtime_error("Could not decode the verified spherical result");
    return {std::size_t(w),std::size_t(h),std::move(pixels)};
}

std::vector<std::string_view> columns(std::string_view row) {
    std::vector<std::string_view> values;
    for (;;) {
        const auto separator=row.find(',');
        values.push_back(row.substr(0,separator));
        if (separator==std::string_view::npos)
            return values;
        row.remove_prefix(separator+1);
    }
}

struct Details {
    std::vector<Raster> images;
    std::vector<panorama::AreaViewTile> tiles;
};
Details load_details(const fs::path &root,const Raster &base) {
    const auto index=root/"area-detail-tiles.csv";
    Details result;
    if (!fs::exists(index))
        return result;
    if (!fs::is_regular_file(index) || fs::file_size(index)>1'000'000)
        throw std::invalid_argument("Invalid area detail index");
    std::ifstream input(index);
    std::string line;
    const auto next=[&] {
        if (!std::getline(input,line))
            return false;
        if (line.ends_with('\r'))
            line.pop_back();
        return true;
    };
    if (!next() || line!="first,second,source,scale,common_face_length,paired_cells,alpha_replay_error,rgb_replay_error,image")
        throw std::invalid_argument("Unrecognized area detail index");
    std::size_t left=256*1024; // The area renderer's total detail-pixel budget.
    while (next()) {
        const auto fields=columns(line);
        if (fields.size()!=9)
            throw std::invalid_argument("Invalid area detail row");
        const auto first=integer(fields[0]),second=integer(fields[1]),scale=integer(fields[3]);
        if (first>=base.width*base.height || second>=base.width*base.height || !scale || scale>128 ||
            (scale&(scale-1)) || 2*scale*scale>left)
            throw std::invalid_argument("Invalid area detail bounds");
        const bool horizontal=second==first+1 && first/base.width==second/base.width;
        if (!horizontal && second!=first+base.width)
            throw std::invalid_argument("Invalid area detail geometry");
        const auto expected="area-detail-"+std::to_string(first)+"-"+std::to_string(second)+".png";
        if (fields[8]!=expected)
            throw std::invalid_argument("Invalid area detail filename");
        auto image=read_raster(root/expected,2*scale*scale);
        if (image.width!=(horizontal ? 2*scale:scale) || image.height!=(horizontal ? scale:2*scale))
            throw std::invalid_argument("Area detail dimensions do not match its two parent cells");
        result.images.push_back(std::move(image));
        result.tiles.push_back({first,second,scale,result.images.back().rgba()});
        left-=2*scale*scale;
    }
    if (input.bad())
        throw std::runtime_error("Could not read the area detail index");
    return result;
}

void render_planar(int argc,char **argv) {
    if (argc!=7 && argc!=9)
        throw std::invalid_argument("Usage: panorama_view --area REVIEW_DIR OUTPUT.png CENTRE_X CENTRE_Y ZOOM [WIDTH HEIGHT]");
    const fs::path input(argv[2]),output(argv[3]);
    if (fs::exists(output))
        throw std::invalid_argument("Planar view output already exists");
    panorama::AreaViewConfig config;
    config.centre_x=number(argv[4],"Expected a finite horizontal centre coordinate");
    config.centre_y=number(argv[5],"Expected a finite vertical centre coordinate");
    config.zoom=number(argv[6],"Expected a finite zoom factor");
    if (argc==9) {
        config.width=integer(argv[7]);
        config.height=integer(argv[8]);
    }
    const auto raster=read_raster(input/"review-covered.png",panorama::maximum_original_image_pixels);
    const auto details=load_details(input,raster);
    const auto view=panorama::render_area_view(raster.width,raster.height,raster.rgba(),details.tiles,config);
    panorama::write_fractional_coverage_png(output,view.rgb,view.coverage);
}

std::vector<std::uint8_t> mask_coverage(const Raster &mask,const Raster &source) {
    const auto area=source.width*source.height;
    if (mask.width!=source.width || mask.height!=source.height)
        throw std::invalid_argument("Provenance mask dimensions must match the spherical image");
    const auto rgba=mask.rgba();
    std::vector<std::uint8_t> result(area);
    for (std::size_t i=0;i<area;++i) {
        const auto p=4*i;
        if (rgba[p]!=rgba[p+1] || rgba[p]!=rgba[p+2] || rgba[p+3]!=255)
            throw std::invalid_argument("Expected an opaque grayscale provenance mask");
        result[i]=rgba[p];
    }
    return result;
}

void write_provenance_view(const fs::path &folder,const panorama::SphericalView &view) {
    const auto write_mask=[&](const fs::path &name,std::span<const double> coverage) {
        panorama::RgbImage mask{view.rgb.width,view.rgb.height,std::vector<std::uint8_t>(3*coverage.size())};
        for (std::size_t p=0;p<coverage.size();++p) {
            const auto code=std::uint8_t(std::lround(255*coverage[p]));
            std::fill_n(mask.pixels.begin()+3*p,3,code);
        }
        panorama::write_rgb_png(folder/name,mask);
    };
    if (!fs::create_directory(folder))
        throw std::invalid_argument("Perspective review output directory already exists");
    try {
        panorama::write_fractional_coverage_png(folder/"view.png",view.rgb,view.coverage);
        write_mask("inferred-mask.png",view.inferred_coverage);
        if (!view.transition_coverage.empty())
            write_mask("observed-transition-mask.png",view.transition_coverage);
    } catch (...) {
        std::error_code ignored;
        fs::remove(folder/"view.png",ignored);
        fs::remove(folder/"inferred-mask.png",ignored);
        fs::remove(folder/"observed-transition-mask.png",ignored);
        fs::remove(folder,ignored);
        throw;
    }
}

panorama::SphericalViewConfig view_config(int count,char **argv,int offset) {
    panorama::SphericalViewConfig config;
    config.yaw=angle(argv[3+offset]);
    config.pitch=angle(argv[4+offset]);
    if (count>=6)
        config.horizontal_fov=angle(argv[5+offset]);
    if (count==8) {
        config.width=integer(argv[6+offset]);
        config.height=integer(argv[7+offset]);
    }
    return config;
}

void render_published(int argc,char **argv) {
    if (argc!=6 && argc!=7 && argc!=9)
        throw std::invalid_argument("Usage: panorama_view --result STITCH_OUTPUT OUTPUT_VIEW_DIR YAW PITCH [HORIZONTAL_FOV [WIDTH HEIGHT]]");
    const fs::path output(argv[3]);
    if (fs::exists(output))
        throw std::invalid_argument("Perspective output already exists");
    const auto config=view_config(argc-1,argv,1);
    const auto bound=panorama::read_spherical_view_manifest(fs::path(argv[2])/"result");
    const auto raster=decode_bound_raster(bound.image,panorama::maximum_original_image_pixels,true);
    const auto area=raster.width*raster.height;
    const auto inferred=bound.inferred_mask.empty() ? std::vector<std::uint8_t>(area) :
        mask_coverage(decode_bound_raster(bound.inferred_mask,area,false),raster);
    const auto transition=bound.transition_mask.empty() ? std::vector<std::uint8_t>{} :
        mask_coverage(decode_bound_raster(bound.transition_mask,area,false),raster);
    const auto view=panorama::render_spherical_view(raster.width,raster.height,raster.rgba(),config,inferred,transition);
    write_provenance_view(output,view);
}

void render_spherical(int argc,char **argv,bool provenance) {
    const int offset=provenance ? 2:0;
    const int count=argc-offset;
    if (count!=5 && count!=6 && count!=8)
        throw std::invalid_argument(provenance
            ? "Usage: panorama_view --provenance INPUT.png INFERRED.png OUTPUT_DIR YAW PITCH [HORIZONTAL_FOV [WIDTH HEIGHT]]"
            : "Usage: panorama_view INPUT.png OUTPUT.png YAW PITCH [HORIZONTAL_FOV [WIDTH HEIGHT]]");
    const fs::path output(argv[2+offset]);
    if (fs::exists(output))
        throw std::invalid_argument("Perspective output already exists");
    const auto config=view_config(count,argv,offset);
    const auto raster=read_raster(argv[provenance ? 2:1],panorama::maximum_original_image_pixels,true);
    const auto inferred=provenance
        ? mask_coverage(read_raster(argv[3],raster.width*raster.height),raster) : std::vector<std::uint8_t>{};
    const auto view=panorama::render_spherical_view(raster.width,raster.height,raster.rgba(),config,inferred);
    if (provenance)
        write_provenance_view(output,view);
    else
        panorama::write_fractional_coverage_png(output,view.rgb,view.coverage);
}
} // namespace

int main(int argc,char **argv) try {
    const auto mode=argc>1 ? std::string_view(argv[1]) : std::string_view{};
    if (mode=="--area")
        render_planar(argc,argv);
    else if (mode=="--result")
        render_published(argc,argv);
    else
        render_spherical(argc,argv,mode=="--provenance");
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
