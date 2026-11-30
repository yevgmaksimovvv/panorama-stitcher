#include "fisheye_reduced_export.hpp"

#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace panorama::fisheye_cli {
namespace {
namespace fs=std::filesystem;

void require(bool condition,const char *message) {
    if(!condition)throw std::runtime_error(message);
}

RgbImage image_at(const fs::path &path,std::size_t width,std::size_t height) {
    auto image=read_rgb8(path);
    require(image.width==width && image.height==height,"Different dimensions in registered source evidence");
    return image;
}

RgbImage opaque_projection(std::span<const std::uint8_t> bytes,std::size_t width,std::size_t height) {
    int w=0,h=0,channels=0;
    require(bytes.size()<=std::size_t(std::numeric_limits<int>::max()) &&
        stbi_info_from_memory(bytes.data(),int(bytes.size()),&w,&h,&channels) &&
        w==int(width) && h==int(height) && channels==4 &&
        !stbi_is_16_bit_from_memory(bytes.data(),int(bytes.size())),
        "Registered result must be an 8-bit RGBA sphere at its recorded size");
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> raster(
        stbi_load_from_memory(bytes.data(),int(bytes.size()),&w,&h,&channels,4),stbi_image_free);
    require(bool(raster),"Cannot decode the bound registered sphere");
    const auto area=checked_area(width,height);
    RgbImage rgb{width,height,std::vector<std::uint8_t>(3*area)};
    for(std::size_t p=0;p<area;++p) {
        require(raster.get()[4*p+3]==255,"An unobserved reference sample prevents floor reduction");
        std::copy_n(raster.get()+4*p,3,rgb.pixels.data()+3*p);
    }
    return rgb;
}

using Colour=std::array<std::uint8_t,3>;
Colour colour(const RgbImage &image,std::size_t pixel) {
    return {image.pixels[3*pixel],image.pixels[3*pixel+1],image.pixels[3*pixel+2]};
}

Colour legend_colour(const fs::path &path,std::size_t frame) {
    std::ifstream input(path);
    std::string row;
    require(bool(std::getline(input,row)),"Missing registered source legend");
    while(std::getline(input,row)) {
        std::istringstream record(row);
        std::array<std::string,4> fields;
        for(auto &field:fields)
            require(bool(std::getline(record,field,',')),"Invalid registered source legend");
        if(std::stoul(fields[0])!=frame)continue;
        Colour result{};
        for(std::size_t c=0;c<result.size();++c) {
            const auto value=std::stoul(fields[c+1]);
            require(value<=255,"Invalid registered source colour");
            result[c]=std::uint8_t(value);
        }
        require(result!=Colour{},"Registered donor has no source colour");
        return result;
    }
    throw std::runtime_error("Registered donor is absent from the source legend");
}

void write_mask(RgbImage &image,std::size_t pixel,unsigned value) {
    std::fill_n(image.pixels.data()+3*pixel,3,std::uint8_t(value));
}

void check_written(const fs::path &path,const RgbImage &expected) {
    require(image_at(path,expected.width,expected.height).pixels==expected.pixels,
            "Reduced export differs from its verified samples");
}
} // namespace

void write_reduced_registered_floor(const fs::path &reference,const fs::path &output,
        std::string_view selected,std::size_t width,std::size_t source_frame,
        const std::optional<VerifiedHorizon> &horizon) {
    require(selected=="floor-transition-preview.png","The source view is not a registered floor export");
    const auto height=width/2,area=checked_area(width,height);
    const auto old_w=2*width,old_h=2*height;

    const auto bound=read_spherical_view_manifest(reference);
    require(!bound.inferred_mask.empty() && !bound.transition_mask.empty(),
            "Registered floor export has incomplete source evidence");
    // All four source samples have to be opaque, including both sides of
    // every donor transition.
    const auto image=opaque_projection(bound.image,old_w,old_h);
    const auto donor=image_at(reference/"floor-transition-preview-inferred.png",old_w,old_h);
    const auto transition=image_at(reference/"observed-transition-mask.png",old_w,old_h);
    const bool contour=fs::is_regular_file(reference/"registered-observed-source-map.png");
    const auto owners=image_at(reference/(contour?"registered-observed-source-map.png":"source-map.png"),old_w,old_h);
    const auto review=image_at(reference/"export-review.png",old_w,old_h);
    const auto donor_id=legend_colour(reference/"sources.csv",source_frame);
    const auto reduced=prepare_working_rgb(image,area).image;
    require(reduced.width==width && reduced.height==height,"Incorrect reduced sphere dimensions");

    const RgbImage opaque{width,height,std::vector<std::uint8_t>(3*area,255)};
    RgbImage floor{width,height,std::vector<std::uint8_t>(3*area)};
    auto blend=floor,source_map=floor,mixed_sources=floor,review_mask=floor;
    std::size_t floor_pixels=0,mixed_pixels=0;
    for(std::size_t y=0;y<height;++y)for(std::size_t x=0;x<width;++x) {
        const auto p=y*width+x;
        const auto a=(2*y)*old_w+2*x;
        const std::array taps{a,a+1,a+old_w,a+old_w+1};
        unsigned floor_mass=0,transition_mass=0;
        Colour review_union{};
        for(const auto tap:taps) {
            const auto floor_value=colour(donor,tap),transition_value=colour(transition,tap);
            require(floor_value[0]==floor_value[1] && floor_value[1]==floor_value[2] &&
                transition_value[0]==transition_value[1] && transition_value[1]==transition_value[2] &&
                (!floor_value[0] || !transition_value[0]),"Invalid source mixing on the reference raster");
            floor_mass+=floor_value[0];
            transition_mass+=transition_value[0];
            const auto mark=colour(review,tap);
            for(std::size_t c=0;c<mark.size();++c)review_union[c]|=mark[c];
        }
        const auto floor_weight=(floor_mass+3)/4;
        write_mask(floor,p,floor_weight);
        // Keep the two viewer masks disjoint. A shared footprint is
        // conservatively shown with donor provenance.
        if(!floor_weight)write_mask(blend,p,(transition_mass+3)/4);
        floor_pixels+=floor_mass!=0;

        const auto original=colour(owners,a);
        const bool unanimous=original!=Colour{} && std::ranges::all_of(taps,[&](auto tap) {
            return colour(owners,tap)==original;
        });
        auto selected_owner=Colour{};
        if(floor_mass==4*255)selected_owner=donor_id;
        else if(!floor_mass && unanimous)selected_owner=original;
        else {
            write_mask(mixed_sources,p,255);
            ++mixed_pixels;
        }
        std::copy(selected_owner.begin(),selected_owner.end(),source_map.pixels.begin()+3*p);
        std::copy(review_union.begin(),review_union.end(),review_mask.pixels.begin()+3*p);
    }
    require(floor_pixels>0,"The verified registered floor has no reduced contribution");

    const auto result=output/"result";
    require(fs::create_directories(result),"Could not stage the reduced registered floor export");
    const auto view=result/"floor-transition-preview.png";
    write_coverage_png(view,reduced,opaque);
    write_rgb_png(result/"export-coverage.png",opaque);
    write_rgb_png(result/"floor-transition-preview-inferred.png",floor);
    write_rgb_png(result/"observed-transition-mask.png",blend);
    write_rgb_png(result/"source-map.png",source_map);
    write_rgb_png(result/"mixed-source-mask.png",mixed_sources);
    write_rgb_png(result/"export-review.png",review_mask);
    fs::copy_file(reference/"sources.csv",result/"sources.csv");
    check_written(result/"export-coverage.png",opaque);
    check_written(result/"floor-transition-preview-inferred.png",floor);
    check_written(result/"observed-transition-mask.png",blend);
    check_written(result/"source-map.png",source_map);
    check_written(result/"mixed-source-mask.png",mixed_sources);
    check_written(result/"export-review.png",review_mask);
    write_spherical_view_manifest(result,"floor-transition-preview");
    const auto encoded=read_spherical_view_manifest(result);
    require(opaque_projection(encoded.image,width,height).pixels==reduced.pixels,
        "Reduced projection differs from its verified samples");

    constexpr std::string_view proof="../candidates/floor/result/";
    std::ofstream report(result/"export-report.json");
    report<<std::setprecision(17)<<"{\"image\":\"floor-transition-preview.png\",\"status\":\"review_required\","
          "\"model\":\"area_reduced_registered_floor\",\"width\":"<<width<<",\"height\":"<<height
          <<",\"opaque_pixels\":"<<area<<",\"transparent_pixels\":0,\"partial_pixels\":0,"
          "\"coverage_mask\":\"export-coverage.png\",\"review_mask\":\"export-review.png\","
          "\"source_map\":\"source-map.png\",\"source_map_scope\":\"unanimous_source\",\"source_legend\":\"sources.csv\","
          "\"mixed_source_mask\":\"mixed-source-mask.png\",\"mixed_source_pixels\":"<<mixed_pixels
          <<",\"floor_mode\":\"registered_original_preview\",\"inferred_mask\":\"floor-transition-preview-inferred.png\","
            "\"observed_transition_mask\":\"observed-transition-mask.png\",\"floor_provenance\":{\"kind\":\"registered_original\","
            "\"mask\":\"floor-transition-preview-inferred.png\",\"source_frame\":"<<source_frame
          <<",\"pixels_with_donor_contribution\":"<<floor_pixels<<",\"retouched\":false},"
            "\"floor_source_record\":\"" <<proof<<"nadir-registration.json\","
          "\"registration_grid\":{\"width\":"<<old_w<<",\"height\":"<<old_h<<",\"export_report\":\"" <<proof<<"export-report.json\","
            "\"logs\":\"../candidates/floor/logs\"},"
          "\"resampling\":\"linear_RGB_area\",\"measured_coverage\":{\"equatorial_run_degrees\":360,"
          "\"north_row_opaque\":"<<width<<",\"south_row_opaque\":"<<width<<"}";
    if(fs::is_regular_file(reference/"registered-floor-final-boundary.json"))
        report<<",\"registered_floor_boundary_at_registration_grid\":\""<<proof<<"registered-floor-final-boundary.json\"";
    if(contour)
        report<<",\"registered_contour_proof\":\""<<proof<<"registered-contour-audit.json\"";
    if(horizon)
        report<<",\"horizon\":{\"pitch\":"<<horizon->pitch<<",\"roll\":"<<horizon->roll
              <<",\"status\":\"measured_before_resampling\"}";
    report<<"}\n";
    report.close();
    require(bool(report),"Could not bind the reduced registered floor report");
}
} // namespace panorama::fisheye_cli
