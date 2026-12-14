#include "fisheye_reduced_export.hpp"

#include "panorama/codecs.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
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

std::array<std::size_t,4> reference_taps(std::size_t p,std::size_t width) {
    const auto old_width=2*width;
    const auto first=2*(p/width)*old_width+2*(p%width);
    return {first,first+1,first+old_width,first+old_width+1};
}

std::uint8_t donor_role(unsigned mass,unsigned full) {
    return mass==0 ? 0 : mass==full ? 2 : 1;
}

void write_reduced_floor_boundary(const fs::path &result,const RgbImage &reference,const RgbImage &donor,
        const RgbImage &encoded,std::span<const std::uint8_t> roles,
        std::span<const RegisteredFloorGradientRange> reference_ranges) {
    const auto w=encoded.width,h=encoded.height,old_w=reference.width;
    const auto reference_area=checked_area(old_w,reference.height);
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    const auto next_reference=[&](std::size_t p,bool horizontal) {
        return horizontal ? p-p%old_w+(p%old_w+1)%old_w : p+old_w;
    };
    const auto native_role=[&](std::size_t p){return donor_role(donor.pixels[3*p],255);};
    using Edge=std::pair<std::size_t,std::size_t>;
    std::map<Edge,const RegisteredFloorGradientRange *> ranges;
    std::ofstream source(result/"registered-floor-gradient-ranges.csv");
    source<<"from,to,min_r,min_g,min_b,max_r,max_g,max_b\n"<<std::setprecision(17);
    for (const auto &range:reference_ranges) {
        const auto p=range.from,q=range.to;
        require(p<reference_area && q<reference_area && native_role(p)!=native_role(q) &&
                (q==next_reference(p,true) || q==next_reference(p,false)),
                "Reference floor gradient is not on its donor boundary");
        for (std::size_t c=0;c<3;++c)
            require(std::isfinite(range.minimum[c]) && std::isfinite(range.maximum[c]) &&
                    range.minimum[c]<=range.maximum[c],"Invalid reference floor gradient range");
        require(ranges.emplace(Edge{p,q},&range).second,"Duplicate reference floor gradient");
        source<<p<<','<<q;
        for (double value:range.minimum)source<<','<<value;
        for (double value:range.maximum)source<<','<<value;
        source<<'\n';
    }
    source.close();
    require(bool(source),"Could not record reference floor gradients");

    std::array<double,256> linear{};
    for (std::size_t c=0;c<linear.size();++c)linear[c]=srgb_to_linear(c/255.);
    RgbImage review{w,h,std::vector<std::uint8_t>(3*checked_area(w,h))};
    std::size_t outer=0,inner=0,wrap=0,unmeasured=0,conflicts=0;
    double maximum=0.;
    std::ofstream edges(result/"registered-floor-edges.csv");
    edges<<"from,to,kind,wrap,reference_gradient_terms,missing_terms,linear_rgb_excess,status\n"<<std::setprecision(17);
    const auto inspect=[&](std::size_t p,std::size_t q,bool horizontal) {
        if (roles[p]==roles[q])return;
        const bool exterior=!roles[p] || !roles[q];
        const bool wraps=horizontal && p%w==w-1;
        outer+=exterior;
        inner+=!exterior;
        wrap+=wraps;
        std::array<double,3> minimum{},maximum_at_edge{};
        std::size_t used=0,missing=0;
        const auto accumulate=[&](std::size_t a,std::size_t b) {
            if (native_role(a)!=native_role(b)) {
                const auto found=ranges.find({a,b});
                if (found==ranges.end()) {
                    ++missing;
                    return;
                }
                const auto &range=*found->second;
                ++used;
                for (std::size_t c=0;c<3;++c) {
                    minimum[c]+=range.minimum[c]*.25;
                    maximum_at_edge[c]+=range.maximum[c]*.25;
                }
            } else {
                // Inside a contributor region, carry the exact recorded
                // gradient from the validated registration-grid raster.
                for (std::size_t c=0;c<3;++c) {
                    const auto gradient=linear[reference.pixels[3*a+c]]-linear[reference.pixels[3*b+c]];
                    minimum[c]+=gradient*.25;
                    maximum_at_edge[c]+=gradient*.25;
                }
            }
        };
        const auto from=reference_taps(p,w),to=reference_taps(q,w);
        for (std::size_t i=0;i<from.size();++i) {
            const auto middle=next_reference(from[i],horizontal);
            require(next_reference(middle,horizontal)==to[i],"Unexpected reduced floor footprint");
            accumulate(from[i],middle);
            accumulate(middle,to[i]);
        }
        const bool measured=used && !missing;
        double excess=0.;
        if (measured)
            for (std::size_t c=0;c<3;++c) {
                const auto actual=linear[encoded.pixels[3*p+c]]-linear[encoded.pixels[3*q+c]];
                excess=std::max({excess,minimum[c]-actual,actual-maximum_at_edge[c]});
            }
        const bool conflict=measured && excess>limit;
        if (!measured || conflict) {
            const auto channel=measured ? 1 : 0;
            review.pixels[3*p+channel]=review.pixels[3*q+channel]=255;
        }
        unmeasured+=!measured;
        conflicts+=conflict;
        maximum=std::max(maximum,excess);
        edges<<p<<','<<q<<','<<(exterior?"outer":"full_contribution")<<','<<wraps<<','<<used<<','<<missing<<','
             <<(measured?excess:-1.)<<','<<(!measured?"unmeasured":conflict?"colour_conflict":"within_limit")<<'\n';
    };
    for (std::size_t p=0;p<roles.size();++p) {
        inspect(p,p-p%w+(p%w+1)%w,true);
        if (p+w<roles.size())inspect(p,p+w,false);
    }
    edges.close();
    require(bool(edges),"Could not record reduced floor boundary edges");
    write_rgb_png(result/"registered-floor-witness-mask.png",review);
    std::ofstream report(result/"registered-floor-final-boundary.json");
    report<<std::setprecision(17)<<std::boolalpha
          <<"{\"image\":\"floor-transition-preview.png\",\"method\":\"area_footprint_with_registered_gradients\""
          <<",\"registration_width\":"<<old_w<<",\"width\":"<<w
          <<",\"verified\":"<<(outer+inner && !unmeasured && !conflicts)
          <<",\"outer_edges\":"<<outer<<",\"full_contribution_edges\":"<<inner<<",\"wrap_edges\":"<<wrap
          <<",\"unmeasured_edges\":"<<unmeasured<<",\"colour_conflicts\":"<<conflicts
          <<",\"maximum_linear_rgb_excess\":"<<maximum<<",\"linear_rgb_excess_limit\":"<<limit
          <<",\"reference_gradients\":\"registered-floor-gradient-ranges.csv\",\"edges\":\"registered-floor-edges.csv\""
            ",\"mask\":\"registered-floor-witness-mask.png\"}\n";
    report.close();
    require(bool(report),"Could not record reduced floor boundary evidence");
}
} // namespace

void write_reduced_registered_floor(const fs::path &reference,const fs::path &output,
        std::string_view selected,std::size_t width,std::size_t source_frame,
        const std::optional<VerifiedHorizon> &horizon,
        std::span<const RegisteredFloorGradientRange> reference_ranges) {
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
    std::vector<std::uint8_t> roles(area);
    std::size_t floor_pixels=0,mixed_pixels=0;
    for(std::size_t y=0;y<height;++y)for(std::size_t x=0;x<width;++x) {
        const auto p=y*width+x;
        const auto taps=reference_taps(p,width);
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
        roles[p]=donor_role(floor_mass,4*255);
        // Keep the two viewer masks disjoint. A shared footprint is
        // conservatively shown with donor provenance.
        if(!floor_weight)write_mask(blend,p,(transition_mass+3)/4);
        floor_pixels+=floor_mass!=0;

        const auto original=colour(owners,taps[0]);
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
    const auto encoded_rgb=opaque_projection(encoded.image,width,height);
    require(encoded_rgb.pixels==reduced.pixels,
        "Reduced projection differs from its verified samples");
    write_reduced_floor_boundary(result,image,donor,encoded_rgb,roles,reference_ranges);

    constexpr std::string_view proof="../candidates/floor/result/";
    std::ofstream report(result/"export-report.json");
    report<<std::setprecision(17)<<"{\"image\":\"floor-transition-preview.png\",\"status\":\"review_required\","
          "\"model\":\"area_reduced_registered_floor\",\"width\":"<<width<<",\"height\":"<<height
          <<",\"opaque_pixels\":"<<area<<",\"transparent_pixels\":0,\"partial_pixels\":0,"
          "\"coverage_mask\":\"export-coverage.png\",\"review_mask\":\"export-review.png\","
          "\"source_map\":\"source-map.png\",\"source_map_scope\":\"unanimous_source\",\"source_legend\":\"sources.csv\","
          "\"mixed_source_mask\":\"mixed-source-mask.png\",\"mixed_source_pixels\":"<<mixed_pixels
          <<",\"floor_mode\":\"registered_original_preview\",\"inferred_mask\":\"floor-transition-preview-inferred.png\","
            "\"observed_transition_mask\":\"observed-transition-mask.png\","
            "\"registered_floor_boundary\":\"registered-floor-final-boundary.json\","
            "\"floor_provenance\":{\"kind\":\"registered_original\","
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
