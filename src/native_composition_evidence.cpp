#include "panorama/native_composition_evidence.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
void require(bool v,const char *m){if(!v)throw std::invalid_argument(m);}
}
NativeCompositionEvidence project_native_cell_evidence(std::span<const RgbImage> images,
    const SeriesComposition &r,const NativeImageGeometryAudit &a){
    const auto n=images.size(),area=checked_area(r.panorama.width,r.panorama.height);
    require(n>=2&&n<=15&&area&&area<=8'000'000&&r.completed&&r.source_index.size()==area,
        "Native cell evidence requires a completed source composition");
    validate_native_image_geometry_config(a.configuration);
    require(a.processing_completed&&a.source_cameras.empty()&&a.source_projective_lenses.empty()&&uses_source_harris_queries(a.configuration.query_placement)&&
        a.columns==a.configuration.columns&&a.rows==a.configuration.rows&&a.source_meshes.size()==n&&
        r.source_meshes.size()==n&&a.source_deformations.empty()&&r.source_deformations.empty()&&
        a.original_sizes.size()==n&&a.original_fingerprints.size()==n,
        "Native cell evidence has no matching source-mesh/Harris context");
    const NativeCellIndex index(a);
    for(std::size_t f=0;f<n;++f)
        require(images[f].width==a.original_sizes[f][0]&&images[f].height==a.original_sizes[f][1]&&
            images[f].pixels.size()==3*checked_area(images[f].width,images[f].height)&&
            r.source_meshes[f].width()==images[f].width&&r.source_meshes[f].height()==images[f].height&&
            rgb8_fingerprint(images[f])==a.original_fingerprints[f]&&same_source_mesh(r.source_meshes[f],a.source_meshes[f]),
            "Native cell evidence is stale for these original pixels or meshes");
    std::vector<std::uint16_t> contributors(area);
    for(std::size_t p=0;p<area;++p)if(r.source_index[p]!=255){require(r.source_index[p]<n,"Invalid primary source");contributors[p]=std::uint16_t(1U<<r.source_index[p]);}
    const auto blends=[&](const auto &records){for(const auto &record:records){
        require(record.pixel<area&&contributors[record.pixel],"Native cell blend has no observed primary");
        double sum=0;for(std::size_t f=0;f<record.weights.size();++f){const auto w=record.weights[f];
            require(std::isfinite(w)&&w>=0&&w<=1&&(f<n||w==0),"Invalid native cell contributor weight");
            sum+=w;if(w>0)contributors[record.pixel]|=std::uint16_t(1U<<f);
        }require(std::abs(sum-1)<1e-5,"Native cell contributor weights are not normalized");
    }};
    blends(r.blends);blends(r.convex_handoffs);
    NativeCompositionEvidence out;out.width=r.panorama.width;out.height=r.panorama.height;out.classes.resize(area);
    for(std::size_t p=0;p<area;++p){
        auto result=NativeCellEvidence::no_data;
        if(contributors[p]){
            const auto world=series_reference_point(r.surface,{double(r.origin_x)+p%out.width,double(r.origin_y)+p/out.width});
            require(world.has_value(),"Native evidence canvas has no reference coordinate");
            std::array<std::optional<Point2d>,15> positions;
            for(std::size_t f=0;f<n;++f){
                // A proved outside point is absence. An exhausted inverse
                // inside a certified footprint must not fabricate single-view coverage.
                const auto q=source_mesh_original_coordinate(r.source_meshes[f],*world,a.configuration.maximum_inverse_iterations);
                if(q&&inside_pixel_support(images[f].width,images[f].height,q->x,q->y,r.pixel_support))positions[f]=q;
            }
            result=index.classify(std::span(positions).first(n),contributors[p]);
        }
        out.classes[p]=std::uint8_t(result);++out.cell_class_pixels[std::size_t(result)];
    }
    return out;
}
}
