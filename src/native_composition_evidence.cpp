#include "panorama/native_composition_evidence.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
void require(bool v,const char *m){if(!v)throw std::invalid_argument(m);}
NativeCellEvidence observed(const NativeGeometryObservation *o,const NativeImageGeometryConfig &c){
    if(!o||!o->eligible||!o->match_valid)return NativeCellEvidence::unobserved_or_ambiguous;
    require(std::isfinite(o->symmetric_drift)&&o->symmetric_drift>=0&&
        std::isfinite(o->predicted_distance)&&o->predicted_distance>=0,"Invalid measured native cell evidence");
    if(o->symmetric_drift>c.maximum_p95_drift)return NativeCellEvidence::measured_drift;
    if(o->predicted_distance>c.maximum_patch_distance)return NativeCellEvidence::unobserved_or_ambiguous;
    return NativeCellEvidence::supported_landmark_cell;
}
}
NativeCompositionEvidence project_native_cell_evidence(std::span<const RgbImage> images,
    const SeriesComposition &r,const NativeImageGeometryAudit &a){
    const auto n=images.size(),area=checked_area(r.panorama.width,r.panorama.height);
    require(n>=2&&n<=15&&area&&area<=8'000'000&&r.completed&&r.source_index.size()==area,
        "Native cell evidence requires a completed source composition");
    validate_native_image_geometry_config(a.configuration);
    require(a.processing_completed&&a.source_cameras.empty()&&a.configuration.query_placement==NativeQueryPlacement::source_harris&&
        a.columns==a.configuration.columns&&a.rows==a.configuration.rows&&a.source_meshes.size()==n&&
        r.source_meshes.size()==n&&a.source_deformations.empty()&&r.source_deformations.empty()&&
        a.original_sizes.size()==n&&a.original_fingerprints.size()==n,
        "Native cell evidence has no matching source-mesh/Harris context");
    const auto cells=a.columns*a.rows;
    require(a.observations.size()==a.pairs.size()*2*cells,"Native cell evidence lost raw query attempts");
    for(std::size_t f=0;f<n;++f)
        require(images[f].width==a.original_sizes[f][0]&&images[f].height==a.original_sizes[f][1]&&
            images[f].pixels.size()==3*checked_area(images[f].width,images[f].height)&&
            r.source_meshes[f].width()==images[f].width&&r.source_meshes[f].height()==images[f].height&&
            rgb8_fingerprint(images[f])==a.original_fingerprints[f]&&same_source_mesh(r.source_meshes[f],a.source_meshes[f]),
            "Native cell evidence is stale for these original pixels or meshes");
    std::vector<const NativeGeometryObservation*> table(n*n*cells);
    for(std::size_t pair=0;pair<a.pairs.size();++pair){
        const auto &p=a.pairs[pair];require(p.first<p.second&&p.second<n,"Invalid native cell pair");
        for(std::size_t j=0;j<2*cells;++j){
            const auto &o=a.observations[pair*2*cells+j];const auto from=j<cells?p.first:p.second,to=j<cells?p.second:p.first;
            require(o.pair==pair&&o.source==from&&o.target==to&&o.cell==j%cells&&o.reverse==(j>=cells)&&
                (!o.match_valid||o.eligible),"Native cell evidence query indexing differs");
            auto &slot=table[(from*n+to)*cells+o.cell];require(!slot,"Duplicate native cell pair query");slot=&o;
        }
    }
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
            bool single=false,unknown=false,drift=false;
            for(std::size_t f=0;f<n;++f)if(contributors[p]&(1U<<f)){
                require(positions[f].has_value(),"Rendered contributor has no acquired source coordinate");
                const auto &q=*positions[f];
                const auto x=std::min(a.columns-1,std::size_t(std::clamp(q.x,0.,double(images[f].width-1))*a.columns/images[f].width)),
                           y=std::min(a.rows-1,std::size_t(std::clamp(q.y,0.,double(images[f].height-1))*a.rows/images[f].height));
                bool coobserved=false,corroborated=false;
                for(std::size_t other=0;other<n;++other)if(other!=f&&positions[other]){
                    coobserved=true;const auto kind=observed(table[(f*n+other)*cells+y*a.columns+x],a.configuration);
                    drift|=kind==NativeCellEvidence::measured_drift;
                    corroborated|=kind==NativeCellEvidence::supported_landmark_cell;
                }
                // An unobservable extra view is absence of evidence, not a
                // contradiction of an existing reciprocal landmark witness.
                // A MEASURED displacement in any view still takes precedence.
                unknown|=coobserved&&!corroborated;
                single|=!coobserved;
            }
            result=drift?NativeCellEvidence::measured_drift:unknown?NativeCellEvidence::unobserved_or_ambiguous:
                single?NativeCellEvidence::single_view:NativeCellEvidence::supported_landmark_cell;
        }
        out.classes[p]=std::uint8_t(result);++out.cell_class_pixels[std::size_t(result)];
    }
    return out;
}
}
