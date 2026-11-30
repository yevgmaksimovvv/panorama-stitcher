#include "panorama/native_composition_evidence.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v,const char*m){if(!v)throw std::runtime_error(m);}
template<class F>void rejects(F f){bool rejected=false;try{f();}catch(const std::invalid_argument&){rejected=true;}require(rejected,"Stale or malformed landmark-cell context accepted");}
struct Fixture {
    // Value-only audit snapshots test projection/classification, not matching.
    // Actual RGB matching is exercised separately by real-photo native tests.
    std::vector<RgbImage> images;
    SeriesComposition composition;
    NativeImageGeometryAudit audit;
    explicit Fixture(bool shifted=false,std::size_t frame_count=2){
        const std::size_t width=shifted?96:64;
        composition.completed=true;composition.panorama={width,64,std::vector<std::uint8_t>(3*width*64)};
        composition.pixel_support=PixelSupport::complete_pixels;composition.source_index.resize(width*64);
        audit.processing_completed=true;audit.columns=audit.rows=4;
        audit.configuration.columns=audit.configuration.rows=4;
        audit.configuration.sampling=NativePatchSampling::common_footprint;
        audit.configuration.query_placement=NativeQueryPlacement::source_harris;
        audit.configuration.descriptor=NativePatchDescriptor::gaussian_grid;
        for(std::size_t f=0;f<frame_count;++f){
            const double offset=shifted?32.*f:0;
            RgbImage image{64,64,std::vector<std::uint8_t>(64*64*3)};
            for(std::size_t p=0;p<64*64;++p)for(unsigned c=0;c<3;++c)
                image.pixels[3*p+c]=std::uint8_t(25+((p*37+p/64*11+c*17)%200));
            images.push_back(image);audit.original_sizes.push_back({64,64});audit.original_fingerprints.push_back(rgb8_fingerprint(image));
            const std::vector<Point2d> vertices{{offset-.5,-.5},{offset+63.5,-.5},{offset-.5,63.5},{offset+63.5,63.5}};
            composition.source_meshes.emplace_back(64,64,2,2,vertices);audit.source_meshes.push_back(composition.source_meshes.back());
        }
        for(std::size_t p=0;p<width*64;++p)composition.source_index[p]=p%width<64?0:1;
        for(std::size_t first=0;first<frame_count;++first)for(std::size_t second=first+1;second<frame_count;++second){
        const auto pair_index=audit.pairs.size();NativeGeometryPairAudit pair;pair.first=first;pair.second=second;pair.required=true;audit.pairs.push_back(pair);
        for(std::size_t direction=0;direction<2;++direction)for(std::size_t cell=0;cell<16;++cell){
            NativeGeometryObservation o;o.pair=pair_index;o.cell=cell;o.source=direction?second:first;o.target=direction?first:second;o.reverse=bool(direction);
            o.source_point={8.+16*(cell%4),8.+16*(cell/4)};o.matched=o.source_point;
            if(shifted)o.matched.x+=32*(double(o.source)-o.target);
            o.eligible=o.match_valid=o.matched.x>=0&&o.matched.x<=63;
            o.symmetric_drift=o.predicted_distance=0;audit.observations.push_back(o);
        }
        }
    }
};
void classes(){
    Fixture f;auto r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[2]==4096,"Identity landmark cells were not projected over the selected source");
    f.audit.observations[5].symmetric_drift=3.25;
    r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[3]==256&&r.classes[24*64+24]==std::uint8_t(NativeCellEvidence::measured_drift),"Measured drift was not localized to its source cell");
    f.audit.observations[5].eligible=f.audit.observations[5].match_valid=false;
    r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[4]==256&&r.cell_class_pixels[3]==0,"Unobservable texture was falsely classified as a measured geometric displacement");
    auto &observation = f.audit.observations[5];
    observation.eligible = observation.match_valid = true;
    observation.symmetric_drift = .45;
    observation.predicted_distance = -1;
    r = project_native_cell_evidence(f.images, f.composition, f.audit);
    require(r.cell_class_pixels[4] == 256 && r.cell_class_pixels[3] == 0,
            "A measured near match without a nominal patch score was promoted to support");
    observation.symmetric_drift = 3.25;
    r = project_native_cell_evidence(f.images, f.composition, f.audit);
    require(r.cell_class_pixels[3] == 256 && r.cell_class_pixels[4] == 0,
            "An unavailable nominal patch score hid a measured geometric disagreement");
    f.composition.source_index[0]=255;r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[0]==1,"Unobserved output was given landmark support");
}
void visibility(){
    Fixture f(true);const auto r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[1]==4096&&r.cell_class_pixels[2]==2048,"Single-view and overlapping source regions differ from independent translated rectangles");
}
void contributors(){
    Fixture f;const auto pixel=24*64+40;
    f.audit.observations[16+6].match_valid=false;
    auto r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.classes[pixel]==2,"An unused source direction replaced primary-source evidence");
    SeriesBlendPixel blend;blend.pixel=pixel;blend.weights[0]=blend.weights[1]=.5F;f.composition.blends.push_back(blend);
    r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.classes[pixel]==4,"An unconfirmed secondary blend source was hidden behind the primary source");
}
void invalid(){
    Fixture f;auto images=f.images;images[0].pixels[0]^=1;
    rejects([&]{(void)project_native_cell_evidence(images,f.composition,f.audit);});
    auto invalid_distance = f.audit;
    for (auto value : {-2., std::numeric_limits<double>::quiet_NaN()}) {
        invalid_distance.observations[5].predicted_distance = value;
        rejects([&]{ (void)project_native_cell_evidence(f.images, f.composition, invalid_distance); });
    }
    auto stale=f.audit;stale.observations[1].cell=0;
    rejects([&]{(void)project_native_cell_evidence(f.images,f.composition,stale);});
    stale=f.audit;stale.source_meshes[0]=f.composition.source_meshes[1];
    // Identity meshes coincide, so explicitly use a different source chart.
    const std::vector<Point2d> moved{{.5,-.5},{64.5,-.5},{.5,63.5},{64.5,63.5}};
    stale.source_meshes[0]=ForwardSourceMesh(64,64,2,2,moved);
    rejects([&]{(void)project_native_cell_evidence(f.images,f.composition,stale);});
}
void corroboration(){
    Fixture f(false,3);
    for(std::size_t cell=0;cell<16;++cell)f.audit.observations[32+cell].match_valid=false;
    auto r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[2]==4096,"An unobservable extra view erased existing valid landmark evidence");
    f.audit.observations[32+5].match_valid=true;f.audit.observations[32+5].symmetric_drift=3.25;
    r=project_native_cell_evidence(f.images,f.composition,f.audit);
    require(r.cell_class_pixels[3]==256,"A valid peer hid a measured contradictory peer displacement");
}
void inverse_budget(){
    Fixture f;const std::vector<Point2d> curved{{-.5,-.5},{63.5,-.5},{-.5,63.5},{83.5,73.5}};
    f.composition.source_meshes[1]=ForwardSourceMesh(64,64,2,2,curved);
    f.audit.source_meshes[1]=f.composition.source_meshes[1];
    f.audit.configuration.maximum_inverse_iterations=1;
    bool rejected=false;try{(void)project_native_cell_evidence(f.images,f.composition,f.audit);}
    catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Unproved inverse inside a known footprint was silently turned into single-view coverage");
}
void index_snapshot(){
    Fixture f(false,3);
    const NativeCellIndex original(f.audit);
    std::array<std::optional<Point2d>,3> positions{{Point2d{24,24},Point2d{24,24},Point2d{24,24}}};
    require(original.classify(positions,1)==NativeCellEvidence::supported_landmark_cell,"Native index lost a peer witness");
    f.audit.observations[32+5].symmetric_drift=3.25;
    const NativeCellIndex changed(f.audit);
    require(original.classify(positions,1)==NativeCellEvidence::supported_landmark_cell&&
        changed.classify(positions,1)==NativeCellEvidence::measured_drift,
        "Native index was not an owned snapshot or a peer hid measured disagreement");
    require(changed.classify(positions,2)==NativeCellEvidence::supported_landmark_cell,
        "An unused source direction invalidated a different contributor");
    require(changed.classify(positions,3)==NativeCellEvidence::measured_drift,
        "A blended source concealed a measured contradiction");
    positions[1].reset();positions[2].reset();
    require(changed.classify(positions,1)==NativeCellEvidence::single_view,
        "Absence of other acquired views was classified as successful matching");
    rejects([&]{(void)changed.classify(positions,2);});
    rejects([&]{(void)changed.classify(positions,8);});
    positions[0]=Point2d{-1,24};
    rejects([&]{(void)changed.classify(positions,1);});
    require(changed.classify(positions,0)==NativeCellEvidence::no_data,
        "An unrendered position was promoted to evidence");
}
}
int main(int argc,char**argv){try{require(argc==2,"Supply evidence test group");const std::string_view n(argv[1]);
    if(n=="classes")classes();else if(n=="visibility")visibility();else if(n=="contributors")contributors();else if(n=="invalid")invalid();else if(n=="corroboration")corroboration();else if(n=="inverse_budget")inverse_budget();else if(n=="index_snapshot")index_snapshot();else throw std::invalid_argument("Unknown evidence test");
    std::cout<<"PASS "<<n<<'\n';}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
