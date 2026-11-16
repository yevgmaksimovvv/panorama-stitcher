#include "panorama/native_composition_evidence.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <fstream>
namespace panorama {
void write_native_composition_evidence(const std::filesystem::path &root,const SeriesComposition &r,const NativeCompositionEvidence &e){
    if(std::filesystem::exists(root)||e.width!=r.panorama.width||e.height!=r.panorama.height||
        e.classes.size()!=checked_area(e.width,e.height)||r.panorama.pixels.size()!=3*e.classes.size())
        throw std::invalid_argument("Invalid/existing native cell evidence output");
    constexpr std::array<std::array<std::uint8_t,3>,5> palette{{{0,0,0},{70,110,170},{32,180,92},{235,55,45},{235,160,40}}};
    auto colour=r.panorama,overlay=r.panorama;std::array<std::size_t,5> counts{};
    for(std::size_t p=0;p<e.classes.size();++p){const auto k=e.classes[p];if(k>=5)throw std::invalid_argument("Invalid native cell category");++counts[k];
        for(unsigned c=0;c<3;++c){colour.pixels[3*p+c]=palette[k][c];overlay.pixels[3*p+c]=k?std::uint8_t(.6*r.panorama.pixels[3*p+c]+.4*palette[k][c]):0;}
    }
    if(counts!=e.cell_class_pixels)throw std::invalid_argument("Native cell category counts differ");
    std::filesystem::create_directories(root);write_rgb_png(root/"landmark-cells.png",colour);write_rgb_png(root/"landmark-overlay.png",overlay);
    using namespace detail::raster;Canvas sheet(1800,1050);sheet.rectangle(0,0,1800,100,ink);
    sheet.text(24,20,"GEOMETRY EVIDENCE / ACTUAL SELECTED SOURCE MESHES",3,white);
    sheet.text(24,66,"SOURCE HARRIS CELLS / LANDMARK SUPPORT DOES NOT CERTIFY EVERY CELL PIXEL",2,white);
    sheet.text(24,124,"COLOUR COMPOSITION / QUALIFICATION KEPT SEPARATE",2);sheet.fit(r.panorama,24,158,852,700,true);
    sheet.text(924,124,"LOCAL CELLS / CORROBORATING LANDMARK WITNESSES",2);sheet.fit(overlay,924,158,852,700,true);
    sheet.text(24,890,"GREEN SUPPORTED LANDMARK CELL / RED MEASURED DRIFT / ORANGE UNOBSERVED OR AMBIGUOUS",2);
    sheet.text(24,930,"BLUE SINGLE VIEW / BLACK NO DATA / ALL ACTUAL BLEND CONTRIBUTORS INCLUDED",2);
    sheet.text(24,990,"DIAGNOSTIC CELLS ONLY / NO CALIBRATED PROBABILITY / PANORAMA PERMISSION IS UNCHANGED",2);
    sheet.save(root/"landmark-sheet.png");std::ofstream out(root/"evidence.json");
    out<<"{\"source_landmark_cell_diagnostics\":true,\"dense_pixel_certification\":false,\"calibrated_probability\":false,\"includes_optional_coobserved_pairs\":true,\"actual_blend_contributors_included\":true,\"support_rule\":\"every_contributor_has_a_valid_peer_and_no_measured_peer_drift\",\"panorama_permission_changed\":false,\"class_order\":[\"no_data\",\"single_view\",\"supported_landmark_cell\",\"measured_drift\",\"unobserved_or_ambiguous\"],\"pixel_counts_in_cells\":[";
    for(std::size_t k=0;k<5;++k)out<<(k?",":"")<<counts[k];out<<"]}\n";out.close();if(!out)throw std::runtime_error("Cannot save native cell evidence");
}
}
