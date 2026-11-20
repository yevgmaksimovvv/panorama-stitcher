#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/resampling.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <tuple>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Key = std::tuple<std::size_t,std::size_t,std::size_t>;
Key key(const std::vector<std::string> &r) { return {index(r[0]),index(r[1]),index(r[3])}; }
bool independent(const std::vector<std::string> &r) {
    return r[6] != "near_fitting_centre" && r[6] != "no_source_corner";
}
bool prior_support(const std::vector<std::string> &r) { return index(r[10]) == 1 && number(r[12]) <= 2; }
bool support(const std::vector<std::string> &r, std::size_t model) {
    return index(r[9+4*model]) == 1 && number(r[10+4*model]) <= 2;
}
std::string pixel_error(double number) {
    if (number < 0)
        return "UNOBSERVED";
    std::ostringstream s;
    s << std::fixed << std::setprecision(2) << number << " PX";
    return s.str();
}
void write_example(const fs::path &output, const RgbImage &first, const RgbImage &last,
                   std::size_t last_frame, const std::vector<std::string> &row,
                   const std::vector<std::string> &measured) {
    using namespace panorama::detail::raster;
    Canvas canvas(1040,488);
    canvas.text(20,17,"LOST NATIVE RGB WITNESS / REPLAYED FACTORS",3);
    canvas.text(20,57,"CROSSES MARK THE FROZEN SOURCE AND MEASURED TARGET PIXELS",2);
    const std::array photos{&first,&last};
    const std::array frames{index(row[1]),index(row[2])};
    const std::array points{Point2d{number(row[4]),number(row[5])},Point2d{number(measured[10]),number(measured[11])}};
    for (std::size_t side = 0; side < 2; ++side) {
        require(frames[side] == 0 || frames[side] == last_frame,"Closing witness does not use the provided input pair");
        const auto &im = *photos[frames[side] == last_frame];
        constexpr std::size_t width = 72;
        const auto &p = points[side];
        require(im.width >= width && im.height >= width &&
                    inside_pixel_support(im.width,im.height,p.x,p.y,PixelSupport::complete_pixels),
                "Frozen crop is outside the supplied original photograph");
        const auto x0 = std::size_t(std::clamp(std::lround(p.x)-long(width/2),0L,long(im.width-width)));
        const auto y0 = std::size_t(std::clamp(std::lround(p.y)-long(width/2),0L,long(im.height-width)));
        RgbImage crop{width,width,std::vector<std::uint8_t>(3*width*width)};
        for (std::size_t y = 0; y < width; ++y)
            std::copy_n(im.pixels.data()+3*((y0+y)*im.width+x0),3*width,crop.pixels.data()+3*y*width);
        const auto x = 20+side*320;
        canvas.text(x,99,"FRAME F"+std::to_string(frames[side]),2);
        canvas.fit(crop,x,132,288,288,true);
        const auto mx = x+std::lround(4*(p.x-x0)+2);
        const auto my = 132+std::lround(4*(p.y-y0)+2);
        canvas.rectangle(mx-8,my-1,17,3,{80,255,148});
        canvas.rectangle(mx-1,my-8,3,17,{80,255,148});
    }
    canvas.text(660,105,"MAX FROZEN ERROR",2);
    constexpr std::array<std::string_view,4> titles{"BASELINE","CAMERAS ONLY","POINTS ONLY","BOTH CHANGED"};
    const std::array errors{number(row[7]),number(row[11]),number(row[15]),number(row[19])};
    for (std::size_t i = 0; i < titles.size(); ++i) {
        canvas.text(660,147+i*67,titles[i],2);
        canvas.text(660,171+i*67,pixel_error(errors[i]),2,errors[i] > 2 ? Colour{203,51,38} : Colour{24,109,72});
    }
    canvas.text(20,453,"PLACEMENT COMPARED AGAINST THE SAME PREVIOUSLY MEASURED POINT",2);
    canvas.save(output);
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 4 || argc == 7,
            "Supply PRIOR_AUDIT REJECTED_REFIT ATTRIBUTION [CAMERA_REVIEW FIRST_ORIGINAL LAST_ORIGINAL]");
    const fs::path prior(argv[1]), rejected(argv[2]), attribution(argv[3]);
    const auto old = csv(prior/"observations.csv",13,16'000'000);
    const auto candidate = csv(rejected/"observations.csv",13,16'000'000);
    const auto replay = csv(attribution/"observations.csv",13,16'000'000);
    require(candidate == replay && old.size() == candidate.size(),"Both-factor replay differs from the previously rejected refit");
    std::map<Key,std::size_t> planned;
    for (std::size_t i = 0; i < old.size(); ++i) {
        const auto &a = old[i], &b = replay[i];
        require(std::equal(a.begin(),a.begin()+6,b.begin()) && independent(a) == independent(b) &&
                    a[7] == b[7] && a[9] == b[9] && a[11] == b[11],
                "Replayed rows changed the prior RGB query or common-centre control");
        if (independent(a))
            require(planned.emplace(key(a),i).second,"Duplicate original query");
    }
    const auto factors = csv(attribution/"attribution-observations.csv",20,16'000'000);
    std::array<std::size_t,3> passing{}, lost{}, reproduces_loss{};
    std::size_t witnesses = 0, full_losses = 0, geometry_crosses = 0, repeated_rgb_failure = 0;
    std::optional<std::vector<std::string>> example;
    std::ofstream ledger(attribution/"verified-losses.csv");
    ledger << "pair,source,target,cell,old_frozen_px,camera_only_frozen_px,points_only_frozen_px,both_frozen_px,"
              "camera_only_loses_confirmation,points_only_loses_confirmation,candidate_rgb_status\n";
    for (const auto &r : factors) {
        const auto slot = planned.find(key(r));
        require(slot != planned.end(),"Unknown or repeated independent factor query");
        const auto &a = old[slot->second], &b = replay[slot->second];
        planned.erase(slot);
        const bool old_ok = prior_support(a);
        require(std::equal(r.begin(),r.begin()+6,a.begin()) && (index(r[6]) == 1) == old_ok &&
                    (index(r[16]) == 1) == (b[6] == "surface_transfer") && r[17] == b[10] && r[18] == b[12],
                "Factor evidence moved a fixed source pixel or replaced the full refit RGB result");
        witnesses += old_ok;
        const bool full_loss = old_ok && !support(r,2);
        for (std::size_t i = 0; i < passing.size(); ++i) {
            const bool good = support(r,i);
            passing[i] += good;
            lost[i] += old_ok && !good;
            reproduces_loss[i] += full_loss && !good;
        }
        if (!full_loss)
            continue;
        ++full_losses;
        geometry_crosses += number(r[7]) >= 0 && number(r[7]) <= 2 && number(r[19]) > 2;
        repeated_rgb_failure += index(r[17]) == 0;
        ledger << r[0] << ',' << r[1] << ',' << r[2] << ',' << r[3] << ',' << r[7] << ',' << r[11] << ','
               << r[15] << ',' << r[19] << ',' << !support(r,0) << ',' << !support(r,1) << ',' << b[8] << '\n';
        if (!example && index(r[0]) == 0)
            example = r;
    }
    require(planned.empty() && full_losses > 0,"No complete independent native factor comparison");
    finish(ledger);
    if (argc == 7 && example) {
        const auto table = camera_csv(fs::path(argv[4])/"cameras.csv",17);
        const auto first = read_rgb8(argv[5],maximum_original_image_pixels);
        const auto last = read_rgb8(argv[6],maximum_original_image_pixels);
        const auto matches_bound_rgb = [&](const RgbImage &photo, const auto &bound) {
            const auto work = prepare_working_rgb(photo);
            return rgb8_fingerprint(work.image) == std::stoull(bound[1]);
        };
        require(!table.rows.empty() && matches_bound_rgb(first,table.rows.front()) && matches_bound_rgb(last,table.rows.back()),
                "Provided original closing images differ from the authenticated preparation");
        const auto targets = csv(attribution/"native-scene-frozen-points.csv",15,16'000'000);
        const auto it = std::ranges::find_if(targets,[&](const auto &r){ return key(r) == key(*example); });
        require(it != targets.end() && index((*it)[8]) == 1,"Missing frozen RGB witness coordinates");
        write_example(attribution/"closing-loss.png",first,last,table.rows.size()-1,*example,*it);
    }
    std::cout << "{\"checked_independent_rows\":" << factors.size() << ",\"prior_confirmations\":" << witnesses
              << ",\"camera_only_confirmations\":" << passing[0] << ",\"points_only_confirmations\":" << passing[1]
              << ",\"full_refit_confirmations\":" << passing[2] << ",\"camera_only_losses\":" << lost[0]
              << ",\"points_only_losses\":" << lost[1] << ",\"full_refit_losses\":" << full_losses
              << ",\"full_losses_reproduced_by_camera_only\":" << reproduces_loss[0]
              << ",\"full_losses_reproduced_by_points_only\":" << reproduces_loss[1]
              << ",\"frozen_geometry_crosses_2px\":" << geometry_crosses
              << ",\"repeat_rgb_match_failed\":" << repeated_rgb_failure << "}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
