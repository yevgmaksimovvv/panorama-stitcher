#include "native_probe_io.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/rotation_camera.hpp"

#include <algorithm>
#include <bit>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <stb_image.h>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Colour = std::array<double,3>;
Colour sample(const RgbImage &original, Point2d p,const std::array<double,256> &lookup) {
    require(inside_pixel_support(original.width,original.height,p.x,p.y,PixelSupport::sample_centres),
            "Stored RGB sample is outside the original");
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const double u = p.x-x, v = p.y-y;
    Colour out{};
    for (std::size_t dy = 0; dy < 2; ++dy)
        for (std::size_t dx = 0; dx < 2; ++dx) {
            const auto ix = std::min(original.width-1,x+dx), iy = std::min(original.height-1,y+dy);
            const auto weight = (dx ? u : 1-u)*(dy ? v : 1-v);
            for (std::size_t c = 0; c < 3; ++c)
                out[c] += weight*lookup[original.pixels[3*(iy*original.width+ix)+c]];
        }
    return out;
}
std::size_t verify_facet_witnesses(const fs::path &audit,const fs::path &cameras,const fs::path &tracks,
                                   const Table &originals) {
    const auto binding = camera_csv(cameras/"cameras.csv",17);
    require(binding.rows.size() == originals.size(),"Original and working camera slots differ");
    std::vector<double> scale;
    for (std::size_t i = 0; i < originals.size(); ++i) {
        const auto sx = number(originals[i][1])/number(binding.rows[i][2]);
        const auto sy = number(originals[i][2])/number(binding.rows[i][3]);
        require(std::isfinite(sx) && sx > 0 && sx == sy,"Unexpected original sensor lift in facet audit");
        scale.push_back(sx);
    }
    const auto lift = [&](std::size_t f,Point2d p) {
        const auto s = scale.at(f);
        return Point2d{(p.x+.5)*s-.5,(p.y+.5)*s-.5};
    };
    std::vector<std::vector<Point2d>> used(originals.size()), old_queries(originals.size());
    for (const auto &r : csv(tracks/"observations.csv",5,8'000'000)) {
        const auto frame = index(r[1]);
        used.at(frame).push_back(lift(frame,{number(r[2]),number(r[3])}));
    }
    for (const auto &r : csv(cameras/"bundle/fitting-matches.csv",7,8'000'000)) {
        const auto a = index(r[0]), b = index(r[1]);
        used.at(a).push_back(lift(a,{number(r[2]),number(r[3])}));
        used.at(b).push_back(lift(b,{number(r[4]),number(r[5])}));
    }
    using Key = std::pair<std::size_t,std::size_t>;
    std::map<Key,std::vector<Point2d>> growth;
    for (const auto &r : csv(audit/"growth.csv",15,16'000'000)) {
        if (r[14] != "surface_landmark_added")
            continue;
        const auto pair = index(r[0]), a = index(r[1]), b = index(r[2]);
        growth[{pair,a}].push_back(lift(a,{number(r[3]),number(r[4])}));
        growth[{pair,b}].push_back(lift(b,{number(r[5]),number(r[6])}));
    }
    for (const auto &r : csv(audit/"observations.csv",13,16'000'000))
        if (r[6] != "no_source_corner")
            old_queries.at(index(r[1])).push_back({number(r[4]),number(r[5])});
    const auto clear = [&](std::size_t pair,std::size_t frame,Point2d p) {
        const auto near = [&](Point2d n) {
            return std::max(std::abs(p.x-n.x),std::abs(p.y-n.y)) <= 12*scale.at(frame);
        };
        const auto it = growth.find({pair,frame});
        return !std::ranges::any_of(used.at(frame),near) &&
               (it == growth.end() || !std::ranges::any_of(it->second,near));
    };
    std::size_t checked = 0;
    for (const auto &r : csv(audit/"facet-witnesses.csv",10,16'000'000)) {
        if (index(r[8]) != 1)
            continue;
        const auto pair = index(r[0]), a = index(r[1]), b = index(r[2]);
        const Point2d p{number(r[3]),number(r[4])};
        require(number(r[7]) >= 0 && number(r[7]) <= 2 && clear(pair,a,p) &&
                    clear(pair,b,{number(r[5]),number(r[6])}) &&
                    !std::ranges::any_of(old_queries.at(a),[&](Point2d n){ return std::hypot(n.x-p.x,n.y-p.y) <= 3; }),
                "Facet colour witness is not independent of the frozen training and original audit centres");
        ++checked;
    }
    return checked;
}

struct DirectionCheck {
    std::size_t measured = 0, confirmed = 0, emitted = 0, protected_cells = 0;
};
DirectionCheck verify_directions(const fs::path &root,const fs::path &prior,const fs::path &camera_root,
                                 const RgbImage &status,const Table &manifest,const Table &samples) {
    const auto prior_status = read_rgb8(prior/"surface-status.png"), kind = read_rgb8(root/"sample-kind.png");
    require(prior_status.width == status.width && prior_status.height == status.height &&
                kind.width == status.width && kind.height == status.height,"Direction proof uses a different sphere grid");
    constexpr std::array<std::array<std::uint8_t,3>,3> palette{{{19,27,36},{66,226,145},{70,166,247}}};
    const auto count = status.width*status.height;
    std::vector<std::uint8_t> sample_kind(count);
    DirectionCheck result;
    for (std::size_t i = 0; i < count; ++i) {
        const std::array old_rgb{prior_status.pixels[3*i],prior_status.pixels[3*i+1],prior_status.pixels[3*i+2]};
        const std::array layer_rgb{kind.pixels[3*i],kind.pixels[3*i+1],kind.pixels[3*i+2]};
        const auto it = std::ranges::find(palette,layer_rgb);
        require(it != palette.end(),"Unknown directional sample type");
        sample_kind[i] = std::uint8_t(it-palette.begin());
        if (old_rgb != palette[0]) {
            require(std::equal(old_rgb.begin(),old_rgb.end(),status.pixels.begin()+3*i) &&
                        sample_kind[i] == (old_rgb == palette[1] ? 1 : 0),
                    "Directional layer altered a modelled finite-depth ray");
            ++result.protected_cells;
        } else {
            require(sample_kind[i] != 1,"An angular assumption was labelled finite depth");
        }
    }

    const auto table = camera_csv(camera_root/"cameras.csv",17);
    require(table.rows.size() == manifest.size(),"Common-direction camera binding differs");
    std::vector<RotationCamera> cameras;
    for (std::size_t i = 0; i < manifest.size(); ++i) {
        const auto &row = table.rows[i];
        const auto w = index(manifest[i][1]), h = index(manifest[i][2]);
        const auto sx = double(w)/number(row[2]), sy = double(h)/number(row[3]);
        require(index(row[0]) == i && sx == sy && std::isfinite(sx) && sx > 0,
                "Unexpected native camera lift for spherical direction");
        Homography rotation{};
        for (std::size_t k = 0; k < rotation.size(); ++k)
            rotation[k] = number(row[8+k]);
        cameras.emplace_back(PinholeIntrinsics{w,h,number(row[4])*sx,number(row[5])*sx,
            (number(row[6])+.5)*sx-.5,(number(row[7])+.5)*sx-.5},rotation,
            table.division ? number(row[17]) : 0);
    }
    using Key = std::tuple<std::size_t,std::size_t,std::size_t>;
    std::map<Key,bool> confirmed;
    const auto audit = csv(root/"directional-audit.csv",12,16'000'000);
    for (const auto &r : audit) {
        const auto i = index(r[1]), a = index(r[2]), b = index(r[3]);
        require(i < count && a < b && b < cameras.size() &&
                    std::equal(palette[0].begin(),palette[0].end(),prior_status.pixels.begin()+3*i),
                "Directional audit tried to fill a modelled depth ray");
        const bool pass = index(r[8]) == 1 && number(r[9]) >= 0 && number(r[9]) <= 2;
        require(bool(index(r[10])) == pass,"A directional witness bypassed the original RGB limit");
        require(confirmed.emplace(Key{i,a,b},pass).second,"Duplicate original direction-pair trial");
        ++result.measured;
        result.confirmed += pass;
    }
    for (const auto &r : samples) {
        const auto i = index(r[0]), owner = index(r[1]), peer = index(r[4]);
        require(i < count && sample_kind[i] != 0,"An emitted colour has no declared provenance type");
        if (sample_kind[i] != 2)
            continue;
        require(confirmed.at({i,std::min(owner,peer),std::max(owner,peer)}),
                "An emitted angular colour has no original RGB match");
        const auto ray = equirectangular_direction({double(i%status.width),double(i/status.width)},
                                                   status.width,status.height);
        const auto p = cameras.at(owner).original_coordinate(ray), q = cameras.at(peer).original_coordinate(ray);
        require(p && q && std::hypot(p->x-number(r[2]),p->y-number(r[3])) < 1e-6 &&
                    std::hypot(q->x-number(r[5]),q->y-number(r[6])) < 1e-6,
                "Directional colour is sampled away from its acquired output ray");
        ++result.emitted;
    }
    require(result.emitted == std::size_t(std::ranges::count(sample_kind,2)),
            "The angular source map and independent RGB ledger differ");
    return result;
}

struct ContextCheck {
    std::size_t retried = 0, confirmed = 0, unchanged = 0;
};
ContextCheck verify_direction_context(const fs::path &root,const fs::path &prior) {
    const auto before = csv(prior/"directional-audit.csv",12,16'000'000);
    const auto after = csv(root/"directional-audit.csv",12,16'000'000);
    const auto contexts = csv(root/"directional-context.csv",5,16'000'000);
    require(before.size() == after.size(),"Wider context changed the fixed direction sample set");
    using Key = std::pair<std::size_t,std::size_t>;
    std::map<Key,std::size_t> by_attempt;
    for (std::size_t i = 0; i < contexts.size(); ++i) {
        const auto &r = contexts[i];
        const auto fine = index(r[2]), coarse = index(r[3]);
        require(fine >= 3 && fine < 12 && coarse == std::min(std::size_t{12},2*fine) &&
                    by_attempt.emplace(Key{index(r[0]),index(r[1])},i).second,
                "Invalid or repeated wider-context attempt");
    }
    ContextCheck result;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto &old = before[i], &now = after[i];
        require(std::equal(old.begin(),old.begin()+6,now.begin()),"Wider context moved a frozen source query");
        const auto context = by_attempt.find({index(old[0]),index(old[1])});
        if (context == by_attempt.end()) {
            require(old == now,"Wider context changed a query without a texture failure");
            ++result.unchanged;
            continue;
        }
        require(old[8] == "0" && old[10] == "0" && old[11] == contexts[context->second][4] &&
                    (old[11] == "source_low_texture" || old[11] == "source_aperture"),
                "Wider context overrode an observable fine-scale result");
        ++result.retried;
        result.confirmed += index(now[10]) == 1;
        by_attempt.erase(context);
    }
    require(by_attempt.empty(),"Wider context has no corresponding frozen query");
    return result;
}
} // namespace

int main(int argc,char **argv) try {
    require(argc >= 4,"Supply SPHERICAL_DEPTH_OUTPUT [--before PRIOR_OUTPUT] [--fit-binding CAMERA_REVIEW TRACKS] [--verify-directions CAMERA_REVIEW] [--direction-context-before SINGLE_SCALE_OUTPUT] ORIGINAL_0 ORIGINAL_1 ...");
    const fs::path root(argv[1]);
    std::optional<fs::path> before;
    std::optional<std::array<fs::path,2>> fit_binding;
    std::optional<fs::path> direction_binding;
    std::optional<fs::path> context_before;
    int first = 2;
    for (; first < argc; ++first) {
        const std::string_view option(argv[first]);
        if (option == "--before") {
            require(first+1 < argc,"Missing prior spherical output directory");
            before = argv[++first];
        } else if (option == "--fit-binding") {
            require(first+2 < argc,"Missing fitting camera or track directory");
            fit_binding = std::array{fs::path(argv[first+1]),fs::path(argv[first+2])};
            first += 2;
        } else if (option == "--verify-directions") {
            require(first+1 < argc,"Missing common-direction camera directory");
            direction_binding = argv[++first];
        } else if (option == "--direction-context-before") {
            require(first+1 < argc,"Missing archived single-scale directional output");
            context_before = argv[++first];
        } else {
            break;
        }
    }
    const auto manifest = csv(root/"original-images.csv",4);
    require(manifest.size() == std::size_t(argc-first) && manifest.size() <= 15,
            "Original image inputs differ from binding");
    int width = 0,height = 0,channels = 0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load((root/"depth-diagnostic-rgba.png").string().c_str(),&width,&height,&channels,4),stbi_image_free);
    const auto status = read_rgb8(root/"surface-status.png"), evidence = read_rgb8(root/"source-evidence.png");
    require(rgba && channels == 4 && width == 2*height && height > 0 &&
            std::size_t(width) == status.width && std::size_t(height) == status.height &&
            evidence.width == status.width && evidence.height == status.height,"Wrong spherical-depth PNG format");
    constexpr std::array<std::array<std::uint8_t,3>,5> palette{{
        {19,27,36},{116,98,164},{111,127,144},{247,114,70},{66,226,145}}};
    const auto count = status.width*status.height;
    std::array<std::size_t,palette.size()> hist{};
    std::vector<bool> colour(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto state = std::ranges::find(palette,
            std::array{status.pixels[3*i],status.pixels[3*i+1],status.pixels[3*i+2]});
        require(state != palette.end(),"Unrecognized spherical-depth evidence colour");
        ++hist[std::size_t(state-palette.begin())];
        colour[i] = state == palette.end()-1;
        const auto owner = evidence.pixels[3*i+2];
        const auto bits = unsigned(evidence.pixels[3*i]) | (unsigned(evidence.pixels[3*i+1])<<8);
        require(rgba.get()[4*i+3] == (colour[i] ? 255 : 0),"Image alpha does not follow corroboration");
        if (colour[i])
            require(owner && owner <= manifest.size() && (bits&(1u<<(owner-1))) &&
                    std::popcount(bits) >= 2 && (bits>>manifest.size()) == 0,
                    "A rendered centre lacks two bound RGB sources");
        else
            require(!owner && !bits && !rgba.get()[4*i] && !rgba.get()[4*i+1] && !rgba.get()[4*i+2],
                    "An unsupported centre contains a colour or source");
    }
    const auto sample_rows = csv(root/"rgb-samples.csv",7,32'000'000);
    require(sample_rows.size() == hist.back(),"The RGB ledger omitted or added a rendered centre");
    struct Probe { std::size_t row, side; Point2d coordinate; };
    std::vector<std::vector<Probe>> per_source(manifest.size());
    std::vector<std::array<Colour,2>> samples(sample_rows.size());
    std::vector<bool> visited(count);
    for (std::size_t i = 0; i < sample_rows.size(); ++i) {
        const auto &r = sample_rows[i];
        const auto pixel = index(r[0]), owner = index(r[1]), peer = index(r[4]);
        require(pixel < count && !visited[pixel] && colour[pixel] && owner < manifest.size() &&
                    peer < manifest.size() && owner != peer && evidence.pixels[3*pixel+2] == owner+1,
                "RGB ledger contains an unobserved or duplicate pixel");
        const auto bits = unsigned(evidence.pixels[3*pixel]) | (unsigned(evidence.pixels[3*pixel+1])<<8);
        require(bits&(1u<<peer),"The recorded peer did not corroborate its pixel");
        visited[pixel] = true;
        per_source[owner].push_back({i,0,{number(r[2]),number(r[3])}});
        per_source[peer].push_back({i,1,{number(r[5]),number(r[6])}});
    }
    std::array<double,256> lookup{};
    for (std::size_t i = 0; i < lookup.size(); ++i)
        lookup[i] = srgb_to_linear(i/255.);
    for (std::size_t f = 0; f < manifest.size(); ++f) {
        const auto &r = manifest[f];
        const auto im = read_rgb8(argv[first+f],maximum_original_image_pixels);
        require(index(r[0]) == f && im.width == index(r[1]) && im.height == index(r[2]) &&
                    rgb8_fingerprint(im) == std::stoull(r[3]),"Original RGB binding differs from composition");
        for (const auto &q : per_source[f])
            samples[q.row][q.side] = sample(im,q.coordinate,lookup);
    }
    double disagreement = 0;
    int code_error = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto pixel = index(sample_rows[i][0]);
        for (std::size_t c = 0; c < 3; ++c) {
            disagreement = std::max(disagreement,std::abs(samples[i][0][c]-samples[i][1][c]));
            const int expected = int(std::lround(255*linear_to_srgb(samples[i][0][c])));
            code_error = std::max(code_error,std::abs(expected-int(rgba.get()[4*pixel+c])));
        }
    }
    require(disagreement <= NativeBlendConfig{}.maximum_colour_difference+1e-12 && code_error <= 1,
            "Rendered RGB does not match the two bound original samples");
    std::size_t wrap_pairs = 0;
    for (std::size_t y = 0; y < status.height; ++y)
        wrap_pairs += colour[y*status.width] && colour[(y+1)*status.width-1];
    const auto witnesses = fit_binding
        ? std::optional(verify_facet_witnesses(root.parent_path(),(*fit_binding)[0],(*fit_binding)[1],manifest))
        : std::nullopt;
    require(!direction_binding || before.has_value(),"Directional verification needs the protected depth output");
    require(!context_before || direction_binding.has_value(),"Wider context verification needs the common-direction cameras");
    const auto directions = direction_binding ? std::optional(verify_directions(root,*before,*direction_binding,
        status,manifest,sample_rows)) : std::nullopt;
    const auto context = context_before ? std::optional(verify_direction_context(root,*context_before)) : std::nullopt;
    std::cout << std::setprecision(17) << "{\"all_rgba_pixels_checked\":" << count
              << ",\"unobserved_centres\":" << hist[0] << ",\"reciprocal_unproved_centres\":" << hist[1]
              << ",\"no_rgb_witness_centres\":" << hist[2] << ",\"colour_disagreement_centres\":" << hist[3]
              << ",\"original_sample_pairs_checked\":" << hist[4] << ",\"corroborated_wrap_pairs\":" << wrap_pairs
              << ",\"maximum_source_rgb_difference\":" << disagreement
              << ",\"maximum_output_code_error\":" << code_error;
    if (witnesses)
        std::cout << ",\"additional_facet_witnesses_checked\":" << *witnesses;
    if (directions)
        std::cout << ",\"directional_audit_rows_checked\":" << directions->measured
                  << ",\"confirmed_directional_pairs_checked\":" << directions->confirmed
                  << ",\"emitted_directional_rays_checked\":" << directions->emitted
                  << ",\"finite_depth_states_unchanged\":" << directions->protected_cells;
    if (context)
        std::cout << ",\"wider_context_queries_checked\":" << context->retried
                  << ",\"wider_context_confirmations_checked\":" << context->confirmed
                  << ",\"unretried_direction_queries_unchanged\":" << context->unchanged;
    if (before) {
        int w = 0,h = 0,c = 0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> prior(
            stbi_load((*before/"depth-diagnostic-rgba.png").string().c_str(),&w,&h,&c,4),stbi_image_free);
        require(prior && w == width && h == height && c == 4,"Prior RGBA does not match the fixed sphere grid");
        std::size_t original = 0, gained = 0, lost = 0, lost_to_colour_disagreement = 0, changed_retained = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto old_alpha = prior.get()[4*i+3];
            require(old_alpha == 0 || old_alpha == 255,"Prior alpha is not binary");
            const bool old = old_alpha == 255;
            original += old;
            gained += !old && colour[i];
            lost += old && !colour[i];
            lost_to_colour_disagreement += old && !colour[i] &&
                std::equal(palette[3].begin(),palette[3].end(),status.pixels.begin()+3*i);
            changed_retained += old && colour[i] &&
                !std::equal(prior.get()+4*i,prior.get()+4*i+3,rgba.get()+4*i);
        }
        std::cout << ",\"prior_corroborated_centres\":" << original << ",\"new_corroborated_centres\":" << gained
                  << ",\"prior_corroborated_centres_lost\":" << lost
                  << ",\"prior_lost_to_colour_disagreement\":" << lost_to_colour_disagreement
                  << ",\"retained_centres_changed_rgb\":" << changed_retained;
    }
    std::cout << "}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
