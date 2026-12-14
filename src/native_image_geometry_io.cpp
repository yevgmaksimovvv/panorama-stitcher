#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_sensor_map.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/harris.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <stdexcept>

namespace panorama {
namespace {
using Colour = detail::raster::Colour;
constexpr Colour green{20, 180, 70}, amber{235, 170, 0}, red{235, 40, 40}, purple{180, 40, 210},
    gray{145, 150, 155};
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save native geometry evidence");
}
Colour colour(const NativeGeometryObservation &o) {
    if(o.status=="native_sampling_work_or_metric_unproved" || o.status=="native_nonlinear_mapping_unproved")
        return purple;
    if (!o.eligible)
        return gray;
    if (!o.match_valid)
        return purple;
    return o.symmetric_drift <= 1 ? green : o.symmetric_drift <= 2 ? amber : red;
}
void dot(detail::raster::Canvas &canvas, int x, int y, Colour c) {
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const auto xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < int(canvas.image.width) && yy < int(canvas.image.height)) {
                const auto p = 3 * (std::size_t(yy) * canvas.image.width + std::size_t(xx));
                for (std::size_t k = 0; k < 3; ++k)
                    canvas.image.pixels[p + k] = c[k];
            }
        }
}
void line(detail::raster::Canvas &canvas, int x0, int y0, int x1, int y1, Colour c) {
    const auto dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1, dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    auto error = dx + dy;
    for (std::size_t work = 0; work < 4096; ++work) {
        if (x0 >= 0 && y0 >= 0 && x0 < int(canvas.image.width) && y0 < int(canvas.image.height)) {
            const auto p = 3 * (std::size_t(y0) * canvas.image.width + std::size_t(x0));
            for (std::size_t k = 0; k < 3; ++k)
                canvas.image.pixels[p + k] = c[k];
        }
        if (x0 == x1 && y0 == y1)
            return;
        const auto e = 2 * error;
        if (e >= dy) {
            error += dy;
            x0 += sx;
        }
        if (e <= dx) {
            error += dx;
            y0 += sy;
        }
    }
    throw std::runtime_error("Native geometry diagnostic line escaped drawing budget");
}
struct Fit {
    double x, y, sx, sy;
};
Fit fitted(const RgbImage &image, std::size_t x, std::size_t y, std::size_t width, std::size_t height) {
    const auto ratio = std::min(double(width) / image.width, double(height) / image.height);
    const auto w = std::max<std::size_t>(1, std::size_t(image.width * ratio)),
               h = std::max<std::size_t>(1, std::size_t(image.height * ratio));
    return {double(x + (width - w) / 2), double(y + (height - h) / 2), double(w) / image.width,
            double(h) / image.height};
}
std::pair<int, int> display_point(Fit fit, Point2d p) {
    return {int(std::lround(fit.x + (p.x + .5) * fit.sx - .5)),
            int(std::lround(fit.y + (p.y + .5) * fit.sy - .5))};
}
std::optional<std::array<std::uint8_t, 3>> sample(const RgbImage &image, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > image.width - 1 ||
        p.y > image.height - 1)
        return {};
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto u = p.x - x, v = p.y - y;
    std::array<double, 3> rgb{};
    for (std::size_t dy = 0; dy < 2; ++dy)
        for (std::size_t dx = 0; dx < 2; ++dx) {
            const auto w = (dx ? u : 1 - u) * (dy ? v : 1 - v);
            if (!w)
                continue;
            const auto q =
                std::min(y + dy, image.height - 1) * image.width + std::min(x + dx, image.width - 1);
            for (std::size_t c = 0; c < 3; ++c)
                rgb[c] += w * srgb_to_linear(image.pixels[3 * q + c] / 255.);
        }
    std::array<std::uint8_t, 3> out;
    for (std::size_t c = 0; c < 3; ++c)
        out[c] = std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(rgb[c], 0., 1.))));
    return out;
}
RgbImage crop(const RgbImage &image, Point2d centre,
              const std::function<std::optional<Point2d>(Point2d)> &map = {}) {
    RgbImage out{61, 61, std::vector<std::uint8_t>(61 * 61 * 3)};
    for (std::size_t y = 0; y < 61; ++y)
        for (std::size_t x = 0; x < 61; ++x) {
            const Point2d p{centre.x + double(x) - 30, centre.y + double(y) - 30};
            const auto q = map ? map(p) : std::optional{p};
            const auto rgb = q ? sample(image, *q) : std::nullopt;
            const auto value = rgb.value_or(Colour{238, 242, 246});
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * 61 + x) + c] = value[c];
        }
    return out;
}
} // namespace

void write_native_failure_regions(const std::filesystem::path &file,const NativeImageGeometryAudit &audit) {
    const auto &c=audit.configuration;
    validate_native_image_geometry_config(c);
    const auto cells=c.columns*c.rows;
    if (!audit.processing_completed || audit.columns!=c.columns || audit.rows!=c.rows ||
        audit.observations.size()!=2*cells*audit.pairs.size())
        throw std::invalid_argument("Incomplete native geometry evidence for failure regions");

    std::ofstream out(file);
    out<<std::setprecision(17)
       <<"pair,reverse,source,target,first_cell,windows,confirmed_displacements,unmeasured,"
         "source_min_x,source_min_y,source_max_x,source_max_y,max_confirmed_drift,"
         "most_common_unmeasured_reason,reason_windows\n";
    for (std::size_t p=0;p<audit.pairs.size();++p) {
        const auto &pair=audit.pairs[p];
        if (pair.supported || (!pair.required && !pair.assessable)) continue;
        for (std::size_t side=0;side<2;++side) {
            const auto observations=std::span(audit.observations).subspan((2*p+side)*cells,cells);
            std::vector<std::uint8_t> remaining(cells);
            for (std::size_t k=0;k<cells;++k) {
                const auto &o=observations[k];
                remaining[k]=o.eligible && (!o.match_valid || o.symmetric_drift>c.maximum_p95_drift);
            }
            for (std::size_t seed=0;seed<cells;++seed) {
                if (!remaining[seed]) continue;
                std::vector<std::size_t> component{seed};
                remaining[seed]=0;
                auto minimum=observations[seed].source_point,maximum=minimum;
                std::size_t displaced=0;
                double max_drift=-1.;
                std::map<std::string_view,std::size_t> reasons;
                for (std::size_t i=0;i<component.size();++i) {
                    const auto k=component[i];
                    const auto &o=observations[k];
                    minimum.x=std::min(minimum.x,o.source_point.x);
                    minimum.y=std::min(minimum.y,o.source_point.y);
                    maximum.x=std::max(maximum.x,o.source_point.x);
                    maximum.y=std::max(maximum.y,o.source_point.y);
                    if (o.match_valid && o.status=="native_drift_exceeded") {
                        ++displaced;
                        max_drift=std::max(max_drift,o.symmetric_drift);
                    } else {
                        ++reasons[o.status];
                    }
                    for (auto next:{k%c.columns?k-1:cells,k%c.columns+1<c.columns?k+1:cells,
                                   k>=c.columns?k-c.columns:cells,k+c.columns<cells?k+c.columns:cells}) {
                        if (next<cells && remaining[next]) {
                            remaining[next]=0;
                            component.push_back(next);
                        }
                    }
                }
                const auto reason=std::ranges::max_element(reasons,{},&decltype(reasons)::value_type::second);
                const auto &first=observations[seed];
                out<<p<<','<<side<<','<<first.source<<','<<first.target<<','<<seed<<','<<component.size()
                   <<','<<displaced<<','<<component.size()-displaced<<','<<minimum.x<<','<<minimum.y
                   <<','<<maximum.x<<','<<maximum.y<<','<<max_drift<<','
                   <<(reason==reasons.end()?std::string_view{}:reason->first)<<','
                   <<(reason==reasons.end()?0:reason->second)<<'\n';
            }
        }
    }
    finish(out);
}
void write_native_image_geometry(const std::filesystem::path &root, std::span<const RgbImage> images,
                                 std::span<const Homography> poses, const NativeImageGeometryAudit &audit,
                                 const NativeImageGeometryConfig &c, bool previews) {
    namespace fs = std::filesystem;
    if (fs::exists(root) || !audit.processing_completed || poses.size() != images.size() ||
        audit.configuration != c || audit.original_poses.size() != poses.size() ||
        !std::equal(poses.begin(), poses.end(), audit.original_poses.begin()) ||
        audit.original_fingerprints.size() != images.size() || audit.columns != c.columns ||
        audit.rows != c.rows || audit.observations.size() != audit.pairs.size() * 2 * c.columns * c.rows)
        throw std::invalid_argument("Incomplete or existing native image-geometry output");
    if (!native_camera_snapshot_matches(audit) || !native_projective_lens_snapshot_matches(audit) || audit.original_sizes.size() != images.size() ||
        (!audit.source_deformations.empty() && audit.source_deformations.size() != images.size()) ||
        (!audit.source_meshes.empty() && audit.source_meshes.size()!=images.size()))
        throw std::invalid_argument("Native geometry export map slots differ");
    if(!audit.source_projective_lenses.empty()) {
        if(audit.source_projective_lenses.size()!=images.size()||!audit.source_cameras.empty()||!audit.source_meshes.empty()||!audit.source_deformations.empty())
            throw std::invalid_argument("Native projective lens export map slots differ");
        for(std::size_t f=0;f<images.size();++f){const auto &s=audit.source_projective_lenses[f];
            if(s.width()!=images[f].width||s.height()!=images[f].height||s.homography()!=poses[f]||!s.certificate().injective)
                throw std::invalid_argument("Native projective lens export source context changed");}
    }
    if (!audit.source_cameras.empty()) {
        if (!audit.source_meshes.empty() ||
            std::any_of(audit.source_deformations.begin(), audit.source_deformations.end(),
                        [](const auto &d) { return d && !certify_rotation_sensor_field(*d); }) ||
            !rotation_camera_pose_context_matches(audit.source_cameras, poses))
            throw std::invalid_argument("Native camera export map context differs");
        for (std::size_t f = 0; f < images.size(); ++f) {
            const auto &k = audit.source_cameras[f].intrinsics();
            if (k.width != images[f].width || k.height != images[f].height)
                throw std::invalid_argument("Native camera export source dimensions differ");
        }
    }
    for (std::size_t i = 0; i < images.size(); ++i)
        if (rgb8_fingerprint(images[i]) != audit.original_fingerprints[i] ||
            audit.original_sizes[i] != std::array{images[i].width, images[i].height})
            throw std::invalid_argument("Native geometry export original RGB changed");
    for (const auto &field : audit.source_deformations)
        if (field)
            (void)local_displacement(*field, {.5, .5});
    const bool common=c.sampling==NativePatchSampling::common_footprint;
    if(common ? audit.sampling_reference_poses.size()!=images.size():!audit.sampling_reference_poses.empty())
        throw std::invalid_argument("Native audit frozen sampling context differs");
    for(const auto&h:audit.sampling_reference_poses)if(!invert_homography(h))
        throw std::invalid_argument("Native audit sampling snapshot is singular");
    if(!audit.source_meshes.empty())for(std::size_t f=0;f<images.size();++f)
        if(audit.source_meshes[f].width()!=images[f].width || audit.source_meshes[f].height()!=images[f].height || !audit.source_meshes[f].certificate().injective)
            throw std::invalid_argument("Native audit export mesh context differs");
    fs::create_directories(root);
    if(!audit.source_projective_lenses.empty()) {
        std::ofstream sources(root/"source-projective-lenses.csv");
        sources<<std::setprecision(17)<<"frame,rgb_fingerprint,width,height,beta,radius_squared,h0,h1,h2,h3,h4,h5,h6,h7,h8,numerator_lower,numerator_upper,reversed,model_fingerprint\n";
        for(std::size_t f=0;f<audit.source_projective_lenses.size();++f){const auto &s=audit.source_projective_lenses[f];const auto &c=s.certificate();
            sources<<f<<','<<audit.original_fingerprints[f]<<','<<s.width()<<','<<s.height()<<','<<s.division_coefficient()<<','<<s.radius_squared();
            for(auto v:s.homography())sources<<','<<v;sources<<','<<c.numerator_lower<<','<<c.numerator_upper<<','<<c.reverses_orientation<<','<<audit.source_projective_lens_fingerprints[f]<<'\n';}
        finish(sources);
    }
    if (!audit.source_cameras.empty()) {
        std::ofstream cameras(root / "source-cameras.csv");
        const bool division = std::any_of(audit.source_cameras.begin(), audit.source_cameras.end(),
                                          [](const auto &c) { return c.division_coefficient() != 0; });
        cameras << std::setprecision(17)
                << "frame,rgb_fingerprint,width,height,fx,fy,cx,cy,r0,r1,r2,r3,r4,r5,r6,r7,r8";
        if (division)
            cameras << ",division_coefficient,division_radius_squared";
        cameras << '\n';
        for (std::size_t f = 0; f < audit.source_cameras.size(); ++f) {
            const auto &camera = audit.source_cameras[f];
            const auto &k = camera.intrinsics();
            cameras << f << ',' << audit.original_fingerprints[f] << ',' << k.width << ',' << k.height << ','
                    << k.fx << ',' << k.fy << ',' << k.cx << ',' << k.cy;
            for (auto v : camera.camera_to_world())
                cameras << ',' << v;
            if (division)
                cameras << ',' << camera.division_coefficient() << ',' << camera.aperture_radius_squared();
            cameras << '\n';
        }
        finish(cameras);
        std::ofstream binding(root / "source-camera-context.csv");
        binding << "frame,camera_context_fingerprint\n";
        for (std::size_t f = 0; f < audit.source_cameras.size(); ++f)
            binding << f << ',' << audit.source_camera_fingerprints[f] << '\n';
        finish(binding);
    }
    if (uses_source_harris_queries(c.query_placement)) {
        std::ofstream queries(root / "query-policy.csv");
        const HarrisConfig h;
        auto n = NmsConfig{};
        if (c.query_placement == NativeQueryPlacement::source_harris_positive)
            n.relative_threshold = 0;
        queries << "policy,version,detector,pre_sigma,tensor_sigma,k,nms_radius,relative_threshold,absolute_"
                   "threshold,selection\n"
                << (c.query_placement == NativeQueryPlacement::source_harris_positive
                        ? "source_harris_positive"
                        : "source_harris")
                << ",1,own_harris," << h.pre_sigma << ',' << h.tensor_sigma << ',' << h.k << ',' << n.radius
                << ',' << n.relative_threshold << ',' << n.absolute_threshold
                << ",strongest_source_response_per_cell\n";
        finish(queries);
    }
    if (c.descriptor == NativePatchDescriptor::gaussian_grid) {
        std::ofstream descriptor(root / "descriptor-operator.csv");
        descriptor << "operator,version,sigma,radius,space,padding,normalization_order\n"
                   << "gaussian_grid,1,1,3,frozen_source_lattice,none,after_filter\n";
        finish(descriptor);
    }
    if (c.descriptor == NativePatchDescriptor::colour_window_means) {
        std::ofstream descriptor(root / "descriptor-operator.csv");
        descriptor << "operator,version,radius,space,padding,normalization_order\ncolour_window_means,1,"
                   << c.colour_window_radius << ",frozen_source_lattice,none,after_mean\n";
        finish(descriptor);
    }
    if(common) {
        std::ofstream policy(root/"sampling.csv"),reference(root/"sampling-poses.csv"),work(root/"sampling-work.csv");
        policy<<"mode,version,response,lattice,maximum_work\ncommon_footprint,3,unit_box_bilinear_quadratic_bspline,spd_common_lattice,"<<c.maximum_sampling_work<<'\n';
        reference<<std::setprecision(17)<<"frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for(std::size_t f=0;f<audit.sampling_reference_poses.size();++f) {reference<<f;for(auto x:audit.sampling_reference_poses[f])reference<<','<<x;reference<<'\n';}
        work<<"pair,unproved_sampling\n";for(std::size_t i=0;i<audit.pairs.size();++i)work<<i<<','<<audit.pairs[i].unproved_sampling<<'\n';
        finish(policy);finish(reference);finish(work);
    }
    if(c.search_support==NativeSearchSupport::acquired_translations) {
        std::ofstream policy(root/"search-support.csv"),domains(root/"search-domains.csv");
        policy<<"policy,version,descriptor_cropped,missing_pixel_padding,acquisition_boundary_accepted\nacquired_translations,2,0,0,0\n";
        domains<<std::setprecision(17)<<"observation,reverse,left,right,top,bottom,acquisition_sides\n";
        for(std::size_t i=0;i<audit.observations.size();++i) {
            const auto&o=audit.observations[i];
            for(unsigned reverse=0;reverse<2;++reverse) {
                const auto&d=reverse?o.backward_search_domain:o.forward_search_domain;
                if(d)domains<<i<<','<<reverse<<','<<d->left<<','<<d->right<<','<<d->top<<','<<d->bottom<<','<<unsigned(d->acquisition_sides)<<'\n';
            }
        }
        finish(policy);finish(domains);
    }
    if(!audit.source_meshes.empty()) {
        write_source_meshes(root/"source-mesh",audit.source_meshes);
    }
    if (c.maximum_inverse_iterations != 64) {
        std::ofstream work(root / "inverse-work.csv");
        work << "maximum_iterations\n" << c.maximum_inverse_iterations << '\n';
        finish(work);
    }
    if (c.channel) {
        std::ofstream appearance(root / "appearance.csv");
        appearance << "policy,channel\noriginal_rgb_channel," << *c.channel << '\n';
        finish(appearance);
    }
    std::ofstream config(root / "config.csv"), data(root / "observations.csv"), pairs(root / "pairs.csv"),
        matrices(root / "poses.csv"), sources(root / "sources.csv");
    config << std::setprecision(17)
           << "columns,rows,patch_radius,search_radius,minimum_matches,maximum_failure_cluster,minimum_"
              "stddev,minimum_corner_fraction,maximum_patch_distance,uniqueness_ratio,maximum_roundtrip,"
              "maximum_median_drift,maximum_p95_drift,minimum_match_fraction,minimum_hull_fraction\n"
           << c.columns << ',' << c.rows << ',' << c.patch_radius << ',' << c.search_radius << ','
           << c.minimum_matches << ',' << c.maximum_failure_cluster << ',' << c.minimum_stddev << ','
           << c.minimum_corner_fraction << ',' << c.maximum_patch_distance << ',' << c.uniqueness_ratio << ','
           << c.maximum_roundtrip << ',' << c.maximum_median_drift << ',' << c.maximum_p95_drift << ','
           << c.minimum_match_fraction << ',' << c.minimum_hull_fraction << '\n';
    data << std::setprecision(17)
         << "pair,reverse,cell,source,target,sx,sy,px,py,mx,my,rx,ry,source_std,corner,predicted_distance,"
            "best_distance,second_distance,backward_distance,roundtrip,forward_drift,backward_drift,"
            "symmetric_drift,eligible,match_valid,status\n";
    for (const auto &o : audit.observations)
        data << o.pair << ',' << unsigned(o.reverse) << ',' << o.cell << ',' << o.source << ',' << o.target
             << ',' << o.source_point.x << ',' << o.source_point.y << ',' << o.predicted.x << ','
             << o.predicted.y << ',' << o.matched.x << ',' << o.matched.y << ',' << o.returned.x << ','
             << o.returned.y << ',' << o.source_stddev << ',' << o.corner_fraction << ','
             << o.predicted_distance << ',' << o.best_distance << ',' << o.second_distance << ','
             << o.backward_distance << ',' << o.roundtrip << ',' << o.forward_drift << ',' << o.backward_drift
             << ',' << o.symmetric_drift << ',' << unsigned(o.eligible) << ',' << unsigned(o.match_valid)
             << ',' << o.status << '\n';
    pairs << std::setprecision(17)
          << "pair,first,second,required,assessable,supported,planned,eligible,matched,match_fraction,median_"
             "drift,p95_drift,drift_exceeded,largest_failure_cluster,hull_first,hull_second,reasons\n";
    std::size_t supported = 0, required = 0;
    for (std::size_t i = 0; i < audit.pairs.size(); ++i) {
        const auto &p = audit.pairs[i];
        supported += p.supported;
        required += p.required;
        pairs << i << ',' << p.first << ',' << p.second << ',' << unsigned(p.required) << ','
              << unsigned(p.assessable) << ',' << unsigned(p.supported) << ',' << p.planned << ','
              << p.eligible << ',' << p.matched << ',' << p.match_fraction << ',' << p.median_drift << ','
              << p.p95_drift << ',' << p.drift_exceeded << ',' << p.largest_failure_cluster << ','
              << p.hull_fraction[0] << ',' << p.hull_fraction[1] << ',';
        for (std::size_t j = 0; j < p.reasons.size(); ++j) {
            if (j)
                pairs << '|';
            pairs << p.reasons[j];
        }
        pairs << '\n';
        if (!previews)
            continue;
        using namespace detail::raster;
        Canvas sheet(1680, 1080);
        sheet.rectangle(0, 0, 1680, 100, ink);
        sheet.text(24, 20,
                   c.channel ? "NATIVE IMAGE GEOMETRY / ORIGINAL CHANNEL " + std::to_string(*c.channel)
                             : "NATIVE IMAGE GEOMETRY / ORIGINAL RGB ONLY",
                   3, white);
        sheet.text(24, 68, c.query_placement == NativeQueryPlacement::source_harris ? "SOURCE HARRIS CELLS / FIXED DESCRIPTOR / GREY CELLS REMAIN UNCONFIRMED" : c.descriptor == NativePatchDescriptor::gaussian_grid ? "COMMON FOOTPRINT / FIXED GAUSSIAN DESCRIPTOR / ORIGINAL PHOTO CROPS" : common?"COMMON FOOTPRINT / FROZEN GEOMETRIC BANDWIDTH / RAW PHOTO CROPS":"FIXED GRID / LOCAL SHIFT MEASURED - NO POSE UPDATES / BOTH DIRECTIONS IN CSV", 2,
                   white);
        sheet.fit(images[p.first], 24, 125, 800, 450, true);
        sheet.fit(images[p.second], 856, 125, 800, 450, true);
        const auto left = fitted(images[p.first], 24, 125, 800, 450),
                   right = fitted(images[p.second], 856, 125, 800, 450);
        const NativeGeometryObservation *selected = nullptr;
        for (const auto &o : audit.observations)
            if (o.pair == i) {
                const auto fit = o.reverse ? right : left;
                const auto [x, y] = display_point(fit, o.source_point);
                dot(sheet, x, y, colour(o));
                if (!o.reverse && o.eligible && o.best_distance >= 0) {
                    const auto [tx, ty] = display_point(right, o.matched);
                    line(sheet, x, y, tx, ty, colour(o));
                    dot(sheet, tx, ty, colour(o));
                }
                if (o.match_valid && (!selected || o.symmetric_drift > selected->symmetric_drift))
                    selected = &o;
            }
        sheet.text(24, 596, "GREEN <= 1 PX / YELLOW 1-2 / RED > 2 / PURPLE UNRESOLVED / GREY UNOBSERVABLE",
                   2);
        sheet.text(24, 626,
                   "PAIR F" + std::to_string(p.first) + "-F" + std::to_string(p.second) + " / MATCHED " +
                       std::to_string(p.matched) + " OF " + std::to_string(p.eligible) + " / P95 " +
                       std::to_string(p.p95_drift) + " NATIVE PX",
                   2);
        if (selected) {
            const auto back = invert_homography(poses[selected->target]);
            const auto h = back ? multiply_homographies(*back, poses[selected->source]) : std::nullopt;
            if (!h)
                throw std::logic_error("Native geometry crop pose unavailable");
            const auto field = [&](std::size_t s) -> const LocalDeformation * {
                return audit.source_deformations.empty() || !audit.source_deformations[s]
                           ? nullptr
                           : &*audit.source_deformations[s];
            };
            const auto *sf = field(selected->source), *tf = field(selected->target);
            const auto target_map = [&](Point2d p) {
                if(!audit.source_projective_lenses.empty())
                    return map_projective_lens_pair(audit.source_projective_lenses[selected->source],audit.source_projective_lenses[selected->target],p);
                if (!audit.source_cameras.empty()) {
                    if (sf || tf)
                        return map_rotation_sensor_pair(audit.source_cameras[selected->source],
                                                        audit.source_cameras[selected->target], sf, tf, p,
                                                        c.maximum_inverse_iterations);
                    const auto ray = audit.source_cameras[selected->source].original_direction(p);
                    return ray ? audit.source_cameras[selected->target].original_coordinate(*ray)
                               : std::nullopt;
                }
                if (!audit.source_meshes.empty()) {
                    const auto r = audit.source_meshes[selected->source].original_to_reference(p);
                    return r?audit.source_meshes[selected->target].query_reference(*r,c.maximum_inverse_iterations).point:std::nullopt;
                }
                if (!sf && !tf)
                    return project(*h, p);
                const auto &source = images[selected->source], &target = images[selected->target];
                return map_deformed_pair(*h, {source.width, source.height, sf},
                                         {target.width, target.height, tf}, p);
            };
            const auto a = crop(images[selected->source], selected->source_point),
                       b = crop(images[selected->target], selected->source_point, target_map);
            auto checker = a;
            for (std::size_t y = 0; y < 61; ++y)
                for (std::size_t x = 0; x < 61; ++x)
                    if ((x / 8 + y / 8) % 2)
                        for (std::size_t k = 0; k < 3; ++k)
                            checker.pixels[3 * (y * 61 + x) + k] = b.pixels[3 * (y * 61 + x) + k];
            sheet.fit(a, 24, 675, 520, 280, true);
            sheet.fit(b, 580, 675, 520, 280, true);
            sheet.fit(checker, 1136, 675, 520, 280, true);
            sheet.text(24, 974, "SOURCE ORIGINAL", 2);
            sheet.text(580, 974,
                       !audit.source_projective_lenses.empty() ? "TARGET WITH PROJECTIVE LENS MAP"
                       : !audit.source_cameras.empty()  ? sf || tf ? "TARGET WITH DEFORMED CAMERA RAYS"
                                                                  : "TARGET WITH PHYSICAL CAMERA RAYS"
                       : !audit.source_meshes.empty() ? "TARGET WITH ORIGINAL SOURCE MESH"
                       : sf || tf                     ? "TARGET WITH H AND LOCAL FIELDS"
                                                      : "TARGET WARPED WITH H ONLY",
                       2);
            sheet.text(1136, 974, "UNCORRECTED CHECKER", 2);
            sheet.text(24, 1010, "61 X 61 NATIVE PATCH / MAX MEASURED DRIFT / MEASURED SHIFT NEVER APPLIED",
                       2, muted);
        } else
            sheet.text(24, 760, "NO UNIQUE BIDIRECTIONAL NATIVE MATCH / UNKNOWN IS NOT ZERO ERROR", 2, muted);
        sheet.text(24, 1052,
                   p.supported ? "PAIR IMAGE EVIDENCE SUPPORTED - NOT CAMERA OR FINAL PANORAMA CERTIFICATION"
                               : "PAIR IMAGE EVIDENCE REFUSED - ALL FAILED GRID ATTEMPTS RETAINED",
                   2, muted);
        sheet.save(root / ("pair-F" + std::to_string(p.first) + "-F" + std::to_string(p.second) + ".png"));
    }
    matrices << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    sources << "frame,width,height,rgb_key\n";
    for (std::size_t i = 0; i < images.size(); ++i) {
        matrices << i;
        for (auto value : poses[i])
            matrices << ',' << value;
        matrices << '\n';
        sources << i << ',' << images[i].width << ',' << images[i].height << ','
                << audit.original_fingerprints[i] << '\n';
    }
    finish(config);
    finish(data);
    finish(pairs);
    finish(matrices);
    finish(sources);
    if (!audit.source_deformations.empty()) {
        std::ofstream frames(root / "deformation-frames.csv"),
            controls(root / "deformation-coefficients.csv");
        frames << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,bound_x,bound_y\n";
        controls << std::setprecision(17) << "frame,control,u,v,du,dv\n";
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto &field = audit.source_deformations[i];
            if (!field) {
                frames << i << ",0,0,0,0,0\n";
                continue;
            }
            frames << i << ',' << field->centres.size() << ',' << field->radius << ','
                   << field->lipschitz_bound << ',' << field->displacement_bound.x << ','
                   << field->displacement_bound.y << '\n';
            for (std::size_t k = 0; k < field->centres.size(); ++k)
                controls << i << ',' << k << ',' << field->centres[k].x << ',' << field->centres[k].y << ','
                         << field->coefficients[k].x << ',' << field->coefficients[k].y << '\n';
        }
        finish(frames);
        finish(controls);
    }
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"processing_completed\":true,\"own_cpp_original_image_audit\":true,\"original_rgb_only\":true,"
            "\"working_or_panorama_rgb_used\":false,\"pose_updates_applied\":false,\"all_fixed_grid_attempts_"
            "retained\":true,\"required_graph_connected\":"
         << (audit.required_graph_connected ? "true" : "false")
         << ",\"native_image_alignment_supported\":" << (audit.image_alignment_supported ? "true" : "false")
         << ",\"frames\":" << images.size() << ",\"original_pixels\":" << audit.original_pixels
         << ",\"source_mesh_warp\":" << (audit.source_meshes.empty() ? "false" : "true")
         << ",\"source_mesh_snapshot_exported\":" << (audit.source_meshes.empty() ? "false" : "true")
         << ",\"source_camera_warp\":" << (!audit.source_cameras.empty() ? "true" : "false")
         << ",\"camera_sensor_field_warp\":"
         << (!audit.source_cameras.empty() && !audit.source_deformations.empty() ? "true" : "false")
         << ",\"source_projective_lens_warp\":" << (!audit.source_projective_lenses.empty() ? "true" : "false")
         << ",\"source_camera_snapshot_exported\":" << (!audit.source_cameras.empty() ? "true" : "false")
         << ",\"division_lens_snapshot_exported\":"
         << ((std::any_of(audit.source_cameras.begin(), audit.source_cameras.end(),
                         [](const auto &camera) { return camera.division_coefficient() != 0; }) ||
              std::any_of(audit.source_projective_lenses.begin(),audit.source_projective_lenses.end(),
                          [](const auto &source){return source.division_coefficient()!=0;}))
                 ? "true"
                 : "false")
         << ",\"positive_camera_depth_before_matching\":"
         << (!audit.source_cameras.empty() ? "true" : "false") << ",\"camera_unobservable_centres\":"
         << std::count_if(audit.observations.begin(), audit.observations.end(),
                          [](const auto &o) { return o.status == "outside_camera_target_support"; })
         << ",\"sampling_mode\":\"" << (common ? "common_footprint" : "point")
         << "\",\"frozen_sampling_reference_exported\":" << (common ? "true" : "false")
         << ",\"sampling_operator_version\":" << (common ? 3 : 0)
         << ",\"search_support\":\"" << (c.search_support==NativeSearchSupport::acquired_translations?"acquired_translations_v2":"full_window")
         << "\",\"descriptor_operator\":\""
         << (c.descriptor == NativePatchDescriptor::gaussian_grid         ? "gaussian_grid_v1"
             : c.descriptor == NativePatchDescriptor::colour_window_means ? "colour_window_means_v1"
                                                                          : "pixel_values")
         << '"' << ",\"colour_window_radius\":"
         << (c.descriptor == NativePatchDescriptor::colour_window_means ? c.colour_window_radius : 0)
         << ",\"query_placement\":\""
         << (c.query_placement == NativeQueryPlacement::source_harris_positive ? "source_harris_positive_v1"
             : c.query_placement == NativeQueryPlacement::source_harris        ? "source_harris_v1"
                                                                               : "grid_centres")
         << '"' << ",\"unobservable_no_corner_attempts\":"
         << std::count_if(audit.observations.begin(), audit.observations.end(),
                          [](const auto &o) { return o.status == "source_no_harris_corner"; })
         << ",\"landmarks_certify_every_cell_pixel\":false"
         << ",\"planned_observations\":" << audit.observations.size() << ",\"pairs\":" << audit.pairs.size()
         << ",\"required_pairs\":" << required << ",\"supported_pairs\":" << supported
         << ",\"native_p95_drift_limit\":" << c.maximum_p95_drift
         << ",\"native_roundtrip_limit\":" << c.maximum_roundtrip
         << ",\"scene_independent\":false,\"native_geometry_certified\":false,\"native_photometry_"
            "validated\":false,\"native_quality_certified\":false,\"final_panorama_written\":false,"
            "\"training_run\":false";
    if (!audit.source_deformations.empty() || !audit.source_meshes.empty()) {
        std::size_t unproved = 0;
        for (const auto &p : audit.pairs)
            unproved += p.unproved_mappings;
        json << ",\"nonlinear_fields_applied\":true,\"field_snapshot_exported\":true,\"unproved_mappings\":"
             << unproved;
    }
    if(common){std::size_t unproved=0;for(const auto&p:audit.pairs)unproved+=p.unproved_sampling;json<<",\"unproved_sampling\":"<<unproved;}
    if (c.channel)
        json << ",\"original_rgb_channel\":" << *c.channel;
    if (c.maximum_inverse_iterations != 64)
        json << ",\"maximum_inverse_iterations\":" << c.maximum_inverse_iterations;
    json << "}\n";
    finish(json);
}
} // namespace panorama
