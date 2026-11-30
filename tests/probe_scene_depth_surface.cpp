#include "native_probe_io.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_geometry.hpp"
#include "panorama/resampling.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include "panorama/scene_bundle.hpp"
#include "panorama/scene_depth_surface.hpp"
#include "panorama/scene_depth_refinement.hpp"
#include "panorama/scene_depth_sweep.hpp"
#include "panorama/scene_native_reanchor.hpp"
#include "panorama/spherical_depth_composition.hpp"
#include "panorama/spherical_direction_layer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>

namespace {
using namespace panorama;
using namespace verification::native_io;

std::vector<SceneTrack> read_tracks(const fs::path &path) {
    std::vector<SceneTrack> out;
    std::vector<std::size_t> expected;
    for (const auto &r : csv(path/"tracks.csv",4)) {
        require(index(r[0]) == out.size() && (r[1] == "usable" || r[1] == "conflicting_same_frame"),
                "Unknown scene track disposition");
        SceneTrack t;
        t.status = r[1] == "usable" ? SceneTrackStatus::usable : SceneTrackStatus::conflicting_observations;
        t.source_matches = index(r[3]);
        out.push_back(std::move(t));
        expected.push_back(index(r[2]));
    }
    for (const auto &r : csv(path/"observations.csv",5,8'000'000))
        out.at(index(r[0])).observations.push_back({index(r[1]),{number(r[2]),number(r[3])},number(r[4])});
    for (std::size_t i = 0; i < out.size(); ++i)
        require(out[i].observations.size() == expected[i],"Scene track lost an original observation");
    return out;
}
RotationCamera lifted_camera(const RotationCamera &working, SeriesFrame size) {
    const auto &p = working.intrinsics();
    require(size.width*p.height == size.height*p.width,"Radial lens lift requires uniform sensor sampling");
    const double s = double(size.width)/p.width;
    return RotationCamera({size.width,size.height,p.fx*s,p.fy*s,(p.cx+.5)*s-.5,(p.cy+.5)*s-.5},
                          working.camera_to_world(),working.division_coefficient());
}
struct BoundFrame {
    std::uint64_t fingerprint = 0;
    Homography lift{}, to_working{};
    double reservation = 0;
    std::vector<std::optional<Point2d>> queries;
    std::vector<Point2d> fitting_centres;
};
bool reserved_query(const BoundFrame &frame, Point2d p) {
    return std::ranges::any_of(frame.queries,[&](const auto &centre) {
        return centre && std::max(std::abs(p.x-centre->x),std::abs(p.y-centre->y)) <= frame.reservation;
    });
}
bool near_fitting(const BoundFrame &frame, Point2d p,std::span<const Point2d> added = {}) {
    const auto near = [&](Point2d q) {
        return std::max(std::abs(p.x-q.x),std::abs(p.y-q.y)) <= frame.reservation;
    };
    return std::ranges::any_of(frame.fitting_centres,near) || std::ranges::any_of(added,near);
}
std::vector<InverseDepthRange> depth_domains(const SceneBundle &joint, std::span<const SceneTrack> tracks) {
    std::vector<InverseDepthRange> out(joint.cameras.size(),{std::numeric_limits<double>::infinity(),0});
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        if (!joint.points[i])
            continue;
        const auto p = *joint.points[i];
        for (const auto &o : tracks[i].observations) {
            const auto f = o.frame;
            const auto c = joint.centres[f], axis = joint.cameras[f].optical_axis();
            const auto z = (p.x-c.x)*axis.x+(p.y-c.y)*axis.y+(p.z-c.z)*axis.z;
            if (z > 0 && std::isfinite(1/z)) {
                out[f].far = std::min(out[f].far,1/z);
                out[f].near = std::max(out[f].near,1/z);
            }
        }
    }
    return out;
}
Homography relative_sampling(const Homography &from, const Homography &to) {
    const auto inverse = invert_homography(to);
    const auto relative = inverse ? multiply_homographies(*inverse,from) : std::nullopt;
    require(relative.has_value(),"Singular frozen pair sampling chart");
    return *relative;
}
Homography original_sampling(std::size_t from, std::size_t to, std::span<const BoundFrame> frames,
                             std::span<const Homography> sampling) {
    const auto relative = relative_sampling(sampling[from],sampling[to]);
    const auto target_chart = multiply_homographies(frames[to].lift,relative);
    const auto h = target_chart ? multiply_homographies(*target_chart,frames[from].to_working) : std::nullopt;
    require(h.has_value(),"Cannot lift frozen sampling pair");
    return *h;
}

std::vector<SceneTrackObservation> lifted_observations(const SceneTrack &track, std::span<const BoundFrame> frames) {
    auto out = track.observations;
    for (auto &o : out) {
        const auto lifted = project(frames[o.frame].lift,o.pixel);
        require(lifted.has_value(),"Cannot lift track observation");
        o.pixel = *lifted;
    }
    return out;
}

SceneBundle reanchor_native_rig(const fs::path &output, const std::function<RgbImage(std::size_t)> &read_frame,
                              std::span<const SceneTrack> tracks, const SceneBundle &joint,
                              std::span<const RotationCamera> cameras, std::span<const BoundFrame> frames,
                              std::span<const Homography> sampling, const NativeImageGeometryConfig &config) {
    using Request = std::pair<std::size_t,SceneTrackObservation>;
    std::map<std::pair<std::size_t,std::size_t>,std::array<std::vector<Request>,2>> batches;
    std::vector<SceneTrack> measured(tracks.size());
    std::vector<SceneTrackObservation> anchors(tracks.size());
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        if (!joint.points[i])
            continue;
        const auto native = lifted_observations(tracks[i],frames);
        std::optional<SceneTrackObservation> anchor;
        for (const auto &o : native) {
            if (!reserved_query(frames[o.frame],o.pixel) && (!anchor || o.weight > anchor->weight))
                anchor = o;
        }
        if (!anchor)
            continue;
        anchors[i] = *anchor;
        for (const auto &o : native) {
            if (o.frame == anchor->frame || reserved_query(frames[o.frame],o.pixel))
                continue;
            const auto [a,b] = std::minmax(anchor->frame,o.frame);
            batches[{a,b}][std::size_t(a != anchor->frame)].push_back({i,o});
        }
    }

    std::ofstream ledger(output/"native-reanchor-observations.csv"), track_report(output/"native-reanchor-tracks.csv"),
                  report(output/"native-refit.json"), starts(output/"native-reanchor-starts.csv");
    ledger << std::setprecision(17) << "track,source,target,source_x,source_y,predicted_x,predicted_y,matched_x,matched_y,"
               "weight,forward_drift_px,roundtrip_px,status\n";
    starts << std::setprecision(17) << "track,source,target,coarse_dx_native,coarse_dy_native,plain_status,started_status,used\n";
    std::size_t rows = 0, retained = 0, proposed_starts = 0, recovered = 0;
    for (const auto &[pair,directions] : batches) {
        const std::array slots{pair.first,pair.second};
        const std::array photos{read_frame(slots[0]),read_frame(slots[1])};
        require(rgb8_fingerprint(photos[0]) == frames[slots[0]].fingerprint &&
                    rgb8_fingerprint(photos[1]) == frames[slots[1]].fingerprint,
                "Original photograph changed during native remeasurement");
        std::optional<std::array<RgbImage,2>> working;
        if (frames[slots[0]].lift[0] > 1 || frames[slots[1]].lift[0] > 1)
            working = std::array{prepare_working_rgb(photos[0]).image,prepare_working_rgb(photos[1]).image};
        for (std::size_t d = 0; d < slots.size(); ++d) {
            if (directions[d].empty())
                continue;
            const auto a = slots[d], b = slots[1-d];
            const auto normal = cameras[a].optical_axis();
            std::vector<NativeMappedPointQuery> queries;
            for (const auto &[i,o] : directions[d]) {
                const auto point = *joint.points[i];
                queries.push_back({anchors[i].pixel,
                    [&,point](Point2d p) {
                        return map_scene_landmark_plane(cameras[a],cameras[b],joint.centres[a],joint.centres[b],point,normal,p);
                    },
                    [&,point](Point2d p) {
                        return map_scene_landmark_plane(cameras[b],cameras[a],joint.centres[b],joint.centres[a],point,normal,p);
                    }});
            }
            const auto no_start = std::numeric_limits<std::size_t>::max();
            std::vector<std::size_t> started(directions[d].size(),no_start);
            std::vector<Point2d> deltas(directions[d].size());
            if (working) {
                std::vector<NativeMappedPointQuery> coarse;
                for (const auto &[i,o] : directions[d]) {
                    const auto q = project(frames[a].to_working,anchors[i].pixel);
                    require(q.has_value(),"Cannot map native anchor to its bound working grid");
                    const auto point = *joint.points[i];
                    coarse.push_back({*q,
                        [&,point](Point2d p) {
                            return map_scene_landmark_plane(joint.cameras[a],joint.cameras[b],
                                joint.centres[a],joint.centres[b],point,normal,p);
                        },
                        [&,point](Point2d p) {
                            return map_scene_landmark_plane(joint.cameras[b],joint.cameras[a],
                                joint.centres[b],joint.centres[a],point,normal,p);
                        }});
                }
                const auto starts_on_working = measure_native_mapped_queries((*working)[d],(*working)[1-d],coarse,
                    config,{},relative_sampling(sampling[a],sampling[b]));
                for (std::size_t j = 0; j < starts_on_working.size(); ++j) {
                    const auto &m = starts_on_working[j];
                    if (!m.match_valid)
                        continue;
                    const auto predicted = project(frames[b].lift,m.predicted);
                    const auto matched = project(frames[b].lift,m.matched);
                    if (!predicted || !matched || reserved_query(frames[b],*matched))
                        continue;
                    const Point2d delta{matched->x-predicted->x,matched->y-predicted->y};
                    const auto i = directions[d][j].first;
                    const auto point = *joint.points[i];
                    deltas[j] = delta;
                    started[j] = queries.size();
                    ++proposed_starts;
                    queries.push_back({anchors[i].pixel,
                        [&,point,delta](Point2d p) -> std::optional<Point2d> {
                            const auto q = map_scene_landmark_plane(cameras[a],cameras[b],joint.centres[a],
                                joint.centres[b],point,normal,p);
                            if (!q)
                                return {};
                            const Point2d shifted{q->x+delta.x,q->y+delta.y};
                            const auto &k = cameras[b].intrinsics();
                            return inside_pixel_support(k.width,k.height,shifted.x,shifted.y,PixelSupport::complete_pixels)
                                ? std::optional(shifted) : std::nullopt;
                        },
                        [&,point,delta](Point2d p) {
                            return map_scene_landmark_plane(cameras[b],cameras[a],joint.centres[b],
                                joint.centres[a],point,normal,{p.x-delta.x,p.y-delta.y});
                        }});
                }
            }
            const auto observed = measure_native_mapped_queries(photos[d],photos[1-d],queries,config,{},
                                                               original_sampling(a,b,frames,sampling));
            for (std::size_t j = 0; j < directions[d].size(); ++j) {
                ++rows;
                const auto &[i,o] = directions[d][j];
                const auto eligible = [&](const NativeGeometryObservation &sample) {
                    return sample.match_valid && !reserved_query(frames[b],sample.matched);
                };
                const auto &direct = observed[j];
                const bool use_start = !eligible(direct) && started[j] != no_start && eligible(observed[started[j]]);
                const auto &m = use_start ? observed[started[j]] : direct;
                recovered += use_start;
                if (started[j] != no_start)
                    starts << i << ',' << a << ',' << b << ',' << deltas[j].x << ',' << deltas[j].y << ','
                           << direct.status << ',' << observed[started[j]].status << ',' << use_start << '\n';
                auto status = m.status;
                if (m.match_valid) {
                    if (reserved_query(frames[b],m.matched)) {
                        status = "reserved_native_correspondence";
                    } else {
                        status = "native_observation_added";
                        measured[i].observations.push_back({b,m.matched,o.weight});
                        ++retained;
                    }
                }
                ledger << i << ',' << a << ',' << b << ',' << m.source_point.x << ',' << m.source_point.y << ','
                       << m.predicted.x << ',' << m.predicted.y << ',' << m.matched.x << ',' << m.matched.y
                       << ',' << o.weight << ',' << m.forward_drift << ',' << m.roundtrip << ',' << status << '\n';
            }
        }
        std::cout << "Native reanchor pair " << pair.first << " and " << pair.second
                  << ", observations retained so far " << retained << std::endl;
    }
    ScenePositionSeed seed;
    seed.centres = joint.centres;
    seed.points.resize(tracks.size());
    std::size_t pairs = 0, multi = 0, seeded = 0;
    track_report << "track,observations,anchor,initialized\n";
    for (std::size_t i = 0; i < measured.size(); ++i) {
        auto &observations = measured[i].observations;
        if (!observations.empty()) {
            observations.push_back(anchors[i]);
            std::ranges::sort(observations,{},&SceneTrackObservation::frame);
            pairs += observations.size() == 2;
            multi += observations.size() >= 3;
            seed.points[i] = triangulate_fixed_scene_track(cameras,seed.centres,observations);
            seeded += seed.points[i].has_value();
        }
        track_report << i << ',' << observations.size() << ',' << anchors[i].frame << ',' << seed.points[i].has_value() << '\n';
    }
    const auto refined = refine_scene_bundle(cameras,measured,seed);
    const bool native_solved = refined.improved && refined.numerical_rank == refined.camera_parameters;
    report << std::boolalpha << std::setprecision(17) << "{\"attempted\":" << rows
           << ",\"observations_added\":" << retained << ",\"coarse_starts_proposed\":" << proposed_starts
           << ",\"observations_recovered_by_coarse_start\":" << recovered << ",\"remeasured_two_view_tracks\":" << pairs
           << ",\"remeasured_multiview_tracks\":" << multi << ",\"triangulated_tracks\":" << seeded
           << ",\"fitting_rank\":" << refined.numerical_rank << ",\"fitting_parameters\":" << refined.camera_parameters
           << ",\"refit_status\":\"" << refined.status << "\",\"improved_training\":" << refined.improved
           << ",\"accepted_steps\":" << refined.accepted_steps << ",\"objective_before\":" << refined.initial_loss
           << ",\"objective_after\":" << refined.final_loss;
    std::optional<SceneBundle> mixed;
    if (!native_solved && retained > 0) {
        // Keep the observed track graph. A lifted working-pixel residual
        // carries the sampling uncertainty of its original working grid.
        auto combined = std::vector<SceneTrack>(tracks.begin(),tracks.end());
        std::ofstream mixed_inputs(output/"native-mixed-input.csv");
        mixed_inputs << std::setprecision(17) << "track,frame,x,y,weight,pixel_sigma,remeasured\n";
        ScenePositionSeed mixed_seed;
        mixed_seed.centres = joint.centres;
        mixed_seed.points = joint.points;
        for (std::size_t i = 0; i < combined.size(); ++i) {
            if (!joint.points[i])
                continue;
            auto observations = lifted_observations(tracks[i],frames);
            for (auto &o : observations) {
                const auto corrected = std::ranges::find(measured[i].observations,o.frame,&SceneTrackObservation::frame);
                const bool fresh = corrected != measured[i].observations.end() && o.frame != anchors[i].frame;
                if (fresh)
                    o = *corrected;
                else
                    o.pixel_sigma = frames[o.frame].lift[0];
                mixed_inputs << i << ',' << o.frame << ',' << o.pixel.x << ',' << o.pixel.y << ','
                             << o.weight << ',' << o.pixel_sigma << ',' << fresh << '\n';
            }
            combined[i].observations = std::move(observations);
        }
        finish(mixed_inputs);
        mixed = refine_scene_bundle(cameras,combined,mixed_seed);
        report << ",\"mixed_rank\":" << mixed->numerical_rank << ",\"mixed_parameters\":" << mixed->camera_parameters
               << ",\"mixed_status\":\"" << mixed->status << "\",\"mixed_steps\":" << mixed->accepted_steps
               << ",\"mixed_objective_before\":" << mixed->initial_loss << ",\"mixed_objective_after\":" << mixed->final_loss
               << ",\"mixed_active_tracks\":" << mixed->active_tracks;
    }
    report << ",\"candidate_source\":\"" << (native_solved ? "native_only" :
        mixed && mixed->improved && mixed->numerical_rank == mixed->camera_parameters ? "mixed_resolution" : "none")
           << "\",\"produced_panorama\":false}\n";
    finish(ledger);
    finish(track_report);
    finish(starts);
    finish(report);
    std::cout << "Finished native reanchor: " << seeded << " triangulated, "
              << refined.numerical_rank << '/' << refined.camera_parameters << " rank, " << refined.status << std::endl;
    return mixed ? std::move(*mixed) : refined;
}

SceneBundle replay_native_rank(const fs::path &output, const fs::path &archive,
                               std::span<const SceneTrack> tracks, const SceneBundle &joint,
                               std::span<const RotationCamera> cameras, std::span<const BoundFrame> frames) {
    std::vector<SceneTrack> measured(tracks.size());
    std::vector<std::optional<SceneTrackObservation>> anchors(tracks.size());
    std::size_t actual = 0;
    for (const auto &r : csv(archive/"native-reanchor-observations.csv",13)) {
        if (r[12] != "native_observation_added")
            continue;
        const auto id = index(r[0]), from = index(r[1]), to = index(r[2]);
        require(id < tracks.size() && joint.points[id] && from != to && from < frames.size() && to < frames.size(),
                "Archived native observation differs from the bound active scene");
        const Point2d a{number(r[3]),number(r[4])}, b{number(r[7]),number(r[8])};
        require(number(r[11]) >= 0 && number(r[11]) <= .5 && !reserved_query(frames[from],a) &&
                    !reserved_query(frames[to],b),"Archived native observation failed the fixed RGB reservation");
        const auto old = lifted_observations(tracks[id],frames);
        const auto anchor = std::ranges::find(old,from,&SceneTrackObservation::frame);
        const auto target = std::ranges::find(old,to,&SceneTrackObservation::frame);
        require(anchor != old.end() && target != old.end() && anchor->pixel.x == a.x && anchor->pixel.y == a.y &&
                    target->weight == number(r[9]) &&
                    (!anchors[id] || anchors[id]->frame == from),
                "Archived correspondence does not come from the same original landmark anchor");
        anchors[id] = *anchor;
        measured[id].observations.push_back({to,b,target->weight});
        ++actual;
    }
    ScenePositionSeed seed;
    seed.centres = joint.centres;
    seed.points.resize(tracks.size());
    std::size_t triangulated = 0;
    for (std::size_t i = 0; i < measured.size(); ++i) {
        if (!anchors[i])
            continue;
        auto &observations = measured[i].observations;
        observations.push_back(*anchors[i]);
        std::ranges::sort(observations,{},&SceneTrackObservation::frame);
        seed.points[i] = triangulate_fixed_scene_track(cameras,seed.centres,observations);
        triangulated += seed.points[i].has_value();
    }
    SceneBundleConfig config;
    config.anchor_one_unobservable_centre = true;
    auto fitted = refine_scene_bundle(cameras,measured,seed,0,config);
    std::ofstream report(output/"native-rank-refit.json");
    report << std::boolalpha << std::setprecision(17) << "{\"replayed_observations\":" << actual
           << ",\"triangulated_tracks\":" << triangulated << ",\"initial_unconstrained_rank\":"
           << fitted.initial_unconstrained_rank << ",\"unconstrained_parameters\":" << fitted.unconstrained_parameters
           << ",\"conditioned_rank\":" << fitted.numerical_rank << ",\"conditioned_parameters\":" << fitted.camera_parameters
           << ",\"anchored_frame\":";
    if (fitted.anchored_centre_frame) {
        const auto f = *fitted.anchored_centre_frame, a = *fitted.anchored_centre_axis;
        const auto original = seed.centres[f], candidate = fitted.centres[f];
        const auto before = std::array{original.x,original.y,original.z}[a];
        require(before == std::array{candidate.x,candidate.y,candidate.z}[a],
                "Conditional fit moved the held centre coordinate");
        report << f << ",\"anchored_axis\":" << a << ",\"anchored_value\":" << before;
    } else {
        report << "null,\"anchored_axis\":null,\"anchored_value\":null";
    }
    report << ",\"refit_status\":\"" << fitted.status << "\",\"improved_training\":" << fitted.improved
           << ",\"accepted_steps\":" << fitted.accepted_steps << ",\"objective_before\":" << fitted.initial_loss
           << ",\"objective_after\":" << fitted.final_loss << ",\"produced_panorama\":false}\n";
    finish(report);
    return fitted;
}
struct Row {
    std::size_t from = 0, cell = 0;
    std::optional<Point2d> source;
    std::string_view geometry = "no_source_corner";
    NativeGeometryObservation rigid, depth;
    std::optional<NativeGeometryObservation> candidate;
    std::optional<NativeGeometryObservation> prior;
    std::array<std::optional<NativeGeometryObservation>,2> factors;
    bool frozen_regression = false;
};
bool accepted_measurement(const NativeGeometryObservation &r, const NativeImageGeometryConfig &config) {
    return r.match_valid && r.symmetric_drift <= config.maximum_p95_drift;
}
void write_spherical_depth(const fs::path &output, const SphericalDepthResult &rendered,
                          std::span<const BoundFrame> frames, std::span<const RotationCamera> cameras,
                          std::span<const std::uint8_t> sample_kind = {}) {
    fs::create_directories(output);
    const auto width = rendered.rgb.width, height = rendered.rgb.height;
    RgbImage mask{width,height,std::vector<std::uint8_t>(width*height*3)};
    std::array<std::size_t,5> histogram{};
    for (std::size_t i = 0; i < rendered.status.size(); ++i) {
        ++histogram.at(std::size_t(rendered.status[i]));
        const auto alpha = rendered.status[i] == SphericalDepthPixel::corroborated ? 255 : 0;
        std::fill_n(mask.pixels.data()+3*i,3,alpha);
    }
    write_coverage_png(output/"depth-diagnostic-rgba.png",rendered.rgb,mask);

    using namespace panorama::detail::raster;
    constexpr std::array<Colour,5> colours{{{19,27,36},{116,98,164},{111,127,144},{247,114,70},{66,226,145}}};
    for (std::size_t i = 0; i < rendered.status.size(); ++i)
        std::copy(colours.at(std::size_t(rendered.status[i])).begin(),
                  colours.at(std::size_t(rendered.status[i])).end(),mask.pixels.data()+3*i);
    write_rgb_png(output/"surface-status.png",mask);
    Canvas sheet(1080,1170);
    sheet.text(24,21,sample_kind.empty() ? "SPHERICAL DEPTH / OBSERVED RGB ONLY" :
                                         "SPHERICAL RGB / DEPTH AND VERIFIED DIRECTIONS",3);
    sheet.fit(rendered.rgb,24,61,1024,512);
    if (!sample_kind.empty()) {
        require(sample_kind.size() == rendered.status.size(),"Missing spherical sample type");
        constexpr std::array<Colour,3> kinds{{{19,27,36},{66,226,145},{70,166,247}}};
        for (std::size_t i = 0; i < sample_kind.size(); ++i)
            std::copy(kinds.at(sample_kind[i]).begin(),kinds.at(sample_kind[i]).end(),mask.pixels.data()+3*i);
        write_rgb_png(output/"sample-kind.png",mask);
    }
    sheet.text(24,600,sample_kind.empty() ? "NEAREST SURFACE AND RGB EVIDENCE" : "SOURCE OF EACH COLOURED CENTRE",2);
    sheet.fit(mask,24,628,1024,512);
    sheet.text(24,1150,sample_kind.empty()
        ? "GREEN RGB CONFIRMED / RED COLOR DISAGREEMENT / GRAY NO WITNESS / PURPLE NO RECIPROCAL MAP"
        : "GREEN FINITE DEPTH / BLUE COMMON DIRECTION WITH NATIVE RGB CHECKS / DARK UNOBSERVED",1);
    sheet.save(output/(sample_kind.empty() ? "depth-review.png" : "hybrid-review.png"));
    for (std::size_t i = 0; i < rendered.owner.size(); ++i) {
        mask.pixels[3*i] = rendered.corroborating_sources[i] & 255;
        mask.pixels[3*i+1] = rendered.corroborating_sources[i] >> 8;
        mask.pixels[3*i+2] = rendered.owner[i] == 255 ? 0 : rendered.owner[i]+1;
    }
    write_rgb_png(output/"source-evidence.png",mask);
    std::ofstream sources(output/"original-images.csv"), samples(output/"rgb-samples.csv");
    sources << "frame,width,height,rgb_fingerprint\n";
    for (std::size_t f = 0; f < frames.size(); ++f) {
        const auto &k = cameras[f].intrinsics();
        sources << f << ',' << k.width << ',' << k.height << ',' << frames[f].fingerprint << '\n';
    }
    samples << std::setprecision(17) << "pixel,owner,source_x,source_y,peer,peer_x,peer_y\n";
    for (const auto &s : rendered.samples)
        samples << s.pixel << ',' << int(rendered.owner[s.pixel]) << ',' << s.original_pixel.x << ','
                << s.original_pixel.y << ',' << int(s.peer) << ',' << s.peer_pixel.x << ',' << s.peer_pixel.y << '\n';
    finish(sources);
    finish(samples);
    std::size_t covered_wrap_pairs = 0;
    for (std::size_t y = 0; y < height; ++y)
        covered_wrap_pairs += rendered.status[y*width] == SphericalDepthPixel::corroborated &&
                              rendered.status[(y+1)*width-1] == SphericalDepthPixel::corroborated;
    std::ofstream metadata(output/"metrics.json");
    metadata << "{\"width\":" << width << ",\"height\":" << height
             << ",\"accepted_rgb_witnesses\":" << rendered.accepted_witnesses
             << ",\"unobserved_centres\":" << histogram[0]
             << ",\"reciprocal_unproved_centres\":" << histogram[1]
             << ",\"no_rgb_witness_centres\":" << histogram[2]
             << ",\"colour_disagreement_centres\":" << histogram[3]
             << ",\"corroborated_centres\":" << histogram[4]
             << ",\"corroborated_wrap_pairs\":" << covered_wrap_pairs
             << ",\"source_encoding\":\"uint16_low_red_high_green_owner_plus_one_blue\"";
    if (!sample_kind.empty())
        metadata << ",\"finite_depth_centres\":" << std::ranges::count(sample_kind,1)
                 << ",\"common_direction_centres\":" << std::ranges::count(sample_kind,2);
    metadata << ",\"continuous_coverage_certified\":false,\"panorama_permitted\":false}\n";
    finish(metadata);
}

void write_directional_completion(const fs::path &output, const Table &pairs, SphericalDepthResult depth,
                                  const std::function<RgbImage(std::size_t)> &read_frame,
                                  std::span<const BoundFrame> frames,std::span<const RotationCamera> cameras,
                                  std::span<const Homography> sampling,const NativeImageGeometryConfig &config,
                                  bool try_wider_context) {
    fs::create_directories(output);
    SphericalDirectionLayer layer(std::move(depth));
    std::ofstream reports(output/"directional-pairs.csv"), audits(output/"directional-audit.csv");
    std::ofstream contexts(output/"directional-context.csv");
    reports << "pair,first,second,coobserved,colour_consistent,stride,tested,confirmed\n";
    audits << std::setprecision(17) << "pair,pixel,source,target,source_x,source_y,predicted_x,predicted_y,"
                                       "match_valid,symmetric_drift_px,confirmed,status\n";
    contexts << "pair,pixel,fine_radius,context_radius,fine_status\n";
    std::size_t tested = 0, confirmations = 0, retried = 0, context_confirmations = 0;
    for (const auto &r : pairs) {
        const auto id = index(r[0]), from = index(r[1]), to = index(r[2]);
        const auto first = read_frame(from),second = read_frame(to);
        require(rgb8_fingerprint(first) == frames[from].fingerprint &&
                    rgb8_fingerprint(second) == frames[to].fingerprint,
                "Original RGB changed during the directional audit");
        const auto result = layer.append(first,second,cameras[from],cameras[to],
            {std::uint8_t(from),std::uint8_t(to)},original_sampling(from,to,frames,sampling),config,try_wider_context);
        for (const auto &row : result.audit) {
            const auto &q = row.rgb;
            audits << id << ',' << row.pixel << ',' << from << ',' << to << ',' << q.source_point.x << ','
                   << q.source_point.y << ',' << q.predicted.x << ',' << q.predicted.y << ','
                   << q.match_valid << ',' << q.symmetric_drift << ',' << row.confirmed << ',' << q.status << '\n';
            if (row.fine_status) {
                contexts << id << ',' << row.pixel << ',' << config.patch_radius << ','
                         << result.context_patch_radius << ',' << *row.fine_status << '\n';
                ++retried;
                context_confirmations += row.confirmed;
            }
        }
        reports << id << ',' << from << ',' << to << ',' << result.coobserved << ',' << result.colour_consistent
                << ',' << result.stride << ',' << result.audit.size() << ',' << result.confirmed << '\n';
        tested += result.audit.size();
        confirmations += result.confirmed;
        std::cout << "Angular audit pair " << id << ", measured " << result.audit.size()
                  << ", confirmed " << result.confirmed << std::endl;
    }
    finish(audits);
    finish(reports);
    finish(contexts);
    const auto composite = std::move(layer).finish();
    write_spherical_depth(output,composite.image,frames,cameras,composite.sample_kind);
    std::ofstream metrics(output/"directional-summary.json");
    metrics << "{\"tested_pair_queries\":" << tested << ",\"confirmed_pair_queries\":" << confirmations
            << ",\"wider_context_queries\":" << retried << ",\"wider_context_confirmations\":" << context_confirmations
            << ",\"colour_conflicting_directions\":" << composite.direction_conflicts
            << ",\"native_qualification_counts_sampled_centres_only\":true,\"panorama_permitted\":false}\n";
    finish(metrics);
}
double percentile(std::vector<double> &v, unsigned p) {
    if (v.empty())
        return -1;
    std::ranges::sort(v);
    return v[(v.size()-1)*p/100];
}
void write_visual(const fs::path &file, const RgbImage &a, const RgbImage &b, std::size_t first, std::size_t second,
                  std::span<const Row> rows, const NativeImageGeometryConfig &config,
                  std::optional<bool> correction_decision = {}) {
    using namespace panorama::detail::raster;
    Canvas image(1420,650);
    image.text(20,17,correction_decision ? (*correction_decision ? "AUDITED RESIDUAL CORRECTION / ACCEPTED"
        : "AUDITED RESIDUAL CORRECTION / REFUSED") : "DEPTH TRANSFER / INDEPENDENT RGB CHECKS",3);
    image.text(20,62,"FRAMES F"+std::to_string(first)+" AND F"+std::to_string(second)+
        (correction_decision ? " / CLOSING PAIR" : " / MOST CENTRES WITH BIDIRECTIONAL SURFACE SUPPORT"),2);
    const std::array photos{&a,&b};
    for (std::size_t i = 0; i < 2; ++i)
        image.fit(*photos[i],16+704*i,90,684,480);
    for (const auto &r : rows) {
        if (!r.source)
            continue;
        const std::size_t i = r.from == first ? 0 : 1;
        const auto &photo = *photos[i];
        const auto s = std::min(684./photo.width,480./photo.height);
        const auto w = std::size_t(photo.width*s), h = std::size_t(photo.height*s);
        const auto x = 16+704*i+(684-w)/2+std::lround((r.source->x+.5)*w/photo.width-.5);
        const auto y = 90+(480-h)/2+std::lround((r.source->y+.5)*h/photo.height-.5);
        const auto &observation = correction_decision && r.candidate ? *r.candidate : r.depth;
        const Colour c = correction_decision && r.frozen_regression ? Colour{255,215,70} :
            r.geometry == "near_fitting_centre" ? Colour{145,75,214} :
            r.geometry != "surface_transfer" ? Colour{170,178,188} :
            accepted_measurement(observation,config) ? Colour{45,245,132} : Colour{251,97,63};
        image.rectangle(x-3,y-3,7,7,ink);
        image.rectangle(x-2,y-2,5,5,c);
    }
    image.text(20,601,"GREEN - RGB VERIFIED     RED - RGB FAILED     GRAY - SURFACE UNAVAILABLE",2);
    image.text(20,626,correction_decision ? "YELLOW - FROZEN TARGET REGRESSION     PURPLE - RESERVED CENTRE"
                                         : "PURPLE - EXCLUDED FITTING NEIGHBORHOOD",2);
    image.save(file);
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 6,"Supply CAMERA_REVIEW TRACKS_DIRECTORY NEW_OUTPUT [--native-lift] [--extend-depth] [--render-depth [--audit-facets] [--fill-directions [--direction-context]]|--refine-depth|--refit-native|--attribute-refit DIR|--anchor-native-rank DIR] FRAME_0 FRAME_1 ...");
    const fs::path camera_root(argv[1]), track_root(argv[2]), output(argv[3]);
    require(!fs::exists(output),"Depth audit output must be new");
    bool native_lift = false, grow_depth = false, refine_depth = false, refit_native = false, render_depth = false;
    bool audit_facets = false, fill_directions = false, try_wider_context = false;
    std::optional<fs::path> attribution;
    std::optional<fs::path> anchored_refit;
    int first_arg = 4;
    for (; first_arg < argc; ++first_arg) {
        const std::string_view arg(argv[first_arg]);
        if (arg == "--native-lift")
            native_lift = true;
        else if (arg == "--extend-depth")
            grow_depth = true;
        else if (arg == "--refine-depth")
            refine_depth = true;
        else if (arg == "--refit-native")
            refit_native = true;
        else if (arg == "--render-depth")
            render_depth = true;
        else if (arg == "--audit-facets")
            audit_facets = true;
        else if (arg == "--fill-directions")
            fill_directions = true;
        else if (arg == "--direction-context")
            try_wider_context = true;
        else if (arg == "--attribute-refit") {
            require(first_arg+1 < argc,"Missing saved native geometry directory");
            attribution = argv[++first_arg];
        }
        else if (arg == "--anchor-native-rank") {
            require(first_arg+1 < argc,"Missing saved original RGB observations directory");
            anchored_refit = argv[++first_arg];
        }
        else
            break;
    }
    require(!(refine_depth && refit_native),"Run pair residual and native camera refit as separate experiments");
    require(!attribution || (native_lift && grow_depth && !refine_depth && !refit_native),
            "Refit attribution requires the original images and the fixed depth-growth experiment");
    require(!anchored_refit || (native_lift && grow_depth && !refine_depth && !refit_native && !attribution),
            "Conditional native refit requires its saved original RGB observations and a fixed depth-growth experiment");
    require(!render_depth || (native_lift && grow_depth && !refine_depth && !refit_native && !attribution && !anchored_refit),
            "Depth rendering requires protected geometry and RGB testimony on original photographs");
    require(!audit_facets || render_depth,"Facet validation requires the spherical depth mode");
    require(!fill_directions || render_depth,"Directional RGB completion requires a protected spherical depth mask");
    require(!try_wider_context || fill_directions,"Wider native context requires directional RGB completion");
    const auto cameras_table = camera_csv(camera_root/"cameras.csv",17);
    require(cameras_table.rows == camera_csv(camera_root/"native-audit/source-cameras.csv",17).rows &&
                std::size_t(argc-first_arg) == cameras_table.rows.size(),
            "Images or cameras differ from the original audit");
    std::vector<RotationCamera> cameras;
    for (const auto &r : cameras_table.rows) {
        require(index(r[0]) == cameras.size(),"Camera slot changed");
        Homography orientation{};
        for (std::size_t j = 0; j < 9; ++j)
            orientation[j] = number(r[8+j]);
        cameras.emplace_back(PinholeIntrinsics{index(r[2]),index(r[3]),number(r[4]),number(r[5]),number(r[6]),
                                               number(r[7])},orientation,cameras_table.division ? number(r[17]) : 0);
    }
    const auto tracks = read_tracks(track_root);
    const auto seed = seed_scene_positions(cameras,tracks);
    const auto joint = refine_scene_bundle(cameras,tracks,seed);
    require(joint.improved && joint.numerical_rank == joint.camera_parameters,
            "No full-rank depth camera proposal from the bound tracks");
    const auto audited_config = rotation_camera_native_config();
    const auto domains = grow_depth ? depth_domains(joint,tracks) : std::vector<InverseDepthRange>{};
    const double base_reservation = audited_config.patch_radius+audited_config.search_radius+
                                    detail::native_descriptor_filter_radius;
    auto sampler = audited_config;
    sampler.query_placement = NativeQueryPlacement::grid_centres;
    std::vector<RotationCamera> rigid, displaced;
    std::vector<BoundFrame> frames;
    std::vector<Homography> sampling;
    const auto sampling_rows = csv(camera_root/"native-audit/sampling-poses.csv",10);
    require(sampling_rows.size() == cameras.size(),"Missing frozen sampling charts");
    const auto read_frame = [&](std::size_t i) {
        return read_rgb8(argv[first_arg+i],maximum_original_image_pixels);
    };
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        const auto input = read_frame(i);
        const auto checksum = rgb8_fingerprint(input);
        const auto &k = cameras[i].intrinsics();
        const auto expected = std::stoull(cameras_table.rows[i][1]);
        if (native_lift) {
            const auto reproduced = prepare_working_rgb(input,1'000'000);
            require(reproduced.image.width == k.width && reproduced.image.height == k.height &&
                        rgb8_fingerprint(reproduced.image) == expected,
                    "Native photograph does not reproduce the bound preparation");
        } else {
            require(input.width == k.width && input.height == k.height && checksum == expected,
                    "Depth audit RGB binding changed");
        }
        const SeriesFrame source{input.width,input.height};
        const NativePixelGrid grid{source,{k.width,k.height}};
        rigid.push_back(lifted_camera(cameras[i],source));
        displaced.push_back(lifted_camera(joint.cameras[i],source));
        frames.push_back({checksum,working_to_native_grid(grid),native_to_working_grid(grid),
                          base_reservation*double(input.width)/k.width,
                          detail::native_harris_queries(input,audited_config),{}});
        require(index(sampling_rows[i][0]) == i,"Frozen sampling chart slots changed");
        Homography h{};
        for (std::size_t j = 0; j < 9; ++j)
            h[j] = number(sampling_rows[i][j+1]);
        sampling.push_back(h);
        std::cout << "Bound audit source " << i << ' ' << input.width << 'x' << input.height << std::endl;
    }
    const auto remember = [&](std::size_t f, Point2d p) {
        auto &source = frames.at(f);
        const auto n = project(source.lift,p);
        require(n.has_value(),"Fitting centre cannot be lifted");
        source.fitting_centres.push_back(*n);
    };
    for (const auto &track : tracks)
        for (const auto &o : track.observations)
            remember(o.frame,o.pixel);
    // Include the earlier rotation fitting endpoints as well as the joint
    // inputs. Query selection itself used only original source RGB.
    for (const auto &r : csv(camera_root/"bundle/fitting-matches.csv",7,4'000'000)) {
        remember(index(r[0]),{number(r[2]),number(r[3])});
        remember(index(r[1]),{number(r[4]),number(r[5])});
    }
    fs::create_directories(output);
    std::optional<SceneBundle> native_fit;
    std::vector<std::optional<Direction3d>> native_points;
    std::size_t native_supported_points = 0, native_sweep_points_lost = 0;
    if (refit_native || anchored_refit) {
        native_fit = anchored_refit ? replay_native_rank(output,*anchored_refit,tracks,joint,displaced,frames) :
                                     reanchor_native_rig(output,read_frame,tracks,joint,displaced,frames,sampling,sampler);
        if (!native_fit->improved || native_fit->numerical_rank != native_fit->camera_parameters)
            return 0;
        native_points.resize(tracks.size());
        for (std::size_t i = 0; i < tracks.size(); ++i) {
            if (!joint.points[i])
                continue;
            native_points[i] = native_fit->points[i];
            if (!native_points[i]) {
                const auto positions = lifted_observations(tracks[i],frames);
                native_points[i] = triangulate_fixed_scene_track(native_fit->cameras,native_fit->centres,positions);
            }
            native_supported_points += native_points[i].has_value();
        }
        std::ofstream rig(output/"native-candidate-cameras.csv"), points(output/"native-candidate-points.csv");
        rig << std::setprecision(17) << "frame,centre_x,centre_y,centre_z,r0,r1,r2,r3,r4,r5,r6,r7,r8\n";
        for (std::size_t i = 0; i < native_fit->cameras.size(); ++i) {
            const auto c = native_fit->centres[i];
            rig << i << ',' << c.x << ',' << c.y << ',' << c.z;
            for (const auto r : native_fit->cameras[i].camera_to_world())
                rig << ',' << r;
            rig << '\n';
        }
        points << std::setprecision(17) << "track,available,x,y,z\n";
        for (std::size_t i = 0; i < native_points.size(); ++i) {
            const auto p = native_points[i].value_or(Direction3d{0,0,0});
            points << i << ',' << native_points[i].has_value() << ',' << p.x << ',' << p.y << ',' << p.z << '\n';
        }
        finish(rig);
        finish(points);
    }
    if (attribution) {
        const auto rig = csv(*attribution/"native-candidate-cameras.csv",13);
        const auto points = csv(*attribution/"native-candidate-points.csv",5);
        require(rig.size() == displaced.size() && points.size() == tracks.size(),
                "Saved refit does not cover the same camera and landmark slots");
        native_fit.emplace();
        for (const auto &r : rig) {
            const auto f = index(r[0]);
            require(f == native_fit->cameras.size(),"Saved refit camera slots changed");
            Homography matrix{};
            for (std::size_t k = 0; k < matrix.size(); ++k)
                matrix[k] = number(r[4+k]);
            native_fit->cameras.emplace_back(displaced[f].intrinsics(),matrix,displaced[f].division_coefficient());
            native_fit->centres.push_back({number(r[1]),number(r[2]),number(r[3])});
        }
        const auto components = [](Direction3d c) { return std::array{c.x,c.y,c.z}; };
        require(native_fit->cameras.front() == displaced.front() &&
                    components(native_fit->centres.front()) == components(joint.centres.front()),
                "Saved refit and baseline do not share the reference camera gauge");
        std::size_t gauge_frame = 0, gauge_axis = 0;
        double gauge = 0;
        for (std::size_t f = 0; f < joint.centres.size(); ++f) {
            const auto original = components(joint.centres[f]), reference = components(joint.centres.front());
            for (std::size_t k = 0; k < original.size(); ++k) {
                const double relative = std::abs(original[k]-reference[k]);
                if (relative > gauge) {
                    gauge = relative;
                    gauge_frame = f;
                    gauge_axis = k;
                }
            }
        }
        require(gauge > 0 && components(native_fit->centres[gauge_frame])[gauge_axis] ==
                    components(joint.centres[gauge_frame])[gauge_axis],
                "Saved refit and baseline do not share the physical scale gauge");
        for (const auto &r : points) {
            require(index(r[0]) == native_points.size() && index(r[1]) <= 1,
                    "Saved refit landmark slots changed");
            const bool available = index(r[1]) == 1;
            if (available) {
                require(joint.points[native_points.size()].has_value(),"Saved refit invented a new base landmark");
                native_points.push_back(Direction3d{number(r[2]),number(r[3]),number(r[4])});
                ++native_supported_points;
            } else {
                native_points.push_back(std::nullopt);
            }
        }
    }
    std::ofstream results(output/"observations.csv"), pairs(output/"pairs.csv"), metrics(output/"metrics.json");
    std::ofstream growth;
    std::ofstream facet_witnesses;
    std::size_t extra_centres = 0, extra_witnesses = 0;
    if (audit_facets) {
        facet_witnesses.open(output/"facet-witnesses.csv");
        facet_witnesses << std::setprecision(17)
                       << "pair,source,target,x,y,matched_x,matched_y,symmetric_drift_px,accepted,status\n";
    }
    std::ofstream refinement, fitting, candidates;
    std::ofstream native_guard, native_ledger;
    std::ofstream factors, factor_guards;
    if (attribution) {
        factors.open(output/"attribution-observations.csv");
        factor_guards.open(output/"attribution-pairs.csv");
        factors << std::setprecision(17)
                << "pair,source,target,cell,x,y,prior_within_2px,prior_frozen_error_px,"
                   "camera_only_surface,camera_only_match,camera_only_drift_px,camera_only_frozen_error_px,"
                   "points_only_surface,points_only_match,points_only_drift_px,points_only_frozen_error_px,"
                   "both_surface,both_match,both_drift_px,both_frozen_error_px\n";
        factor_guards << std::setprecision(17)
                      << "pair,factor,decision,old_matches,new_matches,old_within,new_within,lost_surface,"
                         "lost_within,new_exceedances,prior_frozen_p95_px,candidate_frozen_p95_px\n";
    }
    std::size_t native_guard_passed = 0, native_guard_rejected = 0, native_guard_unwitnessed = 0;
    if (native_fit) {
        native_guard.open(output/"native-scene-frozen-pairs.csv");
        native_ledger.open(output/"native-scene-frozen-points.csv");
        native_guard << std::setprecision(17)
                     << "pair,first,second,decision,old_matches,new_matches,old_within,new_within,lost_surface,"
                        "lost_eligible,lost_matches,lost_within,lost_frozen,new_exceedances,frozen_median_before,"
                        "frozen_median_after,frozen_p95_before,frozen_p95_after\n";
        native_ledger << std::setprecision(17)
                    << "pair,source,target,cell,x,y,old_geometry,old_rgb_status,old_match,old_drift_px,old_target_x,"
                       "old_target_y,candidate_geometry,candidate_match,candidate_drift_px\n";
    }
    if (refine_depth) {
        refinement.open(output/"refinement-pairs.csv");
        fitting.open(output/"refinement-fitting.csv");
        candidates.open(output/"refinement-audit.csv");
        refinement << std::setprecision(17)
                   << "pair,first,second,anchors,kernels,fit_status,decision,old_matches,new_matches,old_within,new_within,"
                      "lost_surface,lost_eligible,lost_matches,lost_within,lost_frozen,new_exceedances,"
                      "frozen_median_before,frozen_median_after,frozen_p95_before,frozen_p95_after\n";
        fitting << std::setprecision(17)
                << "pair,source,target,source_x,source_y,target_x,target_y,base_bx,base_by,measured_bx,measured_by,status\n";
        candidates << std::setprecision(17)
                   << "pair,source,target,cell,x,y,old_match,new_match,old_drift_px,new_drift_px,old_status,new_status\n";
    }
    if (grow_depth) {
        growth.open(output/"growth.csv");
        growth << std::setprecision(17)
               << "pair,source,target,working_x,working_y,working_target_x,working_target_y,inverse_depth,"
                  "forward_distance,reverse_distance,roundtrip,world_x,world_y,world_z,status\n";
    }
    results << std::setprecision(17)
            << "pair,source,target,cell,x,y,surface_status,rigid_status,depth_status,rigid_match,depth_match,"
               "rigid_drift_px,depth_drift_px\n";
    pairs << std::setprecision(17) << "pair,first,second,planned,source_corners,reserved,independent,surface_landmarks,"
             "facets,rejected_facets,surface_centres,rigid_eligible,depth_eligible,rigid_within_2px,depth_within_2px,"
             "joint_measured,rigid_common_p95_px,depth_common_p95_px\n";
    std::size_t best_visual = 0, largest_pair_pixels = 0, total_independent = 0, total_surface = 0;
    std::size_t total_rigid_good = 0, total_depth_good = 0, total_plan = 0;
    std::size_t total_growth_attempted = 0, total_growth_added = 0;
    std::size_t total_residual_anchors = 0, candidate_pairs = 0, adopted_pairs = 0;
    std::vector<double> series_rigid,series_depth;
    std::optional<SphericalDepthCanvas> depth_canvas;
    if (render_depth)
        depth_canvas.emplace(1024,joint.centres.front());
    const auto audited_pairs = csv(camera_root/"native-audit/pairs.csv",17);
    for (const auto &p : audited_pairs) {
        const auto id = index(p[0]), from = index(p[1]), to = index(p[2]);
        require(from < to && to < cameras.size(),"Invalid frozen audit pair");
        const std::array slots{from,to};
        const std::array photos{read_frame(from),read_frame(to)};
        largest_pair_pixels = std::max(largest_pair_pixels,photos[0].width*photos[0].height+
                                                            photos[1].width*photos[1].height);
        require(rgb8_fingerprint(photos[0]) == frames[from].fingerprint &&
                    rgb8_fingerprint(photos[1]) == frames[to].fingerprint,
                "Original RGB changed during pair processing");
        std::vector<Direction3d> shared;
        std::vector<Direction3d> native_shared;
        for (std::size_t i = 0; i < tracks.size(); ++i) {
            if (joint.points[i] &&
                std::ranges::any_of(tracks[i].observations,[from](const auto &o){ return o.frame == from; }) &&
                std::ranges::any_of(tracks[i].observations,[to](const auto &o){ return o.frame == to; })) {
                shared.push_back(*joint.points[i]);
                if (native_fit && native_points[i])
                    native_shared.push_back(*native_points[i]);
            }
        }
        const SceneDepthSurface original_surface(displaced[from],displaced[to],joint.centres[from],joint.centres[to],
                                                 shared,sampler.columns,sampler.rows);
        const auto original_point_count = shared.size();
        std::optional<SceneDepthSurface> expanded_surface;
        std::array<std::vector<Point2d>,2> growth_centres;
        std::optional<SceneDepthSurface> native_surface, native_expansion;
        if (native_fit)
            native_surface.emplace(native_fit->cameras[from],native_fit->cameras[to],
                native_fit->centres[from],native_fit->centres[to],native_shared,sampler.columns,sampler.rows);
        const auto native_before_growth = native_shared.size();
        std::optional<std::array<RgbImage,2>> low;
        if (native_lift && (grow_depth || refine_depth))
            low = std::array{prepare_working_rgb(photos[0]).image,prepare_working_rgb(photos[1]).image};
        const auto &working = low ? *low : photos;
        if (grow_depth && domains[from].near > domains[from].far && domains[to].near > domains[to].far) {
            constexpr double alias = 3; // Existing scene-track alias radius, in working coordinates.
            std::vector<std::array<Point2d,2>> occupied;
            const auto project_landmark = [&](Direction3d p) -> std::optional<std::array<Point2d,2>> {
                std::array<Point2d,2> positions{};
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    const auto f = slots[i];
                    const auto c = joint.centres[f];
                    const auto q = joint.cameras[f].original_coordinate({p.x-c.x,p.y-c.y,p.z-c.z});
                    if (!q)
                        return {};
                    positions[i] = *q;
                }
                return positions;
            };
            for (const auto &v : shared)
                if (const auto p = project_landmark(v))
                    occupied.push_back(*p);
            const auto before_growth = shared.size();
            for (std::size_t i = 0; i < slots.size(); ++i) {
                const auto a = slots[i], b = slots[1-i];
                const auto queries = detail::native_harris_queries(working[i],audited_config,[&](Point2d q) {
                    const auto p = project(frames[a].lift,q);
                    return p && !reserved_query(frames[a],*p) && !original_surface.transfer(i,*p).pixel;
                });
                std::vector<Point2d> source;
                for (const auto &q : queries)
                    if (q)
                        source.push_back(*q);
                const auto model = relative_sampling(sampling[a],sampling[b]);
                const auto measurements = sweep_scene_depth(working[i],working[1-i],joint.cameras[a],joint.cameras[b],
                    joint.centres[a],joint.centres[b],domains[a],domains[b],model,source,sampler);
                for (const auto &r : measurements) {
                    ++total_growth_attempted;
                    auto status = r.status;
                    if (r.landmark) {
                        const auto lifted = project(frames[b].lift,r.target);
                        const auto px = project_landmark(*r.landmark);
                        if (!lifted || !px || reserved_query(frames[b],*lifted)) {
                            status = "reserved_or_unobservable_target";
                        } else if (std::ranges::any_of(occupied,[&](const auto &prior) {
                            return std::hypot(prior[0].x-(*px)[0].x,prior[0].y-(*px)[0].y) <= alias ||
                                   std::hypot(prior[1].x-(*px)[1].x,prior[1].y-(*px)[1].y) <= alias;
                        })) {
                            status = "existing_surface_observation";
                        } else {
                            occupied.push_back(*px);
                            shared.push_back(*r.landmark);
                            if (audit_facets) {
                                const auto x = project(frames[a].lift,r.source);
                                require(x.has_value(),"Cannot lift the growth fitting centre");
                                growth_centres[i].push_back(*x);
                                growth_centres[1-i].push_back(*lifted);
                            }
                            if (native_fit) {
                                const auto x = project(frames[a].lift,r.source);
                                require(x.has_value(),"Cannot lift the retained growth observation");
                                const std::array<SceneTrackObservation,2> correspondence = i == 0
                                    ? std::array<SceneTrackObservation,2>{{{a,*x,1},{b,*lifted,1}}}
                                    : std::array<SceneTrackObservation,2>{{{b,*lifted,1},{a,*x,1}}};
                                const auto world = triangulate_fixed_scene_track(native_fit->cameras,
                                    native_fit->centres,correspondence);
                                if (world)
                                    native_shared.push_back(*world);
                                else
                                    ++native_sweep_points_lost;
                            }
                            ++total_growth_added;
                            status = "surface_landmark_added";
                        }
                    }
                    const auto world = r.landmark.value_or(Direction3d{0,0,0});
                    growth << id << ',' << a << ',' << b << ',' << r.source.x << ',' << r.source.y << ','
                           << r.target.x << ',' << r.target.y << ',' << r.inverse_depth << ','
                           << r.forward_distance << ',' << r.reverse_distance << ',' << r.roundtrip << ','
                           << world.x << ',' << world.y << ',' << world.z << ',' << status << '\n';
                }
            }
            if (shared.size() > before_growth)
                expanded_surface.emplace(displaced[from],displaced[to],joint.centres[from],joint.centres[to],
                                         shared,sampler.columns,sampler.rows);
        }
        if (native_fit && native_shared.size() > native_before_growth)
            native_expansion.emplace(native_fit->cameras[from],native_fit->cameras[to],
                native_fit->centres[from],native_fit->centres[to],native_shared,sampler.columns,sampler.rows);
        const auto &base_surface = native_surface ? *native_surface : original_surface;
        const auto &extension = native_fit ? native_expansion : expanded_surface;
        const auto &surface = extension ? *extension : base_surface;
        const auto transfer = [&](std::size_t direction, Point2d q) {
            return base_surface.transfer(direction,q,extension ? &*extension : nullptr);
        };
        const std::array<NativeCoordinateMap,2> base{
            [&](Point2d q) { return transfer(0,q).pixel; },
            [&](Point2d q) { return transfer(1,q).pixel; }};
        const auto prior_transfer = [&](std::size_t direction,Point2d q) {
            return original_surface.transfer(direction,q,expanded_surface ? &*expanded_surface : nullptr);
        };
        const std::array<NativeCoordinateMap,2> prior{
            [&](Point2d q) { return prior_transfer(0,q).pixel; },
            [&](Point2d q) { return prior_transfer(1,q).pixel; }};
        std::array<std::optional<SceneDepthSurface>,2> factor_surfaces, factor_extensions;
        std::array<std::array<NativeCoordinateMap,2>,2> factor_maps;
        if (attribution) {
            factor_surfaces[0].emplace(native_fit->cameras[from],native_fit->cameras[to],
                native_fit->centres[from],native_fit->centres[to],
                std::span(shared).first(original_point_count),sampler.columns,sampler.rows);
            if (shared.size() > original_point_count)
                factor_extensions[0].emplace(native_fit->cameras[from],native_fit->cameras[to],
                    native_fit->centres[from],native_fit->centres[to],shared,sampler.columns,sampler.rows);
            factor_surfaces[1].emplace(displaced[from],displaced[to],joint.centres[from],joint.centres[to],
                std::span(native_shared).first(native_before_growth),sampler.columns,sampler.rows);
            if (native_shared.size() > native_before_growth)
                factor_extensions[1].emplace(displaced[from],displaced[to],joint.centres[from],joint.centres[to],
                    native_shared,sampler.columns,sampler.rows);
            for (std::size_t factor = 0; factor < factor_maps.size(); ++factor)
                for (std::size_t side = 0; side < slots.size(); ++side)
                    factor_maps[factor][side] = [&,factor,side](Point2d q) {
                        const auto &extension = factor_extensions[factor];
                        return factor_surfaces[factor]->transfer(side,q,extension ? &*extension : nullptr).pixel;
                    };
        }
        const auto audit_chart = [&](std::size_t a, std::size_t b) {
            return original_sampling(a,b,frames,sampling);
        };
        LocalDeformationFit correction;
        std::vector<SceneDepthResidualAnchor> anchors;
        const auto width = photos[1].width, height = photos[1].height;
        if (refine_depth) {
            for (std::size_t i = 0; i < slots.size(); ++i) {
                const auto a = slots[i], b = slots[1-i];
                const auto selected = detail::native_harris_queries(working[i],audited_config,[&](Point2d q) {
                    const auto source = project(frames[a].lift,q);
                    if (!source || reserved_query(frames[a],*source))
                        return false;
                    const auto target = base[i](*source);
                    return target && !reserved_query(frames[b],*target);
                });
                std::vector<Point2d> points;
                for (const auto &q : selected)
                    if (q)
                        points.push_back(*project(frames[a].lift,*q));
                if (points.empty())
                    continue;
                const auto measured = measure_native_mapped_points(photos[i],photos[1-i],points,
                    base[i],base[1-i],sampler,{},audit_chart(a,b));
                for (const auto &m : measured) {
                    auto status = m.status;
                    std::optional<Point2d> uncorrected;
                    Point2d target{};
                    if (m.match_valid && !reserved_query(frames[b],m.matched)) {
                        uncorrected = i ? base[0](m.matched) : std::optional(m.predicted);
                        target = i ? m.source_point : m.matched;
                        if (!uncorrected || reserved_query(frames[to],*uncorrected)) {
                            status = "refused_unavailable_or_reserved_residual_anchor";
                        } else if (std::ranges::any_of(anchors,[&](const auto &old) {
                            return std::hypot(old.base.x-uncorrected->x,old.base.y-uncorrected->y) <= 3 ||
                                   std::hypot(old.measured.x-target.x,old.measured.y-target.y) <= 3;
                        })) {
                            status = "refused_alias_residual_anchor";
                        } else {
                            anchors.push_back({*uncorrected,target});
                            status = "residual_anchor_added";
                        }
                    } else if (m.match_valid) {
                        status = "refused_reserved_residual_match";
                    }
                    const auto p = uncorrected.value_or(Point2d{-1,-1});
                    fitting << id << ',' << a << ',' << b << ',' << m.source_point.x << ',' << m.source_point.y
                            << ',' << m.matched.x << ',' << m.matched.y << ',' << p.x << ',' << p.y << ','
                            << target.x << ',' << target.y << ',' << status << '\n';
                }
            }
            total_residual_anchors += anchors.size();
            correction = fit_scene_depth_residual(anchors,width,height);
            candidate_pairs += correction.available;
        }
        const std::array<NativeCoordinateMap,2> proposed{
            [&](Point2d q) { return corrected_scene_depth_transfer(0,q,base[0],width,height,correction.proposed,
                                                                   sampler.maximum_inverse_iterations); },
            [&](Point2d q) { return corrected_scene_depth_transfer(1,q,base[1],width,height,correction.proposed,
                                                                   sampler.maximum_inverse_iterations); }};
        std::vector<Row> rows;
        std::size_t corners = 0, reserved = 0, mapped = 0, rigid_eligible = 0, depth_eligible = 0;
        std::size_t rigid_good = 0, depth_good = 0;
        std::vector<double> common_rigid,common_depth;
        for (std::size_t direction = 0; direction < 2; ++direction) {
            const auto a = slots[direction], b = slots[1-direction];
            const auto &frame = frames[a];
            const auto start = rows.size();
            std::vector<Point2d> points, surface_points;
            std::vector<std::size_t> measured, surface_measured;
            for (std::size_t cell = 0; cell < frame.queries.size(); ++cell) {
                Row row{a,cell,frame.queries[cell],"no_source_corner",{},{},{},{},{},false};
                if (row.source) {
                    ++corners;
                    const auto q = *row.source;
                    const bool near = std::ranges::any_of(frame.fitting_centres,[&](Point2d xy) {
                        return std::max(std::abs(xy.x-q.x),std::abs(xy.y-q.y)) <= frame.reservation;
                    });
                    if (near) {
                        ++reserved;
                        row.geometry = "near_fitting_centre";
                    } else {
                        const auto support = transfer(direction,q);
                        row.geometry = support.status;
                        mapped += support.pixel.has_value();
                        row.depth.status = "not_measured_no_surface";
                        if (support.pixel) {
                            surface_measured.push_back(rows.size());
                            surface_points.push_back(q);
                        }
                        measured.push_back(rows.size());
                        points.push_back(q);
                    }
                }
                rows.push_back(row);
            }
            if (points.empty())
                continue;
            const auto h = audit_chart(a,b);
            const auto fixed = [&](std::size_t s, std::size_t t, Point2d q) -> std::optional<Point2d> {
                const auto ray = rigid[s].original_direction(q);
                return ray ? rigid[t].original_coordinate(*ray) : std::nullopt;
            };
            const auto unchanged = measure_native_mapped_points(photos[direction],photos[1-direction],points,
                [&](Point2d q){ return fixed(a,b,q); },[&](Point2d q){ return fixed(b,a,q); },sampler,{},h);
            if (native_fit) {
                // Replay prior and candidate maps on the same RGB images
                // and frozen footprint. Share their intensity planes.
                std::vector<NativeMappedPointQuery> queries;
                std::vector<std::size_t> prior_slots;
                for (const auto point : surface_points)
                    queries.push_back({point,base[direction],base[1-direction]});
                for (const auto slot : measured) {
                    const auto point = *rows[slot].source;
                    if (prior[direction](point)) {
                        prior_slots.push_back(slot);
                        queries.push_back({point,prior[direction],prior[1-direction]});
                    }
                }
                std::array<std::vector<std::size_t>,2> factor_slots;
                std::array<std::size_t,2> factor_offset{};
                if (attribution)
                    for (std::size_t m = 0; m < factor_maps.size(); ++m) {
                        factor_offset[m] = queries.size();
                        for (const auto slot : measured) {
                            const auto point = *rows[slot].source;
                            if (factor_maps[m][direction](point)) {
                                factor_slots[m].push_back(slot);
                                queries.push_back({point,factor_maps[m][direction],factor_maps[m][1-direction]});
                            }
                        }
                    }
                if (!queries.empty()) {
                    const auto audited = measure_native_mapped_queries(photos[direction],photos[1-direction],queries,sampler,{},h);
                    for (std::size_t i = 0; i < surface_measured.size(); ++i)
                        rows[surface_measured[i]].depth = audited[i];
                    for (std::size_t i = 0; i < prior_slots.size(); ++i)
                        rows[prior_slots[i]].prior = audited[surface_measured.size()+i];
                    if (attribution)
                        for (std::size_t m = 0; m < factor_maps.size(); ++m)
                            for (std::size_t i = 0; i < factor_slots[m].size(); ++i)
                                rows[factor_slots[m][i]].factors[m] = audited[factor_offset[m]+i];
                }
            } else if (!surface_points.empty()) {
                const auto depth = measure_native_mapped_points(photos[direction],photos[1-direction],surface_points,
                    base[direction],base[1-direction],sampler,{},h);
                for (std::size_t i = 0; i < surface_measured.size(); ++i)
                    rows[surface_measured[i]].depth = depth[i];
                if (correction.available) {
                    const auto updated = measure_native_mapped_points(photos[direction],photos[1-direction],surface_points,
                        proposed[direction],proposed[1-direction],sampler,{},h);
                    for (std::size_t i = 0; i < surface_measured.size(); ++i)
                        rows[surface_measured[i]].candidate = updated[i];
                }
            }
            for (std::size_t i = 0; i < measured.size(); ++i) {
                auto &row = rows[measured[i]];
                row.rigid = unchanged[i];
                rigid_eligible += row.rigid.eligible;
                rigid_good += accepted_measurement(row.rigid,sampler);
            }
            require(rows.size()-start == sampler.columns*sampler.rows,"RGB audit query ledger changed");
        }
        if (native_fit) {
            std::vector<SceneDepthRgbComparison> audit;
            std::array<std::vector<SceneDepthRgbComparison>,2> factor_audits;
            const auto frozen_error = [](const std::array<NativeCoordinateMap,2> &maps, std::size_t side,
                                         const NativeGeometryObservation &r) {
                if (!r.match_valid)
                    return -1.;
                const auto a = maps[side](r.source_point), b = maps[1-side](r.matched);
                if (!a || !b)
                    return -1.;
                return std::max(std::hypot(a->x-r.matched.x,a->y-r.matched.y),
                                std::hypot(b->x-r.source_point.x,b->y-r.source_point.y));
            };
            for (const auto &r : rows) {
                if (!r.source || r.geometry == "near_fitting_centre")
                    continue;
                const auto d = std::size_t(r.from != from);
                auto a = r.prior.value_or(NativeGeometryObservation{}), b = r.depth;
                if (!r.prior)
                    a.status = "not_measured_no_surface";
                const auto q = *r.source;
                a.source_point = b.source_point = q;
                audit.push_back({d,a,b});
                native_ledger << id << ',' << r.from << ',' << (d ? from : to) << ',' << r.cell << ','
                              << q.x << ',' << q.y << ',' << prior_transfer(d,q).status << ',' << a.status << ','
                              << a.match_valid << ',' << a.symmetric_drift << ',' << a.matched.x << ',' << a.matched.y
                              << ',' << r.geometry << ',' << b.match_valid << ',' << b.symmetric_drift << '\n';
                if (attribution) {
                    factors << id << ',' << r.from << ',' << (d ? from : to) << ',' << r.cell << ',' << q.x
                            << ',' << q.y << ',' << accepted_measurement(a,sampler) << ',' << frozen_error(prior,d,a);
                    for (std::size_t m = 0; m < factor_maps.size(); ++m) {
                        auto tested = r.factors[m].value_or(NativeGeometryObservation{});
                        tested.source_point = q;
                        factor_audits[m].push_back({d,a,tested});
                        factors << ',' << r.factors[m].has_value() << ',' << tested.match_valid
                                << ',' << tested.symmetric_drift << ',' << frozen_error(factor_maps[m],d,a);
                    }
                    factors << ',' << (r.geometry == "surface_transfer") << ',' << b.match_valid
                            << ',' << b.symmetric_drift << ',' << frozen_error(base,d,a) << '\n';
                }
            }
            const auto d = assess_scene_depth_refinement(audit,prior,base,sampler.maximum_p95_drift);
            native_guard_passed += d.accepted;
            native_guard_rejected += d.disposition == "refused_depth_rgb_regression";
            native_guard_unwitnessed += d.disposition == "refused_no_original_rgb_witness";
            native_guard << id << ',' << from << ',' << to << ',' << d.disposition << ',' << d.original_matches << ','
                         << d.proposed_matches << ',' << d.original_within << ',' << d.proposed_within << ','
                         << d.lost_surface_projection << ',' << d.lost_eligible << ',' << d.lost_matches << ','
                         << d.lost_within << ',' << d.lost_frozen_projection << ',' << d.worsened_exceedances << ','
                         << d.frozen_median_before << ',' << d.frozen_median_after << ','
                         << d.frozen_p95_before << ',' << d.frozen_p95_after << '\n';
            if (attribution)
                for (std::size_t m = 0; m < factor_maps.size(); ++m) {
                    const auto decision = assess_scene_depth_refinement(factor_audits[m],prior,factor_maps[m],
                                                                         sampler.maximum_p95_drift);
                    factor_guards << id << ',' << (m == 0 ? "camera_only" : "points_only") << ',' << decision.disposition
                                  << ',' << decision.original_matches << ',' << decision.proposed_matches
                                  << ',' << decision.original_within << ',' << decision.proposed_within
                                  << ',' << decision.lost_surface_projection << ',' << decision.lost_within
                                  << ',' << decision.worsened_exceedances << ',' << decision.frozen_p95_before
                                  << ',' << decision.frozen_p95_after << '\n';
                }
        }
        SceneDepthRefinementDecision decision;
        if (refine_depth) {
            decision.disposition = "no_certified_residual_candidate";
            if (correction.available) {
                std::vector<SceneDepthRgbComparison> audit;
                std::vector<std::size_t> row_slots;
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    const auto &r = rows[i];
                    if (!r.candidate)
                        continue;
                    const auto &a = r.depth, &b = *r.candidate;
                    const auto q = *r.source;
                    audit.push_back({std::size_t(r.from != from),a,b});
                    row_slots.push_back(i);
                    candidates << id << ',' << r.from << ',' << (r.from == from ? to : from) << ',' << r.cell
                               << ',' << q.x << ',' << q.y << ',' << a.match_valid << ',' << b.match_valid
                               << ',' << a.symmetric_drift << ',' << b.symmetric_drift << ',' << a.status << ',' << b.status << '\n';
                }
                decision = assess_scene_depth_refinement(audit,base,proposed,sampler.maximum_p95_drift);
                for (const auto i : decision.worsened_rows)
                    rows[row_slots[i]].frozen_regression = true;
                if (id == 0)
                    write_visual(output/"refinement-review.png",photos[0],photos[1],from,to,rows,sampler,decision.accepted);
            }
            refinement << id << ',' << from << ',' << to << ',' << anchors.size() << ',' << correction.proposed.centres.size()
                       << ',' << correction.status << ',' << decision.disposition << ',' << decision.original_matches
                       << ',' << decision.proposed_matches << ',' << decision.original_within << ',' << decision.proposed_within
                       << ',' << decision.lost_surface_projection << ',' << decision.lost_eligible << ',' << decision.lost_matches
                       << ',' << decision.lost_within << ',' << decision.lost_frozen_projection << ',' << decision.worsened_exceedances
                       << ',' << decision.frozen_median_before << ',' << decision.frozen_median_after
                       << ',' << decision.frozen_p95_before << ',' << decision.frozen_p95_after << '\n';
            if (decision.accepted) {
                ++adopted_pairs;
                for (auto &r : rows)
                    if (r.candidate)
                        r.depth = *r.candidate;
            }
        }
        for (const auto &row : rows) {
            depth_eligible += row.depth.eligible;
            depth_good += accepted_measurement(row.depth,sampler);
            if (row.rigid.match_valid && row.depth.match_valid) {
                common_rigid.push_back(row.rigid.symmetric_drift);
                common_depth.push_back(row.depth.symmetric_drift);
            }
        }
        for (const auto &r : rows) {
            const auto q = r.source.value_or(Point2d{-1,-1});
            results << id << ',' << r.from << ',' << (r.from == from ? to : from) << ',' << r.cell
                    << ',' << q.x << ',' << q.y << ',' << r.geometry << ',' << r.rigid.status << ',' << r.depth.status
                    << ',' << r.rigid.match_valid << ',' << r.depth.match_valid << ','
                    << r.rigid.symmetric_drift << ',' << r.depth.symmetric_drift << '\n';
        }
        total_plan += rows.size();
        total_independent += corners-reserved;
        total_surface += mapped;
        total_rigid_good += rigid_good;
        total_depth_good += depth_good;
        series_rigid.insert(series_rigid.end(),common_rigid.begin(),common_rigid.end());
        series_depth.insert(series_depth.end(),common_depth.begin(),common_depth.end());
        pairs << id << ',' << from << ',' << to << ',' << rows.size() << ',' << corners << ',' << reserved << ','
              << corners-reserved << ',' << surface.available_landmarks() << ',' << surface.facet_count() << ','
              << surface.rejected_facets() << ',' << mapped << ',' << rigid_eligible << ',' << depth_eligible << ','
              << rigid_good << ',' << depth_good << ',' << common_depth.size() << ',' << percentile(common_rigid,95)
              << ',' << percentile(common_depth,95) << '\n';
        if (mapped > best_visual) {
            best_visual = mapped;
            write_visual(output/"surface-review.png",photos[0],photos[1],from,to,rows,sampler);
        }
        if (depth_canvas) {
            std::vector<SceneDepthWitness> witnesses;
            for (const auto &r : rows)
                if (r.source && accepted_measurement(r.depth,sampler))
                    witnesses.push_back({std::size_t(r.from != from),*r.source});
            if (audit_facets) {
                const auto groups = original_surface.facet_count() +
                    (expanded_surface ? expanded_surface->facet_count() : 0);
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    const auto a = slots[i], b = slots[1-i];
                    const auto selected = detail::native_grouped_harris_queries(working[i],audited_config,groups,
                        [&](Point2d q) -> std::optional<std::size_t> {
                            const auto x = project(frames[a].lift,q);
                            if (!x || near_fitting(frames[a],*x,growth_centres[i]))
                                return {};
                            const auto hit = transfer(i,*x);
                            if (!hit.pixel || near_fitting(frames[b],*hit.pixel,growth_centres[1-i]))
                                return {};
                            const auto duplicate = std::ranges::any_of(frames[a].queries,[&](const auto &p) {
                                return p && std::hypot(p->x-x->x,p->y-x->y) <= 3;
                            });
                            if (duplicate)
                                return {};
                            return hit.source_facet + (hit.extended ? original_surface.facet_count() : 0);
                        });
                    std::vector<Point2d> checks;
                    for (const auto &p : selected)
                        if (p)
                            checks.push_back(*project(frames[a].lift,*p));
                    if (checks.empty())
                        continue;
                    const auto audited = measure_native_mapped_points(photos[i],photos[1-i],checks,
                        base[i],base[1-i],sampler,{},audit_chart(a,b));
                    for (const auto &r : audited) {
                        ++extra_centres;
                        auto status = r.status;
                        const bool pass = accepted_measurement(r,sampler) &&
                                          !near_fitting(frames[b],r.matched,growth_centres[1-i]);
                        if (pass) {
                            witnesses.push_back({i,r.source_point});
                            ++extra_witnesses;
                        } else if (accepted_measurement(r,sampler)) {
                            status = "refused_near_fitted_peer";
                        }
                        facet_witnesses << id << ',' << a << ',' << b << ',' << r.source_point.x << ','
                                        << r.source_point.y << ',' << r.matched.x << ',' << r.matched.y << ','
                                        << r.symmetric_drift << ',' << pass << ',' << status << '\n';
                    }
                }
            }
            depth_canvas->append(original_surface,expanded_surface ? &*expanded_surface : nullptr,
                                 photos[0],photos[1],{std::uint8_t(from),std::uint8_t(to)},witnesses);
        }
        std::cout << "Audited pair " << id << ", surface centres " << mapped << ", depth within 2px "
                  << depth_good << std::endl;
    }
    metrics << std::boolalpha << std::setprecision(17) << "{\"native_lift\":" << native_lift
            << ",\"joint_bundle_status\":\"" << joint.status << "\",\"joint_active_tracks\":" << joint.active_tracks
            << ",\"produced_panorama\":false,\"planned\":" << total_plan << ",\"independent\":" << total_independent
            << ",\"surface_centres\":" << total_surface << ",\"rigid_within_2px\":" << total_rigid_good
            << ",\"depth_within_2px\":" << total_depth_good << ",\"joint_measured\":" << series_depth.size()
            << ",\"common_rigid_p95_px\":" << percentile(series_rigid,95)
            << ",\"common_depth_p95_px\":" << percentile(series_depth,95)
            << ",\"maximum_retained_original_pair_pixels\":" << largest_pair_pixels;
    if (grow_depth) {
        metrics << ",\"depth_growth_attempted\":" << total_growth_attempted << ",\"depth_growth_added\":" << total_growth_added;
        finish(growth);
    }
    if (refine_depth) {
        metrics << ",\"full_resolution_residual_anchors\":" << total_residual_anchors
                << ",\"pair_residual_candidates\":" << candidate_pairs << ",\"pair_residual_adopted\":" << adopted_pairs;
        finish(refinement);
        finish(fitting);
        finish(candidates);
    }
    if (native_fit) {
        metrics << ",\"native_refit_candidate_audit_only\":true";
        if (!attribution)
            metrics << ",\"native_active_tracks\":" << native_fit->active_tracks;
        metrics << ",\"native_supported_old_points\":" << native_supported_points
                << ",\"native_sweep_points_unobservable\":" << native_sweep_points_lost
                << ",\"native_guard_passed_pairs\":" << native_guard_passed
                << ",\"native_guard_regressed_pairs\":" << native_guard_rejected
                << ",\"native_guard_missing_witness_pairs\":" << native_guard_unwitnessed;
        finish(native_guard);
        finish(native_ledger);
    }
    if (attribution) {
        metrics << ",\"camera_structure_attribution\":true";
        finish(factors);
        finish(factor_guards);
    }
    if (depth_canvas) {
        auto rendered = depth_canvas->finish();
        depth_canvas.reset();
        write_spherical_depth(output/"spherical-depth",rendered,frames,displaced);
        if (fill_directions) {
            require(rigid.front() == displaced.front(),"Direction and finite depth do not share the reference axes");
            write_directional_completion(output/"spherical-hybrid",audited_pairs,std::move(rendered),read_frame,
                                         frames,rigid,sampling,sampler,try_wider_context);
        }
    }
    if (audit_facets) {
        metrics << ",\"separate_facet_rgb_queries\":" << extra_centres
                << ",\"separate_facet_rgb_witnesses\":" << extra_witnesses;
        finish(facet_witnesses);
    }
    metrics << "}\n";
    finish(results);
    finish(pairs);
    finish(metrics);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
