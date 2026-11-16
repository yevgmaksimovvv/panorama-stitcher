#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_image_geometry.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>

namespace {
using namespace panorama;
using namespace verification::native_io;
namespace reference = verification::reference_deformation;
using Matrix = std::array<long double, 9>;
using Point = reference::Point;
using Offset = std::array<int, 2>;
Matrix inverse(const Matrix &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
Point project(const Matrix &h, Point p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    require(std::isfinite(z) && std::abs(z) > 1e-20L,
            "Independent local probe encountered a projective pole");
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
Point point(Point2d p) { return {p.x, p.y}; }
double distance(Point2d a, Point2d b) { return std::hypot(a.x - b.x, a.y - b.y); }
double quantile(std::vector<double> values, double fraction) {
    std::erase_if(values, [](double x) { return x < 0 || !std::isfinite(x); });
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(std::ceil(fraction * (values.size() - 1)))];
}
long double sample(const RgbImage &image, Point p) {
    static const auto lut = [] {
        std::array<long double, 256> out{};
        for (unsigned i = 0; i < 256; ++i) {
            const auto x = i / 255.L;
            out[i] = x <= .04045L ? x / 12.92L : std::pow((x + .055L) / 1.055L, 2.4L);
        }
        return out;
    }();
    require(p[0] >= 0 && p[1] >= 0 && p[0] <= image.width - 1 && p[1] <= image.height - 1,
            "Independent local probe escaped acquired RGB");
    const auto x = std::size_t(p[0]), y = std::size_t(p[1]);
    long double result = 0;
    for (unsigned dy = 0; dy < 2; ++dy)
        for (unsigned dx = 0; dx < 2; ++dx) {
            const auto pixel =
                3 * (std::min(y + dy, image.height - 1) * image.width + std::min(x + dx, image.width - 1));
            const auto gray = .2126L * lut[image.pixels[pixel]] + .7152L * lut[image.pixels[pixel + 1]] +
                              .0722L * lut[image.pixels[pixel + 2]];
            result += (dx ? p[0] - x : 1 - (p[0] - x)) * (dy ? p[1] - y : 1 - (p[1] - y)) * gray;
        }
    return result;
}
template <class Map>
long double patch_distance(const RgbImage &a, const RgbImage &b, Point2d centre,
                           std::span<const Offset> offsets, const Map &map, Point2d shift) {
    require(!offsets.empty(), "Independent probe lost a measured patch support");
    std::vector<long double> x, y;
    long double mx = 0, my = 0;
    for (auto offset : offsets) {
        const Point p{centre.x + offset[0], centre.y + offset[1]};
        auto q = map(p);
        q[0] += shift.x;
        q[1] += shift.y;
        x.push_back(sample(a, p));
        y.push_back(sample(b, q));
        mx += x.back();
        my += y.back();
    }
    mx /= x.size();
    my /= y.size();
    long double xx = 0, yy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] -= mx;
        y[i] -= my;
        xx += x[i] * x[i];
        yy += y[i] * y[i];
    }
    require(xx > 0 && yy > 0, "Finite local correlation has zero raw-RGB variance");
    long double squared = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto d = x[i] / std::sqrt(xx) - y[i] / std::sqrt(yy);
        squared += d * d;
    }
    return std::sqrt(squared);
}
struct Query {
    bool protected_claim = false;
    std::size_t group = 0, id = 0, target = 0;
    Point2d source{}, saved{};
};
struct Measurement {
    NativeGeometryObservation point;
    std::vector<Offset> forward, reverse;
};
struct State {
    std::vector<std::optional<LocalDeformation>> fields;
    std::vector<std::optional<reference::Field>> independent;
    std::vector<Measurement> measured;
    std::vector<Homography> poses;
    std::vector<Matrix> matrices,back;
};
std::vector<std::optional<LocalDeformation>>
production_fields(const std::vector<std::optional<reference::Field>> &values) {
    std::vector<std::optional<LocalDeformation>> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i]) {
            LocalDeformation d;
            d.radius = double(values[i]->radius);
            for (auto p : values[i]->centres)
                d.centres.push_back({double(p[0]), double(p[1])});
            for (auto p : values[i]->coefficients)
                d.coefficients.push_back({double(p[0]), double(p[1])});
            require(certify_local_deformation(d), "Prior probe field is not certified");
            result[i] = std::move(d);
        }
    return result;
}
const LocalDeformation *field(const State &state, std::size_t i) {
    return state.fields[i] ? &*state.fields[i] : nullptr;
}
void write_fields(const fs::path &folder, const std::vector<std::optional<LocalDeformation>> &fields) {
    fs::create_directories(folder);
    std::ofstream frames(folder / "deformation-frames.csv"),
        controls(folder / "deformation-coefficients.csv");
    frames << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,bound_x,bound_y\n";
    controls << std::setprecision(17) << "frame,control,u,v,du,dv\n";
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (!fields[i]) {
            frames << i << ",0,0,0,0,0\n";
            continue;
        }
        const auto &d = *fields[i];
        frames << i << ',' << d.centres.size() << ',' << d.radius << ',' << d.lipschitz_bound << ','
               << d.displacement_bound.x << ',' << d.displacement_bound.y << '\n';
        for (std::size_t k = 0; k < d.centres.size(); ++k)
            controls << i << ',' << k << ',' << d.centres[k].x << ',' << d.centres[k].y << ','
                     << d.coefficients[k].x << ',' << d.coefficients[k].y << '\n';
    }
    finish(frames);
    finish(controls);
}
} // namespace
int main(int argc, char **argv) {
    try {
        const bool survey = argc == 6 && std::string_view(argv[5]) == "--survey-training";
        const bool separate_evaluation = argc==7 && std::string_view(argv[5])=="--evaluation";
        require(argc == 5 || survey || separate_evaluation, "Usage: panorama_probe_local_validation FROZEN_RUN PRIOR_CONTEXT "
                                     "CANDIDATE_ROOT NEW_OUTPUT [--survey-training|--evaluation QUERIES_CSV]");
        const fs::path frozen = fs::canonical(argv[1]), prior = fs::canonical(argv[2]),
                       candidate = fs::canonical(argv[3]), root = fs::weakly_canonical(argv[4]);
        require(!fs::exists(root), "Local RGB recheck output must be new");
        const auto inputs = csv(frozen / "inputs.csv", 3),
                   stored = csv(frozen / "working/diagnostic-poses.csv", 10),
                   pooled = csv(separate_evaluation?fs::path(argv[6]):candidate / "pooled-observations.csv", 13),
                   raw = fs::exists(candidate / "full-step-fit-unproved.csv")
                             ? csv(candidate / "full-step-fit-unproved.csv", 5)
                             : Table{},
                   edges = csv(frozen / "working/edges.csv", 12),
                   claims = csv(frozen / "working/common-claims.csv", 8);
        const bool tuple_candidate = raw.empty() && fs::exists(candidate / "deformation-frames.csv");
        require(inputs.size() >= 2 && inputs.size() <= 15 && stored.size() == inputs.size() &&
                    !pooled.empty() && (!raw.empty() || tuple_candidate),
                "Invalid local RGB recheck source arrays");
        const auto source = index(pooled[0][1]);
        require(source < inputs.size(), "Unknown local probe source");
        if (fs::exists(candidate / "full-step-frame.csv")) {
            const auto frame = csv(candidate / "full-step-frame.csv", 2);
            require(frame.size() == 1 && index(frame[0][0]) == source,
                    "This source-query diagnostic cannot substitute an opposite-frame proposal");
        }
        std::vector<RgbImage> images;
        std::vector<Homography> poses;
        std::vector<Matrix> matrices, back;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            require(index(inputs[i][0]) == i && index(stored[i][0]) == i &&
                        verification::file_sha256(inputs[i][1]) == inputs[i][2],
                    "Original local probe RGB changed");
            const fs::path path(inputs[i][1]);
            images.push_back(path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path));
            const auto work = read_rgb8(frozen / "working" / ("F" + std::to_string(i) + ".png"));
            require(work.width == images.back().width && work.height == images.back().height &&
                        work.pixels == images.back().pixels,
                    "Local probe refuses enlarged working RGB");
            Homography h{};
            Matrix m{};
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = double(m[k] = number(stored[i][k + 1]));
            require(invert_homography(h).has_value(), "Singular local probe pose");
            poses.push_back(h);
            matrices.push_back(m);
            back.push_back(inverse(m));
        }
        std::array<State, 2> states;
        states[0].independent = reference::read(prior, images.size());
        states[0].fields = production_fields(states[0].independent);
        states[0].poses=poses;states[0].matrices=matrices;states[0].back=back;
        require(separate_evaluation || states[0].fields[source].has_value(), "Local probe lost the prior source field");
        states[1] = states[0];
        LocalDeformation proposed;
        if (tuple_candidate) {
            require(!survey, "Training survey cannot substitute a jointly refitted target context");
            states[1].independent = reference::read(candidate, images.size());
            states[1].fields = production_fields(states[1].independent);
            require(states[1].fields[source].has_value(), "Joint native recheck lost its measured source");
            proposed = *states[1].fields[source];
        } else {
            require(states[0].fields[source].has_value(),"An incremental coefficient candidate needs an existing source field");
            proposed.radius = states[0].fields[source]->radius;
            reference::Field independent;
            independent.radius = proposed.radius;
            for (const auto &r : raw) {
                require(index(r[0]) == proposed.centres.size(), "Local proposal controls were reordered");
                proposed.centres.push_back({number(r[1]), number(r[2])});
                proposed.coefficients.push_back({number(r[3]), number(r[4])});
                independent.centres.push_back({number(r[1]), number(r[2])});
                independent.coefficients.push_back({number(r[3]), number(r[4])});
            }
            require(certify_local_deformation(proposed), "Raw local fit still has no no-fold certificate");
            independent.contraction = verification::reference_kernel::spatial_bound(
                independent.radius, independent.centres, independent.coefficients, proposed.lipschitz_bound);
            require(independent.contraction <= proposed.lipschitz_bound + 1e-13L,
                    "Independent local field proof failed");
            if(independent.contraction>=1) {
                const auto minimum=verification::reference_regularity::minimum_singular(independent.radius,independent.centres,independent.coefficients);
                require(minimum>0,"Raw field lacks an independent global inverse proof");
                independent.inverse_norm=1/minimum;
            }
            states[1].fields[source] = proposed;
            states[1].independent[source] = independent;
        }
        const bool candidate_poses_loaded=fs::exists(candidate/"candidate-poses.csv");
        if(candidate_poses_loaded) {
            require(!survey,"Fitting support survey must retain the immutable baseline cameras");
            const auto rows=csv(candidate/"candidate-poses.csv",10);
            require(rows.size()==images.size(),"Candidate camera slots differ from original images");
            for(std::size_t f=0;f<rows.size();++f) {
                require(index(rows[f][0])==f,"Candidate camera order changed");
                Homography h{};Matrix m{};
                for(unsigned k=0;k<9;++k)h[k]=double(m[k]=number(rows[f][k+1]));
                require(bool(invert_homography(h)),"Candidate camera matrix is singular");
                states[1].poses[f]=h;states[1].matrices[f]=m;states[1].back[f]=inverse(m);
            }
        }
        std::vector<Query> queries;
        for (const auto &r : pooled) {
            require(index(r[1]) == source && index(r[2]) < images.size() && index(r[2]) != source &&
                        index(r[12]) == 1,
                    "Local probe cohort source changed");
            if (index(r[10]) == 1 && index(r[11]) == 0)
                queries.push_back({false,
                                   index(r[0]),
                                   index(r[3]),
                                   index(r[2]),
                                   {number(r[4]), number(r[5])},
                                   {number(r[6]), number(r[7])}});
        }
        const auto heldout_count = queries.size();
        for (const auto &r : claims) {
            const auto e = index(r[0]);
            require(e < edges.size() && index(edges[e][0]) == e, "Raw protected edge changed");
            const auto a = index(edges[e][1]), b = index(edges[e][2]);
            if (!index(edges[e][5]) || number(r[7]) > 2.5 || (a != source && b != source))
                continue;
            const Point2d p{number(r[2]), number(r[3])}, q{number(r[4]), number(r[5])};
            queries.push_back(
                {true, e, index(r[1]), a == source ? b : a, a == source ? p : q, a == source ? q : p});
        }
        require(heldout_count >= 32 && queries.size() > heldout_count && queries.size() <= 4096,
                "Insufficient or excessive local recheck cohort");
        if (survey) {
            fs::create_directories(root);
            auto expanded = states[0].fields;
            auto &basis = *expanded[source];
            require(proposed.centres.size() >= basis.centres.size(), "Training survey lost the prior basis");
            for (std::size_t i = 0; i < basis.centres.size(); ++i)
                require(proposed.centres[i].x == basis.centres[i].x &&
                            proposed.centres[i].y == basis.centres[i].y,
                        "Training survey cannot move an existing basis centre");
            for (std::size_t i = basis.centres.size(); i < proposed.centres.size(); ++i) {
                basis.centres.push_back(proposed.centres[i]);
                basis.coefficients.push_back({0, 0});
            }
            require(certify_local_deformation(basis), "Zero-expanded prior is not certified");
            write_fields(root / "fixed-basis-prior", expanded);
            std::map<std::size_t, bool> targets;
            for (const auto &r : pooled)
                targets[index(r[2])] = true;
            std::vector<Point2d> grid;
            std::vector<std::size_t> selected;
            std::vector<std::string_view> reasons;
            const auto footprint = [](Point2d p) {
                return std::array<long long, 4>{static_cast<long long>(std::floor(p.x - 13)),
                                                static_cast<long long>(std::floor(p.x + 13)) + 1,
                                                static_cast<long long>(std::floor(p.y - 13)),
                                                static_cast<long long>(std::floor(p.y + 13)) + 1};
            };
            for (unsigned y = 0; y < 24; ++y)
                for (unsigned x = 0; x < 32; ++x) {
                    const Point2d unit{(x + .5) / 32, (y + .5) / 24},
                        p{unit.x * images[source].width - .5, unit.y * images[source].height - .5};
                    grid.push_back(p);
                    auto reason = std::string_view("selected");
                    if ((std::size_t(p.x / 32) + std::size_t(p.y / 32)) % 2 != 0)
                        reason = "reserved_source_checkerboard";
                    else if (std::none_of(basis.centres.begin(), basis.centres.end(), [&](auto c) {
                                 return std::hypot(unit.x - c.x, unit.y - c.y) < basis.radius;
                             }))
                        reason = "outside_fixed_basis_support";
                    else {
                        const auto a = footprint(p);
                        for (std::size_t i = 0; i < heldout_count; ++i) {
                            const auto b = footprint(queries[i].source);
                            if (a[0] <= b[1] && b[0] <= a[1] && a[2] <= b[3] && b[2] <= a[3]) {
                                reason = "heldout_source_pixel_overlap";
                                break;
                            }
                        }
                    }
                    reasons.push_back(reason);
                    if (reason == "selected")
                        selected.push_back(grid.size() - 1);
                }
            require(!selected.empty() && selected.size() <= 1024,
                    "Training survey has no bounded independent source support");
            std::vector<Point2d> points;
            for (auto i : selected)
                points.push_back(grid[i]);
            for (const auto &[target, unused] : targets) {
                (void)unused;
                const auto folder = root / ("target-F" + std::to_string(target));
                write_fields(folder, states[0].fields);
                const auto inv = invert_homography(poses[target]);
                const auto h = inv ? multiply_homographies(*inv, poses[source]) : std::nullopt;
                const auto back_h = h ? invert_homography(*h) : std::nullopt;
                require(h && back_h, "Singular support-survey pose");
                std::cout << "Fixed training support survey F" << source << "-F" << target << " planned "
                          << grid.size() << " selected " << points.size() << std::endl;
                const auto rows = measure_native_border_points(images[source], images[target], *h, points, {},
                                                               12, {16, false}, field(states[0], source),
                                                               field(states[0], target));
                std::ofstream attempts(folder / "source-grid-attempts.csv"),
                    measurements(folder / "local-measured-correspondences.csv");
                attempts << std::setprecision(17)
                         << "query,sx,sy,selected,match_valid,mx,my,roundtrip,predicted_distance,best_"
                            "distance,status\n";
                measurements
                    << std::setprecision(17)
                    << "source,target,query,ax,ay,bx,by,du,dv,in_local_support,training,native_query\n";
                std::size_t at = 0, valid = 0;
                for (std::size_t i = 0; i < grid.size(); ++i) {
                    const auto p = grid[i];
                    attempts << i << ',' << p.x << ',' << p.y << ',' << (reasons[i] == "selected") << ',';
                    if (reasons[i] != "selected") {
                        attempts << "0,0,0,-1,-1,-1," << reasons[i] << '\n';
                        continue;
                    }
                    const auto &o = rows[at++].point;
                    attempts << o.match_valid << ',' << o.matched.x << ',' << o.matched.y << ','
                             << o.roundtrip << ',' << o.predicted_distance << ',' << o.best_distance << ','
                             << o.status << '\n';
                    if (!o.match_valid)
                        continue;
                    const auto q = project(
                        *back_h, deform_image_coordinate(field(states[0], target), images[target].width,
                                                         images[target].height, o.matched));
                    require(bool(q), "Survey landmark has no finite desired source coordinate");
                    measurements << source << ',' << target << ',' << i << ',' << p.x << ',' << p.y << ','
                                 << o.matched.x << ',' << o.matched.y << ','
                                 << (q->x - p.x) / images[source].width << ','
                                 << (q->y - p.y) / images[source].height << ",1,1,3\n";
                    ++valid;
                }
                finish(attempts);
                finish(measurements);
                std::ofstream metadata(folder / "fitting-only.json");
                metadata << "{\"training_only\":true,\"source_grid_fixed\":true,\"validation_values_used_for_"
                            "selection\":false,\"new_source_footprints_disjoint_from_holdout\":true,\"target_"
                            "footprint_independence_proved\":false,\"legacy_training_independence_proved\":"
                            "false,\"planned\":"
                         << grid.size() << ",\"selected\":" << selected.size()
                         << ",\"native_matches\":" << valid
                         << ",\"reference_geometry_loaded\":false,\"candidate_adopted\":false}\n";
                finish(metadata);
                std::cout << "Survey native matches " << valid << '/' << points.size() << std::endl;
            }
            return 0;
        }
        using Key = std::pair<std::size_t, bool>;
        std::map<Key, std::vector<std::size_t>> groups;
        for (std::size_t i = 0; i < queries.size(); ++i)
            groups[{queries[i].target, queries[i].protected_claim}].push_back(i);
        for (auto &state : states)
            state.measured.resize(queries.size());
        for (const auto &[key, indices] : groups) {
            const auto target = key.first;
            std::vector<Point2d> points;
            for (auto i : indices)
                points.push_back(queries[i].source);
            for (unsigned model = 0; model < 2; ++model) {
                std::cout << "RGB recheck F" << source << "-F" << target << " model " << model << " points "
                          << points.size() << " protected " << key.second << std::endl;
                auto &state = states[model];
                const auto inv=invert_homography(state.poses[target]);
                const auto h=inv?multiply_homographies(*inv,state.poses[source]):std::nullopt;
                require(bool(h),"Singular model-specific local pair pose");
                if (key.second) {
                    const auto rows =
                        measure_native_pair_points(images[source], images[target], *h, points, {},
                                                   field(state, source), field(state, target));
                    for (std::size_t j = 0; j < indices.size(); ++j) {
                        auto &m = state.measured[indices[j]];
                        m.point = rows[j];
                        for (int dy = -5; dy <= 5; ++dy)
                            for (int dx = -5; dx <= 5; ++dx)
                                m.forward.push_back({dx, dy});
                        m.reverse = m.forward;
                    }
                } else {
                    const auto rows =
                        measure_native_border_points(images[source], images[target], *h, points, {}, 12,
                                                     {16, false}, field(state, source), field(state, target));
                    for (std::size_t j = 0; j < indices.size(); ++j)
                        state.measured[indices[j]] = {rows[j].point, rows[j].forward_offsets,
                                                      rows[j].reverse_offsets};
                }
            }
        }
        const auto mapped = [&](unsigned model, std::size_t from, std::size_t to, Point p) {
            const auto &state = states[model];
            const auto a =
                reference::forward(state.independent[from], images[from].width, images[from].height, p);
            const auto world = project(states[model].matrices[from], a), q = project(states[model].back[to], world);
            return reference::inverse(state.independent[to], images[to].width, images[to].height, q);
        };
        fs::create_directories(root);
        std::ofstream data(root / "observations.csv"), summary(root / "groups.csv");
        data << std::setprecision(17)
             << "protected,group,id,source,target,sx,sy,saved_x,saved_y,model,forward_mask_equal,reverse_"
                "mask_equal,forward_samples,reverse_samples,claim_error,predicted_x,predicted_y,matched_x,"
                "matched_y,peak_to_saved,predicted_distance,best_distance,second_distance,roundtrip,"
                "symmetric_drift,eligible,match_valid,status\n";
        struct Stats {
            std::size_t planned = 0, valid = 0, equal_mask = 0;
            std::vector<double> errors, drifts, peaks;
        };
        std::map<std::tuple<bool, std::size_t, unsigned>, Stats> stats;
        long double maximum_distance_error = 0, maximum_coordinate_error = 0;
        std::size_t distances_checked = 0;
        for (std::size_t i = 0; i < queries.size(); ++i) {
            const auto &q = queries[i];
            const bool same_forward = states[0].measured[i].forward == states[1].measured[i].forward,
                       same_reverse = states[0].measured[i].reverse == states[1].measured[i].reverse;
            for (unsigned model = 0; model < 2; ++model) {
                const auto &m = states[model].measured[i];
                const auto &o = m.point;
                const auto target = q.target;
                const auto predicted = mapped(model, source, target, point(q.source)),
                           returned = mapped(model, target, source, point(q.saved));
                const auto error = std::max(std::hypot(predicted[0] - q.saved.x, predicted[1] - q.saved.y),
                                            std::hypot(returned[0] - q.source.x, returned[1] - q.source.y));
                auto &s = stats[{q.protected_claim, q.group, model}];
                ++s.planned;
                s.errors.push_back(double(error));
                s.equal_mask += same_forward;
                if (o.match_valid) {
                    ++s.valid;
                    s.drifts.push_back(o.symmetric_drift);
                    s.peaks.push_back(distance(o.matched, q.saved));
                }
                const auto forward = [&](Point p) { return mapped(model, source, target, p); };
                const auto reverse = [&](Point p) { return mapped(model, target, source, p); };
                const auto check = [&](double actual, Point2d centre, const auto &offsets, const auto &map,
                                       Point2d shift, const RgbImage &a, const RgbImage &b) {
                    if (actual < 0)
                        return;
                    const auto exact = patch_distance(a, b, centre, offsets, map, shift);
                    maximum_distance_error = std::max(maximum_distance_error, std::abs(exact - actual));
                    require(std::abs(exact - actual) < 2e-5L,
                            "Local native distance disagrees with independently sampled raw RGB");
                    ++distances_checked;
                };
                if (o.eligible) {
                    maximum_coordinate_error =
                        std::max(maximum_coordinate_error,
                                 std::hypot(predicted[0] - o.predicted.x, predicted[1] - o.predicted.y));
                    require(maximum_coordinate_error < 1e-7L,
                            "Local native prediction disagrees with independent field/pose arithmetic");
                    check(o.predicted_distance, q.source, m.forward, forward, {}, images[source],
                          images[target]);
                    if (o.best_distance >= 0)
                        check(o.best_distance, q.source, m.forward, forward,
                              {o.matched.x - o.predicted.x, o.matched.y - o.predicted.y}, images[source],
                              images[target]);
                    if (o.backward_distance >= 0) {
                        const auto back_prediction = reverse(point(o.matched));
                        check(o.backward_distance, o.matched, m.reverse, reverse,
                              {double(o.returned.x - back_prediction[0]),
                               double(o.returned.y - back_prediction[1])},
                              images[target], images[source]);
                    }
                }
                data << q.protected_claim << ',' << q.group << ',' << q.id << ',' << source << ',' << target
                     << ',' << q.source.x << ',' << q.source.y << ',' << q.saved.x << ',' << q.saved.y << ','
                     << model << ',' << same_forward << ',' << same_reverse << ',' << m.forward.size() << ','
                     << m.reverse.size() << ',' << double(error) << ',' << o.predicted.x << ','
                     << o.predicted.y << ',' << o.matched.x << ',' << o.matched.y << ','
                     << (o.best_distance >= 0 ? distance(o.matched, q.saved) : -1) << ','
                     << o.predicted_distance << ',' << o.best_distance << ',' << o.second_distance << ','
                     << o.roundtrip << ',' << o.symmetric_drift << ',' << o.eligible << ',' << o.match_valid
                     << ',' << o.status << '\n';
            }
        }
        finish(data);
        require(distances_checked >= 128, "Insufficient independent local RGB checks");
        summary << std::setprecision(17)
                << "protected,group,model,planned,valid,same_forward_mask,claim_median,claim_p95,native_"
                   "median,native_p95,peak_to_saved_median,peak_to_saved_p95\n";
        for (const auto &[key, s] : stats)
            summary << std::get<0>(key) << ',' << std::get<1>(key) << ',' << std::get<2>(key) << ','
                    << s.planned << ',' << s.valid << ',' << s.equal_mask << ',' << quantile(s.errors, .5)
                    << ',' << quantile(s.errors, .95) << ',' << quantile(s.drifts, .5) << ','
                    << quantile(s.drifts, .95) << ',' << quantile(s.peaks, .5) << ','
                    << quantile(s.peaks, .95) << '\n';
        finish(summary);
        std::ofstream json(root / "verification.json");
        json << std::setprecision(17)
             << "{\"own_cpp_original_rgb_recheck\":true,\"heldout_points\":" << heldout_count
             << ",\"protected_raw_points\":" << queries.size() - heldout_count
             << ",\"independent_distances_checked\":" << distances_checked
             << ",\"maximum_distance_error\":" << double(maximum_distance_error)
             << ",\"maximum_coordinate_error\":" << double(maximum_coordinate_error)
             << ",\"candidate_poses_loaded\":" << (candidate_poses_loaded?"true":"false")
             << ",\"separate_evaluation_queries\":" << (separate_evaluation?"true":"false")
             << ",\"heldout_border_window_radius\":12,\"heldout_search_radius\":16,\"protected_full_window_"
                "radius\":5,\"protected_search_radius\":4,\"unequal_supports_are_comparable\":false,\"fields_"
                "fitted\":false,\"thresholds_changed\":false,\"reference_geometry_loaded\":false,\"candidate_"
                "adopted\":false,\"final_panorama_written\":false}\n";
        finish(json);
        {
            using namespace detail::raster;
            std::map<std::size_t, std::vector<std::size_t>> regions;
            for (std::size_t i = 0; i < heldout_count; ++i)
                regions[queries[i].group].push_back(i);
            require(regions.size() <= 8, "Local visual review region budget exceeded");
            Canvas sheet(960, 140 + 320 * regions.size());
            sheet.rectangle(0, 0, 960, 90, ink);
            sheet.text(20, 18, "LOCAL GEOMETRY / ORIGINAL PHOTO CROPS", 2, white);
            sheet.text(20, 54, "SOURCE / BASELINE TARGET WARP / PROPOSAL TARGET WARP - NOT ADOPTED", 1,
                       white);
            const auto draw = [&](Point2d p, Point2d q, Colour colour) {
                const auto steps = std::size_t(std::ceil(std::max(std::abs(p.x - q.x), std::abs(p.y - q.y))));
                for (std::size_t k = 0; k <= steps; ++k) {
                    const auto t = steps ? double(k) / steps : 0;
                    const auto x = std::llround(p.x + t * (q.x - p.x)),
                               y = std::llround(p.y + t * (q.y - p.y));
                    if (x >= 0 && y >= 0 && x < static_cast<long long>(sheet.image.width) &&
                        y < static_cast<long long>(sheet.image.height))
                        sheet.rectangle(std::size_t(x), std::size_t(y), 1, 1, colour);
                }
            };
            std::size_t row = 0;
            for (const auto &[region, indices] : regions) {
                const auto target = queries[indices.front()].target;
                Point2d centre{};
                for (auto i : indices) {
                    require(queries[i].target == target, "Visual region mixes target frames");
                    centre.x += queries[i].source.x;
                    centre.y += queries[i].source.y;
                }
                centre.x /= indices.size();
                centre.y /= indices.size();
                const auto side = std::min<std::size_t>({128, images[source].width, images[source].height});
                const auto x0 = std::clamp(std::llround(centre.x) - static_cast<long long>(side / 2), 0LL,
                                           static_cast<long long>(images[source].width - side));
                const auto y0 = std::clamp(std::llround(centre.y) - static_cast<long long>(side / 2), 0LL,
                                           static_cast<long long>(images[source].height - side));
                const auto top = 100 + 320 * row;
                for (unsigned panel = 0; panel < 3; ++panel) {
                    RgbImage crop{side, side, std::vector<std::uint8_t>(3 * side * side, 95)};
                    for (std::size_t y = 0; y < side; ++y)
                        for (std::size_t x = 0; x < side; ++x) {
                            const Point p{static_cast<long double>(x0) + x, static_cast<long double>(y0) + y};
                            const auto q = panel ? mapped(panel - 1, source, target, p) : p;
                            const auto &image = images[panel ? target : source];
                            if (q[0] < 0 || q[1] < 0 || q[0] > image.width - 1 || q[1] > image.height - 1)
                                continue;
                            const auto index = 3 * (std::size_t(std::llround(q[1])) * image.width +
                                                    std::size_t(std::llround(q[0])));
                            std::copy_n(image.pixels.begin() + std::ptrdiff_t(index), 3,
                                        crop.pixels.begin() + std::ptrdiff_t(3 * (y * side + x)));
                        }
                    const auto left = 20 + 320 * panel;
                    std::string label = "REGION " + std::to_string(region) + " / F" + std::to_string(source);
                    if (panel)
                        label = (panel == 1 ? "BASELINE / F" : "PROPOSAL / F") + std::to_string(target);
                    sheet.text(left, top, label, 1);
                    sheet.fit(crop, left, top + 20, 256, 256, true);
                    if (panel) {
                        const auto &values = stats.at({false, region, panel - 1});
                        std::ostringstream text;
                        text << std::fixed << std::setprecision(2) << "MED " << quantile(values.errors, .5)
                             << " / P95 " << quantile(values.errors, .95) << " PX";
                        sheet.text(left, top + 286, text.str(), 1);
                    }
                    for (auto i : indices) {
                        const auto &q = queries[i];
                        const auto returned =
                            panel ? mapped(panel - 1, target, source, point(q.saved)) : point(q.source);
                        const auto display = [&](Point p) {
                            return Point2d{double(left + (p[0] - x0 + .5) * 256 / side - .5),
                                           double(top + 20 + (p[1] - y0 + .5) * 256 / side - .5)};
                        };
                        if (q.source.x < x0 || q.source.y < y0 ||
                            q.source.x >= x0 + static_cast<double>(side) ||
                            q.source.y >= y0 + static_cast<double>(side))
                            continue;
                        const auto a = display(point(q.source)), b = display(returned);
                        if (panel && returned[0] >= x0 && returned[1] >= y0 &&
                            returned[0] < x0 + static_cast<long double>(side) &&
                            returned[1] < y0 + static_cast<long double>(side))
                            draw(a, b, {255, 32, 48});
                        draw({a.x - 2, a.y}, {a.x + 2, a.y}, {0, 240, 255});
                    }
                }
                ++row;
            }
            sheet.text(20, 105 + 320 * row,
                       "RED: FROZEN MATCH RESIDUAL / CYAN: QUERY / NEAREST RGB PREVIEW / NO COLOUR FIT", 1);
            sheet.save(root / "local-geometry-review.png");
        }
        for (const auto &r : inputs)
            require(verification::file_sha256(r[1]) == r[2], "Local recheck modified original RGB");
        std::cout << "Local recheck independently verified " << distances_checked << " patch distances; all "
                  << queries.size() << " attempts retained\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
