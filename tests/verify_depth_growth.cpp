#include "native_probe_io.hpp"
#include "panorama/scene_depth_refinement.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>

namespace {
using namespace verification::native_io;
double p95(std::vector<double> &v) {
    if (v.empty())
        return -1;
    std::ranges::sort(v);
    return v[(v.size()-1)*95/100];
}
bool independent(const std::vector<std::string> &r) {
    return r[6] != "near_fitting_centre" && r[6] != "no_source_corner";
}
bool matched(const std::vector<std::string> &r) { return index(r[10]) == 1; }
bool supported(const std::vector<std::string> &r) { return matched(r) && number(r[12]) <= 2; }
} // namespace

int main(int argc, char **argv) try {
    const bool residual = argc == 8 && std::string_view(argv[7]) == "--refinement";
    const bool conditioned = argc == 9 && std::string_view(argv[7]) == "--conditioned-native-refit";
    const bool reanchor = conditioned || ((argc == 8 || argc == 9) && std::string_view(argv[7]) == "--native-refit");
    require(argc == 7 || residual || reanchor,
            "Supply PRIOR_AUDIT GROWN_AUDIT WORK_WIDTH WORK_HEIGHT RGB_WIDTH RGB_HEIGHT [--refinement|--native-refit [DIRECT_REANCHOR_CSV]|--conditioned-native-refit REANCHOR_DIRECTORY]");
    const fs::path old(argv[1]), grown(argv[2]);
    const double sx = number(argv[5])/number(argv[3]), sy = number(argv[6])/number(argv[4]);
    require(std::isfinite(sx) && sx > 0 && sx == sy,"Expected a uniform acquired sensor lift");
    const double reservation = 12*sx;
    const auto before = csv(old/"observations.csv",13,16'000'000);
    const auto after = csv(grown/"observations.csv",13,16'000'000);
    require(before.size() == after.size(),"Depth growth changed the number of planned validation rows");
    std::map<std::pair<std::size_t,std::size_t>,std::array<double,2>> queries;
    std::size_t fixed = 0, gained_geometry = 0, lost_geometry = 0, gained_rgb = 0, lost_rgb = 0;
    std::size_t previously_supported = 0, expanded_supported = 0;
    std::vector<double> old_errors, expanded_errors;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto &a = before[i], &b = after[i];
        require(std::equal(a.begin(),a.begin()+6,b.begin()) &&
                    a[7] == b[7] && a[9] == b[9] && a[11] == b[11] &&
                    independent(a) == independent(b),
                "Growth moved a frozen RGB query, changed its holdout slot or altered the rigid replay");
        if (a[6] != "no_source_corner") {
            const auto entry = std::pair{index(a[1]),index(a[3])};
            const std::array p{number(a[4]),number(a[5])};
            const auto [it,created] = queries.try_emplace(entry,p);
            require(created || it->second == p,"The original frame uses different query positions across pairs");
        }
        if (!independent(a))
            continue;
        ++fixed;
        gained_geometry += a[6] != "surface_transfer" && b[6] == "surface_transfer";
        lost_geometry += a[6] == "surface_transfer" && b[6] != "surface_transfer";
        const bool old_ok = supported(a), new_ok = supported(b);
        previously_supported += old_ok;
        expanded_supported += new_ok;
        gained_rgb += !old_ok && new_ok;
        lost_rgb += old_ok && !new_ok;
        if (matched(a) && matched(b)) {
            old_errors.push_back(number(a[12]));
            expanded_errors.push_back(number(b[12]));
        }
    }
    const auto native_clear = [&](std::size_t frame, double px, double py) {
        for (auto it = queries.lower_bound({frame,0}); it != queries.end() && it->first.first == frame; ++it)
            if (std::max(std::abs(px-it->second[0]),std::abs(py-it->second[1])) <= reservation)
                return false;
        return true;
    };
    const auto clear = [&](std::size_t frame, double x, double y) {
        return native_clear(frame,(x+.5)*sx-.5,(y+.5)*sy-.5);
    };
    std::size_t additions = 0;
    for (const auto &r : csv(grown/"growth.csv",15,16'000'000)) {
        if (r[14] != "surface_landmark_added")
            continue;
        ++additions;
        require(number(r[7]) > 0 && number(r[10]) >= 0 && number(r[10]) <= .5 &&
                    clear(index(r[1]),number(r[3]),number(r[4])) &&
                    clear(index(r[2]),number(r[5]),number(r[6])),
                "A new landmark lacks reciprocal evidence or overlaps a reserved RGB validation centre");
    }
    std::size_t fitted_anchors = 0, reproduced_candidates = 0, adopted = 0;
    if (residual) {
        const auto pair_reports = csv(grown/"refinement-pairs.csv",21);
        std::vector<std::vector<panorama::SceneDepthResidualAnchor>> anchors(pair_reports.size());
        for (const auto &row : csv(grown/"refinement-fitting.csv",12,16'000'000)) {
            if (row[11] != "residual_anchor_added")
                continue;
            const auto id = index(row[0]), a = index(row[1]), b = index(row[2]);
            const auto second = index(pair_reports.at(id)[2]);
            require(native_clear(a,number(row[3]),number(row[4])) &&
                        native_clear(b,number(row[5]),number(row[6])) &&
                        native_clear(second,number(row[7]),number(row[8])) &&
                        native_clear(second,number(row[9]),number(row[10])),
                    "A full-resolution residual used a reserved RGB centre");
            anchors.at(id).push_back({{number(row[7]),number(row[8])},{number(row[9]),number(row[10])}});
            ++fitted_anchors;
        }
        std::vector<bool> selected(pair_reports.size());
        for (std::size_t i = 0; i < pair_reports.size(); ++i) {
            const auto &r = pair_reports[i];
            const auto fit = panorama::fit_scene_depth_residual(anchors[i],index(argv[5]),index(argv[6]));
            require(index(r[0]) == i && index(r[3]) == anchors[i].size() &&
                        index(r[4]) == fit.proposed.centres.size() && r[5] == fit.status,
                    "Original-resolution residual fit does not reproduce from its recorded anchors");
            reproduced_candidates += fit.available;
            selected[i] = r[6] == "depth_residual_pair_gain";
            if (selected[i]) {
                require(fit.available && index(r[7]) > 0 &&
                            std::all_of(r.begin()+11,r.begin()+17,[](const auto &value){return index(value) == 0;}) &&
                            number(r[18]) <= number(r[17])+1e-8 && number(r[20]) <= number(r[19])+1e-8,
                        "An accepted residual failed its fixed-target condition");
                ++adopted;
            }
        }
        using Key = std::tuple<std::size_t,std::size_t,std::size_t>;
        std::map<Key,std::size_t> slots;
        for (std::size_t i = 0; i < before.size(); ++i) {
            const auto &a = before[i], &b = after[i];
            require(a[6] == b[6],"Residual changed the planned geometric support");
            require(slots.emplace(Key{index(a[0]),index(a[1]),index(a[3])},i).second,"Duplicate fixed RGB query key");
            if (!selected.at(index(a[0])))
                require(a == b,"A refused residual changed the output audit");
        }
        for (const auto &r : csv(grown/"refinement-audit.csv",12,16'000'000)) {
            const auto pair = index(r[0]), at = slots.at({pair,index(r[1]),index(r[3])});
            const auto &a = before[at], &b = after[at];
            require(r[2] == a[2] && r[4] == a[4] && r[5] == a[5] &&
                        r[6] == a[10] && r[8] == a[12] && r[10] == a[8],
                    "A candidate was evaluated on a different original RGB query");
            if (selected[pair])
                require(r[7] == b[10] && r[9] == b[12] && r[11] == b[8],
                        "The adopted residual audit does not match its candidate evidence");
        }
    }
    std::size_t remeasured = 0, mixed_original = 0, mixed_coarse = 0, verified_frozen_rows = 0, regressed_pairs = 0;
    std::size_t coarse_recovered = 0, direct_preserved = 0;
    if (reanchor) {
        using Pair = std::pair<std::size_t,std::size_t>;
        using ReanchorKey = std::tuple<std::size_t,std::size_t,std::size_t>;
        std::map<Pair,std::array<double,3>> native;
        std::map<std::size_t,std::size_t> counts;
        std::map<ReanchorKey,std::vector<std::string>> successful_rows;
        const fs::path measurements = conditioned ? fs::path(argv[8]) : grown;
        for (const auto &r : csv(measurements/"native-reanchor-observations.csv",13,16'000'000)) {
            if (r[12] != "native_observation_added")
                continue;
            const auto track = index(r[0]), source = index(r[1]), target = index(r[2]);
            const std::array m{number(r[7]),number(r[8]),number(r[9])};
            require(source != target && number(r[11]) >= 0 && number(r[11]) <= .5 &&
                        native_clear(source,number(r[3]),number(r[4])) && native_clear(target,m[0],m[1]),
                    "An original-resolution track crossed a reserved RGB centre or failed the return check");
            require(native.emplace(Pair{track,target},m).second,"A remeasured track has duplicate target observations");
            successful_rows.emplace(ReanchorKey{track,source,target},r);
            ++counts[track];
            ++remeasured;
        }
        std::map<ReanchorKey,bool> starts;
        if (fs::exists(measurements/"native-reanchor-starts.csv"))
            for (const auto &r : csv(measurements/"native-reanchor-starts.csv",8)) {
                const ReanchorKey key{index(r[0]),index(r[1]),index(r[2])};
                const bool used = index(r[7]) == 1;
                require(starts.emplace(key,used).second,"Duplicate coarse-start attempt");
                if (used) {
                    require(successful_rows.contains(key) &&
                                (r[6] == "native_match_measured" || r[6] == "native_drift_exceeded"),
                            "A coarse start lacks confirmed original RGB");
                    ++coarse_recovered;
                }
            }
        if (argc == 9 && !conditioned) {
            for (const auto &r : csv(argv[8],13)) {
                if (r[12] != "native_observation_added")
                    continue;
                const ReanchorKey key{index(r[0]),index(r[1]),index(r[2])};
                require(successful_rows.at(key) == r && (!starts.contains(key) || !starts.at(key)),
                        "Coarse initialization replaced a previously confirmed native match");
                ++direct_preserved;
            }
            require(direct_preserved+coarse_recovered == remeasured,
                    "Remeasured tracks did not preserve the direct and recovered cohorts");
        }
        for (const auto &r : csv(measurements/"native-reanchor-tracks.csv",4)) {
            const auto n = counts[index(r[0])];
            require(index(r[1]) == (n ? n+1 : 0),"Remeasured target count lost its original anchor");
        }
        if (fs::exists(grown/"native-mixed-input.csv")) {
            std::map<Pair,bool> seen;
            for (const auto &r : csv(grown/"native-mixed-input.csv",7,16'000'000)) {
                const Pair key{index(r[0]),index(r[1])};
                const bool fresh = index(r[6]) == 1;
                require(seen.emplace(key,fresh).second,"A mixed observation was duplicated");
                if (fresh) {
                    const std::array m{number(r[2]),number(r[3]),number(r[4])};
                    require(native.at(key) == m && number(r[5]) == 1,
                            "A precise original observation differs from its RGB measurement");
                    ++mixed_original;
                } else {
                    require(number(r[5]) == sx,"A lifted observation lost its source-grid uncertainty");
                    ++mixed_coarse;
                }
            }
            require(mixed_original == native.size(),"A verified original observation was omitted or relabelled");
        }
        using Key = std::tuple<std::size_t,std::size_t,std::size_t>;
        std::map<Key,std::size_t> slots;
        for (std::size_t i = 0; i < before.size(); ++i)
            if (independent(before[i]))
                require(slots.emplace(Key{index(before[i][0]),index(before[i][1]),index(before[i][3])},i).second,
                        "Duplicate archived independent query");
        struct Counts { std::size_t old_matches = 0, new_matches = 0, old_good = 0, new_good = 0;
                        std::size_t lost_surface = 0, lost_matches = 0, lost_good = 0; };
        std::map<std::size_t,Counts> pairs;
        for (const auto &r : csv(grown/"native-scene-frozen-points.csv",15,16'000'000)) {
            const auto pair = index(r[0]);
            const auto slot = slots.find({pair,index(r[1]),index(r[3])});
            require(slot != slots.end(),"Duplicate or changed frozen native RGB query");
            const auto &a = before[slot->second], &b = after[slot->second];
            slots.erase(slot);
            require(std::equal(r.begin(),r.begin()+6,a.begin()) && r[6] == a[6] && r[7] == a[8] &&
                        r[8] == a[10] && r[9] == a[12] && r[12] == b[6] && r[13] == b[10] && r[14] == b[12],
                    "Native scene replay differs from the archived prior or candidate RGB measurement");
            auto &p = pairs[pair];
            p.old_matches += matched(a);
            p.new_matches += matched(b);
            p.old_good += supported(a);
            p.new_good += supported(b);
            p.lost_surface += a[6] == "surface_transfer" && b[6] != "surface_transfer";
            p.lost_matches += matched(a) && !matched(b);
            p.lost_good += supported(a) && !supported(b);
            ++verified_frozen_rows;
        }
        require(slots.empty(),"Some frozen native RGB queries were not replayed");
        const auto guard = csv(grown/"native-scene-frozen-pairs.csv",18);
        for (const auto &r : guard) {
            const auto &p = pairs.at(index(r[0]));
            require(index(r[4]) == p.old_matches && index(r[5]) == p.new_matches &&
                        index(r[6]) == p.old_good && index(r[7]) == p.new_good &&
                        index(r[8]) == p.lost_surface && index(r[10]) == p.lost_matches && index(r[11]) == p.lost_good,
                    "Native scene decision differs from the full RGB ledger");
            regressed_pairs += r[3] == "refused_depth_rgb_regression";
            if (r[3] == "depth_residual_pair_gain") {
                require(p.old_matches > 0 &&
                            std::all_of(r.begin()+8,r.begin()+14,[](const auto &value){return index(value) == 0;}) &&
                            number(r[15]) <= number(r[14])+1e-8 && number(r[17]) <= number(r[16])+1e-8,
                        "A regressing native scene pair was marked as accepted");
            }
        }
    }
    std::cout << std::setprecision(17)
              << "{\"planned_rows\":" << before.size() << ",\"fixed_independent_rows\":" << fixed
              << ",\"new_landmarks_checked\":" << additions
              << ",\"geometry_gained\":" << gained_geometry << ",\"geometry_lost\":" << lost_geometry
              << ",\"rgb_within_2px_before\":" << previously_supported << ",\"rgb_within_2px_after\":" << expanded_supported
              << ",\"rgb_within_2px_gained\":" << gained_rgb << ",\"rgb_within_2px_lost\":" << lost_rgb
              << ",\"both_depth_models_measured\":" << old_errors.size()
              << ",\"prior_common_p95_px\":" << p95(old_errors) << ",\"expanded_common_p95_px\":" << p95(expanded_errors)
              << ",\"audit_source_and_rigid_replay_unchanged\":true";
    if (residual)
        std::cout << ",\"fitted_residual_anchors_checked\":" << fitted_anchors
                  << ",\"certified_residual_candidates_reproduced\":" << reproduced_candidates
                  << ",\"guarded_residual_pairs_adopted\":" << adopted;
    if (reanchor)
        std::cout << ",\"remeasured_observations_checked\":" << remeasured
                  << ",\"mixed_native_observations_checked\":" << mixed_original
                  << ",\"mixed_coarse_observations_checked\":" << mixed_coarse
                  << ",\"frozen_native_rgb_rows_checked\":" << verified_frozen_rows
                  << ",\"native_guard_regressed_pairs\":" << regressed_pairs
                  << ",\"coarse_started_observations_checked\":" << coarse_recovered
                  << ",\"direct_native_observations_preserved\":" << direct_preserved;
    std::cout << "}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
