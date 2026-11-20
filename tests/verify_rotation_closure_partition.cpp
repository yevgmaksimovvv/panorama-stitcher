#include "native_probe_io.hpp"
#include "reference_camera_projection.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>

namespace {
using namespace panorama;
using namespace verification::native_io;

std::vector<RotationCamera> read_cameras(const fs::path &folder) {
    const auto table = camera_csv(folder / "cameras.csv", 17);
    std::vector<RotationCamera> cameras;
    for (const auto &row : table.rows) {
        require(index(row[0]) == cameras.size(), "Camera order changed");
        Homography pose{};
        for (std::size_t i = 0; i < pose.size(); ++i)
            pose[i] = number(row[8 + i]);
        cameras.emplace_back(PinholeIntrinsics{index(row[2]), index(row[3]), number(row[4]), number(row[5]),
                                              number(row[6]), number(row[7])},
                             pose, table.division ? number(row[17]) : 0);
    }
    return cameras;
}

bool near_reserved(Point2d p, std::span<const Point2d> centres, double radius) {
    return std::ranges::any_of(centres, [&](Point2d q) {
        return std::max(std::abs(p.x - q.x), std::abs(p.y - q.y)) <= radius;
    });
}

double reprojection_error(const std::vector<RotationCamera> &cameras, const PointPair &p) {
    const auto fwd = verification::try_reference_camera_projection(cameras.front(), cameras.back(), p.left);
    const auto back = verification::try_reference_camera_projection(cameras.back(), cameras.front(), p.right);
    if (!fwd || !back)
        return std::numeric_limits<double>::infinity();
    return std::max(std::hypot(fwd->x - p.right.x, fwd->y - p.right.y),
                    std::hypot(back->x - p.left.x, back->y - p.left.y));
}
} // namespace

int main(int argc, char **argv) try {
    const bool compare_closed = argc == 5 && std::string_view(argv[4]) == "--compare-closed-models";
    const bool compare_anchors = argc == 5 && std::string_view(argv[4]) == "--compare-anchor-refinement";
    const bool fitted_closure_baseline=compare_closed||compare_anchors;
    require(argc == 4 || fitted_closure_baseline,
            "Supply BASELINE_RUN CLOSED_RUN DIAGNOSTIC_OR_DASH [--compare-closed-models|--compare-anchor-refinement]");
    const auto open_folder = fs::path(argv[1]) / "rotation-loop/cameras";
    const auto closed_folder = fs::path(argv[2]) / "rotation-loop/cameras";
    const auto open_audit = open_folder / "native-audit", closed_audit = closed_folder / "native-audit";
    require(csv(open_audit / "sources.csv", 4) == csv(closed_audit / "sources.csv", 4),
            "A source or its original RGB changed");
    require(csv(open_audit / "sampling-poses.csv", 10) == csv(closed_audit / "sampling-poses.csv", 10),
            "Audit sampling was moved to the fitted model");
    const auto config = csv(closed_audit / "config.csv", 15);
    require(config == csv(open_audit / "config.csv", 15) && config.size() == 1, "Native audit gates changed");
    require(csv(open_audit / "search-support.csv", 5) == csv(closed_audit / "search-support.csv", 5),
            "Native search operator changed");
    const auto original_rows = csv(open_audit / "observations.csv", 26, 32'000'000);
    const auto updated_rows = csv(closed_audit / "observations.csv", 26, 32'000'000);
    require(!original_rows.empty() && original_rows.size() == updated_rows.size(), "Audit query rows differ");

    const auto open_cameras = read_cameras(open_folder), closed_cameras = read_cameras(closed_folder);
    require(open_cameras.size() >= 5 && open_cameras.size() == closed_cameras.size(), "Missing ordered cameras");
    const auto last = open_cameras.size() - 1;
    std::array<std::vector<Point2d>, 2> reserved;
    std::vector<std::vector<Point2d>> all_reserved(last+1);
    for (std::size_t i = 0; i < original_rows.size(); ++i) {
        const auto &a = original_rows[i], &b = updated_rows[i];
        require(std::equal(a.begin(), a.begin() + 7, b.begin()), "Audit source query coordinates changed");
        if (a[25] == "source_no_harris_corner")
            continue;
        all_reserved.at(index(a[3])).push_back({number(a[5]),number(a[6])});
        if (index(a[0]) != 0)
            continue;
        require((index(a[3]) == 0 && index(a[4]) == last) || (index(a[3]) == last && index(a[4]) == 0),
                "First audited pair must bind the closing frames");
        reserved[index(a[3]) == last].push_back({number(a[5]), number(a[6])});
    }
    // The Gaussian descriptor filter has a 3-sample margin on each side.
    const auto radius = number(config[0][2]) + number(config[0][3]) + 3;
    const auto excluded = [&](const PointPair &p) {
        return near_reserved(p.left, reserved[0], radius) || near_reserved(p.right, reserved[1], radius);
    };
    const auto open_fit = csv(open_folder / "initialization/fitting-matches.csv", 7);
    const auto closed_fit = csv(closed_folder / "initialization/fitting-matches.csv", 7);
    require(!open_fit.empty(), "Baseline fitting cohort is empty");
    std::size_t refinements=0, scaled_weights=0;
    if (compare_anchors) {
        const auto updates=csv(closed_folder.parent_path()/"anchor-updates.csv",9);
        const auto links=csv(open_folder.parent_path()/"links.csv",5);
        std::size_t descriptor_anchors=0;
        for (const auto &link : links)
            if (index(link[1])==index(link[0])+1)
                descriptor_anchors+=index(link[2]);
        require(closed_fit.size()==open_fit.size() && updates.size()==descriptor_anchors &&
                    descriptor_anchors<=open_fit.size(),"Anchor refinement changed the fitting cohort size");
        const auto weight_file=closed_folder.parent_path()/"working-anchor-weights.csv";
        std::vector<double> declared(open_fit.size(),1);
        std::vector<long double> variance;
        std::size_t closure_descriptors=0;
        const bool weighted=fs::exists(weight_file);
        if (weighted) {
            const auto table=csv(weight_file,2);
            for (const auto &r : table) {
                const auto i=index(r[0]);
                require(i<declared.size() && declared[i]==1 && number(r[1])>0 && number(r[1])<1,
                        "Invalid or duplicated working uncertainty ledger");
                declared[i]=number(r[1]);
            }
            const auto grids=csv(fs::path(argv[2])/"source-grids.csv",10);
            require(grids.size()==last+1,"Working scale ledger has missing cameras");
            for (const auto &g : grids) {
                require(index(g[0])==variance.size(),"Working scale ledger is out of order");
                const auto sx=std::stold(g[1])/std::stold(g[4]), sy=std::stold(g[2])/std::stold(g[5]);
                variance.push_back(sx*sx+sy*sy);
            }
            std::ifstream metrics(open_folder.parent_path()/"metrics.json");
            const std::string json{std::istreambuf_iterator<char>(metrics),{}};
            const std::string key="\"closure_descriptor_inliers\":";
            const auto pos=json.find(key);
            require(pos!=std::string::npos,"Missing closing descriptor count in baseline");
            closure_descriptors=std::stoul(json.substr(pos+key.size()));
        }
        std::size_t closure_row=0;
        for (std::size_t i=0;i<open_fit.size();++i) {
            const auto &old=open_fit[i],&refit=closed_fit[i];
            require(std::equal(old.begin(),old.begin()+4,refit.begin()),
                    "Refinement changed a fitting pair or source location");
            const auto from=index(old[0]),to=index(old[1]);
            const bool closing=from==0 && to==last;
            const bool uses_native=i<updates.size() && index(updates[i][7])==1;
            const bool coarse=(i<updates.size() && !uses_native) ||
                               (closing && closure_row<closure_descriptors);
            const auto multiplier=weighted && coarse ? 4/(variance.at(from)+variance.at(to)) : 1.L;
            require(std::abs(multiplier-declared[i])<1e-14L &&
                        std::abs(number(old[6])*multiplier-number(refit[6]))<1e-14L,
                    "A native row lost precision or a working weight differs from its independent scale");
            scaled_weights+=declared[i]<1;
            closure_row+=closing;
            if (i>=updates.size()) {
                require(old[4]==refit[4] && old[5]==refit[5],"Refinement moved a non-anchor row");
                continue;
            }
            const auto &u=updates[i];
            require(index(u[0])==i && u[1]==old[4] && u[2]==old[5] && index(u[7])<=1,
                    "Original anchor lineage changed");
            if (!index(u[7])) {
                require(old[4]==refit[4] && old[5]==refit[5],"A rejected refinement moved its anchor");
                continue;
            }
            const auto source=index(old[0]),target=index(old[1]);
            const Point2d p{number(old[2]),number(old[3])},q{number(u[3]),number(u[4])},
                q0{number(old[4]),number(old[5])};
            require(target==source+1 && refit[4]==u[3] && refit[5]==u[4] &&
                        !near_reserved(p,all_reserved.at(source),radius) &&
                        !near_reserved(q0,all_reserved.at(target),radius) &&
                        !near_reserved(q,all_reserved.at(target),radius) &&
                        std::max(std::abs(q.x-q0.x),std::abs(q.y-q0.y))<=number(config[0][3]) &&
                        number(u[5])>=0 && number(u[5])<=number(config[0][8]) &&
                        number(u[6])>=0 && number(u[6])<=number(config[0][10]),
                    "A refined anchor entered the audit neighbourhood or violated its measurement gates");
            ++refinements;
        }
    } else if (compare_closed)
        require(open_fit == closed_fit, "Optical models used different observations");
    else
        require(closed_fit.size() > open_fit.size() && std::equal(open_fit.begin(), open_fit.end(), closed_fit.begin()),
                "Adjacent fitting cohort changed");
    std::size_t adjacent_count = 0, closure_count = 0;
    for (std::size_t i = 0; i < closed_fit.size(); ++i) {
        const auto &row = closed_fit[i];
        const auto from = index(row[0]), to = index(row[1]);
        if (from == 0 && to == last) {
            require(fitted_closure_baseline || i >= open_fit.size(), "The open baseline fitted the closing pair");
            require(!excluded({{number(row[2]), number(row[3])}, {number(row[4]), number(row[5])}}),
                    "A reserved audit neighbourhood entered closure training");
            ++closure_count;
        } else {
            require(!closure_count && from + 1 == to && to <= last, "Invalid adjacent fitting row");
            ++adjacent_count;
        }
    }
    require(closure_count > 0 && (fitted_closure_baseline || adjacent_count == open_fit.size()), "Missing closure partition");

    const fs::path diagnostic = argv[3];
    if (diagnostic=="-") {
        require(compare_anchors,"A missing separate sparse comparison is only allowed for the anchor experiment");
        std::cout<<"{\"unchanged_native_queries\":"<<original_rows.size()
                 <<",\"replaced_anchor_targets\":"<<refinements
                 <<",\"rescaled_working_weights\":"<<scaled_weights
                 <<",\"unchanged_fitting_coordinates\":"<<closed_fit.size()-refinements
                 <<",\"separate_closure_fitting_rows\":"<<closure_count<<"}\n";
        return 0;
    }
    const auto edges = csv(diagnostic / "edges.csv", 12), claims = csv(diagnostic / "common-claims.csv", 8);
    const auto edge = std::ranges::find_if(edges, [&](const auto &r) { return index(r[1]) == 0 && index(r[2]) == last; });
    require(edge != edges.end(), "Closing pair absent from separately matched diagnostic");
    const auto grids = csv(fs::path(argv[2]) / "source-grids.csv", 10);
    require(grids.size() == closed_cameras.size(), "Missing original and working endpoint grids");
    const auto lift = [&](std::size_t i, Point2d p) {
        const auto &g = grids.at(i);
        return Point2d{(p.x + .5) * number(g[1]) / number(g[4]) - .5,
                       (p.y + .5) * number(g[2]) / number(g[5]) - .5};
    };
    std::vector<double> before, after;
    std::size_t assessed = 0;
    for (const auto &r : claims) {
        if (r[0] != (*edge)[0] || number(r[7]) < 0 || number(r[7]) > GeometryConfig{}.inlier_threshold)
            continue;
        ++assessed;
        const PointPair p{lift(0, {number(r[2]), number(r[3])}), lift(last, {number(r[4]), number(r[5])})};
        if (!excluded(p))
            continue;
        before.push_back(reprojection_error(open_cameras, p));
        after.push_back(reprojection_error(closed_cameras, p));
    }
    require(!before.empty(), "No independently matched sparse points inside reserved audit neighbourhoods");
    std::ranges::sort(before);
    std::ranges::sort(after);
    const auto quantile = [](const auto &v, std::size_t percentile) { return v[(v.size() - 1) * percentile / 100]; };
    require(std::isfinite(before.back()) && std::isfinite(after.back()), "Sparse closure includes unresolved rays");
    const auto prefix = fitted_closure_baseline ? "baseline" : "open";
    std::cout << std::setprecision(12) << "{\"unchanged_native_queries\":" << original_rows.size()
              << ",\"unchanged_adjacent_fitting_rows\":" << adjacent_count-refinements
              << ",\"replaced_anchor_targets\":" << refinements
              << ",\"rescaled_working_weights\":" << scaled_weights
              << ",\"separate_closure_fitting_rows\":" << closure_count
              << ",\"separate_sparse_consensus\":" << assessed << ",\"reserved_sparse_points\":" << before.size()
              << ",\"" << prefix << "_sparse_median_px\":" << quantile(before, 50)
              << ",\"closed_sparse_median_px\":" << quantile(after, 50)
              << ",\"" << prefix << "_sparse_p95_px\":" << quantile(before, 95)
              << ",\"closed_sparse_p95_px\":" << quantile(after, 95) << "}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
