#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "reference_source_mesh.hpp"
#include "mesh_border_visualization.hpp"
#include "panorama/native_composition_evidence.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include <iomanip>
#include <iostream>
#include <map>
using namespace panorama;
using namespace verification::native_io;
namespace oracle = verification::mesh_oracle;
struct EdgeEvidence {
    bool known = false;
    std::uint16_t sources = 0;
    std::array<long double, 3> contrast{};
};
int main(int argc, char **argv) {
    try {
        require(
            argc == 5 || (argc == 6 && std::string_view(argv[5]) == "--cell-evidence"),
            "Usage: panorama_verify_saved_mesh_composition FEATURE_RUN RENDER_RUN COLOUR_CONTRACT NEW_JSON [--cell-evidence]");
        const auto features = fs::canonical(argv[1]), root = fs::canonical(argv[2]),
                   contract = fs::canonical(argv[3]);
        const auto output = fs::weakly_canonical(argv[4]);
        require(!fs::exists(output), "Full native verifier output must be new");
        fs::create_directories(output.parent_path());
        const auto dir = root / "composition";
        std::ifstream meta_file(dir / "metrics.json");
        const std::string meta((std::istreambuf_iterator<char>(meta_file)), {});
        require(verification::json_root_flag(meta, "completed"),
                "Saved composition processing did not complete");
        const auto data = verification::image_feature_fixture(features);
        const auto meshes = verification::source_mesh_fixture(dir / "source-mesh");
        std::vector<Homography> poses;
        for (const auto &f : data.frames)
            poses.push_back(f.pose);
        const auto colour =
            verification::colour_contract::read(contract, csv(features / "training-inputs.csv", 3),
                                                data.images, poses, {}, meshes)
                .photo;
        const auto coordinates = csv(dir / "surface.csv", 8);
        require(coordinates.size() == 1 && coordinates[0][0] == "planar",
                "Expected saved planar source mesh chart");
        SeriesComposition result;
        result.completed = true;
        result.seam_supported = verification::json_root_flag(meta, "seam_supported");
        result.origin_x = std::llround(number(coordinates[0][4]));
        result.origin_y = std::llround(number(coordinates[0][5]));
        result.panorama = read_rgb8(dir / "refused-candidate.png");
        result.coverage = read_rgb8(dir / "coverage.png");
        const auto width = result.panorama.width, height = result.panorama.height, area = width * height;
        require(area <= 8'000'000 && index(coordinates[0][6]) == width &&
                    index(coordinates[0][7]) == height && result.coverage.width == width &&
                    result.coverage.height == height,
                "Saved native RGB/coverage dimensions differ");
        result.linear_rgb = pfm(dir / "refused-linear.pfm", width, height);
        const auto slots = read_rgb8(dir / "source-slots.png");
        require(slots.width == width && slots.height == height, "Saved primary source dimensions differ");
        result.source_index.resize(area);
        for (std::size_t p = 0; p < area; ++p) {
            const auto v = slots.pixels[3 * p];
            require(v <= data.images.size() && slots.pixels[3 * p + 1] == v && slots.pixels[3 * p + 2] == v,
                    "Invalid saved original source slot");
            result.source_index[p] = v ? std::uint8_t(v - 1) : 255;
        }
        require(csv(dir / "blend-weights.csv", 3).empty(),
                "This complete verifier requires the explicit no-feather mesh contract");
        if (fs::exists(dir / "convex-handoffs.csv"))
            for (const auto &r : csv(dir / "convex-handoffs.csv", data.images.size() + 4)) {
                SeriesBlendPixel b;
                b.pixel = index(r[0]);
                require(b.pixel < area, "Saved convex pixel outside canvas");
                for (std::size_t f = 0; f < data.images.size(); ++f)
                    b.weights[f] = float(number(r[f + 1]));
                result.convex_handoffs.push_back(b);
            }
        if (fs::exists(dir / "review-risk-bits.png")) {
            const auto risk = read_rgb8(dir / "review-risk-bits.png");
            require(risk.width == width && risk.height == height, "Saved native risk dimensions differ");
            result.review_risk.resize(area);
            for (std::size_t p = 0; p < area; ++p)
                result.review_risk[p] = risk.pixels[3 * p];
        }
        if (fs::exists(dir / "forced-native-border-conflicts.csv"))
            for (const auto &r : csv(dir / "forced-native-border-conflicts.csv", 11))
                result.forced_native_border_conflicts.push_back({index(r[0]),
                                                                 index(r[1]),
                                                                 index(r[2]),
                                                                 index(r[3]),
                                                                 {number(r[4]), number(r[5])},
                                                                 {number(r[6]), number(r[7])},
                                                                 index(r[8]) != 0,
                                                                 number(r[9]),
                                                                 number(r[10])});
        std::cout << "Independent quadratic inverse / EVERY saved output pixel" << std::endl;
        const auto checked = oracle::check(result, data.images, colour, meshes, true);
        require(checked.coverage_queries == area && checked.channels == 3 * checked.pixels,
                "Full original-RGB verifier skipped canvas channels");
        std::vector<oracle::Map> maps;
        for (const auto &m : meshes)
            maps.emplace_back(m);
        const auto world = [&](std::size_t p) {
            require(p < area, "Native seam ledger pixel outside canvas");
            return oracle::P{static_cast<long double>(result.origin_x) + p % width,
                             static_cast<long double>(result.origin_y) + p / width};
        };
        const auto key = [](std::size_t a, std::size_t b) { return (std::uint64_t(a) << 32) | b; };
        std::unordered_map<std::uint64_t, EdgeEvidence> edges;
        std::ifstream rows(dir / "raw-seam-observations.csv");
        std::string line;
        require(bool(std::getline(rows, line)) && row(line).size() == 11,
                "Saved original seam ledger schema differs");
        std::size_t raw_rows = 0;
        double maximum_ledger_error = 0;
        while (std::getline(rows, line)) {
            require(++raw_rows <= 2'000'000, "Saved native seam ledger work budget exceeded");
            const auto r = row(line);
            require(r.size() == 11, "Saved native seam row differs");
            const auto p = index(r[0]), q = index(r[1]), f = index(r[2]);
            require(f < data.images.size() && p < q, "Invalid saved seam source/order");
            const auto a = oracle::sample(data.images[f], maps[f], world(p), colour.frames[f].map),
                       b = oracle::sample(data.images[f], maps[f], world(q), colour.frames[f].map);
            require(index(r[3])<=1 && index(r[4])<=1 && bool(a) == bool(index(r[3])) && bool(b) == bool(index(r[4])),
                    "Original seam footprint differs from independent quadratic mapping");
            auto &e = edges[key(p, q)];
            require(!(e.sources & (1U << f)), "Duplicate original source in seam ledger");
            e.sources |= std::uint16_t(1U << f);
            for (unsigned c = 0; c < 3; ++c) {
                const auto left = number(r[5 + c]), right = number(r[8 + c]);
                if (a)
                    maximum_ledger_error = std::max(maximum_ledger_error, double(std::abs((*a)[c] - left)));
                if (b)
                    maximum_ledger_error = std::max(maximum_ledger_error, double(std::abs((*b)[c] - right)));
                if (a && b)
                    e.contrast[c] = std::max(e.contrast[c], std::abs(static_cast<long double>(left) - right));
            }
            e.known = e.known || (bool(a) && bool(b));
        }
        require(!rows.bad() && maximum_ledger_error <= 2e-6,
                "Saved native seam RGB failed independent original-photo reconstruction");
        if (fs::exists(dir / "subpixel-seam-observations.csv"))
            for (const auto &r : csv(dir / "subpixel-seam-observations.csv", 23)) {
                const auto p = index(r[0]), q = index(r[1]), s = index(r[2]), t = index(r[3]);
                require(s < maps.size() && t < maps.size(), "Invalid saved subpixel source");
                const auto a = world(p), b = world(q);
                const auto fraction = number(r[4]);
                require(fraction > 0 && fraction < 1, "Invalid saved shared subpixel fraction");
                const oracle::P at{(1 - fraction) * a[0] + fraction * b[0],
                                   (1 - fraction) * a[1] + fraction * b[1]};
                const std::array values{oracle::sample(data.images[s], maps[s], a, colour.frames[s].map),
                                        oracle::sample(data.images[s], maps[s], at, colour.frames[s].map),
                                        oracle::sample(data.images[t], maps[t], at, colour.frames[t].map),
                                        oracle::sample(data.images[t], maps[t], b, colour.frames[t].map)};
                for (unsigned i = 0; i < 4; ++i) {
                    require(values[i].has_value(), "Saved shared subpixel location is not observed");
                    for (unsigned c = 0; c < 3; ++c)
                        require(std::abs((*values[i])[c] - number(r[11 + 3 * i + c])) <= 2e-6L,
                                "Subpixel seam colours differ from original photographs");
                }
                auto &e = edges.at(key(p, q));
                require(!e.known, "Shared subpixel proof overwrote a different native contrast contract");
                e.known = true;
                for (unsigned c = 0; c < 3; ++c) {
                    const auto native = std::abs(number(r[11 + c]) - number(r[14 + c])) +
                                        std::abs(number(r[17 + c]) - number(r[20 + c]));
                    require(std::abs(native - number(r[8 + c])) < 1e-9,
                            "Shared subpixel native contrast arithmetic differs");
                    e.contrast[c] = native;
                }
            }
        std::set<std::uint64_t> forced;
        for (const auto &j : result.forced_native_border_conflicts)
            forced.insert(key(j.first, j.second));
        std::set<std::size_t> mixed;
        for (const auto &b : result.convex_handoffs)
            mixed.insert(b.pixel);
        std::size_t seam_edges = 0, bad_edges = 0, unknown_edges = 0, non_border_bad = 0;
        long double maximum_excess = 0;
        for (std::size_t p = 0; p < area; ++p)
            if (result.source_index[p] != 255)
                for (auto q : {p % width + 1 < width ? p + 1 : area, p + width < area ? p + width : area}) {
                    if (q == area || result.source_index[q] == 255 ||
                        (result.source_index[p] == result.source_index[q] && !mixed.contains(p) &&
                         !mixed.contains(q)))
                        continue;
                    ++seam_edges;
                    const auto found = edges.find(key(p, q));
                    require(found != edges.end(), "Rendered seam has no complete original-source ledger");
                    const auto &e = found->second;
                    unknown_edges += !e.known;
                    long double excess = 0;
                    for (unsigned c = 0; c < 3; ++c)
                        excess = std::max(excess, std::abs(static_cast<long double>(result.linear_rgb[p][c]) -
                                                           result.linear_rgb[q][c]) -
                                                      e.contrast[c]);
                    maximum_excess = std::max(maximum_excess, excess);
                    if (e.known &&
                        excess > static_cast<long double>(SeriesCompositionConfig{}.conflict_threshold)) {
                        ++bad_edges;
                        non_border_bad += !forced.contains(key(p, q));
                    }
                }
        require(seam_edges == edges.size(), "Saved ledger omitted or invented a rendered seam");
        if (verification::json_root_flag(meta, "review_atlas_optimized"))
            require(!non_border_bad && !unknown_edges,
                    "Independent audit refutes the claimed remaining safe atlas");
        verification::write_mesh_border_proof(output.parent_path()/"native-border-proof.png",result,data.images);
        std::ofstream out(output);
        out << std::setprecision(17)
            << "{\"own_cpp_complete_original_rgb_verification\":true,\"all_canvas_pixels_checked\":"
            << checked.coverage_queries << ",\"observed_pixels_checked\":" << checked.pixels
            << ",\"rgb_channels_checked\":" << checked.channels
            << ",\"maximum_float_error\":" << checked.maximum_float_error
            << ",\"maximum_rgb8_error\":" << checked.maximum_code_error
            << ",\"original_seam_rows_checked\":" << raw_rows
            << ",\"maximum_seam_ledger_float_error\":" << maximum_ledger_error
            << ",\"all_rendered_seam_edges_checked\":" << seam_edges << ",\"conflicting_edges\":" << bad_edges
            << ",\"non_border_conflicting_edges\":" << non_border_bad
            << ",\"unknown_edges\":" << unknown_edges
            << ",\"maximum_actual_seam_excess\":" << double(maximum_excess)
            << ",\"forced_border_conflicts_retained\":" << forced.size()
            << ",\"quality_thresholds_changed\":false,\"final_panorama\":false}\n";
        finish(out);
        if (argc == 6) {
            // Supplemental production measurements happen AFTER the independent
            // numeric RGB/seam verification. They are not its geometric oracle
            // and cannot grant publication to this saved research proposal.
            result.source_meshes = meshes;
            result.pixel_support = meta.find("\"source_pixel_support\":\"complete_pixels\"") != std::string::npos
                ? PixelSupport::complete_pixels : PixelSupport::sample_centres;
            NativeImageGeometryConfig config;
            config.sampling = NativePatchSampling::common_footprint;
            config.descriptor = NativePatchDescriptor::gaussian_grid;
            config.query_placement = NativeQueryPlacement::source_harris;
            config.maximum_inverse_iterations = 256;
            std::vector<NativeGeometryPair> pairs;
            for(std::size_t a=0;a<data.images.size();++a)for(std::size_t b=a+1;b<data.images.size();++b)
                pairs.push_back({a,b,true});
            const auto audit = audit_native_image_geometry(data.images,poses,pairs,config,{}, {},meshes,poses);
            const auto diagnostics = project_native_cell_evidence(data.images,result,audit);
            const auto diagnostic_root=output.parent_path()/(output.stem().string()+"-cells");
            write_native_composition_evidence(diagnostic_root,result,diagnostics);
            write_native_image_geometry(output.parent_path()/(output.stem().string()+"-audit"),data.images,poses,audit,config,false);
        }
        std::cout << "FULL ORIGINAL CHECK: " << checked.channels << " RGB channels, " << seam_edges
                  << " seams, conflicts " << bad_edges << " / outside retained border " << non_border_bad
                  << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
