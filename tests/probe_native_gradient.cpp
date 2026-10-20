#include "evidence_space.hpp"
#include "native_probe_io.hpp"
#include "panorama/blend_guard.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/framing.hpp"
#include "panorama/screened_gradient.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <iostream>
#include <unordered_map>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Colour = std::array<float, 3>;
struct Seam {
    std::size_t p = 0, q = 0;
    unsigned observed = 0;
    std::array<Colour, 4> colours{};
    std::array<double, 3> gradient{};
};
std::uint8_t encode(float x) {
    return std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(double(x), 0., 1.))));
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 4,
                "Usage: panorama_probe_native_gradient FROZEN_NATIVE_RUN NEW_OUTPUT COLOUR_REFERENCE");
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Native gradient output already exists");
        verification::require_evidence_space(root, 3ULL * 1024 * 1024 * 1024);
        const auto canvas = csv(input / "native/canvas.csv", 10), maps = csv(input / "native/maps.csv", 7),
                   inputs = csv(input / "inputs.csv", 3);
        require(canvas.size() == 1 && inputs.size() >= 5 && inputs.size() <= 15 &&
                    maps.size() == inputs.size(),
                "Native gradient source arrays differ");
        const auto w = index(canvas[0][0]), h = index(canvas[0][1]), area = checked_area(w, h),
                   reference = index(argv[3]);
        require(area <= 32'000'000 && reference < inputs.size() && number(canvas[0][9]) == .06,
                "Native gradient extent/threshold changed");
        for (std::size_t c = 0; c < 3; ++c)
            require(number(maps[reference][c + 1]) == 1 && number(maps[reference][c + 4]) == 0,
                    "Native gradient anchor is not the existing colour reference");
        for (const auto &r : inputs)
            require(verification::file_sha256(r[1]) == r[2], "Native gradient original source changed");
        const auto primary = pfm(input / "native/native-linear.pfm", w, h);
        auto source = read_rgb8(input / "native/source-id.png", 32'000'000),
             coverage = read_rgb8(input / "native/coverage-bits.png", 32'000'000);
        require(source.width == w && source.height == h && coverage.width == w && coverage.height == h,
                "Native gradient mask dimensions differ");
        std::vector<std::uint8_t> observed(area), fixed(area), active(area);
        std::size_t fixed_count = 0, unique_count = 0, reference_count = 0;
        for (std::size_t p = 0; p < area; ++p) {
            const auto bits = unsigned(coverage.pixels[3 * p]) | (unsigned(coverage.pixels[3 * p + 1]) << 8),
                       s = unsigned(source.pixels[3 * p]);
            require((bits == 0) == (s == 255) && (bits == 0 || (s < inputs.size() && (bits & (1U << s)))) &&
                        !(bits >> inputs.size()),
                    "Native gradient source/coverage provenance changed");
            observed[p] = bits != 0;
            if (!bits)
                continue;
            const bool unique = std::popcount(bits) < 2, anchor = s == reference;
            fixed[p] = unique || anchor;
            fixed_count += fixed[p];
            unique_count += unique;
            reference_count += anchor;
        }
        std::vector<Seam> seams;
        std::vector<GradientOffsetEdge> forcing[3];
        std::ifstream ledger(input / "native-seam-observations.csv");
        std::string line;
        require(bool(std::getline(ledger, line)) && row(line).size() == 18,
                "Missing complete frozen native seam ledger");
        std::unordered_map<std::size_t, std::size_t> seam_index;
        while (std::getline(ledger, line)) {
            const auto r = row(line);
            require(r.size() == 18 && seams.size() < 1'000'000, "Native seam ledger schema/budget differs");
            Seam edge;
            edge.p = index(r[0]);
            edge.q = index(r[1]);
            edge.observed = unsigned(index(r[4]));
            require(edge.p < area && edge.q < area &&
                        ((edge.q == edge.p + 1 && edge.p / w == edge.q / w) || edge.q == edge.p + w) &&
                        index(r[2]) == source.pixels[3 * edge.p] && index(r[3]) == source.pixels[3 * edge.q],
                    "Frozen native seam identity changed");
            for (std::size_t k = 0; k < 4; ++k)
                for (std::size_t c = 0; c < 3; ++c)
                    edge.colours[k][c] = float(number(r[6 + 3 * k + c]));
            require(edge.colours[0] == primary[edge.p] && edge.colours[3] == primary[edge.q],
                    "Native seam selected RGB is not the float master");
            const bool a = (edge.observed & 3) == 3, b = (edge.observed & 12) == 12;
            require(a || b, "Frozen native seam gradient is unknown");
            double excess = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                double g = 0;
                if (a)
                    g = std::abs(double(edge.colours[0][c]) - edge.colours[1][c]);
                if (b)
                    g = std::max(g, std::abs(double(edge.colours[2][c]) - edge.colours[3][c]));
                edge.gradient[c] = g;
                const auto jump = double(primary[edge.q][c]) - primary[edge.p][c];
                const auto delta = std::clamp(jump, -g, g) - jump;
                forcing[c].push_back({edge.p, edge.q, delta});
                excess = std::max(excess, std::abs(jump) - g);
            }
            require(excess <= .06 && excess == number(r[5]),
                    "Frozen native baseline violates its strict seam bound");
            const auto key = 2 * edge.p + std::size_t(edge.q == edge.p + w);
            require(seam_index.emplace(key, seams.size()).second, "Duplicate frozen native seam");
            seams.push_back(edge);
        }
        require(!ledger.bad(), "Cannot read native seam ledger");
        const auto contrast = [&](std::size_t p, std::size_t q) -> std::optional<std::array<double, 3>> {
            if (p > q)
                std::swap(p, q);
            if (source.pixels[3 * p] == source.pixels[3 * q]) {
                std::array<double, 3> result;
                for (std::size_t c = 0; c < 3; ++c)
                    result[c] = std::abs(double(primary[p][c]) - primary[q][c]);
                return result;
            }
            const auto it = seam_index.find(2 * p + std::size_t(q == p + w));
            require(it != seam_index.end(), "Frozen native seam ledger omitted a transition");
            return seams[it->second].gradient;
        };
        fs::create_directories(root);
        ScreenedGradientConfig config;
        std::ofstream binding(root / "binding.csv"), stats(root / "solver.csv"),
            force_file(root / "forcing.csv");
        binding << std::setprecision(17)
                << "input_run,reference,canvas_sha,source_sha,coverage_sha,ledger_sha,screening\n"
                << quote(input.string()) << ',' << reference;
        for (const auto &p : {input / "native/canvas.csv", input / "native/source-id.png",
                              input / "native/coverage-bits.png", input / "native-seam-observations.csv"})
            binding << ',' << verification::file_sha256(p);
        binding << ',' << config.screening << '\n';
        finish(binding);
        stats << std::setprecision(17)
              << "channel,converged,iterations,levels,unknown,fixed_forcing,workspace_bytes,rhs_norm,"
                 "residual_norm,maximum_residual\n";
        force_file << std::setprecision(17) << "first,second,delta_r,delta_g,delta_b\n";
        for (std::size_t i = 0; i < seams.size(); ++i)
            force_file << seams[i].p << ',' << seams[i].q << ',' << forcing[0][i].delta << ','
                       << forcing[1][i].delta << ',' << forcing[2][i].delta << '\n';
        finish(force_file);
        auto current = primary;
        for (std::size_t c = 0; c < 3; ++c) {
            std::cout << "native gradient channel " << c << " / " << area << " pixels / fixed " << fixed_count
                      << std::endl;
            const auto result = solve_screened_gradient(w, h, observed, fixed, forcing[c], config);
            stats << c << ',' << unsigned(result.converged) << ',' << result.iterations << ','
                  << result.levels << ',' << result.unknown_pixels << ',' << result.fixed_forcing_edges << ','
                  << result.workspace_bytes << ',' << result.rhs_norm << ',' << result.residual_norm << ','
                  << result.maximum_residual << '\n';
            finish(stats);
            std::cout << result.status << " iterations " << result.iterations << " residual "
                      << result.residual_norm << " max " << result.maximum_residual << " workspace "
                      << result.workspace_bytes << std::endl;
            require(result.converged, "Native gradient solve did not converge; no candidate permitted");
            write_offset(root / ("offset-" + std::to_string(c) + ".f64"), w, h, result.offset);
            for (std::size_t p = 0; p < area; ++p) {
                current[p][c] = float(double(primary[p][c]) + result.offset[p]);
                require(std::isfinite(current[p][c]), "Native gradient colour overflow");
            }
        }
        for (std::size_t p = 0; p < area; ++p)
            active[p] = current[p] != primary[p];
        const auto proposed = std::count(active.begin(), active.end(), 1);
        std::cout << "native strict post-guard / proposed " << proposed << std::endl;
        BlendGuardConfig guard_config;
        guard_config.maximum_pixels = 32'000'000;
        guard_config.numerical_slack = 0;
        const auto guard = guard_blended_rgb(
            w, h, observed, current, active, [&](auto p) { return primary[p]; }, contrast, .06, guard_config);
        RgbImage before{w, h, std::vector<std::uint8_t>(3 * area)}, display = before, mask = before;
        std::size_t changed = 0, clipped = 0;
        double squared_before = 0, squared_after = 0;
        for (std::size_t p = 0; p < area; ++p) {
            changed += current[p] != primary[p];
            bool outside = false;
            if (fixed[p] || !observed[p])
                require(current[p] == primary[p],
                        "Native gradient changed a unique/reference/unobserved pixel");
            for (std::size_t c = 0; c < 3; ++c) {
                before.pixels[3 * p + c] = observed[p] ? encode(primary[p][c]) : 0;
                display.pixels[3 * p + c] = observed[p] ? encode(current[p][c]) : 0;
                mask.pixels[3 * p + c] = active[p] ? 255 : 0;
                outside |= current[p][c] < 0 || current[p][c] > 1;
            }
            clipped += observed[p] && outside;
        }
        for (const auto &edge : seams) {
            double a = 0, b = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                a = std::max(a, std::abs(double(primary[edge.p][c]) - primary[edge.q][c]) - edge.gradient[c]);
                b = std::max(b, std::abs(double(current[edge.p][c]) - current[edge.q][c]) - edge.gradient[c]);
            }
            squared_before += a * a;
            squared_after += b * b;
        }
        write_rgb_pfm(root / "native-linear.pfm", w, h, current);
        write_rgb_png(root / "diagnostic-candidate.png", display);
        write_rgb_png(root / "active-mask.png", mask);
        const auto rect = maximum_observed_rectangle(w, h, observed);
        require(bool(rect), "Native gradient lost observed framing");
        write_rgb_png(root / "diagnostic-candidate-framed.png", crop_rgb(display, *rect));
        using namespace detail::raster;
        Canvas sheet(1680, 1000);
        sheet.rectangle(0, 0, 1680, 100, ink);
        sheet.text(24, 20, "NATIVE GRADIENT-DOMAIN TONAL TRANSITION", 3, white);
        sheet.text(24, 68, "OWN MULTIGRID AND PCG / UNIQUE AND REFERENCE PIXELS FIXED", 2, white);
        sheet.text(24, 122, "BEFORE / FROZEN SAFE PRIMARY", 2);
        sheet.fit(crop_rgb(before, *rect), 24, 155, 1632, 350, true);
        sheet.text(24, 526, "AFTER / SCREENED OFFSET - NOT A BLURRED RGB IMAGE", 2);
        sheet.fit(crop_rgb(display, *rect), 24, 559, 1632, 350, true);
        sheet.text(24, 931,
                   "CHANGED " + std::to_string(changed) + " / POST-GUARD RESTORED " +
                       std::to_string(guard.restored_pixels) + " / STRICT EDGE THRESHOLD 0.06",
                   2);
        sheet.text(24, 970, "DIAGNOSTIC / WHOLE NATIVE QUALITY AND TRUE COLOUR NOT CERTIFIED", 2, muted);
        sheet.save(root / "comparison.png");
        std::ofstream checks(root / "render.csv");
        checks << std::setprecision(17)
               << "proposed,changed,restored,blocked_edges,maximum_excess,squared_before,squared_after,fixed,"
                  "unique,reference,display_clipped\n"
               << proposed << ',' << changed << ',' << guard.restored_pixels << ',' << guard.blocked_edges
               << ',' << guard.maximum_excess << ',' << squared_before << ',' << squared_after << ','
               << fixed_count << ',' << unique_count << ',' << reference_count << ',' << clipped << '\n';
        finish(checks);
        for (const auto &r : inputs)
            require(verification::file_sha256(r[1]) == r[2], "Native gradient original file changed");
        std::ofstream json(root / "metrics.json");
        json << std::setprecision(17)
             << "{\"completed\":true,\"own_cpp_multigrid_pcg\":true,\"fine_residual_checked\":true,\"f64_"
                "offset_preserved\":true,\"unique_and_reference_pixels_unchanged\":true,\"coverage_poses_and_"
                "affine_maps_unchanged\":true,\"native_edge_threshold\":0.06,\"native_edge_slack\":0,"
                "\"native_maximum_excess\":"
             << guard.maximum_excess << ",\"changed_pixels\":" << changed
             << ",\"restored_pixels\":" << guard.restored_pixels
             << ",\"squared_seam_excess_before\":" << squared_before
             << ",\"squared_seam_excess_after\":" << squared_after
             << ",\"source_files_unchanged\":true,\"native_geometry_validated\":false,\"native_photometry_"
                "validated\":false,\"native_quality_certified\":false,\"final_panorama_written\":false,"
                "\"training_run\":false}\n";
        finish(json);
        std::cout << "native gradient changed " << changed << " restored " << guard.restored_pixels
                  << " squared seams " << squared_before << " -> " << squared_after << " max strict excess "
                  << guard.maximum_excess << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
