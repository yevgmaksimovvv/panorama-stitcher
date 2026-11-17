#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/geometry.hpp"
#include <array>
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace panorama;
using namespace verification::native_io;
namespace {
using namespace panorama::detail::raster;
void mark(Canvas &canvas, const RgbImage &source, std::size_t left, Point2d p, Colour colour, int radius) {
    const auto scale = std::min(800. / source.width, 600. / source.height);
    const auto dw = std::max<std::size_t>(1, std::size_t(source.width * scale));
    const auto dh = std::max<std::size_t>(1, std::size_t(source.height * scale));
    const auto x = std::llround(left + (800 - dw) / 2. + (p.x + .5) * dw / source.width - .5);
    const auto y = std::llround(140 + (600 - dh) / 2. + (p.y + .5) * dh / source.height - .5);
    for (int d = -radius; d <= radius; ++d)
        for (auto [xx, yy] : {std::pair{x + d, y}, std::pair{x, y + d}})
            if (xx >= 0 && yy >= 0 && xx < static_cast<long long>(canvas.image.width) &&
                yy < static_cast<long long>(canvas.image.height))
                for (unsigned c = 0; c < 3; ++c)
                    canvas.image.pixels[3 * (std::size_t(yy) * canvas.image.width + std::size_t(xx)) + c] =
                        colour[c];
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 5, "Supply series RGB directory, native audit, new output and pair index");
        const auto input = fs::canonical(argv[1]), audit = fs::canonical(argv[2]);
        const auto output = fs::weakly_canonical(argv[3]);
        const auto pair_id = index(argv[4]);
        require(!fs::exists(output), "Native diagnostic output must be new");
        const auto sources = csv(audit / "sources.csv", 4), pairs = csv(audit / "pairs.csv", 17);
        const auto config = csv(audit / "config.csv", 15);
        require(config.size() == 1 && number(config[0][11]) == 1 && number(config[0][12]) == 2,
                "Diagnostic legend requires the fixed 1px/2px native gates");
        const auto columns = index(config[0][0]), rows = index(config[0][1]);
        require(columns && rows && columns <= 4096 / rows, "Native diagnostic grid budget exceeded");
        const auto cells = columns * rows;
        require(pair_id < pairs.size(), "Native diagnostic pair absent");
        const auto &pair = pairs[pair_id];
        const std::array<std::size_t, 2> frames{index(pair[1]), index(pair[2])};
        require(frames[0] < sources.size() && frames[1] < sources.size(), "Native source slot absent");
        std::array<RgbImage, 2> images;
        for (unsigned s = 0; s < 2; ++s) {
            const auto f = frames[s];
            images[s] = read_rgb8(input / ("F" + std::to_string(f) + ".png"));
            require(index(sources[f][0]) == f && index(sources[f][1]) == images[s].width &&
                        index(sources[f][2]) == images[s].height &&
                        std::stoull(sources[f][3]) == rgb8_fingerprint(images[s]),
                    "Native diagnostic source pixels differ from measured originals");
        }
        Canvas canvas(1680, 850);
        canvas.text(20, 20,
                    "INDEPENDENT NATIVE RGB CHECK / F" + std::to_string(frames[0]) + " TO F" +
                        std::to_string(frames[1]),
                    2);
        canvas.text(20, 62,
                    "FIXED SOURCE QUERIES / ALL ATTEMPTS RETAINED / PAIR " +
                        std::string(index(pair[5]) ? "SUPPORTED" : "REFUSED"),
                    2);
        canvas.text(20, 102, "SOURCE F" + std::to_string(frames[0]), 2);
        canvas.text(860, 102, "SOURCE F" + std::to_string(frames[1]), 2);
        for (unsigned s = 0; s < 2; ++s)
            canvas.fit(images[s], 20 + 840 * s, 140, 800, 600);
        std::array<std::size_t, 5> counts{};
        std::vector<std::size_t> parents(2 * cells), sizes(2 * cells), kinds(2 * cells);
        std::vector<std::uint8_t> seen(2 * cells), bad(2 * cells);
        std::vector<Point2d> positions(2 * cells);
        std::iota(parents.begin(), parents.end(), 0);
        std::ifstream observations(audit / "observations.csv");
        std::string line;
        require(bool(std::getline(observations, line)) && row(line).size() == 26,
                "Native observation schema changed");
        while (std::getline(observations, line)) {
            const auto r = row(line);
            require(r.size() == 26, "Malformed native observation row");
            if (index(r[0]) != pair_id)
                continue;
            const auto source = index(r[3]);
            require(source == frames[0] || source == frames[1], "Observation source is outside pair");
            const unsigned side = source == frames[0] ? 0 : 1;
            require(index(r[4]) == frames[1 - side], "Observation target is outside pair");
            const auto cell = index(r[2]);
            require(cell < cells && !seen[side * cells + cell], "Repeated or invalid native cell");
            const auto id = side * cells + cell;
            seen[id] = 1;
            std::size_t kind = 4;
            if (index(r[24])) {
                require(index(r[23]) && number(r[22]) >= 0, "Invalid native match record");
                kind = number(r[22]) <= 1 ? 0 : number(r[22]) <= 2 ? 1 : 2;
            } else if (index(r[23]))
                kind = 3;
            ++counts[kind];
            bad[id] = kind == 2 || kind == 3;
            kinds[id] = kind;
            positions[id] = {number(r[5]), number(r[6])};
        }
        require(!observations.bad(), "Native observation read failed");
        std::size_t total = 0;
        for (auto count : counts)
            total += count;
        require(total == index(pair[6]), "Native diagnostic dropped planned observations");
        require(total == 2 * cells && std::all_of(seen.begin(), seen.end(), [](auto v) { return v; }),
                "Native diagnostic source grid is incomplete");
        // Independent disjoint-set accounting from the immutable observation
        // ledger; production uses a queue flood fill. Never recompute matching.
        const auto root = [&](std::size_t p) {
            while (parents[p] != p) {
                parents[p] = parents[parents[p]];
                p = parents[p];
            }
            return p;
        };
        for (unsigned side = 0; side < 2; ++side)
            for (std::size_t y = 0; y < rows; ++y)
                for (std::size_t x = 0; x < columns; ++x) {
                    const auto id = side * cells + y * columns + x;
                    if (!bad[id])
                        continue;
                    for (auto neighbour : {x ? id - 1 : id, y ? id - columns : id})
                        if (bad[neighbour])
                            parents[root(neighbour)] = root(id);
                }
        std::size_t largest = 0;
        for (std::size_t id = 0; id < bad.size(); ++id)
            if (bad[id])
                largest = std::max(largest, ++sizes[root(id)]);
        require(largest == index(pair[13]), "Independent native failure-cluster accounting differs");
        const std::array<Colour, 5> palette{
            {{20, 240, 50}, {255, 205, 20}, {255, 35, 35}, {255, 40, 230}, {135, 150, 165}}};
        for (std::size_t id = 0; id < seen.size(); ++id) {
            const auto side = id / cells, kind = kinds[id];
            if (bad[id] && sizes[root(id)] == largest)
                mark(canvas, images[side], 20 + 840 * side, positions[id], white, 6);
            mark(canvas, images[side], 20 + 840 * side, positions[id], palette[kind], kind == 4 ? 1 : 3);
        }
        canvas.text(20, 765, "GREEN DRIFT <= 1 PX / YELLOW 1-2 / RED > 2 / MAGENTA ELIGIBLE BUT UNMATCHED",
                    1);
        canvas.text(20, 795,
                    "GRAY UNOBSERVABLE / WHITE TIPS LARGEST FAILURE CLUSTER " + std::to_string(largest) +
                        " / LIMIT " + config[0][5],
                    1);
        canvas.text(20, 825,
                    "ALL " + std::to_string(total) + " ATTEMPTS / GREEN " + std::to_string(counts[0]) +
                        " / YELLOW " + std::to_string(counts[1]) + " / RED " + std::to_string(counts[2]) +
                        " / MAGENTA " + std::to_string(counts[3]) + " / GRAY " + std::to_string(counts[4]),
                    1);
        fs::create_directories(output);
        canvas.save(output / "native-query-map.png");
        std::ofstream evidence(output / "counts.csv");
        evidence << "pair,source,target,planned,green,yellow,red,unmatched_eligible,unobservable,"
                    "independently_verified_largest_failure_cluster\n"
                 << pair_id << ',' << frames[0] << ',' << frames[1] << ',' << total;
        for (auto count : counts)
            evidence << ',' << count;
        evidence << ',' << largest << '\n';
        finish(evidence);
        std::cout << "Plotted all " << total << " native attempts with original RGB binding\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
