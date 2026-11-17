#include "native_probe_io.hpp"
#include <array>
#include <iomanip>
#include <iostream>

// Independent of production maps, cell-index, render and audit libraries.
using namespace verification::native_io;
namespace {
using Real = long double;
using Matrix = std::array<Real, 9>;
struct Point { Real x = 0, y = 0; };
Matrix inverse(const Matrix &h) {
    Real a[3][6]{};
    for (unsigned y = 0; y < 3; ++y) {
        for (unsigned x = 0; x < 3; ++x)
            a[y][x] = h[3 * y + x];
        a[y][y + 3] = 1;
    }
    for (unsigned k = 0; k < 3; ++k) {
        unsigned pivot = k;
        for (unsigned j = k + 1; j < 3; ++j)
            if (std::abs(a[j][k]) > std::abs(a[pivot][k]))
                pivot = j;
        require(a[pivot][k] != 0, "Independent planar evidence map is singular");
        for (unsigned x = 0; x < 6; ++x)
            std::swap(a[k][x], a[pivot][x]);
        const auto scale = a[k][k];
        for (auto &v : a[k])
            v /= scale;
        for (unsigned y = 0; y < 3; ++y) {
            if (y == k)
                continue;
            const auto factor = a[y][k];
            for (unsigned x = 0; x < 6; ++x)
                a[y][x] -= factor * a[k][x];
        }
    }
    Matrix result{};
    for (unsigned y = 0; y < 3; ++y)
        for (unsigned x = 0; x < 3; ++x)
            result[3 * y + x] = a[y][x + 3];
    return result;
}
struct Source {
    std::size_t width = 0, height = 0;
    Real beta = 0;
    Matrix inverse_pose{};
    std::optional<Point> native(Point p) const {
        const auto &h = inverse_pose;
        const auto z = h[6] * p.x + h[7] * p.y + h[8];
        if (z == 0)
            return {};
        const auto cx = (width - 1) / 2.L, cy = (height - 1) / 2.L;
        const auto x = (h[0] * p.x + h[1] * p.y + h[2]) / z - cx;
        const auto y = (h[3] * p.x + h[4] * p.y + h[5]) / z - cy;
        const auto norm = std::hypot(x, y);
        Point q{cx + x, cy + y};
        if (beta != 0 && norm > 0) {
            const auto r2 = (Real(width) * width + Real(height) * height) / 4;
            const auto aperture = std::sqrt(r2);
            if (norm > aperture / (1 + beta))
                return {};
            // Monotone original-radius bisection, not the analytic quadratic inverse.
            Real low = 0, high = aperture;
            for (unsigned iteration = 0; iteration < 100; ++iteration) {
                const auto radius = (low + high) / 2;
                if (radius / (1 + beta * radius * radius / r2) < norm)
                    low = radius;
                else
                    high = radius;
            }
            const auto gain = (low + high) / (2 * norm);
            q = {cx + x * gain, cy + y * gain};
        }
        if (q.x < -.5L || q.y < -.5L || q.x > width - .5L || q.y > height - .5L)
            return {};
        return q;
    }
};
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 4, "Supply original F-image series, exact planar review and NEW verification JSON");
        const auto series = fs::canonical(argv[1]);
        const auto review = fs::canonical(argv[2]);
        const auto output = fs::weakly_canonical(argv[3]);
        require(!fs::exists(output), "Planar evidence proof must be new");
        const auto root = review / "native-audit";
        const auto grid = csv(review / "preview-grid.csv", 5);
        const auto metadata = csv(root / "sources.csv", 4);
        const auto models = csv(root / "source-projective-lenses.csv", 19);
        const auto config = csv(root / "config.csv", 15);
        const auto pairs = csv(root / "pairs.csv", 17);
        require(grid.size() == 1 && config.size() == 1 && metadata.size() >= 2 && metadata.size() <= 15 &&
                    models.size() == metadata.size(), "Planar evidence context is incomplete");
        const auto n = metadata.size(), width = index(grid[0][0]), height = index(grid[0][1]);
        const auto columns = index(config[0][0]), rows = index(config[0][1]), cells = columns * rows;
        require(width && height && width <= 1'000'000 / height && columns && rows && cells <= 1024,
                "Independent planar evidence work budget exceeded");
        const Point origin{number(grid[0][2]), number(grid[0][3])};
        const auto step = Real(number(grid[0][4]));
        require(step > 0, "Invalid independent planar evidence grid");
        std::vector<panorama::RgbImage> images;
        std::vector<Source> sources;
        for (std::size_t f = 0; f < n; ++f) {
            auto image = panorama::read_rgb8(series / ("F" + std::to_string(f) + ".png"));
            const auto &r = models[f];
            require(index(metadata[f][0]) == f && index(r[0]) == f &&
                        index(metadata[f][1]) == image.width && index(metadata[f][2]) == image.height &&
                        index(r[2]) == image.width && index(r[3]) == image.height &&
                        std::stoull(metadata[f][3]) == panorama::rgb8_fingerprint(image),
                    "Independent planar evidence original RGB changed");
            Matrix h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(r[k + 6]);
            const auto beta = Real(number(r[4]));
            require(std::abs(beta) < 1, "Independent planar lens is not monotone on acquired aperture");
            sources.push_back({image.width, image.height, beta, inverse(h)});
            images.push_back(std::move(image));
        }
        std::vector<unsigned> evidence(n * n * cells, 4);
        std::ifstream observations(root / "observations.csv");
        std::string line;
        require(bool(std::getline(observations, line)) && row(line).size() == 26,
                "Independent planar evidence observation schema differs");
        std::size_t planned = 0;
        while (std::getline(observations, line)) {
            const auto r = row(line);
            require(r.size() == 26, "Malformed independent planar evidence row");
            const auto pair = planned / (2 * cells), direction = (planned % (2 * cells)) / cells;
            require(pair < pairs.size() && index(r[0]) == pair && index(r[1]) == direction &&
                        index(r[2]) == planned % cells && index(r[3]) == index(pairs[pair][1 + direction]) &&
                        index(r[4]) == index(pairs[pair][2 - direction]),
                    "Independent planar evidence lost a planned query");
            const auto source = index(r[3]), target = index(r[4]);
            require(source < n && target < n, "Independent planar evidence frame is absent");
            if (index(r[24])) {
                require(index(r[23]) && number(r[22]) >= 0 && number(r[15]) >= 0,
                        "Invalid independent planar measured evidence");
                evidence[(source * n + target) * cells + index(r[2])] =
                    number(r[22]) > number(config[0][12]) ? 3 : number(r[15]) > number(config[0][8]) ? 4 : 2;
            }
            ++planned;
        }
        require(!observations.bad() && planned == pairs.size() * 2 * cells,
                "Independent planar evidence ledger is incomplete");
        const auto ownership = panorama::read_rgb8(review / "planar-source-index.png");
        const auto preview = panorama::read_rgb8(review / "planar-diagnostic.png");
        const auto overlay = panorama::read_rgb8(review / "planar-landmark-evidence.png");
        for (const auto *im : {&ownership, &preview, &overlay})
            require(im->width == width && im->height == height, "Planar evidence image grid changed");
        constexpr std::array<std::array<unsigned, 3>, 5> palette{
            {{220, 220, 220}, {40, 135, 245}, {25, 205, 75}, {245, 35, 35}, {220, 35, 200}}};
        std::array<std::size_t, 5> counts{};
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const auto pixel = y * width + x;
                const Point world{origin.x + (x + .5L) * step, origin.y + (y + .5L) * step};
                std::array<std::optional<Point>, 15> positions;
                std::size_t chosen = n;
                Real best = INFINITY;
                for (std::size_t f = 0; f < n; ++f) {
                    const auto q = positions[f] = sources[f].native(world);
                    if (!q)
                        continue;
                    const auto dx = (q->x - (sources[f].width - 1) / 2.L) / sources[f].width;
                    const auto dy = (q->y - (sources[f].height - 1) / 2.L) / sources[f].height;
                    const auto score = dx * dx + dy * dy;
                    if (score < best) {
                        best = score;
                        chosen = f;
                    }
                }
                unsigned category = 0;
                std::array<unsigned, 3> expected_rgb{};
                if (chosen < n) {
                    const auto &im = images[chosen];
                    const auto q = *positions[chosen];
                    const auto nx = std::size_t(std::clamp(std::llround(q.x), 0LL, static_cast<long long>(im.width - 1)));
                    const auto ny = std::size_t(std::clamp(std::llround(q.y), 0LL, static_cast<long long>(im.height - 1)));
                    for (unsigned c = 0; c < 3; ++c)
                        expected_rgb[c] = im.pixels[3 * (ny * im.width + nx) + c];
                    const auto cx = std::min(columns - 1, std::size_t(std::clamp(q.x, Real(0), Real(im.width - 1)) * columns / im.width));
                    const auto cy = std::min(rows - 1, std::size_t(std::clamp(q.y, Real(0), Real(im.height - 1)) * rows / im.height));
                    bool coobserved = false, witness = false, contradiction = false;
                    for (std::size_t peer = 0; peer < n; ++peer) {
                        if (peer == chosen || !positions[peer])
                            continue;
                        coobserved = true;
                        const auto kind = evidence[(chosen * n + peer) * cells + cy * columns + cx];
                        witness |= kind == 2;
                        contradiction |= kind == 3;
                    }
                    category = contradiction ? 3 : !coobserved ? 1 : witness ? 2 : 4;
                } else {
                    expected_rgb.fill((x / 12 + y / 12) % 2 ? 210 : 235);
                }
                ++counts[category];
                for (unsigned c = 0; c < 3; ++c) {
                    const auto actual = 3 * pixel + c;
                    require(ownership.pixels[actual] == (chosen < n ? chosen + 1 : 0),
                            "Planar source ownership differs from independent original-radius inverse");
                    require(preview.pixels[actual] == expected_rgb[c],
                            "Planar preview differs from independent nearest original RGB");
                    require(overlay.pixels[actual] == (2U * expected_rgb[c] + palette[category][c]) / 3U,
                            "Planar evidence overlay differs from independent peer/contradiction accounting");
                }
            }
        }
        std::ofstream proof(output);
        proof << "{\"verified\":true,\"original_sources\":" << n << ",\"planned_queries_read\":" << planned
              << ",\"all_preview_pixels_verified\":" << width * height << ",\"cell_class_pixels\":["
              << counts[0] << ',' << counts[1] << ',' << counts[2] << ',' << counts[3] << ',' << counts[4]
              << "],\"production_geometry_cell_index_or_renderer_calls\":false,\"own_bisection_inverse\":true,"
                 "\"landmark_cells_certify_every_pixel\":false,\"publication_permitted\":false}\n";
        finish(proof);
        std::cout << "Independently verified " << width * height << " planar preview/evidence pixels\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
