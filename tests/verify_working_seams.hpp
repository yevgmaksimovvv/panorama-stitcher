// Included after the independent Oracle declaration, inside the verifier namespace.
// Does not call production geometry, sampling, seam or coverage-proof code.
bool independent_gap_interval(const Oracle &o, std::size_t source, std::size_t p, std::size_t q,
                              long double a, long double b, unsigned side) {
    const auto &h = o.inverse[source];
    const auto &im = o.images[source];
    const long double x = static_cast<long double>(o.ox) + p % o.width,
                      y = static_cast<long double>(o.oy) + p / o.width,
                      dx = static_cast<long double>(q % o.width) - p % o.width,
                      dy = static_cast<long double>(q / o.width) - p / o.width;
    const auto nx = h[0] * x + h[1] * y + h[2], ny = h[3] * x + h[4] * y + h[5],
               d = h[6] * x + h[7] * y + h[8], sx = h[0] * dx + h[1] * dy, sy = h[3] * dx + h[4] * dy,
               sd = h[6] * dx + h[7] * dy;
    const auto da = d + a * sd, db = d + b * sd;
    require(da * db > 0, "Gap witness crosses a projective horizon");
    std::array<long double, 4> bounds;
    if (o.fields[source].centres.empty()) {
        const auto u1 = ((nx + a * sx) / da + .5L) / im.width, u2 = ((nx + b * sx) / db + .5L) / im.width,
                   v1 = ((ny + a * sy) / da + .5L) / im.height, v2 = ((ny + b * sy) / db + .5L) / im.height;
        bounds = {std::min(u1, u2) - 1e-11L, std::max(u1, u2) + 1e-11L, std::min(v1, v2) - 1e-11L,
                  std::max(v1, v2) + 1e-11L};
    } else {
        const auto t = (a + b) / 2, z = d + t * sd;
        const P target{((nx + t * sx) / z + .5L) / im.width, ((ny + t * sy) / z + .5L) / im.height};
        const auto centre = o.fields[source].inverse(target);
        long double lip = 0;
        for (auto c : o.fields[source].coefficients)
            lip += std::hypot(c[0], c[1]) * (2.109375L / o.fields[source].radius);
        const auto denominator = std::min(std::abs(da), std::abs(db));
        const auto speed = std::hypot((sx * d - nx * sd) / im.width, (sy * d - ny * sd) / im.height) /
                           (denominator * denominator);
        const auto radius = speed * (b - a) / (2 * (1 - lip)) + 1e-11L;
        bounds = {centre[0] - radius, centre[0] + radius, centre[1] - radius, centre[1] + radius};
    }
    return side == 0   ? bounds[1] < 0
           : side == 1 ? bounds[0] >= 1
           : side == 2 ? bounds[3] < 0
           : side == 3 ? bounds[2] >= 1
                       : false;
}
struct SeamVerification {
    bool completed = false;
    std::size_t edges = 0, conflicts = 0, unknown = 0, gaps = 0;
    double maximum_excess = 0;
};
SeamVerification audit_original_seams(const Oracle &o, const fs::path &composition, const RgbImage &source,
                                      const std::vector<std::array<float, 3>> &master,
                                      const std::vector<int> &mix, const Table &mixtures, bool claimed) {
    SeamVerification result;
    if (!fs::exists(composition / "raw-seam-observations.csv"))
        return result;
    const auto area = master.size(), n = o.images.size();
    const auto key = [](std::size_t p, std::size_t q) { return (std::uint64_t(p) << 32) | q; };
    std::unordered_map<std::uint64_t, unsigned> gaps;
    std::unordered_map<std::uint64_t, std::pair<long double, long double>> gap_intervals;
    if (fs::exists(composition / "coverage-gap-proofs.csv")) {
        const auto rows = csv(composition / "coverage-gap-proofs.csv", 11);
        for (const auto &r : rows) {
            const auto p = index(r[0]), q = index(r[1]), s = index(r[5]);
            const auto a = std::stold(r[2]), b = std::stold(r[3]);
            require(p < area && q < area && p < q &&
                        (q - p == o.width || (q - p == 1 && p / o.width == q / o.width)) && s < n && a >= 0 &&
                        a < b && b <= 1 && source.pixels[3 * p] && source.pixels[3 * q],
                    "Invalid no-data interval edge identity");
            const auto [interval, inserted] = gap_intervals.emplace(key(p, q), std::pair{a, b});
            require(inserted || interval->second == std::pair{a, b},
                    "Per-camera no-data proofs do not share one common interval");
            auto &mask = gaps[key(p, q)];
            require(!(mask & (1U << s)), "Duplicate no-data source proof");
            mask |= 1U << s;
            require(independent_gap_interval(o, s, p, q, a, b, unsigned(index(r[10]))),
                    "Independent analytic enclosure refuted no-data interval proof");
        }
        for (const auto &[edge, mask] : gaps) {
            (void)edge;
            require(mask == (1U << n) - 1, "A coverage proof omitted a camera");
        }
        result.gaps = gaps.size();
    }
    std::unordered_map<std::uint64_t, std::vector<std::string>> bridges;
    if (fs::exists(composition / "subpixel-seam-observations.csv")) {
        const auto rows = csv(composition / "subpixel-seam-observations.csv", 23);
        for (const auto &r : rows)
            require(bridges.emplace(key(index(r[0]), index(r[1])), r).second,
                    "Duplicate subpixel edge receipt");
    }
    std::ifstream ledger(composition / "raw-seam-observations.csv");
    std::string line;
    require(bool(std::getline(ledger, line)) && row(line).size() == 11,
            "Invalid complete original seam ledger");
    std::vector<std::string> next;
    std::size_t records = 0;
    const auto advance = [&] {
        next.clear();
        if (std::getline(ledger, line)) {
            require(++records <= 2'000'000 && line.size() < 4096, "Original seam ledger work budget");
            next = row(line);
            require(next.size() == 11, "Malformed original seam observation");
        } else
            require(ledger.eof(), "Original seam ledger read failed");
    };
    advance();
    const auto contributors = [&](std::size_t p) {
        unsigned mask = 0;
        if (mix[p] >= 0) {
            const auto &r = mixtures[std::size_t(mix[p])];
            for (std::size_t s = 0; s < n; ++s)
                if (number(r[1 + s]) > 0)
                    mask |= 1U << s;
        } else if (source.pixels[3 * p])
            mask = 1U << (source.pixels[3 * p] - 1);
        return mask;
    };
    for (std::size_t p = 0; p < area; ++p)
        if (source.pixels[3 * p])
            for (auto q :
                 {p % o.width + 1 < o.width ? p + 1 : area, p + o.width < area ? p + o.width : area}) {
                if (q == area || !source.pixels[3 * q] || gaps.contains(key(p, q)))
                    continue;
                if (source.pixels[3 * p] == source.pixels[3 * q] && mix[p] < 0 && mix[q] < 0)
                    continue;
                const auto active = contributors(p) | contributors(q);
                unsigned seen = 0;
                bool full = false;
                std::array<double, 3> contrast{};
                while (!next.empty() && index(next[0]) == p && index(next[1]) == q) {
                    const auto s = index(next[2]);
                    require(s < n && (active & (1U << s)) && !(seen & (1U << s)),
                            "Seam ledger invented/duplicated a contributing source");
                    seen |= 1U << s;
                    const auto a = o.pixel(s, p), b = o.pixel(s, q);
                    require(index(next[3]) == bool(a) && index(next[4]) == bool(b),
                            "Seam ledger invented or hid native observations");
                    std::array<std::array<float, 3>, 2> stored{};
                    for (std::size_t i = 0; i < 2; ++i)
                        for (std::size_t c = 0; c < 3; ++c) {
                            stored[i][c] = float(number(next[5 + 3 * i + c]));
                            const auto &gold = i ? b : a;
                            require(gold ? std::abs((*gold)[c] - stored[i][c]) <= 2e-6L : stored[i][c] == 0,
                                    "Unused seam RGB is not reconstructed from its original source");
                        }
                    if (a && b) {
                        full = true;
                        for (std::size_t c = 0; c < 3; ++c)
                            contrast[c] =
                                std::max(contrast[c], std::abs(double(stored[0][c]) - stored[1][c]));
                    }
                    advance();
                }
                require(seen == active,
                        "Complete seam ledger omitted a contributor or changed edge ordering");
                if (!full) {
                    const auto found = bridges.find(key(p, q));
                    if (found != bridges.end()) {
                        const auto &r = found->second;
                        const auto a = index(r[2]), b = index(r[3]);
                        require(a < n && b < n && mix[p] < 0 && mix[q] < 0 && source.pixels[3 * p] == a + 1 &&
                                    source.pixels[3 * q] == b + 1,
                                "Subpixel receipt source identity changed");
                        long double t = -1;
                        std::size_t queries = 0;
                        for (unsigned level = 1; level <= 6 && t < 0; ++level)
                            for (unsigned k = 1; k < (1U << level); k += 2) {
                                const long double fraction = static_cast<long double>(k) / (1U << level);
                                ++queries;
                                const auto x = static_cast<long double>(o.ox) + p % o.width +
                                               fraction *
                                                   (static_cast<long double>(q % o.width) - p % o.width),
                                           y = static_cast<long double>(o.oy) + p / o.width +
                                               fraction *
                                                   (static_cast<long double>(q / o.width) - p / o.width);
                                if (o.sample(a, x, y) && o.sample(b, x, y)) {
                                    t = fraction;
                                    break;
                                }
                            }
                        require(t >= 0 && t == std::stold(r[4]) && queries == index(r[5]),
                                "Subpixel receipt cherry-picked a colour-convenient geometric sample");
                        const auto x = static_cast<long double>(o.ox) + p % o.width +
                                       t * (static_cast<long double>(q % o.width) - p % o.width),
                                   y = static_cast<long double>(o.oy) + p / o.width +
                                       t * (static_cast<long double>(q / o.width) - p / o.width);
                        const std::array<std::optional<C>, 4> gold{o.pixel(a, p), o.sample(a, x, y),
                                                                   o.sample(b, x, y), o.pixel(b, q)};
                        std::array<std::array<float, 3>, 4> stored;
                        for (std::size_t i = 0; i < 4; ++i)
                            for (std::size_t c = 0; c < 3; ++c) {
                                stored[i][c] = float(number(r[11 + 3 * i + c]));
                                require(gold[i] && std::abs((*gold[i])[c] - stored[i][c]) <= 2e-6L,
                                        "Subpixel receipt is not original RGB");
                            }
                        for (std::size_t c = 0; c < 3; ++c) {
                            contrast[c] = std::abs(double(stored[0][c]) - stored[1][c]) +
                                          std::abs(double(stored[2][c]) - stored[3][c]);
                            require(contrast[c] == number(r[8 + c]), "Subpixel native contrast changed");
                        }
                        full = true;
                        bridges.erase(found);
                    }
                }
                double excess = 0;
                for (std::size_t c = 0; c < 3; ++c)
                    excess = std::max(excess, std::abs(double(master[p][c]) - master[q][c]) - contrast[c]);
                ++result.edges;
                result.unknown += !full;
                result.conflicts += full && excess > .06;
                result.maximum_excess = std::max(result.maximum_excess, excess);
            }
    require(next.empty() && bridges.empty(), "Extra/unbound original seam observations");
    require(!claimed || (!result.unknown && !result.conflicts),
            "Claimed seam support contradicts independent strict 0.06 audit");
    result.completed = true;
    return result;
}
