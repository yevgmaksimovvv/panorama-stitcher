#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/radiometry_audit.hpp"
#include "panorama/radiometry_evidence.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama::radiometry;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Malformed residual audit input was accepted");
}
PairEvidence base() {
    PairEvidence e;
    e.grid_step = 4;
    e.observation_radius = 1;
    for (auto &f : e.channels) {
        f.candidate_available = true;
        f.proposed_gain = f.gain = 1;
        f.validation_p95_limit = .1;
    }
    return e;
}
void residuals() {
    auto e = base();
    e.channels[0].proposed_gain = e.channels[0].gain = .5;
    e.channels[0].proposed_bias = .1;
    e.channels[0].fitted_source_to_target = false;
    e.channels[0].validation_p95_limit = .02;
    e.channels[1].validation_p95_limit = .04;
    e.channels[2].candidate_available = false;
    e.observations = {{18, {.4F, .4F, .4F}, {.3F, .5F, .4F}, false, 1, 7},
                      {22, {.4F, .4F, .4F}, {.1F, .4F, .4F}, true, 7, 7},
                      {26, {.4F, 1.F, 1.F}, {.3F, 1.F, 1.F}, false, 1, 1}};
    const auto a = audit_window_residuals(16, 16, e);
    require(a.windows.size() == 3 && a.range_eligible_channels == 7 && a.assessed_channels == 5 &&
                a.unavailable_channels == 2 && a.exceeded_windows == 2 && a.exceeded_training_windows == 1 &&
                a.exceeded_validation_windows == 1,
            "Window audit dropped original range-eligible observations or hid unknown evidence");
    require(a.windows[0].exceeded_channels == 2 && a.windows[1].exceeded_channels == 1 &&
                a.windows[2].exceeded_channels == 0 && a.windows[0].normalized_errors[2] == -1 &&
                a.windows[2].normalized_errors[1] == -1 && a.windows[0].calibration_channels == 1,
            "Training mask, clipping or unavailable fit became a false zero-error observation");
    const long double error = std::abs(.5L * e.observations[1].source[0] + .1L - e.observations[1].target[0]);
    require(std::abs(a.windows[1].normalized_errors[0] - error / .01L) < 1e-12L,
            "Inverse-direction p95 budget changed native target units");
}
void neighbour_steps() {
    auto e = base();
    e.observations.assign(2, ColourSample{0, {.8F, .4F, .4F}, {.1F, .4F, .4F}});
    constexpr std::size_t width = 16;
    const auto check_pair = [&](std::size_t start_x, std::size_t x, std::size_t y, bool joined) {
        e.observations[0].pixel = start_x;
        e.observations[1].pixel = y * width + x;
        const auto audit = audit_window_residuals(width, width, e);
        require(audit.maximum_neighbour_steps == 2 && audit.exceeded_windows == 2 &&
                    audit.components.size() == (joined ? 1U : 2U) &&
                    (audit.windows[0].component == audit.windows[1].component) == joined,
                "Failed-window adjacency differs from the two-step grid radius");
    };
    for (std::size_t steps = 1; steps <= 3; ++steps) {
        const auto offset = steps * e.grid_step;
        check_pair(0, offset, 0, steps <= 2);
        check_pair(0, 0, offset, steps <= 2);
        check_pair(0, offset, offset, steps <= 2);
        check_pair(width - 1, width - 1 - offset, offset, steps <= 2);
    }
    // One linear stride past the right edge must not connect across rows.
    check_pair(width - 1, e.grid_step - 1, 1, false);
}
void components() {
    neighbour_steps();
    auto e = base();
    for (const auto [x, y] : {std::pair{30U, 30U}, {10U, 2U}, {6U, 2U}, {2U, 2U}, {14U, 6U}})
        e.observations.push_back(
            {y * 40 + x, {.8F, .4F, .4F}, {x == 6 ? .8F : .1F, .4F, .4F}, x != 2, std::uint8_t(x == 2 ? 0 : 7), 7});
    const auto a = audit_window_residuals(40, 40, e);
    require(a.components.size() == 2 && a.windows[0].component == 2 && a.windows[1].component == 1 &&
                a.windows[2].component == 0 && a.windows[3].component == 1 && a.windows[4].component == 1,
            "Neighbouring failed-measurement components are not canonical or included a consistent sample");
    const auto &first = a.components[0];
    require(first.windows == 3 && first.training_windows == 1 && first.validation_windows == 2 && first.x == 1 &&
                first.y == 1 && first.width == 15 && first.height == 7 && first.exceeded_channels[0] == 3,
            "Component envelope/counts changed its actual failed measurements");
    // The consistent point is deliberately INSIDE the envelope, not a member.
    require(a.windows[2].exceeded_channels == 0 && a.windows[2].component == 0,
            "A measurement envelope was falsely treated as dense object/pixel segmentation");
    std::reverse(e.observations.begin(), e.observations.end());
    const auto reversed = audit_window_residuals(40, 40, e);
    for (const auto &w : a.windows) {
        const auto found = std::find_if(reversed.windows.begin(), reversed.windows.end(),
                                        [&](const auto &r) { return r.pixel == w.pixel; });
        require(found != reversed.windows.end() && found->component == w.component &&
                    found->exceeded_channels == w.exceeded_channels && found->normalized_errors == w.normalized_errors,
                "Reordering retained observations changed residual components");
    }
}
void oracle() {
    std::mt19937 rng(104729);
    std::size_t total = 0;
    for (std::size_t trial = 0; trial < 180; ++trial) {
        auto e = base();
        e.grid_step = 1 + rng() % 5;
        e.observation_radius = rng() % 4;
        for (std::size_t c = 0; c < 3; ++c) {
            auto &f = e.channels[c];
            f.candidate_available = (rng() % 5) != 0;
            f.proposed_gain = f.gain = .4 + .1 * (rng() % 11);
            f.proposed_bias = .01 * (int(rng() % 9) - 4);
            f.fitted_source_to_target = rng() % 2;
            f.validation_p95_limit = .037 + .002 * c;
        }
        std::vector<std::size_t> pixels(37 * 31);
        std::iota(pixels.begin(), pixels.end(), 0);
        std::shuffle(pixels.begin(), pixels.end(), rng);
        for (std::size_t i = 0; i < 90; ++i) {
            ColourSample s;
            s.pixel = pixels[i];
            s.validation = rng() % 2;
            s.range_channels = rng() % 8;
            s.valid_channels = s.validation ? s.range_channels : std::uint8_t((rng() % 8) & s.range_channels);
            for (std::size_t c = 0; c < 3; ++c) {
                s.source[c] = float(.05 + .04 * (rng() % 22));
                s.target[c] = float(.05 + .04 * (rng() % 22));
            }
            e.observations.push_back(s);
        }
        const auto actual = audit_window_residuals(37, 31, e);
        std::vector<unsigned> failed(90), component(90);
        std::vector<std::array<long double, 3>> normalized(90);
        std::size_t eligible = 0, assessed = 0, exceeded = 0;
        for (std::size_t i = 0; i < 90; ++i) {
            normalized[i].fill(-1);
            const auto &s = e.observations[i];
            for (std::size_t c = 0; c < 3; ++c) {
                const auto &f = e.channels[c];
                if (!(s.range_channels & (1U << c)))
                    continue;
                ++eligible;
                if (!f.candidate_available)
                    continue;
                ++assessed;
                const long double residual =
                    std::abs(static_cast<long double>(f.proposed_gain) * s.source[c] + f.proposed_bias - s.target[c]);
                const long double threshold = static_cast<long double>(f.validation_p95_limit) *
                                              (f.fitted_source_to_target ? 1.L : f.proposed_gain);
                normalized[i][c] = residual / threshold;
                if (normalized[i][c] > 1)
                    failed[i] |= 1U << c;
            }
            exceeded += failed[i] != 0;
            require(actual.windows[i].pixel == s.pixel && actual.windows[i].exceeded_channels == failed[i],
                    "Window classifier differs from independent long-double residual oracle");
            for (std::size_t c = 0; c < 3; ++c)
                require(std::abs(normalized[i][c] - actual.windows[i].normalized_errors[c]) < 2e-12L,
                        "Normalized residual differs from independent native-direction oracle");
        }
        require(actual.range_eligible_channels == eligible && actual.assessed_channels == assessed &&
                    actual.unavailable_channels == eligible - assessed && actual.exceeded_windows == exceeded,
                "Residual summary disagrees with independently counted observations");
        std::size_t components = 0;
        while (true) {
            std::size_t first = 90;
            for (std::size_t i = 0; i < 90; ++i)
                if (failed[i] && !component[i] &&
                    (first == 90 || e.observations[i].pixel < e.observations[first].pixel))
                    first = i;
            if (first == 90)
                break;
            component[first] = ++components;
            std::vector<std::size_t> queue{first};
            // Deliberately dense all-pairs graph: no hash/grid traversal from production.
            for (std::size_t k = 0; k < queue.size(); ++k)
                for (std::size_t j = 0; j < 90; ++j) {
                    if (!failed[j] || component[j])
                        continue;
                    const auto a = e.observations[queue[k]].pixel, b = e.observations[j].pixel;
                    const auto dx = std::abs(static_cast<long long>(a % 37) - static_cast<long long>(b % 37)),
                               dy = std::abs(static_cast<long long>(a / 37) - static_cast<long long>(b / 37));
                    if (dx % e.grid_step == 0 && dy % e.grid_step == 0 &&
                        dx <= static_cast<long long>(2 * e.grid_step) &&
                        dy <= static_cast<long long>(2 * e.grid_step)) {
                        component[j] = components;
                        queue.push_back(j);
                    }
                }
        }
        require(actual.components.size() == components, "Component count differs from independent dense-graph oracle");
        for (std::size_t i = 0; i < 90; ++i)
            require(actual.windows[i].component == component[i],
                    "Sparse component membership differs from dense oracle");
        for (std::size_t id = 1; id <= components; ++id) {
            std::size_t count = 0, training = 0, validation = 0, min_x = 37, min_y = 31, max_x = 0, max_y = 0;
            std::array<std::size_t, 3> exceeded_channels{};
            long double maximum_error = -1;
            for (std::size_t i = 0; i < 90; ++i)
                if (component[i] == id) {
                    ++count;
                    e.observations[i].validation ? ++validation : ++training;
                    const auto x = e.observations[i].pixel % 37, y = e.observations[i].pixel / 37;
                    min_x = std::min(min_x, x);
                    min_y = std::min(min_y, y);
                    max_x = std::max(max_x, x);
                    max_y = std::max(max_y, y);
                    for (std::size_t c = 0; c < 3; ++c)
                        if (failed[i] & (1U << c)) {
                            ++exceeded_channels[c];
                            maximum_error = std::max(maximum_error, normalized[i][c]);
                        }
                }
            const auto x0 = min_x > e.observation_radius ? min_x - e.observation_radius : 0;
            const auto y0 = min_y > e.observation_radius ? min_y - e.observation_radius : 0;
            const auto x1 = std::min<std::size_t>(36, max_x + e.observation_radius);
            const auto y1 = std::min<std::size_t>(30, max_y + e.observation_radius);
            const auto &c = actual.components[id - 1];
            require(c.id == id && c.windows == count && c.training_windows == training &&
                        c.validation_windows == validation && c.x == x0 && c.y == y0 && c.width == x1 - x0 + 1 &&
                        c.height == y1 - y0 + 1 && c.exceeded_channels == exceeded_channels &&
                        std::abs(maximum_error - c.maximum_normalized_error) < 2e-12L,
                    "Component envelope/counts/extreme error differ from independent graph oracle");
        }
        total += 90;
    }
    std::cout << "independent residual/component oracle windows=" << total << '\n';
}
void invalid() {
    auto e = base();
    e.observations = {{4, {.4F, .4F, .4F}, {.3F, .3F, .3F}, true}};
    rejects([&] { (void)audit_window_residuals(0, 16, e); });
    auto bad = e;
    bad.observations.push_back(bad.observations.front());
    rejects([&] { (void)audit_window_residuals(16, 16, bad); });
    for (const auto mutation : {0, 1, 2, 3, 4, 5}) {
        bad = e;
        if (mutation == 0)
            bad.grid_step = 0;
        if (mutation == 1)
            bad.observation_radius = 9;
        if (mutation == 2)
            bad.observations.front().pixel = 256;
        if (mutation == 3)
            bad.observations.front().source[0] = std::numeric_limits<float>::quiet_NaN();
        if (mutation == 4)
            bad.observations.front().range_channels = 3;
        if (mutation == 5)
            bad.observations.front().valid_channels = 0;
        rejects([&] { (void)audit_window_residuals(16, 16, bad); });
    }
    for (auto &f : e.channels)
        f.proposed_gain = std::numeric_limits<double>::infinity();
    const auto unavailable = audit_window_residuals(16, 16, e);
    require(unavailable.assessed_channels == 0 && unavailable.unavailable_channels == 3 &&
                unavailable.exceeded_windows == 0 && unavailable.windows[0].normalized_errors[0] == -1,
            "Unavailable response became an exact zero-error fit");
}
void immutable() {
    auto e = base();
    e.observations = {{8, {.6F, .5F, .4F}, {.1F, .1F, .1F}, false, 0, 7}};
    e.channels[0].source_residuals = {123};
    const auto before = e;
    const auto result = audit_window_residuals(16, 16, e);
    require(result.exceeded_training_windows == 1 && result.windows.front().exceeded_channels == 7 &&
                e.observations.front().valid_channels == before.observations.front().valid_channels &&
                e.observations.front().source == before.observations.front().source &&
                e.observations.front().target == before.observations.front().target &&
                e.channels[0].source_residuals == before.channels[0].source_residuals &&
                e.channels[0].proposed_gain == before.channels[0].proposed_gain,
            "Post-fit explanation changed calibration or hid shape-excluded training contradictions");
}
void export_contract(const std::filesystem::path &output) {
    using namespace panorama;
    namespace fs = std::filesystem;
    const auto root = output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    RgbImage rgb{16, 16, std::vector<std::uint8_t>(16 * 16 * 3, 120)};
    PairComposition p{rgb, rgb, rgb, rgb, rgb, rgb, FloatImage(16, 16), FloatImage(16, 16)};
    p.radiometry = base();
    p.radiometry.allow_render = false;
    p.radiometry.observations = {{68, {.8F, .8F, .8F}, {.1F, .1F, .1F}, false, 0, 7},
                                 {72, {.8F, .8F, .8F}, {.1F, .1F, .1F}, true, 7, 7},
                                 {221, {.4F, .4F, .4F}, {.4F, .4F, .4F}, true, 7, 7}};
    for (auto &f : p.radiometry.channels) {
        f.source_residuals = {-1, .7, 0};
        f.target_residuals = {-1, .7, 0};
    }
    const auto original = p.panorama.pixels;
    auto malformed = p;
    malformed.panorama.pixels.pop_back();
    rejects([&] { write_radiometry(root / "invalid", malformed, {}); });
    require(!fs::exists(root / "invalid"), "Invalid diagnostic RGB left a partial audit output");
    write_radiometry(root / "valid", p, {});
    require(p.panorama.pixels == original && !p.radiometry.allow_render &&
                p.radiometry.observations.front().valid_channels == 0,
            "Diagnostic export changed source RGB, calibration eligibility or acceptance");
    const auto read_csv = [](const fs::path &path, std::size_t fields) {
        std::ifstream in(path);
        require(bool(in), "Missing window audit CSV");
        std::vector<std::vector<double>> result;
        std::string line;
        require(bool(std::getline(in, line)), "Missing window audit CSV header");
        while (std::getline(in, line)) {
            std::istringstream stream(line);
            std::vector<double> row;
            std::string field;
            while (std::getline(stream, field, ',')) {
                std::size_t used = 0;
                const auto value = std::stod(field, &used);
                require(used == field.size() && std::isfinite(value), "Invalid numeric audit CSV field");
                row.push_back(value);
            }
            require(row.size() == fields, "Window audit CSV changed schema");
            result.push_back(std::move(row));
        }
        return result;
    };
    const auto windows = read_csv(root / "valid/window-audit.csv", 16);
    const auto groups = read_csv(root / "valid/window-components.csv", 12);
    require(windows.size() == 3 && windows[0][0] == 0 && windows[0][1] == 68 && windows[0][5] == 0 &&
                windows[0][6] == 7 && windows[0][7] == 7 && windows[0][8] == 7 && windows[0][9] == 1 &&
                windows[1][4] == 1 && windows[1][8] == 7 && windows[1][9] == 1 && windows[2][8] == 0 &&
                windows[2][9] == 0 && std::abs(windows[0][13] - 7) < 1e-6,
            "Window CSV hid shape-excluded training errors or changed retained validation/row identities");
    require(groups.size() == 1 && groups[0][0] == 1 && groups[0][1] == 3 && groups[0][2] == 3 && groups[0][3] == 7 &&
                groups[0][4] == 3 && groups[0][5] == 2 && groups[0][6] == 1 && groups[0][7] == 1,
            "Component CSV differs from explicit envelope/member oracle");
    const auto png = read_rgb8(root / "valid/window-audit.png");
    require(png.width == 1680 && png.height == 980, "Diagnostic PNG roundtrip changed canvas dimensions");
    std::ifstream in(root / "valid/metrics.json");
    const std::string json{std::istreambuf_iterator<char>(in), {}};
    require(json.find("\"changes_acceptance\":false") != std::string::npos &&
                json.find("\"dense_object_or_pixel_segmentation\":false") != std::string::npos &&
                json.find("\"pixelwise_probability\":false") != std::string::npos,
            "Diagnostic export claimed segmentation, calibration or acceptance authority");
    const auto audit = audit_window_residuals(rgb.width, rgb.height, p.radiometry);
    const auto radius_field = "\"maximum_neighbour_grid_steps\":" + std::to_string(audit.maximum_neighbour_steps) + ',';
    require(json.find("\"local_window_audit\":{\"available\":true") != std::string::npos &&
                json.find(radius_field) != std::string::npos,
            "Reported audit availability or radius differs from the component grid");
    p.radiometry.observations.clear();
    write_radiometry(root / "empty", p, {});
    std::ifstream empty(root / "empty/metrics.json");
    const std::string empty_json{std::istreambuf_iterator<char>(empty), {}};
    require(empty_json.find("\"local_window_audit\":{\"available\":false") != std::string::npos &&
                empty_json.find(radius_field) != std::string::npos,
            "Empty audit changed availability or grid radius");
    require(!fs::exists(root / "empty/window-audit.png") && !fs::exists(root / "empty/window-audit.csv"),
            "No observations produced a misleading apparent residual field");
    std::cout << root << " residual audit CSV/PNG contract passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || argc == 3, "Expected radiometric audit test name and optional output root");
        const std::string_view name = argv[1];
        if (name == "residuals")
            residuals();
        else if (name == "components")
            components();
        else if (name == "oracle")
            oracle();
        else if (name == "invalid")
            invalid();
        else if (name == "immutable")
            immutable();
        else if (name == "export" && argc == 3)
            export_contract(argv[2]);
        else
            throw std::invalid_argument("Unknown residual audit test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
