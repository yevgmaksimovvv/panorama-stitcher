#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string read(const fs::path &path) {
    require(fs::is_regular_file(path) && fs::file_size(path) <= 128'000'000, "Missing or over-budget comparison file");
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot read comparison artifact");
    std::string text{std::istreambuf_iterator<char>(in), {}};
    require(!in.bad(), "Artifact read failed");
    return text;
}
struct Row {
    std::string header;
    std::vector<double> values;
};
Row csv(const std::string &text) {
    std::istringstream in(text);
    Row out;
    std::string line;
    require(bool(std::getline(in, out.header)) && bool(std::getline(in, line)), "Incomplete comparison CSV");
    require(!line.empty() && line.back() != ',', "CSV comparison row ends in an empty field");
    std::istringstream fields(line);
    std::string field;
    while (std::getline(fields, field, ',')) {
        std::size_t used = 0;
        const auto value = std::stod(field, &used);
        require(used == field.size() && std::isfinite(value), "Nonfinite or malformed comparison value");
        out.values.push_back(value);
    }
    require(!out.values.empty() &&
                out.values.size() == std::size_t(1 + std::count(out.header.begin(), out.header.end(), ',')),
            "CSV comparison field count differs from header");
    while (std::getline(in, line))
        require(line.empty(), "Unexpected additional CSV comparison row");
    return out;
}
double compare_csv(const std::string &first, const std::string &second) {
    const auto a = csv(first);
    const auto b = csv(second);
    require(a.header == b.header && a.values.size() == b.values.size(), "CSV comparison changed fields/units");
    double maximum = 0;
    for (std::size_t i = 0; i < a.values.size(); ++i)
        maximum = std::max(maximum, std::abs(a.values[i] - b.values[i]));
    require(maximum <= 1e-12, "Regional numeric artifact differs beyond rounding tolerance");
    return maximum;
}
std::pair<double, std::size_t> compare_many_csv(const std::string &first, const std::string &second,
                                                std::size_t columns) {
    std::istringstream a(first), b(second);
    std::string ah, bh, al, bl;
    require(bool(std::getline(a, ah)) && bool(std::getline(b, bh)) && ah == bh &&
                std::size_t(1 + std::count(ah.begin(), ah.end(), ',')) == columns,
            "Multirow audit CSV header/units differ");
    double maximum = 0;
    std::size_t count = 0;
    while (true) {
        const auto ga = bool(std::getline(a, al)), gb = bool(std::getline(b, bl));
        require(ga == gb, "Multirow audit CSV lost observations/components");
        if (!ga)
            break;
        const auto av = csv(ah + '\n' + al + '\n'), bv = csv(bh + '\n' + bl + '\n');
        require(av.values.size() == columns && bv.values.size() == columns, "Multirow audit field count changed");
        for (std::size_t c = 0; c < columns; ++c) {
            maximum = std::max(maximum, std::abs(av.values[c] - bv.values[c]));
            ++count;
        }
    }
    require(maximum <= 1e-12, "Multirow audit values/membership differ beyond rounding tolerance");
    return {maximum, count};
}
void self_test() {
    require(compare_csv("x,y\n1,2\n", "x,y\n1.0000000000000002,2\n") < 1e-12, "Roundoff control failed");
    for (const auto bad : {"x,y\n1,2.01\n", "x,y\n1,nan\n", "x,z\n1,2\n", "x,y\n1\n", "x,y\n1,2\n3,4\n",
                           "x,y\n1,2junk\n", "x,y\n", "x,y\n1,2,\n"}) {
        bool rejected = false;
        try {
            (void)compare_csv("x,y\n1,2\n", bad);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Negative numeric-comparison self-test was accepted");
    }
    require(compare_many_csv("x,y\n1,2\n3,4\n", "x,y\n1,2\n3,4.0000000000000008\n", 2).second == 4 &&
                compare_many_csv("x,y\n", "x,y\n", 2).second == 0,
            "Multirow/empty audit comparison positive control failed");
    for (const auto bad : {"x,y\n1,2\n", "x,z\n1,2\n3,4\n", "x,y\n1,2\n3,nan\n", "x,y\n1,2\n3,4\n5,6\n",
                           "x,y\n1,2\n3,4.01\n", "x,y\n1,2\n3,4,\n"}) {
        bool rejected = false;
        try {
            (void)compare_many_csv("x,y\n1,2\n3,4\n", bad, 2);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Negative multirow audit comparison control was accepted");
    }
    std::cout << "{\"self_test\":true,\"positive\":3,\"negative\":14}\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--windows") {
            const auto [difference, count] = compare_many_csv(read(argv[2]), read(argv[3]), 16);
            std::cout << std::setprecision(17) << "{\"own_cpp_numeric_comparison\":true,\"values_checked\":" << count
                      << ",\"maximum_difference\":" << difference << ",\"all_checks_passed\":true}\n";
            return 0;
        }
        const bool single_pair = argc == 4 && std::string_view(argv[1]) == "--pair";
        require(argc == 3 || single_pair, "Usage: panorama_compare_regional_runs [--pair] FIRST SECOND | --self-test");
        const fs::path first_root = argv[single_pair ? 2 : 1], second_root = argv[single_pair ? 3 : 2];
        std::ostringstream report;
        report << std::setprecision(17) << "{\"implementation\":\"own C++20 artifact comparison\",\"cases\":[";
        bool first_case = true;
        const std::vector<std::string> ids = single_pair
                                                 ? std::vector<std::string>{"explicit_pair"}
                                                 : std::vector<std::string>{"graf-1-2", "graf-1-4-hard", "leuven-1-2"};
        for (const auto &id : ids) {
            const auto first = single_pair ? first_root : first_root / id / "result";
            const auto second = single_pair ? second_root : second_root / id / "result";
            std::size_t exact_files = 0;
            for (const auto file :
                 {"before-checkerboard.png", "reference-only.png", "source-eligible.png", "composition-sheet.png",
                  "diagnostic-composition.png", "coverage.png", "metrics.json"}) {
                require(read(first / file) == read(second / file), "Regional image/mask/decision artifacts differ");
                ++exact_files;
            }
            for (const auto file : {"seam.png", "source-weight.pfm", "selected-observations.png", "panorama.png",
                                    "panorama-transparent.png", "radiometry/window-audit.png"}) {
                require(fs::exists(first / file) == fs::exists(second / file),
                        "Regional optional result presence differs");
                if (fs::exists(first / file)) {
                    require(read(first / file) == read(second / file),
                            "Regional optional RGB/RGBA/weight artifact differs");
                    ++exact_files;
                }
            }
            double maximum = 0;
            for (const auto file : {"photometric.csv", "radiometry/maps.csv"})
                maximum = std::max(maximum, compare_csv(read(first / file), read(second / file)));
            std::size_t audit_cells = 0, numeric_files = 2;
            for (const auto &[file, columns] :
                 {std::pair{"radiometry/window-audit.csv", 16U}, std::pair{"radiometry/window-components.csv", 12U}}) {
                require(fs::exists(first / file) == fs::exists(second / file), "Optional audit CSV presence differs");
                if (fs::exists(first / file)) {
                    const auto [difference, count] = compare_many_csv(read(first / file), read(second / file), columns);
                    maximum = std::max(maximum, difference);
                    audit_cells += count;
                    ++numeric_files;
                }
            }
            report << (first_case ? "" : ",") << "{\"id\":\"" << id << "\",\"byte_identical_artifacts\":" << exact_files
                   << ",\"numeric_csv_files\":" << numeric_files << ",\"audit_numeric_cells\":" << audit_cells
                   << ",\"maximum_numeric_difference\":" << maximum << '}';
            first_case = false;
        }
        report << "],\"all_checks_passed\":true}\n";
        std::cout << report.str();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
