#include "fisheye_commands.hpp"

#include <chrono>
#include <fstream>
#include <iostream>

namespace {
namespace fs = std::filesystem;
using namespace panorama::fisheye_cli;

void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Run {
    const fs::path path = fs::current_path() /
        ("fisheye-selection-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Run() { require(fs::create_directory(path), "Cannot create isolated selection fixture"); }
    ~Run() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void write(const fs::path &path, std::string_view text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << text;
    out.close();
    require(bool(out), "Cannot write selection fixture");
}

const std::string accepted = R"({"selected_for_aperture_and_plane_diagnostics":true,"panorama_permitted":false})";
const std::string refused = R"({"selected_for_aperture_and_plane_diagnostics":false,"panorama_permitted":false})";

void decisions(const fs::path &run) {
    const auto base = run / "refit";
    const auto candidate = run / "optical-centre/refit";
    const auto file = run / "optical-centre/selection.json";
    require(selected_rig(run) == run, "Missing baseline should retain the original camera");
    write(base / "poses.csv", "0,1,0,0,0,1,0,0,0,1\n");
    write(candidate / "poses.csv", "0,0,-1,0,1,0,0,0,0,1\n");
    require(selected_rig(run) == base, "Missing decision selected a candidate");

    for (const auto &record : std::vector<std::string>{
             accepted,
             R"({"selected_for_aperture_and_plane_diagnostics": true})",
             " {\r\n\t\"panorama_permitted\": false,\n \"selected_for_aperture_and_plane_diagnostics\" :\n true\n}\r\n",
             R"({"nested":[{"selected_for_aperture_and_plane_diagnostics":false},null,-0.25E+7],"selected_for_aperture_and_plane_diagnostics":true})",
             R"({"text":"\"selected_for_aperture_and_plane_diagnostics\":false},\\\/\b\f\n\r\t\uD83D\uDE80","\u0073elected_for_aperture_and_plane_diagnostic\u0073":true})",
             accepted + std::string(4095 - accepted.size(), ' ')}) {
        write(file, record);
        require(selected_rig(run) == candidate, "Equivalent selection rejected: " + record);
    }

    write(file, R"({"nested":{"selected_for_aperture_and_plane_diagnostics":true},"selected_for_aperture_and_plane_diagnostics":false})");
    require(!read_rig_selection(file).selected && selected_rig(run) == base, "Nested flag overrode false");
    write(file, R"({"nested":{"independent_windows":999},"independent_windows" : 10,
                    "independent_gain\u0065d": 2, "overlapping_rgb_windows": 0,
                    "selected_for_aperture_and_plane_diagnostics":true})");
    const auto evidence = read_rig_selection(file);
    require(evidence.independent_windows == "10" && evidence.independent_gained == "2" &&
            evidence.overlapping_rgb_windows == "0", "Replay counters do not match the root values");

    const auto reject = [&](const std::string &record, std::string_view reason) {
        write(file, record);
        try {
            (void)selected_rig(run);
        } catch (const std::runtime_error &error) {
            require(std::string_view(error.what()).find(reason) != std::string_view::npos, error.what());
            return;
        }
        throw std::runtime_error("Invalid selection silently chose a rig: " + record);
    };
    reject(R"({})", "Missing top-level");
    reject(R"({"nested":{"selected_for_aperture_and_plane_diagnostics":true}})", "Missing top-level");
    for (const auto *value : {"\"true\"", "null", "1", "{}", "[false]"})
        reject(std::string(R"({"selected_for_aperture_and_plane_diagnostics":)") + value + "}", "boolean");
    const auto prefix = accepted.substr(0, accepted.size() - 1);
    reject(prefix + R"(,"selected_for_aperture_and_plane_diagnostics":false})", "Duplicate");
    reject(prefix + R"(,"\u0073elected_for_aperture_and_plane_diagnostics":true})", "Duplicate");
    reject(prefix + R"(,"🚀":1,"\ud83d\ude80":2})", "Duplicate");
    for (const auto &record : std::vector<std::string>{
             "", " ", "[]", prefix, accepted + "{}", accepted + '\0', prefix + ",}",
             R"({"selected_for_aperture_and_plane_diagnostics":trueX})",
             R"({"selected_for_aperture_and_plane_diagnostics":false,)",
             R"({"selected_for_aperture_and_plane_diagnostic\u00xz":true})"})
        reject(record, "Malformed");
    for (const auto *value : {"[true,]", "{,}", "nul", "01", ".5", "1.", "2e+", "NaN", "\"\t\"",
                             R"("\z")", R"("\ud800")", R"("\udc00")", "\"\xc0\x80\"", "\"\xf4\x90\x80\x80\""})
        reject(prefix + R"(,"extra":)" + value + "}", "Malformed");
    reject(prefix + R"(,"extra":)" + std::string(80, '[') + std::string(80, ']') + "}", "nesting limit");
    reject(accepted + std::string(4096 - accepted.size(), ' '), "Oversize");
    reject(accepted + std::string(5000, ' '), "Oversize");
}

void in_process(const fs::path &run) {
    const auto base = run / "refit";
    const auto candidate = run / "optical-centre/refit";
    const auto retained = run / "retained";
    const auto filtered = retained / "radial-profile-joint/refit";
    for (const auto &rig : {run, base, candidate, filtered})
        write(rig / "poses.csv", "poses");

    // A compact working set has no refit. A refused trial retains the baseline.
    // The live decision is authoritative even when a saved record says otherwise.
    write(run / "optical-centre/selection.json", accepted);
    require(selected_rig(run, &run) == run && selected_rig(run, &base) == base, "Lost live baseline");
    write(run / "optical-centre/selection.json", refused);
    require(selected_rig(run, &candidate) == candidate, "Reread a decision in the same process");
    require(selected_rig(retained, &filtered) == filtered, "Lost the retained camera set");
    for (const auto &invalid : {fs::path{}, base, candidate, retained / "refit"}) {
        try {
            (void)selected_rig(retained, &invalid);
        } catch (const std::runtime_error &) {
            continue;
        }
        throw std::runtime_error("Missing or unrelated live rig was accepted");
    }
}

void priority(const fs::path &run) {
    auto prior = run / "refit";
    write(prior / "poses.csv", "base");
    for (const auto *stage : {"optical-centre", "radial-shape", "radial-profile", "radial-profile-joint",
                              "bearing-profile", "dual-optical-centres"}) {
        const auto candidate = run / stage / "refit";
        const auto file = run / stage / "selection.json";
        write(file, accepted);
        require(selected_rig(run) == prior, "Missing poses changed the camera");
        write(candidate / "poses.csv", stage);
        write(file, refused);
        require(selected_rig(run) == prior, "False did not retain the last accepted camera");
        write(file, accepted);
        require(selected_rig(run) == candidate, "Selection priority changed");
        prior = candidate;
    }
}
} // namespace

int main() try {
    Run run;
    decisions(run.path / "decisions");
    priority(run.path / "priority");
    in_process(run.path / "live");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
