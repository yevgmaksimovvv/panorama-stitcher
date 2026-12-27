#include "fisheye_stages.hpp"
#include "panorama/series_refinement.hpp"

#include <barrier>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace panorama::fisheye_cli;

void check(bool valid, const char *message) {
    if (!valid)
        throw std::runtime_error(message);
}

std::string read(const fs::path &path) {
    std::ifstream file(path);
    check(bool(file), "Missing stage log");
    return {std::istreambuf_iterator<char>(file), {}};
}

template<class Run>
void expect_error(Run run, const std::string &message) {
    try {
        run();
    } catch (const std::runtime_error &error) {
        check(message == error.what(), "Wrong stage failure");
        return;
    }
    throw std::runtime_error("Missing stage failure");
}

// Both log pairs must be open before either nested matcher writes or throws.
std::barrier both_open(2);

template<int Id>
std::vector<SeriesFitMatch> reject_pair(std::span<const RgbImage>, std::ostream &progress) {
    both_open.arrive_and_wait();
    progress << std::hex << Id << '\n';
    both_open.arrive_and_wait();
    throw std::runtime_error("rejected " + std::to_string(Id));
}

template<int Id>
void run(const fs::path &root) {
    const auto run_dir = root / std::to_string(Id);
    std::ostringstream progress;
    const StageLogs stages{run_dir / "logs", progress};
    fs::create_directories(stages.directory);
    ReviewRequest review;
    review.output = run_dir / "rig";
    review.originals = {root / "input/a.png", root / "input/b.png"};
    review.options.measure_apertures = review.options.compose_seams = true;
    review.match_provider = reject_pair<Id>;
    check(!stages.calibrate(review, true), "Trial accepted a matcher failure");
    const auto error_path = stages.directory / "calibration.errors.log";
    check(read(error_path) == "panorama_fisheye_review: rejected " + std::to_string(Id) + "\n",
          "Calibration errors crossed runs");
    std::ostringstream expected;
    expected << std::hex << Id << '\n';
    check(read(stages.directory / "calibration.log") == expected.str(), "Matcher logs crossed runs");

    review.match_provider = [](std::span<const RgbImage>, std::ostream &out) -> std::vector<SeriesFitMatch> {
        out.setstate(std::ios::badbit);
        throw std::runtime_error("failed with a broken log");
    };
    expect_error([&] { (void)stages.calibrate(review, true); }, "Could not write stage logs");
    review.match_provider = nullptr;
    auto invalid = review;
    invalid.originals.clear();
    expect_error([&] { (void)stages.calibrate(invalid, false); },
                 "calibration failed. See " + error_path.string());

    const auto rig = stages.calibrate(review, false);
    check(rig == review.output && read(error_path).empty(), "Calibration did not recover");
    const auto log = read(stages.directory / "calibration.log");
    std::ostringstream summary;
    summary << "Fisheye diagnostics in " << review.output << '\n';
    check(log.starts_with("Descriptor pairs 1/1\n") && log.ends_with(summary.str()),
          "Wrong nested calibration output");

    VerificationRequest replay;
    replay.root = *rig;
    replay.originals = review.originals;
    replay.aperture_path = *rig / "aperture";
    replay.seam_path = *replay.aperture_path / "seams";
    auto rejected = replay;
    rejected.partial_multiband = true;
    check(!stages.try_replay("trial", rejected), "Invalid verification trial succeeded");
    check(read(stages.directory / "trial.log").empty() &&
          read(stages.directory / "trial.errors.log") == "Multiband mode requires an output and a reference\n",
          "Wrong verification error log");
    const auto result = stages.replay("seam-proof", replay);
    check(result.located_frames == 2 && result.verified_centres > 0, "Replay did not recover");

    FloorRequest floor;
    floor.run = *rig;
    floor.output = run_dir / "floor";
    floor.originals = review.originals;
    floor.chosen_rig = *rig;
    const auto selection = stages.floor(floor);
    check(!selection.selected_frame && selection.attempts == 0 &&
          read(stages.directory / "floor-search.log").empty() &&
          read(stages.directory / "floor-search.errors.log").empty(), "Wrong floor search result");
    check(progress.str() == "calibration\ncalibration\ncalibration\ncalibration\ntrial\nseam-proof\nfloor-search\n",
          "Stage progress was lost or interleaved");
    const StageLogs missing{run_dir / "absent", progress};
    expect_error([&] { (void)missing.try_replay("trial", rejected); }, "Could not open stage logs");
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 2, "Expected fixture directory");
    const fs::path root(argv[1]);
    auto first = std::async(std::launch::async, run<21>, root);
    auto second = std::async(std::launch::async, run<42>, root);
    first.get();
    second.get();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
