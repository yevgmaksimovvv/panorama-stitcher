#include "fisheye_stages.hpp"

#include <fstream>
#include <stdexcept>
#include <type_traits>

namespace panorama::fisheye_cli {
namespace {

// A trial may reject the candidate. Missing or incomplete logs always stop the run.
template<class Run>
auto run_stage(const StageLogs &logs, const std::string &name, bool trial, Run run,
               std::string_view error_prefix = {}) {
    logs.progress << name << std::endl;
    const auto error_path = logs.directory / (name + ".errors.log");
    std::ofstream output(logs.directory / (name + ".log")), errors(error_path);
    if (!output || !errors)
        throw std::runtime_error("Could not open stage logs");
    errors.tie(&output);
    errors << std::unitbuf;
    std::optional<std::invoke_result_t<Run, std::ostream &, std::ostream &>> result;
    try {
        result.emplace(run(output, errors));
    } catch (const std::exception &error) {
        errors << error_prefix << error.what() << '\n';
    }
    output.flush();
    errors.flush();
    output.close();
    errors.close();
    if (!output || !errors)
        throw std::runtime_error("Could not write stage logs");
    if (!result && !trial)
        throw std::runtime_error(name + " failed. See " + error_path.string());
    return result;
}

auto verify_stage(const StageLogs &logs, const std::string &name, const VerificationRequest &request, bool trial) {
    return run_stage(logs, name, trial, [&](std::ostream &report, std::ostream &diagnostics) {
        return verify_render(request, report, diagnostics);
    });
}

} // namespace

std::optional<std::filesystem::path> StageLogs::calibrate(const ReviewRequest &request, bool trial) const {
    return run_stage(*this, "calibration", trial, [&](std::ostream &report, std::ostream &) {
        return review_originals(request, report);
    }, "panorama_fisheye_review: ");
}

FloorSelection StageLogs::floor(const FloorRequest &request) const {
    return run_stage(*this, "floor-search", false, [&](std::ostream &, std::ostream &) {
        return select_floor_and_save(request);
    }).value();
}

Verification StageLogs::replay(const std::string &name, const VerificationRequest &request) const {
    return verify_stage(*this, name, request, false).value();
}

std::optional<Verification> StageLogs::try_replay(const std::string &name, const VerificationRequest &request) const {
    return verify_stage(*this, name, request, true);
}

} // namespace panorama::fisheye_cli
