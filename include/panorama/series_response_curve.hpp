#pragma once
#include "panorama/response_curve.hpp"

namespace panorama::response {
struct SeriesCurveObservation {
    std::size_t first = 0, second = 0;
    Basis first_basis{}, second_basis{};
    // Robust-fit numerical floor in the COMMON reference scale; not sensor noise.
    double reference_scale_floor = .0001;
    bool validation = false, eligible = true;
};
struct SeriesCurvePair {
    std::size_t first = 0, second = 0, training = 0, validation = 0, unknown_validation = 0;
    bool latent_supported = false;
    double correlation = -1, median = -1, p95 = -1;
};
struct SeriesCurveFit {
    bool available = false, latent_supported = false, data_rank_converged = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0, data_rank = 0, variables = 0, qp_iterations = 0;
    double maximum_kkt_error = -1;
    std::vector<ResponseCurve> curves;
    std::vector<SeriesCurvePair> pairs;
};
// Reference is an explicit ORIGINAL frame; its quality selection is a separate
// caller obligation. An index or canonical identity gauge is not a quality score.
// Image callers must first enforce GLOBAL native-pixel holdout disjointness
// (protect_response_holdout), not just assign each pair its own split flags.
// Reference identity is eliminated exactly. Independent per-frame constraint
// blocks are solved jointly. Training and numerical rank never read validation.
// latent_supported is NOT native-target validation or permission to render a
// panorama: inverse(target) o source must also pass on original native pixels.
SeriesCurveFit fit_series_response(std::size_t frames, std::size_t reference,
                                   std::span<const SeriesCurveObservation> observations,
                                   const CurveConfig &config = {});
} // namespace panorama::response
