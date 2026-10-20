#include "panorama/radiometry_evidence.hpp"
#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/radiometry_audit.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <optional>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write radiometric evidence");
}
void write_window_audit(const std::filesystem::path &root, const PairComposition &p,
                        const radiometry::WindowResidualAuditSet &audit) {
    std::ofstream windows(root / "window-audit.csv"), components(root / "window-components.csv");
    windows << std::setprecision(17)
            << "row,pixel,x,y,validation,calibration_channels,range_channels,assessed_channels,exceeded_channels,"
               "component,target_error_r,target_error_g,target_error_b,normalized_error_r,normalized_error_g,"
               "normalized_error_b\n";
    for (std::size_t i = 0; i < audit.windows.size(); ++i) {
        const auto &w = audit.windows[i];
        windows << i << ',' << w.pixel << ',' << w.pixel % p.panorama.width << ',' << w.pixel / p.panorama.width << ','
                << w.validation << ',' << unsigned(w.calibration_channels) << ',' << unsigned(w.range_channels) << ','
                << unsigned(w.assessed_channels) << ',' << unsigned(w.exceeded_channels) << ',' << w.component;
        for (const auto &values : {w.target_errors, w.normalized_errors})
            for (auto value : values)
                windows << ',' << value;
        windows << '\n';
    }
    components << std::setprecision(17)
               << "component,x,y,width,height,windows,training_windows,validation_windows,exceeded_r,exceeded_g,"
                  "exceeded_b,maximum_normalized_error\n";
    for (const auto &c : audit.components)
        components << c.id << ',' << c.x << ',' << c.y << ',' << c.width << ',' << c.height << ',' << c.windows << ','
                   << c.training_windows << ',' << c.validation_windows << ',' << c.exceeded_channels[0] << ','
                   << c.exceeded_channels[1] << ',' << c.exceeded_channels[2] << ',' << c.maximum_normalized_error
                   << '\n';
    finish(windows);
    finish(components);
    auto marked = p.panorama;
    const auto paint = [&](std::size_t x, std::size_t y, std::array<std::uint8_t, 3> colour) {
        std::copy(colour.begin(), colour.end(), marked.pixels.begin() + std::ptrdiff_t(3 * (y * marked.width + x)));
    };
    for (const auto &w : audit.windows) {
        if (!w.exceeded_channels && w.range_channels == 7 && w.assessed_channels == 7)
            continue;
        const auto x = w.pixel % marked.width, y = w.pixel / marked.width;
        const std::array<std::uint8_t, 3> colour =
            w.exceeded_channels ? std::array<std::uint8_t, 3>{250, 35, 35} : std::array<std::uint8_t, 3>{40, 110, 250};
        for (std::size_t yy = y ? y - 1 : 0; yy <= std::min(y + 1, marked.height - 1); ++yy)
            for (std::size_t xx = x ? x - 1 : 0; xx <= std::min(x + 1, marked.width - 1); ++xx)
                paint(xx, yy, colour);
    }
    std::vector<std::size_t> order(audit.components.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        const auto &ca = audit.components[a], &cb = audit.components[b];
        return ca.windows != cb.windows ? ca.windows > cb.windows : ca.id < cb.id;
    });
    for (std::size_t i = 0; i < std::min<std::size_t>(3, order.size()); ++i) {
        const auto &c = audit.components[order[i]];
        for (std::size_t y = c.y; y < c.y + c.height; ++y)
            for (std::size_t x = c.x; x < c.x + c.width; ++x)
                if (x - c.x < 2 || c.x + c.width - 1 - x < 2 || y - c.y < 2 || c.y + c.height - 1 - y < 2)
                    paint(x, y, {255, 205, 30});
    }
    using namespace detail::raster;
    Canvas sheet(1680, 980);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "LOCAL COLOUR CONTRADICTIONS / EXPLANATION ONLY", 3, white);
    sheet.text(24, 72,
               p.radiometry.allow_render ? "RESPONSE SUPPORTED / EXCEEDED WINDOWS ARE STILL SHOWN"
                                         : "COLOUR RESPONSE REFUSED / ALL ORIGINAL WINDOW MEANS RETAINED",
               2, white);
    sheet.text(24, 144, "DIAGNOSTIC RGB / NOT A GEOMETRY CERTIFICATE", 2);
    sheet.text(864, 144, "RED / EXISTING P95 BUDGET EXCEEDED", 2);
    sheet.fit(p.panorama, 24, 178, 792, 620, true);
    sheet.fit(marked, 864, 178, 792, 620, true);
    sheet.text(24, 834, "ALL EXCEEDED POINTS SHOWN / YELLOW ENCLOSES THE 3 LARGEST MEASUREMENT GROUPS", 2);
    sheet.text(24, 866, "BLUE / ONE OR MORE CHANNELS UNUSABLE OR UNAVAILABLE / NOT ZERO ERROR", 2);
    sheet.text(24, 898,
               "OBSERVED " + std::to_string(audit.windows.size()) + " / EXCEEDED " +
                   std::to_string(audit.exceeded_windows) + " / HELD OUT " +
                   std::to_string(audit.exceeded_validation_windows) + " / GROUPS " +
                   std::to_string(audit.components.size()),
               2);
    sheet.text(24, 938,
               "ENVELOPES ARE NOT OBJECT BOUNDARIES / NO PIXELWISE PROBABILITY / NO ACCEPTANCE OR SOURCE CHANGES", 2,
               muted);
    sheet.save(root / "window-audit.png");
}
} // namespace
void write_radiometry(const std::filesystem::path &root, const PairComposition &p, const CompositionConfig &config) {
    if (!p.radiometry.observations.empty()) {
        const auto area = checked_area(p.panorama.width, p.panorama.height);
        if (area > 8'000'000 || p.panorama.pixels.size() != 3 * area)
            throw std::invalid_argument("Invalid diagnostic RGB for window audit");
    }
    std::filesystem::create_directories(root);
    const auto &r = p.radiometry;
    const radiometry::FitConfig fit_config;
    std::optional<radiometry::WindowResidualAuditSet> local_audit;
    if (!r.observations.empty()) {
        local_audit = radiometry::audit_window_residuals(p.panorama.width, p.panorama.height, r);
        write_window_audit(root, p, *local_audit);
    }
    if (p.quantization_floor) {
        write_pfm(root / "quantization-floor.pfm", *p.quantization_floor);
        RgbImage image{p.panorama.width, p.panorama.height, std::vector<std::uint8_t>(p.panorama.pixels.size())};
        for (std::size_t i = 0; i < p.quantization_floor->pixels().size(); ++i) {
            const auto value = p.quantization_floor->pixels()[i];
            const double t = std::clamp(double(value) / .05, 0., 1.);
            const std::array<double, 3> colour = value < 0
                                                     ? std::array<double, 3>{70, 75, 85}
                                                     : std::array<double, 3>{30 + 220 * t, 150 - 60 * t, 240 - 200 * t};
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * i + c] = static_cast<std::uint8_t>(std::lround(colour[c]));
        }
        write_rgb_png(root / "quantization-floor.png", image);
    }
    std::ofstream maps(root / "maps.csv");
    maps << std::setprecision(17)
         << "source_gain_r,source_gain_g,source_gain_b,source_bias_r,source_bias_g,source_bias_b,"
            "target_gain_r,target_gain_g,target_gain_b,target_bias_r,target_bias_g,target_bias_b\n";
    bool first = true;
    for (const auto &values : {p.gain, p.bias, p.target_gain, p.target_bias})
        for (const auto value : values) {
            maps << (first ? "" : ",") << value;
            first = false;
        }
    maps << '\n';
    finish(maps);
    std::ofstream observations(root / "observations.csv");
    observations << std::setprecision(17)
                 << "channel,pixel,canvas_x,canvas_y,validation,source,target,source_error,target_error\n";
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < r.observations.size(); ++i) {
            const auto &s = r.observations[i];
            observations << c << ',' << s.pixel << ',' << s.pixel % p.panorama.width << ','
                         << s.pixel / p.panorama.width << ',' << s.validation << ',' << s.source[c] << ','
                         << s.target[c] << ',' << r.channels[c].source_residuals.at(i) << ','
                         << r.channels[c].target_residuals.at(i) << '\n';
        }
    finish(observations);
    std::ofstream eligibility(root / "observation-eligibility.csv");
    eligibility << "channel,row,pixel,eligible\n";
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < r.observations.size(); ++i) {
            const auto &s = r.observations[i];
            if (s.valid_channels > 7)
                throw std::invalid_argument("Invalid native channel eligibility mask");
            eligibility << c << ',' << i << ',' << s.pixel << ',' << bool(s.valid_channels & (1U << c)) << '\n';
        }
    finish(eligibility);
    std::ofstream shape(root / "observation-shape.csv"), all_mean(root / "all-mean-residuals.csv");
    shape << std::setprecision(17) << "channel,row,pixel,range_eligible,shape_correlation,eligible\n";
    all_mean << std::setprecision(17)
             << "channel,row,pixel,validation,eligible,source,target,model_source_error,model_target_error\n";
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < r.observations.size(); ++i) {
            const auto &s = r.observations[i];
            const auto &fit = r.channels[c];
            shape << c << ',' << i << ',' << s.pixel << ',' << bool(s.range_channels & (1U << c)) << ','
                  << s.shape_correlation[c] << ',' << bool(s.valid_channels & (1U << c)) << '\n';
            const bool available = fit.candidate_available && fit.proposed_gain > 0;
            const auto error =
                available ? std::abs(fit.proposed_gain * s.source[c] + fit.proposed_bias - s.target[c]) : -1;
            all_mean << c << ',' << i << ',' << s.pixel << ',' << s.validation << ','
                     << bool(s.valid_channels & (1U << c)) << ',' << s.source[c] << ',' << s.target[c] << ','
                     << (available ? error / fit.proposed_gain : -1) << ',' << error << '\n';
        }
    finish(shape);
    finish(all_mean);
    std::ofstream raw(root / "raw-paired-observations.csv"), all_raw(root / "all-raw-centres.csv"),
        attempts(root / "sampling-attempts.csv");
    raw << std::setprecision(17)
        << "channel,pixel,canvas_x,canvas_y,validation,source,target,source_error,target_error\n";
    all_raw
        << std::setprecision(17)
        << "channel,pixel,canvas_x,canvas_y,validation,source,target,mean_model_source_error,mean_model_target_error\n";
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < r.raw_observations.size(); ++i) {
            const auto &s = r.raw_observations[i];
            raw << c << ',' << s.pixel << ',' << s.pixel % p.panorama.width << ',' << s.pixel / p.panorama.width << ','
                << s.validation << ',' << s.source[c] << ',' << s.target[c] << ','
                << r.raw_channels[c].source_residuals.at(i) << ',' << r.raw_channels[c].target_residuals.at(i) << '\n';
        }
        for (const auto &s : r.all_raw_observations) {
            const auto &fit = r.channels[c];
            const bool available = fit.candidate_available && fit.proposed_gain > 0;
            const double error =
                available ? std::abs(fit.proposed_gain * s.source[c] + fit.proposed_bias - s.target[c]) : -1;
            all_raw << c << ',' << s.pixel << ',' << s.pixel % p.panorama.width << ',' << s.pixel / p.panorama.width
                    << ',' << s.validation << ',' << s.source[c] << ',' << s.target[c] << ','
                    << (available ? error / fit.proposed_gain : -1) << ',' << error << '\n';
        }
    }
    attempts << "pixel,canvas_x,canvas_y,validation,status\n";
    for (const auto &s : r.sampling_attempts)
        attempts << s.pixel << ',' << s.pixel % p.panorama.width << ',' << s.pixel / p.panorama.width << ','
                 << s.validation << ',' << s.status << '\n';
    finish(raw);
    finish(all_raw);
    finish(attempts);
    std::ofstream json(root / "metrics.json");
    json
        << std::setprecision(17)
        << "{\"format_version\":2,\"implementation\":\"own C++ affine fit and raw-quality reference choice\","
           "\"examined\":"
        << (r.examined ? "true" : "false") << ",\"allow_render\":" << (r.allow_render ? "true" : "false")
        << ",\"status\":\"" << r.status << "\",\"reference\":\"" << r.reference << "\",\"grid_step\":" << r.grid_step
        << ",\"observations\":" << r.observations.size() << ",\"observation_radius\":" << r.observation_radius
        << ",\"clipping_policy\":\"" << r.clipping_policy << '"'
        << ",\"local_shape_checked\":" << (r.local_shape_checked ? "true" : "false")
        << ",\"local_shape_minimum_correlation\":0.97,\"local_shape_minimum_variance\":0.00001"
        << ",\"local_shape_filter_precedes_response_fit\":true,\"shape_filter_uses_response_parameters\":false"
        << ",\"local_shape_filters_training_only\":true,\"all_range_eligible_validation_retained\":true"
        << ",\"all_observed_mean_residuals_written\":true"
        << ",\"local_window_audit\":{\"available\":" << (local_audit ? "true" : "false")
        << ",\"changes_acceptance\":false,\"changes_calibration_or_source_selection\":false,"
           "\"uses_original_range_eligibility_not_training_shape_mask\":true,\"uses_existing_channel_p95_limits\":true,"
           "\"dense_object_or_pixel_segmentation\":false,\"pixelwise_probability\":false,"
           "\"unavailable_normalized_error\":-1,\"maximum_neighbour_grid_steps\":2,\"components\":"
        << (local_audit ? local_audit->components.size() : 0)
        << ",\"exceeded_windows\":" << (local_audit ? local_audit->exceeded_windows : 0)
        << ",\"exceeded_training_windows\":" << (local_audit ? local_audit->exceeded_training_windows : 0)
        << ",\"exceeded_validation_windows\":" << (local_audit ? local_audit->exceeded_validation_windows : 0)
        << ",\"assessed_channels\":" << (local_audit ? local_audit->assessed_channels : 0)
        << ",\"unavailable_range_eligible_channels\":" << (local_audit ? local_audit->unavailable_channels : 0)
        << ",\"observed_windows\":" << (local_audit ? local_audit->windows.size() : 0)
        << ",\"original_range_eligible_channels\":" << (local_audit ? local_audit->range_eligible_channels : 0) << '}'
        << ",\"all_geometry_complete_means_retained\":true,\"unusable_channel_residual\":-1"
        << ",\"observation_kind\":\""
        << (r.observation_radius ? "native_window_means_with_explicit_channel_eligibility" : "linear_pixel_samples")
        << "\""
        << ",\"paired_raw_observations\":" << r.raw_observations.size()
        << ",\"all_raw_centres\":" << r.all_raw_observations.size()
        << ",\"sampling_attempts\":" << r.sampling_attempts.size()
        << ",\"photometry_is_not_native_registration_validation\":true"
        << ",\"source_quantization_floor\":" << r.source_quantization_floor
        << ",\"target_quantization_floor\":" << r.target_quantization_floor
        << ",\"introduced_source_clipping\":" << p.introduced_source_clipping
        << ",\"introduced_target_clipping\":" << p.introduced_target_clipping
        << ",\"quantization_map_available\":" << (p.quantization_floor ? "true" : "false")
        << ",\"quantization_propagated\":" << (r.quantization_propagated ? "true" : "false")
        << ",\"amplified_quantization_pixels\":" << p.amplified_quantization_pixels
        << ",\"quantization_warning_threshold\":0.02,\"unobserved_floor_value\":-1"
        << ",\"quantization_floor_is_measured_white_noise\":false,\"configuration\":{\"minimum_training\":"
        << fit_config.minimum_training << ",\"minimum_validation\":" << fit_config.minimum_validation
        << ",\"iterations\":" << fit_config.iterations << ",\"maximum_gain\":" << fit_config.maximum_gain
        << ",\"minimum_validation_correlation\":" << fit_config.minimum_correlation
        << ",\"native_radius\":" << config.quality.radius << ",\"native_noise_block\":" << config.quality.noise_block
        << ",\"native_sigma\":" << config.quality.smoothing_sigma
        << ",\"minimum_native_structure\":" << config.quality.minimum_structure
        << ",\"maximum_observations\":64000,\"holdout_cell\":32,\"holdout_modulus\":4,"
           "\"minimum_reference_measurements\":32,\"maximum_reference_median_clipping\":0.25,"
           "\"minimum_reference_signal_to_noise\":1,\"dominance_snr_ratio\":1.5,\"dominance_structure_ratio\":2,"
           "\"strong_dominance_snr_ratio\":2,\"minimum_similar_structure_ratio\":0.8,"
           "\"bounded_gain_relative_margin\":0.02,\"bounded_bias_absolute_margin\":0.005},\"raw_quality\":[";
    for (std::size_t i = 0; i < 2; ++i) {
        const auto &q = r.raw_quality[i];
        json << (i ? "," : "") << "{\"measured\":" << q.measured << ",\"structure\":" << q.structure
             << ",\"signal_to_noise\":" << q.signal_to_noise << ",\"clipped_fraction\":" << q.clipped_fraction << '}';
    }
    json << "],\"channels\":[";
    for (std::size_t i = 0; i < 3; ++i) {
        const auto &f = r.channels[i];
        json << (i ? "," : "") << "{\"supported\":" << (f.supported ? "true" : "false") << ",\"reason\":\"" << f.reason
             << "\",\"fitted_source_to_target\":" << (f.fitted_source_to_target ? "true" : "false")
             << ",\"candidate_available\":" << (f.candidate_available ? "true" : "false") << ",\"proposed_gain\":";
        if (f.candidate_available)
            json << f.proposed_gain;
        else
            json << "null";
        json << ",\"proposed_bias\":";
        if (f.candidate_available)
            json << f.proposed_bias;
        else
            json << "null";
        json << ",\"relation_gain\":" << f.gain << ",\"relation_bias\":" << f.bias << ",\"training\":" << f.training
             << ",\"validation\":" << f.validation << ",\"source_range\":" << f.source_range
             << ",\"target_range\":" << f.target_range << ",\"validation_correlation\":" << f.validation_correlation
             << ",\"source_quantization_sigma\":" << f.source_quantization_sigma
             << ",\"target_quantization_sigma\":" << f.target_quantization_sigma
             << ",\"validation_median_source\":" << f.validation_median_source
             << ",\"validation_p95_source\":" << f.validation_p95_source
             << ",\"validation_median_target\":" << f.validation_median_target
             << ",\"validation_p95_target\":" << f.validation_p95_target
             << ",\"training_residual_scale\":" << f.training_residual_scale
             << ",\"validation_median_limit\":" << f.validation_median_limit
             << ",\"validation_p95_limit\":" << f.validation_p95_limit << '}';
    }
    json << "],\"raw_paired_channels\":[";
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &f = r.raw_channels[c];
        json << (c ? "," : "") << "{\"supported\":" << (f.supported ? "true" : "false") << ",\"reason\":\"" << f.reason
             << "\",\"validation_correlation\":" << f.validation_correlation
             << ",\"validation_median_source\":" << f.validation_median_source
             << ",\"validation_p95_source\":" << f.validation_p95_source
             << ",\"validation_median_target\":" << f.validation_median_target
             << ",\"validation_p95_target\":" << f.validation_p95_target << '}';
    }
    json << "],\"notes\":\"Both linear-RGB mappings are explicit in maps.csv; photometric.csv retains its source-only "
            "meaning. Nominal quantization floors propagate through gains and do not replace measured noise maps. "
            "All held-out residuals are unweighted. An allowed render is not a calibrated probability of quality. "
            "A non-examined ordinary path is not expanded-model validation. Patch-mean attempts stay inside "
            "target-anchored 32px validation cells; incomplete or clipped windows remain explicitly unavailable. "
            "Paired raw samples use identical selected centres; all raw common centres are also retained. This is "
            "conditional same-image evidence, not independent scene calibration. Raw full-resolution conflicts remain "
            "separate seam gates. Quantization map: blue lower proxy, "
            "orange higher, grey unobserved; scale 0..0.05 linear. This proxy is not a confidence interval.\"}\n";
    finish(json);
}
} // namespace panorama
