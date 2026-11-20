#include "panorama/rotation_camera_io.hpp"
#include "panorama/rotation_camera_selection_io.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace panorama {
namespace {
bool same_cameras(std::span<const RotationCamera> a, std::span<const RotationCamera> b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto &x = a[i].intrinsics(), &y = b[i].intrinsics();
        if (x.width != y.width || x.height != y.height || x.fx != y.fx || x.fy != y.fy || x.cx != y.cx ||
            x.cy != y.cy || a[i].camera_to_world() != b[i].camera_to_world() ||
            a[i].division_coefficient() != b[i].division_coefficient())
            return false;
    }
    return true;
}
void frozen_geometry_picture(const std::filesystem::path &path, std::span<const RgbImage> images,
                             const RotationCameraImageReview &r) {
    if (!r.bundle_adopted || !r.bundle_guard || !r.bundle_baseline_native || r.bundle_guard->points.empty())
        return;
    using namespace detail::raster;
    Canvas sheet(1680, 1040);
    const Colour old_colour{160, 75, 65}, new_colour{30, 150, 80}, target_colour{35, 90, 210};
    const auto number = [](double v) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(3) << v;
        return out.str();
    };
    sheet.text(20, 18, "CAMERA BUNDLE / ALL FROZEN TARGETS / SAME ORIGINAL RGB", 2);
    sheet.text(20, 55, "BEFORE RED / AFTER GREEN / P95 IN ORIGINAL PIXELS / NO TARGET RESELECTION", 1);
    const auto &guard = *r.bundle_guard;
    double maximum = r.native.configuration.maximum_p95_drift;
    for (const auto &p : guard.pairs)
        maximum = std::max({maximum, p.p95_before, p.p95_after});
    maximum *= 1.15;
    const auto y_at = [&](double value) { return std::size_t(std::lround(350 - 260 * value / maximum)); };
    const auto limit = y_at(r.native.configuration.maximum_p95_drift);
    sheet.rectangle(20, limit, 1640, 2, {220, 175, 50});
    sheet.text(24, limit > 14 ? limit - 14 : 0,
               "UNCHANGED NATIVE P95 LIMIT " + number(r.native.configuration.maximum_p95_drift), 1);
    for (std::size_t i = 0; i < guard.pairs.size(); ++i) {
        const auto &p = guard.pairs[i];
        const auto left = 20 + i * 1640 / guard.pairs.size(),
                   right = 20 + (i + 1) * 1640 / guard.pairs.size();
        if (!p.points) {
            sheet.rectangle(left + 2, 343, std::max<std::size_t>(1, right - left - 4), 7, {130, 130, 130});
            continue;
        }
        const auto width = std::max<std::size_t>(1, (right - left - 8) / 2);
        sheet.rectangle(left + 2, y_at(p.p95_before), width, 350 - y_at(p.p95_before), old_colour);
        sheet.rectangle(left + 4 + width, y_at(p.p95_after), width, 350 - y_at(p.p95_after), new_colour);
        if (guard.pairs.size() <= 20)
            sheet.text(left + 3, 361, "PAIR " + std::to_string(i), 1);
    }
    sheet.text(20, 397,
               "FROZEN TARGETS " + std::to_string(guard.points.size()) +
                   " / RE-SEARCH MATCHES NOT CONFIRMED " + std::to_string(guard.missing_matches) +
                   " / ALL AUDIT ROWS RETAINED IN CSV",
               1);
    const auto worst =
        std::max_element(guard.points.begin(), guard.points.end(),
                         [](const auto &a, const auto &b) { return a.error_before < b.error_before; });
    const auto &o = r.bundle_baseline_native->observations[worst->observation];
    const auto &image = images[o.target];
    const long long x0 = static_cast<long long>(std::floor(o.matched.x)) - 30,
                    y0 = static_cast<long long>(std::floor(o.matched.y)) - 30;
    RgbImage crop{61, 61, std::vector<std::uint8_t>(61 * 61 * 3)};
    for (unsigned y = 0; y < 61; ++y)
        for (unsigned x = 0; x < 61; ++x) {
            const auto xx = x0 + x, yy = y0 + y;
            for (unsigned c = 0; c < 3; ++c)
                crop.pixels[3 * (y * 61 + x) + c] =
                    xx >= 0 && yy >= 0 && std::size_t(xx) < image.width && std::size_t(yy) < image.height
                        ? image.pixels[3 * (std::size_t(yy) * image.width + std::size_t(xx)) + c]
                        : ((x / 4 + y / 4) % 2 ? 210 : 175);
        }
    const auto selected = selected_rotation_cameras(r);
    const auto predicted = [&](std::span<const RotationCamera> cameras) {
        const auto ray = cameras[o.source].original_direction(o.source_point);
        return ray ? cameras[o.target].original_coordinate(*ray) : std::nullopt;
    };
    const auto before = predicted(r.model.cameras), after = predicted(selected);
    const auto line = [&](int ax, int ay, int bx, int by, Colour colour) {
        const auto steps = std::max(std::abs(bx - ax), std::abs(by - ay));
        if (steps > 4096)
            throw std::length_error("Frozen camera diagnostic line exceeds drawing budget");
        for (int i = 0; i <= steps; ++i) {
            const auto x = steps ? ax + (bx - ax) * i / steps : ax,
                       y = steps ? ay + (by - ay) * i / steps : ay;
            if (x >= 0 && y >= 0 && x < int(sheet.image.width) && y < int(sheet.image.height))
                for (unsigned c = 0; c < 3; ++c)
                    sheet.image.pixels[3 * (std::size_t(y) * sheet.image.width + std::size_t(x)) + c] =
                        colour[c];
        }
    };
    const auto draw = [&](std::size_t left, std::optional<Point2d> p, Colour colour) {
        sheet.fit(crop, left, 460, 480, 480, true);
        const auto display = [&](Point2d q) {
            return std::pair{int(std::lround(left + (q.x - x0 + .5) * 480 / 61 - .5)),
                             int(std::lround(460 + (q.y - y0 + .5) * 480 / 61 - .5))};
        };
        const auto [tx, ty] = display(o.matched);
        line(tx - 5, ty, tx + 5, ty, target_colour);
        line(tx, ty - 5, tx, ty + 5, target_colour);
        if (p) {
            const auto [px, py] = display(*p);
            line(tx, ty, px, py, colour);
            line(px - 3, py - 3, px + 3, py + 3, colour);
            line(px - 3, py + 3, px + 3, py - 3, colour);
        }
    };
    sheet.text(20, 435, "LARGEST BASELINE ERROR / BEFORE", 1);
    sheet.text(580, 435, "SAME MEASURED TARGET / AFTER", 1);
    draw(20, before, old_colour);
    draw(580, after, new_colour);
    if (!before)
        sheet.text(24, 945, "INITIAL CAMERA CANNOT OBSERVE THIS TARGET", 1);
    sheet.text(1120, 485, "FROZEN OBSERVATION " + std::to_string(worst->observation), 1);
    sheet.text(1120, 515, "SOURCE F" + std::to_string(o.source) + " -> F" + std::to_string(o.target), 1);
    sheet.text(1120, 555, "BEFORE ERROR " + number(worst->error_before) + " PX", 1);
    sheet.text(1120, 585, "AFTER ERROR  " + number(worst->error_after) + " PX", 1);
    sheet.text(1120, 635, "BLUE: BASELINE MEASURED TARGET", 1);
    sheet.text(1120, 665, "CROSS: PREDICTED SOURCE POSITION", 1);
    sheet.text(1120, 705, "CROP CHOSEN BY BEFORE ERROR", 1);
    sheet.text(20, 975,
               "GEOMETRY IS TESTED AGAINST EVERY OLD TARGET, INCLUDING THE UNCONFIRMED RE-SEARCH POINTS.", 1);
    sheet.text(20, 1007,
               "THIS IS CAMERA REGISTRATION DIAGNOSTICS / NO COLOUR, SEAM, CONTINUOUS SPHERE OR PUBLICATION "
               "CERTIFICATE",
               1);
    sheet.save(path);
}
void initialization_picture(const std::filesystem::path &path, std::span<const RgbImage> images,
                            const RotationCameraImageReview &review, const NativeImageGeometryAudit &audit) {
    if (!review.initialization)
        return;
    using namespace detail::raster;
    Canvas sheet(1680, 1140);
    const auto &init = *review.initialization;
    const auto number = [](double value) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(3) << value;
        return out.str();
    };
    sheet.text(20, 20, "PHYSICAL CAMERA INITIALIZATION / SAME RGB MATCH POOL", 2);
    sheet.text(20, 55,
               "ALL TRAINING STARTS / COST LOG(1+C) / BEFORE RED / AFTER BLUE / "
               "WINNER MARKED",
               1);
    double maximum = 1;
    for (const auto &s : init.starts)
        maximum = std::max(
            {maximum, std::log1p(std::max(0., s.initial_cost)), std::log1p(std::max(0., s.final_cost))});
    for (std::size_t i = 0; i < init.starts.size(); ++i) {
        const auto &s = init.starts[i];
        const auto x = 20 + i * 1640 / init.starts.size(), width = 1640 / init.starts.size();
        const auto bar = [&](double cost, std::size_t offset, Colour colour) {
            if (cost < 0 || !std::isfinite(cost))
                return;
            const auto h = std::size_t(180 * std::log1p(cost) / maximum);
            sheet.rectangle(x + offset, 280 - h, std::max<std::size_t>(1, width / 3), h, colour);
        };
        bar(s.initial_cost, 2, {170, 75, 65});
        bar(s.final_cost, width / 3 + 4, blue);
        if (init.selected && *init.selected == i)
            sheet.rectangle(x + 2, 282, std::max<std::size_t>(1, width - 6), 4, {30, 150, 80});
        sheet.text(x + 2, 290, "S" + std::to_string(i), 1);
        if (init.starts.size() <= 8) {
            sheet.text(x + 2, 313, number(s.final_cost), 1);
            sheet.text(x + 2, 335, s.qualified ? "NUMERICALLY FINISHED" : "UNQUALIFIED", 1);
        }
    }
    const auto required = std::count_if(audit.pairs.begin(), audit.pairs.end(),
                                        [](const auto &p) { return p.required; }),
               supported = std::count_if(audit.pairs.begin(), audit.pairs.end(),
                                         [](const auto &p) { return p.required && p.supported; });
    sheet.text(20, 375,
               "PROPOSED CAMERA / REQUIRED RGB LINKS " + std::to_string(supported) + " / " +
                   std::to_string(required) + " / NATIVE P95 LIMIT " +
                   number(audit.configuration.maximum_p95_drift) + " PX",
               2);
    sheet.text(20, 415, "FIT COST IS NOT IMAGE VALIDATION / MODEL PUBLICATION REMAINS FORBIDDEN", 1);
    const NativeGeometryObservation *worst = nullptr;
    for (const auto &o : audit.observations)
        if (o.match_valid && audit.pairs.at(o.pair).required &&
            (!worst || o.symmetric_drift > worst->symmetric_drift))
            worst = &o;
    if (worst && audit.source_cameras.size() == images.size()) {
        RgbImage source{61, 61, std::vector<std::uint8_t>(61 * 61 * 3, 100)}, target = source;
        const auto pixel = [](const RgbImage &image, Point2d p, std::uint8_t *out) {
            const auto x = std::llround(p.x), y = std::llround(p.y);
            if (x < 0 || y < 0 || x >= (long long)image.width || y >= (long long)image.height)
                return;
            for (unsigned c = 0; c < 3; ++c)
                out[c] = image.pixels[3 * (std::size_t(y) * image.width + std::size_t(x)) + c];
        };
        for (unsigned y = 0; y < 61; ++y)
            for (unsigned x = 0; x < 61; ++x) {
                const Point2d p{std::round(worst->source_point.x) + double(x) - 30,
                                std::round(worst->source_point.y) + double(y) - 30};
                pixel(images[worst->source], p, &source.pixels[3 * (y * 61 + x)]);
                const auto ray = audit.source_cameras[worst->source].original_direction(p);
                const auto q =
                    ray ? audit.source_cameras[worst->target].original_coordinate(*ray) : std::nullopt;
                if (q)
                    pixel(images[worst->target], *q, &target.pixels[3 * (y * 61 + x)]);
            }
        auto checker = source;
        for (unsigned y = 0; y < 61; ++y)
            for (unsigned x = 0; x < 61; ++x)
                if ((x / 8 + y / 8) % 2)
                    for (unsigned c = 0; c < 3; ++c)
                        checker.pixels[3 * (y * 61 + x) + c] = target.pixels[3 * (y * 61 + x) + c];
        sheet.text(20, 460, "SOURCE ORIGINAL", 2);
        sheet.text(580, 460, "TARGET VIA CAMERA RAYS", 2);
        sheet.text(1140, 460, "RAW CHECKER", 2);
        sheet.fit(source, 20, 500, 500, 500, true);
        sheet.fit(target, 580, 500, 500, 500, true);
        sheet.fit(checker, 1140, 500, 500, 500, true);
        sheet.text(20, 1030,
                   "MAX MEASURED REQUIRED-LINK DRIFT / F" + std::to_string(worst->source) + " -> F" +
                       std::to_string(worst->target) + " / " + number(worst->symmetric_drift) + " NATIVE PX",
                   2);
        sheet.text(20, 1070,
                   "61 X 61 ORIGINAL PIXELS / NEAREST DISPLAY ONLY / NO MEASURED "
                   "SHIFT APPLIED",
                   1);
        sheet.text(20, 1100,
                   "CROP IS A DIAGNOSTIC MEASUREMENT, NOT GROUND TRUTH / ALL "
                   "ATTEMPTS RETAINED IN CSV",
                   1);
    }
    sheet.save(path);
}
} // namespace
RotationRayPreview render_rotation_camera_rays(std::span<const RgbImage> images,
                                               std::span<const RotationCamera> cameras, std::size_t width,
                                               std::size_t height) {
    if (images.size() != cameras.size() || cameras.empty() || cameras.size() > 15)
        throw std::invalid_argument("Camera ray source slots differ");
    std::vector<std::uint64_t> keys;
    std::size_t total = 0;
    for (std::size_t f = 0; f < images.size(); ++f) {
        const auto &im = images[f];
        const auto &k = cameras[f].intrinsics();
        const auto area = checked_area(im.width, im.height);
        if (im.width != k.width || im.height != k.height || area > maximum_original_image_pixels ||
            area > maximum_original_series_pixels - total ||
            im.pixels.size() != 3 * area)
            throw std::invalid_argument("Camera ray RGB shape or budget differs");
        total += area;
        keys.push_back(rgb8_fingerprint(im));
    }
    auto map = sample_spherical_ray_coverage(cameras, width, height);
    RgbImage preview{map.width, map.height, std::vector<std::uint8_t>(3 * map.width * map.height)},
        coverage = preview, checker = preview, slots = preview;
    std::array<double, 256> lut{};
    for (unsigned i = 0; i < 256; ++i)
        lut[i] = srgb_to_linear(i / 255.);
    for (std::size_t p = 0; p < map.source_mask.size(); ++p) {
        const auto ray =
            equirectangular_direction({double(p % map.width), double(p / map.width)}, map.width, map.height);
        std::size_t owner = images.size();
        double best = std::numeric_limits<double>::infinity();
        Point2d native{};
        for (std::size_t f = 0; f < images.size(); ++f)
            if (map.source_mask[p] & (1U << f)) {
                const auto q = cameras[f].original_coordinate(ray);
                if (!q)
                    throw std::logic_error("Camera coverage and colour lookup disagree");
                const auto &k = cameras[f].intrinsics();
                const auto distance = std::pow((q->x - k.cx) / k.fx, 2) + std::pow((q->y - k.cy) / k.fy, 2);
                if (!std::isfinite(distance))
                    throw std::runtime_error("Nonfinite camera preview source distance");
                if (distance < best || (distance == best && keys[f] < keys[owner])) {
                    best = distance;
                    owner = f;
                    native = *q;
                }
            }
        if (owner < images.size()) {
            const auto rgb = reconstruct_native_border(images[owner], native.x, native.y, lut,
                                                       NativeBorderReconstruction::constant_edge)
                                 .linear_rgb;
            for (unsigned c = 0; c < 3; ++c) {
                preview.pixels[3 * p + c] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(rgb[c], 0., 1.))));
                coverage.pixels[3 * p + c] = 255;
                slots.pixels[3 * p + c] = std::uint8_t(owner + 1);
            }
        }
        for (unsigned c = 0; c < 3; ++c)
            checker.pixels[3 * p + c] = map.source_mask[p]
                                            ? preview.pixels[3 * p + c]
                                            : (((p % map.width) / 12 + (p / map.width) / 12) % 2 ? 215 : 175);
    }
    return {std::move(map), std::move(preview), std::move(coverage), std::move(checker), std::move(slots)};
}
void write_rotation_camera_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                  const RotationCameraImageReview &r) {
    namespace fs = std::filesystem;
    const bool fresh = r.kind == RotationCameraReviewKind::new_physical_hypothesis;
    const bool no_selected_family = fresh && r.model_selection && !r.model_selection->available;
    if ((!fresh && r.kind != RotationCameraReviewKind::initializer_refinement) ||
        fresh != (bool(r.initialization) || no_selected_family) ||
        (!fresh && (r.hypothesis_visibility || r.model_selection)) ||
        (no_selected_family && (r.initialization || r.model.available)) ||
        (fresh &&
         (r.bundle_adopted || r.bundle_guard || r.bundle_visibility || r.bundle_baseline_native ||
          r.bundle_proposal_native || (r.model.available && (!r.bundle || !r.hypothesis_visibility)) ||
          (!r.model.available && r.hypothesis_visibility))))
        throw std::invalid_argument("Camera review mixed new-hypothesis and refinement evidence");
    if (images.size() < 2 || images.size() > 15 ||
        (!r.model.original_poses.empty() && r.model.original_poses.size() != images.size()) ||
        (fs::exists(output) && (!fs::is_directory(output) || !fs::is_empty(output))))
        throw std::invalid_argument("Camera review needs a new output and bound source slots");
    if (r.image_supported && (!r.completed || !r.model.available ||
                              (!fresh && !r.model.rotation_compatible && !r.bundle_adopted) ||
                              !r.native.image_alignment_supported || r.eligible_not_visible))
        throw std::invalid_argument("Inconsistent camera image-support decision");
    if (!r.model.available && (r.bundle || r.bundle_adopted || r.bundle_guard || r.bundle_visibility ||
                               r.bundle_baseline_native || r.bundle_proposal_native))
        throw std::invalid_argument("Camera bundle has no bound initializer");
    if (r.model_selection) {
        const auto &selection = *r.model_selection;
        if (!selection.completed || selection.frames.size() != images.size())
            throw std::invalid_argument("Camera family selection source slots changed");
        for (std::size_t f = 0; f < images.size(); ++f)
            if (selection.frames[f].width != images[f].width ||
                selection.frames[f].height != images[f].height)
                throw std::invalid_argument("Camera family selection sensor changed");
        const auto replay = select_rotation_camera_family(
            selection.frames, selection.matches, selection.reference, selection.configuration,
            selection.camera_configuration, selection.bundle_configuration);
        if (rotation_camera_selection_fingerprint(replay) != rotation_camera_selection_fingerprint(selection))
            throw std::invalid_argument("Camera family selection changed after out-of-fit validation");
        if (selection.available) {
            if (!r.initialization || !selection.selected ||
                r.initialization->reference != selection.reference ||
                r.initialization->matches.size() != selection.matches.size())
                throw std::invalid_argument("Selected camera family lost its full fitting pool");
            auto expected = selection.bundle_configuration;
            expected.refine_division_lenses = *selection.selected == RotationCameraFamily::division;
            expected.shared_division_coefficient &= expected.refine_division_lenses;
            if (r.initialization->bundle_configuration != expected ||
                r.initialization->camera_configuration != selection.camera_configuration)
                throw std::invalid_argument("Final camera fit used an unselected family");
            for (std::size_t i = 0; i < selection.matches.size(); ++i) {
                const auto &a = selection.matches[i], &b = r.initialization->matches[i];
                if (a.source != b.source || a.target != b.target || a.points.left.x != b.points.left.x ||
                    a.points.left.y != b.points.left.y || a.points.right.x != b.points.right.x ||
                    a.points.right.y != b.points.right.y || a.weight != b.weight)
                    throw std::invalid_argument("Final selected camera fit changed a fitting observation");
            }
        }
    }
    if (r.initialization) {
        const auto &init = *r.initialization;
        std::vector<SeriesFrame> frames;
        for (const auto &image : images)
            frames.push_back({image.width, image.height});
        if (init.frames.size() != frames.size())
            throw std::invalid_argument("Camera initialization source slots changed");
        for (std::size_t i = 0; i < frames.size(); ++i)
            if (frames[i].width != init.frames[i].width || frames[i].height != init.frames[i].height)
                throw std::invalid_argument("Camera initialization sensor changed");
        const auto replay = initialize_rotation_cameras(frames, init.seeds, init.matches, init.reference,
                                                        init.camera_configuration, init.bundle_configuration);
        if (replay.selected != init.selected || replay.qualified != init.qualified ||
            replay.starts != init.starts || (r.image_supported && !init.qualified))
            throw std::invalid_argument("Camera initialization training selection changed");
        if (init.selected) {
            if (r.model.original_poses != init.seeds.at(*init.selected) ||
                r.model.reference != init.reference || !r.bundle ||
                r.model.configuration != init.camera_configuration ||
                r.bundle->configuration != init.bundle_configuration ||
                r.bundle->matches.size() != init.matches.size())
                throw std::invalid_argument("Native camera review changed the training-selected seed");
            for (std::size_t i = 0; i < init.matches.size(); ++i) {
                const auto &a = init.matches[i], &b = r.bundle->matches[i];
                if (a.source != b.source || a.target != b.target || a.weight != b.weight ||
                    a.points.left.x != b.points.left.x || a.points.left.y != b.points.left.y ||
                    a.points.right.x != b.points.right.x || a.points.right.y != b.points.right.y)
                    throw std::invalid_argument("Native camera review changed the frozen training pool");
            }
            const auto &start = init.starts.at(*init.selected);
            if (r.bundle->final_cost != start.final_cost || r.bundle->status != start.status)
                throw std::invalid_argument("Camera review fit differs from training-selected fit");
        } else if (r.model.available)
            throw std::invalid_argument("Native camera review has no selected initializer");
    }
    const auto selected = selected_rotation_cameras(r);
    const auto selected_poses = selected_rotation_camera_poses(r);
    if (r.model.available) {
        if (r.model.original_poses.size() != images.size() || r.model.cameras.size() != images.size() ||
            r.model.camera_poses.size() != images.size() || r.model.frames.size() != images.size() ||
            r.native.original_fingerprints.size() != images.size() ||
            r.native.original_poses.size() != selected_poses.size() ||
            !same_cameras(r.native.source_cameras, selected) ||
            !std::equal(r.native.original_poses.begin(), r.native.original_poses.end(),
                        selected_poses.begin()) ||
            r.visibility.size() != r.native.observations.size())
            throw std::invalid_argument("Incomplete original-bound camera preview");
        std::vector<SeriesFrame> frames;
        for (const auto &im : images)
            frames.push_back({im.width, im.height});
        const auto expected = estimate_rotation_cameras(frames, r.model.original_poses, r.model.reference,
                                                        r.model.configuration);
        if (!expected.available || expected.camera_poses != r.model.camera_poses ||
            expected.rotation_compatible != r.model.rotation_compatible ||
            r.native.sampling_reference_poses != r.sampling_reference_poses)
            throw std::invalid_argument("Camera preview geometry or frozen sampling reference is stale");
        for (std::size_t i = 0; i < images.size(); ++i)
            if (images[i].width != r.model.cameras[i].intrinsics().width ||
                images[i].height != r.model.cameras[i].intrinsics().height ||
                rgb8_fingerprint(images[i]) != r.native.original_fingerprints[i] ||
                expected.cameras[i].camera_to_world() != r.model.cameras[i].camera_to_world() ||
                expected.cameras[i].intrinsics().fx != r.model.cameras[i].intrinsics().fx ||
                expected.cameras[i].intrinsics().fy != r.model.cameras[i].intrinsics().fy ||
                expected.cameras[i].intrinsics().cx != r.model.cameras[i].intrinsics().cx ||
                expected.cameras[i].intrinsics().cy != r.model.cameras[i].intrinsics().cy)
                throw std::invalid_argument("Camera preview source image changed after measurement");
        if (r.bundle) {
            const auto &fit = *r.bundle;
            if (fit.reference != r.model.reference || !same_cameras(fit.initial, r.model.cameras))
                throw std::invalid_argument("Camera bundle was fit from a different initializer");
            const auto reproduced =
                refine_rotation_cameras(fit.initial, fit.matches, fit.reference, fit.configuration);
            if (reproduced.status != fit.status || reproduced.improved_fit != fit.improved_fit ||
                reproduced.converged != fit.converged || reproduced.parameters != fit.parameters ||
                reproduced.focal_domain_limited != fit.focal_domain_limited ||
                reproduced.lens_domain_limited != fit.lens_domain_limited ||
                reproduced.numerically_stalled != fit.numerically_stalled ||
                reproduced.focal_domain_rejections != fit.focal_domain_rejections ||
                reproduced.lens_domain_rejections != fit.lens_domain_rejections ||
                reproduced.numerical_rank != fit.numerical_rank ||
                reproduced.accepted_steps != fit.accepted_steps ||
                reproduced.initial_cost != fit.initial_cost || reproduced.final_cost != fit.final_cost ||
                reproduced.proposed_poses != fit.proposed_poses ||
                !same_cameras(reproduced.proposed, fit.proposed))
                throw std::invalid_argument("Camera bundle parameters or owned observations changed");
            if (fresh) {
                const auto protection =
                    assess_rotation_hypothesis_visibility(selected, r.native, fit.matches);
                if (!r.hypothesis_visibility || protection != *r.hypothesis_visibility)
                    throw std::invalid_argument("New camera hypothesis domain or fitting visibility changed");
            } else if (fit.improved_fit) {
                if (!r.bundle_guard || !r.bundle_visibility ||
                    (r.bundle_adopted ? (!r.bundle_baseline_native || r.bundle_proposal_native)
                                      : (!r.bundle_proposal_native || r.bundle_baseline_native)))
                    throw std::invalid_argument("Camera bundle lost before/after native evidence");
                const auto &before = r.bundle_adopted ? *r.bundle_baseline_native : r.native;
                const auto &after = r.bundle_adopted ? r.native : *r.bundle_proposal_native;
                if (before.sampling_reference_poses != r.sampling_reference_poses ||
                    after.sampling_reference_poses != r.sampling_reference_poses ||
                    before.original_poses != r.model.camera_poses ||
                    after.original_poses != fit.proposed_poses ||
                    !same_cameras(before.source_cameras, r.model.cameras) ||
                    !same_cameras(after.source_cameras, fit.proposed))
                    throw std::invalid_argument("Camera bundle native poses changed");
                const auto guard = assess_native_refinement(before, after);
                const auto protection = assess_rotation_bundle_visibility(fit.proposed, before, after);
                const bool adopt = !fit.focal_domain_limited && !fit.lens_domain_limited && !fit.numerically_stalled &&
                                   after.image_alignment_supported && after.required_graph_connected &&
                                   protection.eligible_samples_coobservable &&
                                   protection.complete_source_domains &&
                                   protection.frozen_matches_coobservable &&
                                   guard.frozen_targets_nonregressing && guard.material_gain;
                if (adopt != r.bundle_adopted || guard.nonregressing != r.bundle_guard->nonregressing ||
                    protection.complete_source_domains != r.bundle_visibility->complete_source_domains ||
                    protection.frozen_matches_coobservable !=
                        r.bundle_visibility->frozen_matches_coobservable ||
                    protection.eligible_samples_coobservable !=
                        r.bundle_visibility->eligible_samples_coobservable ||
                    guard.frozen_targets_nonregressing != r.bundle_guard->frozen_targets_nonregressing ||
                    guard.material_gain != r.bundle_guard->material_gain ||
                    guard.missing_eligible != r.bundle_guard->missing_eligible ||
                    guard.missing_matches != r.bundle_guard->missing_matches ||
                    guard.regressed_pairs != r.bundle_guard->regressed_pairs ||
                    guard.newly_exceeded_frozen_points != r.bundle_guard->newly_exceeded_frozen_points)
                    throw std::invalid_argument("Camera bundle adoption or frozen native guard changed");
            } else if (r.bundle_adopted || r.bundle_guard || r.bundle_visibility ||
                       r.bundle_baseline_native || r.bundle_proposal_native)
                throw std::invalid_argument("Non-improving camera bundle acquired a new native decision");
        } else if (r.bundle_adopted || r.bundle_guard || r.bundle_visibility || r.bundle_baseline_native ||
                   r.bundle_proposal_native)
            throw std::invalid_argument("Camera bundle decision has no fitting provenance");
        std::size_t invisible = 0, matched_invisible = 0, behind = 0, matched_behind = 0;
        for (std::size_t i = 0; i < r.native.observations.size(); ++i) {
            const auto &o = r.native.observations[i];
            if (o.source >= images.size() || o.target >= images.size() || r.visibility[i].observation != i)
                throw std::invalid_argument("Camera visibility lost an original observation");
            const auto ray = selected[o.source].original_direction(o.source_point);
            const auto axis = selected[o.target].optical_axis();
            const bool front = ray && (ray->x * axis.x + ray->y * axis.y + ray->z * axis.z) > 0;
            const bool visible = ray && selected[o.target].original_coordinate(*ray).has_value();
            if (visible != r.visibility[i].physically_visible || front != r.visibility[i].positive_depth)
                throw std::invalid_argument("Stale camera visibility decision");
            if (o.eligible && !front) {
                ++behind;
                matched_behind += o.match_valid;
            }
            if (o.eligible && !visible) {
                ++invisible;
                matched_invisible += o.match_valid;
            }
        }
        const bool qualified_family =
            fresh ? r.initialization && r.initialization->qualified && r.bundle && r.bundle->converged &&
                        !r.bundle->focal_domain_limited && !r.bundle->lens_domain_limited &&
                        !r.bundle->numerically_stalled && r.bundle->parameters &&
                        r.bundle->numerical_rank == r.bundle->parameters && r.hypothesis_visibility &&
                        r.hypothesis_visibility->complete_source_domains &&
                        r.hypothesis_visibility->eligible_samples_coobservable &&
                        r.hypothesis_visibility->fitting_observations_positive_depth
                  : r.model.rotation_compatible || r.bundle_adopted;
        if (invisible != r.eligible_not_visible || matched_invisible != r.matched_not_visible ||
            behind != r.eligible_behind_camera || matched_behind != r.matched_behind_camera ||
            r.image_supported !=
                (qualified_family && r.native.processing_completed && r.native.image_alignment_supported &&
                 r.native.required_graph_connected && !invisible))
            throw std::invalid_argument("Camera review changed physical visibility or acceptance");
    }
    fs::create_directories(output);
    if (r.model_selection)
        write_rotation_camera_selection(output / "model-selection", *r.model_selection);
    const auto finish = [](std::ofstream &s) {
        s.flush();
        if (!s)
            throw std::runtime_error("Cannot write camera evidence");
    };
    if (r.initialization) {
        fs::create_directories(output / "initialization");
        const auto &init = *r.initialization;
        std::ofstream context(output / "initialization/context.csv");
        context << "reference,frames,starts\n"
                << init.reference << ',' << init.frames.size() << ',' << init.seeds.size() << '\n';
        finish(context);
        std::ofstream starts(output / "initialization/starts.csv"),
            seeds(output / "initialization/seeds.csv"),
            matches(output / "initialization/fitting-matches.csv"),
            sampling(output / "initialization/frozen-sampling-poses.csv");
        const bool division_fit = init.bundle_configuration.refine_division_lenses;
        starts << std::setprecision(17)
               << "start,selected,available,qualified,converged,domain_limited,"
                  "stalled,initial_cost,final_cost,rank,parameters,status";
        if (division_fit)
            starts << ",lens_domain_limited";
        starts << '\n';
        for (std::size_t i = 0; i < init.starts.size(); ++i) {
            const auto &s = init.starts[i];
            starts << i << ',' << (init.selected && *init.selected == i) << ',' << s.available << ','
                   << s.qualified << ',' << s.converged << ',' << s.focal_domain_limited << ','
                   << s.numerically_stalled << ',' << s.initial_cost << ',' << s.final_cost << ','
                   << s.numerical_rank << ',' << s.parameters << ',' << s.status;
            if (division_fit)
                starts << ',' << s.lens_domain_limited;
            starts << '\n';
        }
        seeds << std::setprecision(17) << "start,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t i = 0; i < init.seeds.size(); ++i)
            for (std::size_t f = 0; f < init.seeds[i].size(); ++f) {
                seeds << i << ',' << f;
                for (auto v : init.seeds[i][f])
                    seeds << ',' << v;
                seeds << '\n';
            }
        sampling << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t f = 0; f < r.sampling_reference_poses.size(); ++f) {
            sampling << f;
            for (auto v : r.sampling_reference_poses[f])
                sampling << ',' << v;
            sampling << '\n';
        }
        matches << std::setprecision(17) << "source,target,sx,sy,tx,ty,weight\n";
        for (const auto &m : init.matches)
            matches << m.source << ',' << m.target << ',' << m.points.left.x << ',' << m.points.left.y << ','
                    << m.points.right.x << ',' << m.points.right.y << ',' << m.weight << '\n';
        finish(starts);
        finish(seeds);
        finish(matches);
        finish(sampling);
    }
    std::size_t covered = 0;
    const NativeImageGeometryAudit *bundle_before = fresh ? nullptr
                                                    : r.bundle_adopted && r.bundle_baseline_native
                                                        ? &*r.bundle_baseline_native
                                                        : &r.native;
    const NativeImageGeometryAudit *bundle_after = fresh || r.bundle_adopted  ? &r.native
                                                   : r.bundle_proposal_native ? &*r.bundle_proposal_native
                                                                              : nullptr;
    if (r.initialization)
        initialization_picture(output / "initialization-review.png", images, r,
                               bundle_after ? *bundle_after : r.native);
    if (r.bundle) {
        fs::create_directories(output / "bundle");
        const auto &fit = *r.bundle;
        std::ofstream matches(output / "bundle/fitting-matches.csv"), steps(output / "bundle/steps.csv");
        matches << std::setprecision(17) << "source,target,sx,sy,tx,ty,weight\n";
        for (const auto &m : fit.matches)
            matches << m.source << ',' << m.target << ',' << m.points.left.x << ',' << m.points.left.y << ','
                    << m.points.right.x << ',' << m.points.right.y << ',' << m.weight << '\n';
        steps << std::setprecision(17) << "iteration,trial,damping,cost,maximum_increment,accepted,status\n";
        for (const auto &s : fit.steps)
            steps << s.iteration << ',' << s.trial << ',' << s.damping << ',' << s.cost << ','
                  << s.maximum_increment << ',' << s.accepted << ',' << s.status << '\n';
        finish(matches);
        finish(steps);
        const auto save_cameras = [&](const fs::path &path, std::span<const RotationCamera> cameras) {
            std::ofstream out(path);
            const bool division = std::any_of(cameras.begin(), cameras.end(),
                                              [](const auto &c) { return c.division_coefficient() != 0; });
            out << std::setprecision(17) << "frame,width,height,fx,fy,cx,cy,r0,r1,r2,r3,r4,r5,r6,r7,r8";
            if (division)
                out << ",division_coefficient,division_radius_squared";
            out << '\n';
            for (std::size_t f = 0; f < cameras.size(); ++f) {
                const auto &c = cameras[f];
                const auto &k = c.intrinsics();
                out << f << ',' << k.width << ',' << k.height << ',' << k.fx << ',' << k.fy << ',' << k.cx
                    << ',' << k.cy;
                for (auto v : c.camera_to_world())
                    out << ',' << v;
                if (division)
                    out << ',' << c.division_coefficient() << ',' << c.aperture_radius_squared();
                out << '\n';
            }
            finish(out);
        };
        save_cameras(output / "bundle/initial-cameras.csv", fit.initial);
        save_cameras(output / "bundle/proposed-cameras.csv", fit.proposed);
        std::ofstream config(output / "bundle/configuration.csv");
        const auto &c = fit.configuration;
        config << std::setprecision(17)
               << "maximum_iterations,maximum_damping_trials,maximum_matches,huber_pixels,initial_damping,"
                  "maximum_rotation_increment,maximum_log_focal_increment,minimum_focal_ratio,maximum_focal_"
                  "ratio,shared_normalized_focal\n"
               << c.maximum_iterations << ',' << c.maximum_damping_trials << ',' << c.maximum_matches << ','
               << c.huber_pixels << ',' << c.initial_damping << ',' << c.maximum_rotation_increment << ','
               << c.maximum_log_focal_increment << ',' << c.minimum_focal_ratio << ','
               << c.maximum_focal_ratio << ',' << c.shared_normalized_focal << '\n';
        finish(config);
        std::ofstream lens_config(output / "bundle/lens-configuration.csv");
        lens_config << std::setprecision(17) << "refine_division_lenses,maximum_division_increment\n"
                    << c.refine_division_lenses << ',' << c.maximum_division_increment << '\n';
        finish(lens_config);
        if (c.shared_division_coefficient) {
            std::ofstream sharing(output / "bundle/lens-sharing.csv");
            sharing << "shared_division_coefficient\n1\n";
            finish(sharing);
        }
        if (r.bundle_baseline_native)
            write_native_image_geometry(output / "bundle/baseline-native", images, r.model.camera_poses,
                                        *r.bundle_baseline_native, r.bundle_baseline_native->configuration,
                                        false);
        if (r.bundle_proposal_native)
            write_native_image_geometry(output / "bundle/proposed-native", images, fit.proposed_poses,
                                        *r.bundle_proposal_native, r.bundle_proposal_native->configuration,
                                        false);
        if (r.bundle_guard) {
            std::ofstream pairs(output / "bundle/frozen-pairs.csv");
            pairs << std::setprecision(17)
                  << "pair,points,median_before,median_after,p95_before,p95_after,regressed\n";
            for (const auto &p : r.bundle_guard->pairs)
                pairs << p.pair << ',' << p.points << ',' << p.median_before << ',' << p.median_after << ','
                      << p.p95_before << ',' << p.p95_after << ',' << p.regressed << '\n';
            finish(pairs);
        }
        frozen_geometry_picture(output / "bundle/frozen-geometry.png", images, r);
        if (fit.improved_fit && !r.bundle_adopted && r.bundle_proposal_native) {
            const auto directory = output / "bundle/proposal-view";
            fs::create_directories(directory);
            const auto preview = render_rotation_camera_rays(images, fit.proposed);
            write_coverage_png(directory / "ray-preview-covered.png", preview.rgb, preview.coverage);
            write_rgb_png(directory / "sampled-direction-mask.png", preview.coverage);
            write_rgb_png(directory / "ray-source-slots.png", preview.source_slots);
            std::ofstream parameters(directory / "cameras.csv");
            const bool division = std::any_of(fit.proposed.begin(), fit.proposed.end(), [](const auto &c) { return c.division_coefficient() != 0; });
            parameters << std::setprecision(17)
                       << "frame,rgb_fingerprint,width,height,fx,fy,cx,cy,r0,r1,r2,r3,r4,r5,r6,r7,r8";
            if (division) parameters << ",division_coefficient,division_radius_squared";
            parameters << '\n';
            for (std::size_t f = 0; f < fit.proposed.size(); ++f) {
                const auto &camera = fit.proposed[f];
                const auto &k = camera.intrinsics();
                parameters << f << ',' << r.native.original_fingerprints[f] << ',' << k.width << ','
                           << k.height << ',' << k.fx << ',' << k.fy << ',' << k.cx << ',' << k.cy;
                for (auto value : camera.camera_to_world())
                    parameters << ',' << value;
                if (division)
                    parameters << ',' << camera.division_coefficient() << ','
                               << camera.aperture_radius_squared();
                parameters << '\n';
            }
            finish(parameters);
            const auto supported =
                std::count_if(r.bundle_proposal_native->pairs.begin(), r.bundle_proposal_native->pairs.end(),
                              [](const auto &p) { return p.supported; });
            detail::raster::Canvas sheet(1680, 940);
            sheet.text(20, 18, "REJECTED CAMERA BUNDLE PROPOSAL / DIAGNOSTIC ONLY", 2);
            sheet.text(20, 55,
                       "NATIVE PAIRS " + std::to_string(supported) + " / " +
                           std::to_string(r.bundle_proposal_native->pairs.size()) +
                           " / NO PUBLICATION PERMISSION",
                       2);
            sheet.fit(preview.checkerboard, 20, 100, 1640, 650);
            for (unsigned i = 0; i < 3; ++i) {
                const auto f = i == 0 ? 0 : i == 1 ? r.model.reference : images.size() - 1;
                sheet.text(20 + i * 550, 765, "INPUT F" + std::to_string(f), 1);
                sheet.fit(images[f], 20 + i * 550, 790, 520, 120);
            }
            sheet.text(
                20, 920,
                "FIT IMPROVED / CAMERA OR NUMERICAL QUALIFICATION REFUSED THIS MODEL / ALL SOURCES RETAINED",
                1);
            sheet.save(directory / "camera-review.png");
            std::ofstream state(directory / "metrics.json");
            state << std::boolalpha
                  << "{\"processing_completed\":true,\"camera_hypothesis_available\":true,\"native_image_"
                     "supported\":false,\"model_kind\":\"unverified_bundle_proposal\",\"native_pairs_"
                     "supported\":"
                  << supported << ",\"native_pairs\":" << r.bundle_proposal_native->pairs.size()
                  << ",\"publication_permitted\":false,\"continuous_spherical_coverage_certified\":false,"
                     "\"colour_calibrated\":false,\"seams_certified\":false}\n";
            finish(state);
        }
    }
    if (r.model.available) {
        write_native_image_geometry(output / "native-audit", images, selected_poses, r.native,
                                    r.native.configuration, false);
        std::ofstream cameras(output / "cameras.csv"), poses(output / "source-poses.csv"),
            fits(output / "projection-changes.csv"), visibility(output / "visibility.csv");
        const bool division = std::any_of(selected.begin(), selected.end(), [](const auto &c) { return c.division_coefficient() != 0; });
        cameras << std::setprecision(17)
                << "frame,rgb_fingerprint,width,height,fx,fy,cx,cy,r0,r1,r2,r3,r4,r5,r6,r7,r8";
        if (division) cameras << ",division_coefficient,division_radius_squared";
        cameras << '\n';
        poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        fits << std::setprecision(17)
             << "frame,initial_orthogonality_error,initial_polar_residual,initial_polar_iterations,initial_"
                "chart_samples,initial_unprojectable_chart_"
                "samples,maximum_chart_displacement\n";
        for (std::size_t f = 0; f < images.size(); ++f) {
            const auto &c = selected[f];
            const auto &k = c.intrinsics();
            cameras << f << ',' << r.native.original_fingerprints[f] << ',' << k.width << ',' << k.height
                    << ',' << k.fx << ',' << k.fy << ',' << k.cx << ',' << k.cy;
            for (auto v : c.camera_to_world())
                cameras << ',' << v;
            if (division)
                cameras << ',' << c.division_coefficient() << ',' << c.aperture_radius_squared();
            cameras << '\n';
            poses << f;
            for (auto v : r.model.original_poses[f])
                poses << ',' << v;
            poses << '\n';
            const auto &fit = r.model.frames[f];
            fits << f << ',' << fit.orthogonality_error << ',' << fit.polar_residual << ','
                 << fit.polar_iterations << ',' << fit.chart_samples << ',' << fit.unprojectable_chart_samples
                 << ',' << fit.maximum_reference_chart_displacement << '\n';
        }
        visibility << "observation,physically_visible,positive_depth,eligible,match_valid\n";
        for (const auto &v : r.visibility) {
            if (v.observation >= r.native.observations.size())
                throw std::invalid_argument("Invalid camera visibility index");
            const auto &o = r.native.observations[v.observation];
            visibility << v.observation << ',' << v.physically_visible << ',' << v.positive_depth << ','
                       << o.eligible << ',' << o.match_valid << '\n';
        }
        finish(cameras);
        finish(poses);
        finish(fits);
        finish(visibility);
        const auto ray_preview = render_rotation_camera_rays(images, selected);
        const auto &map = ray_preview.directions;
        covered = map.sampled_covered_directions;
        const auto &preview = ray_preview.rgb, &coverage = ray_preview.coverage,
                   &checker = ray_preview.checkerboard, &slots = ray_preview.source_slots;
        write_coverage_png(output / "ray-preview-covered.png", preview, coverage);
        write_rgb_png(output / "sampled-direction-mask.png", coverage);
        write_rgb_png(output / "ray-source-slots.png", slots);
        detail::raster::Canvas sheet(1680, 860);
        sheet.text(20, 18, "ROTATION CAMERA / ORIGINAL RGB / WORLD RAY DIRECTIONS", 2);
        sheet.text(20, 53,
                   r.image_supported ? "NATIVE LANDMARKS SUPPORTED / COLOUR AND SEAMS NOT CERTIFIED"
                                     : "REFUSED CAMERA MODEL / DIAGNOSTIC PROJECTION ONLY",
                   2);
        sheet.text(20, 85, "FULL 360 X 180 DIRECTION CHART", 1);
        sheet.text(860, 85, "SAME ACQUIRED SECTOR / ENLARGED FOR INSPECTION", 1);
        sheet.fit(checker, 20, 110, 800, 450);
        if (covered) {
            std::size_t lx = map.width, rx = 0, ty = map.height, by = 0;
            for (std::size_t p = 0; p < map.source_mask.size(); ++p)
                if (map.source_mask[p]) {
                    lx = std::min(lx, p % map.width);
                    rx = std::max(rx, p % map.width);
                    ty = std::min(ty, p / map.width);
                    by = std::max(by, p / map.width);
                }
            lx = lx > 4 ? lx - 4 : 0;
            ty = ty > 4 ? ty - 4 : 0;
            rx = std::min(map.width - 1, rx + 4);
            by = std::min(map.height - 1, by + 4);
            RgbImage zoom{rx - lx + 1, by - ty + 1,
                          std::vector<std::uint8_t>(3 * (rx - lx + 1) * (by - ty + 1))};
            for (std::size_t y = 0; y < zoom.height; ++y)
                std::copy_n(checker.pixels.begin() + std::ptrdiff_t(3 * ((ty + y) * map.width + lx)),
                            3 * zoom.width, zoom.pixels.begin() + std::ptrdiff_t(3 * y * zoom.width));
            sheet.fit(zoom, 860, 110, 800, 450);
        }
        sheet.text(20, 585, "CHECKERBOARD = NO SOURCE RAY / NO GENERATED FILL / INPUTS BELOW", 1);
        for (unsigned slot = 0; slot < 3; ++slot) {
            const auto f = slot == 0 ? 0 : slot == 1 ? r.model.reference : images.size() - 1;
            sheet.text(20 + slot * 550, 620, "INPUT F" + std::to_string(f) + " / NO COLOUR CALIBRATION", 1);
            sheet.fit(images[f], 20 + slot * 550, 645, 520, 175);
        }
        sheet.text(
            20, 835,
            "CENTRE-SAMPLED HYPOTHESIS COVERAGE / NO CONTINUOUS SPHERE OR PANORAMA PUBLICATION CERTIFICATE",
            1);
        sheet.save(output / "camera-review.png");
    }
    std::ofstream meta(output / "metrics.json.tmp");
    meta << std::boolalpha << std::setprecision(17) << "{\"processing_completed\":" << r.completed
         << ",\"status\":\"" << r.status << "\",\"camera_hypothesis_available\":" << r.model.available
         << ",\"original_homographies_rotation_compatible\":" << r.model.rotation_compatible
         << ",\"native_image_supported\":" << r.image_supported << ",\"frames\":" << images.size()
         << ",\"training_multistart_computed\":" << bool(r.initialization)
         << ",\"training_multistart_qualified\":" << (r.initialization && r.initialization->qualified)
         << ",\"training_multistart_count\":" << (r.initialization ? r.initialization->starts.size() : 0)
         << ",\"review_kind\":\"" << (fresh ? "new_physical_hypothesis" : "initializer_refinement") << '"'
         << ",\"new_hypothesis_assessed\":" << (fresh && r.hypothesis_visibility.has_value())
         << ",\"new_hypothesis_complete_source_domains\":"
         << (r.hypothesis_visibility && r.hypothesis_visibility->complete_source_domains)
         << ",\"new_hypothesis_fitting_positive_depth\":"
         << (r.hypothesis_visibility && r.hypothesis_visibility->fitting_observations_positive_depth)
         << ",\"new_hypothesis_eligible_samples_coobservable\":"
         << (r.hypothesis_visibility && r.hypothesis_visibility->eligible_samples_coobservable)
         << ",\"bundle_refinement_assessed\":" << bool(r.bundle_guard)
         << ",\"unique_calibration_certified\":false"
         << ",\"focal_ratio\":"
         << (r.model.available ? selected[r.model.reference].intrinsics().fx /
                                     std::max(selected[r.model.reference].intrinsics().width,
                                              selected[r.model.reference].intrinsics().height)
                               : -1)
         << ",\"initializer_focal_ratio\":" << r.model.focal.focal_ratio
         << ",\"bundle_computed\":" << bool(r.bundle) << ",\"bundle_adopted\":" << r.bundle_adopted
         << ",\"unverified_bundle_preview_available\":"
         << (r.bundle && r.bundle->improved_fit && !r.bundle_adopted && bool(r.bundle_proposal_native))
         << ",\"bundle_status\":\"" << r.bundle_status << '"'
         << ",\"bundle_matches\":" << (r.bundle ? r.bundle->matches.size() : 0)
         << ",\"bundle_initial_cost\":" << (r.bundle ? r.bundle->initial_cost : -1)
         << ",\"bundle_final_cost\":" << (r.bundle ? r.bundle->final_cost : -1)
         << ",\"bundle_numerical_rank\":" << (r.bundle ? r.bundle->numerical_rank : 0)
         << ",\"bundle_parameters\":" << (r.bundle ? r.bundle->parameters : 0)
         << ",\"bundle_optimizer_status\":\"" << (r.bundle ? r.bundle->status : "not_processed") << '"'
         << ",\"bundle_optimizer_converged\":" << (r.bundle && r.bundle->converged)
         << ",\"bundle_focal_domain_limited\":" << (r.bundle && r.bundle->focal_domain_limited)
         << ",\"bundle_lens_domain_limited\":" << (r.bundle && r.bundle->lens_domain_limited)
         << ",\"automatic_camera_model_selection\":" << bool(r.model_selection)
         << ",\"camera_model_selection_available\":" << (r.model_selection && r.model_selection->available)
         << ",\"division_lens_refinement_requested\":"
         << (r.initialization ? r.initialization->bundle_configuration.refine_division_lenses
                              : r.bundle && r.bundle->configuration.refine_division_lenses)
         << ",\"shared_division_coefficient\":"
         << (r.initialization ? r.initialization->bundle_configuration.shared_division_coefficient
                              : r.bundle && r.bundle->configuration.shared_division_coefficient)
         << ",\"sensor_projection_model\":\""
         << (std::any_of(selected.begin(), selected.end(),
                         [](const auto &c) { return c.division_coefficient() != 0; })
                 ? "division_radial_v1"
                 : "pinhole_v1")
         << '"' << ",\"bundle_numerically_stalled\":" << (r.bundle && r.bundle->numerically_stalled)
         << ",\"bundle_focal_domain_rejections\":" << (r.bundle ? r.bundle->focal_domain_rejections : 0)
         << ",\"bundle_lens_domain_rejections\":" << (r.bundle ? r.bundle->lens_domain_rejections : 0)
         << ",\"bundle_accepted_steps\":" << (r.bundle ? r.bundle->accepted_steps : 0)
         << ",\"bundle_baseline_supported_pairs\":";
    if (bundle_before)
        meta << std::count_if(bundle_before->pairs.begin(), bundle_before->pairs.end(),
                              [](const auto &p) { return p.supported; });
    else
        meta << "null";
    meta << ",\"bundle_proposal_supported_pairs\":";
    if (bundle_after)
        meta << std::count_if(bundle_after->pairs.begin(), bundle_after->pairs.end(),
                              [](const auto &p) { return p.supported; });
    else
        meta << "null";
    meta << ",\"bundle_native_nonregressing\":" << (r.bundle_guard && r.bundle_guard->nonregressing)
         << ",\"bundle_frozen_targets_nonregressing\":"
         << (r.bundle_guard && r.bundle_guard->frozen_targets_nonregressing)
         << ",\"bundle_material_gain\":" << (r.bundle_guard && r.bundle_guard->material_gain)
         << ",\"bundle_complete_source_domains\":"
         << (r.bundle_visibility && r.bundle_visibility->complete_source_domains)
         << ",\"bundle_frozen_matches_coobservable\":"
         << (r.bundle_visibility && r.bundle_visibility->frozen_matches_coobservable)
         << ",\"bundle_missing_eligible\":" << (r.bundle_guard ? r.bundle_guard->missing_eligible : 0)
         << ",\"bundle_missing_matches\":" << (r.bundle_guard ? r.bundle_guard->missing_matches : 0)
         << ",\"bundle_regressed_pairs\":" << (r.bundle_guard ? r.bundle_guard->regressed_pairs : 0)
         << ",\"bundle_newly_exceeded_frozen_points\":"
         << (r.bundle_guard ? r.bundle_guard->newly_exceeded_frozen_points : 0)
         << ",\"focal_profile_curvature\":" << r.model.focal.profile_curvature << ",\"intrinsics_model\":\""
         << (r.model.configuration.intrinsics == RotationCameraIntrinsics::independent_focal
                 ? "centred_square_per_source_focal"
                 : "centred_square_shared_normalized_focal")
         << '"' << ",\"original_maximum_orthogonality_error\":" << r.model.focal.maximum_orthogonality_error
         << ",\"all_native_attempts\":" << r.native.observations.size()
         << ",\"eligible_not_physically_visible\":" << r.eligible_not_visible
         << ",\"matched_not_physically_visible\":" << r.matched_not_visible
         << ",\"eligible_behind_camera\":" << r.eligible_behind_camera
         << ",\"matched_behind_camera\":" << r.matched_behind_camera
         << ",\"focal_minimum_ratio\":" << r.model.configuration.focal.minimum_ratio
         << ",\"focal_maximum_ratio\":" << r.model.configuration.focal.maximum_ratio
         << ",\"focal_grid_samples\":" << r.model.configuration.focal.grid_samples
         << ",\"focal_refinement_steps\":" << r.model.configuration.focal.refinement_steps
         << ",\"minimum_focal_profile_curvature\":" << r.model.configuration.focal.minimum_profile_curvature
         << ",\"maximum_original_orthogonality_error_limit\":"
         << r.model.configuration.focal.maximum_orthogonality_error
         << ",\"maximum_polar_iterations\":" << r.model.configuration.maximum_polar_iterations
         << ",\"sampled_covered_directions\":" << covered
         << ",\"direction_preview_available\":" << r.model.available
         << ",\"source_slots_zero_is_missing_otherwise_frame_plus_one\":true"
         << ",\"continuous_spherical_coverage_certified\":false,\"colour_calibrated\":false,\"seams_"
            "certified\":false"
         << ",\"publication_permitted\":false,\"quality_thresholds_changed\":false,\"reference_evaluation_"
            "matrices_used\":false}\n";
    finish(meta);
    meta.close();
    fs::rename(output / "metrics.json.tmp", output / "metrics.json");
}
} // namespace panorama
