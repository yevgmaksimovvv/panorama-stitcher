#include "panorama/fisheye_rotation.hpp"
#include "auto_calibration.hpp"
#include "damage_repair.hpp"
#include "optical_support.hpp"
#include "ring_trajectory.hpp"
#include "panorama/native_blend.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Rotation = cv::Matx33d;
using Angles = cv::Vec3d;
using Sensor = panorama::FisheyeSensor;
using Projection = panorama::FisheyeProjection;
constexpr double tau = 2. * std::numbers::pi;
constexpr double degrees = 180. / std::numbers::pi;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<Rotation> readPoses(const fs::path& file) {
    std::ifstream input(file);
    require(bool(input), "Cannot read calibration poses");
    std::string line;
    std::getline(input, line);
    std::vector<Rotation> poses;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        std::ranges::replace(line, ',', ' ');
        std::istringstream row(line);
        std::size_t index;
        require(bool(row >> index) && index == poses.size(), "Invalid pose index");
        Rotation pose;
        for (auto& value : pose.val)
            require(bool(row >> value) && std::isfinite(value), "Invalid pose matrix");
        require(cv::norm(cv::Mat(pose * pose.t() - Rotation::eye())) < 1.e-5
                && cv::determinant(pose) > 0., "Pose matrix is not a rotation");
        poses.push_back(pose);
    }
    return poses;
}

Angles toAngles(const Rotation& r) {
    return {std::atan2(r(0, 2), r(2, 2)), std::asin(std::clamp(-r(1, 2), -1., 1.)),
            std::atan2(r(1, 0), r(1, 1))};
}

Rotation fromAngles(Angles a) {
    const auto [cy, sy] = std::pair(std::cos(a[0]), std::sin(a[0]));
    const auto [cp, sp] = std::pair(std::cos(a[1]), std::sin(a[1]));
    const auto [cr, sr] = std::pair(std::cos(a[2]), std::sin(a[2]));
    return Rotation(cy, 0, sy, 0, 1, 0, -sy, 0, cy)
         * Rotation(1, 0, 0, 0, cp, -sp, 0, sp, cp)
         * Rotation(cr, -sr, 0, sr, cr, 0, 0, 0, 1);
}

struct Knot {
    int slot;
    Angles pose;
};
struct Estimate {
    Rotation linear, hermite, uniform;
    Angles leftVelocity, rightVelocity;
    int leftSlot, rightSlot;
};

double slope(double left, double right, double leftWidth, double rightWidth) {
    if (left * right <= 0.) return 0.;
    const double a = 2. * rightWidth + leftWidth, b = rightWidth + 2. * leftWidth;
    return (a + b) / (a / left + b / right);
}

Angles velocity(const Knot& previous, const Knot& here, const Knot& next) {
    const double left = here.slot - previous.slot, right = next.slot - here.slot;
    Angles result;
    for (int d = 0; d < 3; ++d)
        result[d] = slope((here.pose[d] - previous.pose[d]) / left,
                          (next.pose[d] - here.pose[d]) / right, left, right);
    return result;
}

Estimate interpolate(int target, int period, const std::vector<Knot>& anchors) {
    require(anchors.size() >= 3, "At least three surviving ring frames are required");
    auto ring = anchors;
    for (std::size_t i = 1; i < ring.size(); ++i)
        ring[i].pose[0] = ring[i - 1].pose[0] + std::fmod(ring[i].pose[0] - ring[i - 1].pose[0] + 2. * tau, tau);
    require(ring.back().pose[0] - ring.front().pose[0] < tau, "The known slots do not form one forward turn");

    std::vector<Knot> cyclic;
    for (const int turn : {-1, 0, 1})
        for (auto knot : ring) {
            knot.slot += turn * period;
            knot.pose[0] += turn * tau;
            cyclic.push_back(knot);
        }
    const auto right = std::ranges::find_if(cyclic, [&](const Knot& knot) { return knot.slot > target; });
    const auto left = right - 1;
    const auto rate0 = velocity(*(left - 1), *left, *right);
    const auto rate1 = velocity(*left, *right, *(right + 1));
    const auto span = right->slot - left->slot;
    const auto t = double(target - left->slot) / span;
    const auto t2 = t * t, t3 = t2 * t;
    const auto straight = (1. - t) * left->pose + t * right->pose;
    const auto curved = (2 * t3 - 3 * t2 + 1) * left->pose + (t3 - 2 * t2 + t) * span * rate0 +
                        (-2 * t3 + 3 * t2) * right->pose + (t3 - t2) * span * rate1;
    const auto step = tau / period;
    const auto firstPhase = anchors.front().pose[0] - step * anchors.front().slot;
    std::vector<double> phases;
    for (const auto& anchor : anchors)
        phases.push_back(firstPhase + std::remainder(anchor.pose[0] - step * anchor.slot - firstPhase, tau));
    std::ranges::sort(phases);
    const auto phase = .5 * (phases[phases.size()/2] + phases[(phases.size()-1)/2]);
    const Angles uniform(phase + step * target, straight[1], straight[2]);
    return {fromAngles(straight), fromAngles(curved), fromAngles(uniform),
            rate0 * degrees, rate1 * degrees, left->slot, right->slot};
}

double rotationError(Rotation estimated, Rotation target) {
    const auto delta = estimated.t() * target;
    return degrees * std::acos(std::clamp((cv::trace(cv::Mat(delta))[0] - 1.) * .5, -1., 1.));
}

enum class Trajectory { linear, hermite, uniform };
constexpr std::array trajectoryNames{"linear", "hermite", "uniform"};

Rotation rotationOf(const Estimate& estimate, int model) {
    switch (static_cast<Trajectory>(model)) {
    case Trajectory::linear: return estimate.linear;
    case Trajectory::hermite: return estimate.hermite;
    case Trajectory::uniform: return estimate.uniform;
    }
    throw std::logic_error("Unknown trajectory");
}

struct PoseValidation {
    std::array<double,3> medians;
    int selected;
};

std::optional<PoseValidation> chooseModel(int period, const std::vector<Knot>& anchors) {
    if (anchors.size() < 4) return {};
    std::array<std::vector<double>,3> errors;
    for (const auto& witness : anchors) {
        auto fit = anchors;
        std::erase_if(fit, [&](const Knot& knot) { return knot.slot == witness.slot; });
        const auto candidate = interpolate(witness.slot, period, fit);
        for (int model = 0; model < 3; ++model)
            errors[model].push_back(rotationError(rotationOf(candidate,model), fromAngles(witness.pose)));
    }
    PoseValidation result{{},0};
    for (int model = 0; model < 3; ++model) {
        auto& e = errors[model];
        std::ranges::sort(e);
        result.medians[model] = .5 * (e[e.size()/2] + e[(e.size()-1)/2]);
        if (result.medians[model] < result.medians[result.selected])
            result.selected = model;
    }
    return result;
}

struct Donor {
    int slot;
    Rotation worldToSensor;
    cv::Mat image;
    std::optional<Sensor> ownLens{};
    std::optional<missing::Aperture> support{};
};
struct Warp {
    cv::Mat colour, count, owner, uncertainty;
    std::size_t visible = 0;
};
struct Grid {
    cv::Size size;
    Sensor lens;
    std::vector<cv::Vec3d> rays;
    std::size_t usable = 0;

    Grid(cv::Size dimensions, double focal, double bend, Projection projection)
        : Grid(dimensions, Sensor({std::size_t(dimensions.width), std::size_t(dimensions.height)},
            focal * std::min(dimensions.width, dimensions.height), projection, bend)) {}
    Grid(cv::Size dimensions, Sensor optical, const std::optional<missing::Aperture>& support = {},
         const cv::Mat& domain = {})
        : size(dimensions), lens(std::move(optical)) {
        rays.reserve(size.area());
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                const panorama::Point2d pixel{double(x), double(y)};
                const auto ray = (domain.empty() || domain.at<std::uint8_t>(y,x)!=0) &&
                    (!support || support->contains_interpolation_taps(pixel))
                    ? lens.direction(pixel) : std::nullopt;
                rays.push_back(ray ? cv::Vec3d(ray->x, ray->y, ray->z) : cv::Vec3d());
                usable += ray.has_value();
            }
    }
};

Warp project(const Grid& grid, const Rotation& target, const std::vector<Donor>& donors, bool paint, bool audit = false) {
    Warp result;
    if (paint) {
        result.count = cv::Mat::zeros(grid.size, CV_8U);
        result.owner = cv::Mat::zeros(grid.size, CV_8U);
    }
    std::vector<cv::Mat> maps;
    std::vector<Rotation> transforms;
    for (const auto& donor : donors) {
        transforms.push_back(donor.worldToSensor * target);
        if (paint) maps.emplace_back(grid.size, CV_32FC2, cv::Scalar(-1, -1));
    }
    std::atomic_size_t covered{0};
    cv::parallel_for_(cv::Range(0, grid.size.height), [&](const cv::Range& rows) {
        std::size_t local = 0;
        for (int y = rows.start; y < rows.end; ++y) {
            for (int x = 0; x < grid.size.width; ++x) {
                const auto r = grid.rays[y * grid.size.width + x];
                if (r.dot(r) == 0.) continue;
                int best = -1;
                double facing = -2.;
                cv::Point2f sample;
                unsigned count = 0;
                for (std::size_t i = 0; i < donors.size(); ++i) {
                    const auto ray = transforms[i] * r;
                    const auto& donor = donors[i];
                    const auto& lens = donor.ownLens ? *donor.ownLens : grid.lens;
                    const auto size = donor.support ?
                        cv::Size(int(donor.support->width),int(donor.support->height)) :
                        donor.ownLens ? donor.image.size() : grid.size;
                    const auto point = lens.coordinate({ray[0], ray[1], ray[2]});
                    if (!point || point->x < 0 || point->x >= size.width - 1 ||
                        point->y < 0 || point->y >= size.height - 1) continue;
                    if (donor.support && !donor.support->contains_interpolation_taps(*point)) continue;
                    if (!paint) { ++local; break; }
                    ++count;
                    if (audit) maps[i].at<cv::Point2f>(y,x) = {float(point->x),float(point->y)};
                    if (ray[2] > facing) {
                        facing = ray[2];
                        best = int(i);
                        sample = {float(point->x), float(point->y)};
                    }
                }
                if (best < 0) continue;
                ++local;
                maps[best].at<cv::Point2f>(y, x) = sample;
                result.count.at<std::uint8_t>(y, x) = std::uint8_t(count);
                result.owner.at<std::uint8_t>(y, x) = std::uint8_t(donors[best].slot + 1);
            }
        }
        covered.fetch_add(local, std::memory_order_relaxed);
    });
    result.visible = covered;
    if (paint) {
        result.colour = cv::Mat::zeros(grid.size, CV_8UC3);
        std::vector<cv::Mat> layers;
        for (std::size_t i = 0; i < donors.size(); ++i) {
            cv::Mat layer;
            cv::remap(donors[i].image, layer, maps[i], {}, cv::INTER_LINEAR);
            layer.copyTo(result.colour, result.owner == donors[i].slot + 1);
            if (audit) layers.push_back(std::move(layer));
        }
        if (audit) {
            std::array<double,256> linear;
            for (std::size_t i=0;i<linear.size();++i) {
                const double value=i/255.;
                linear[i]=value<=.04045 ? value/12.92 : std::pow((value+.055)/1.055,2.4);
            }
            const double tolerance=panorama::NativeBlendConfig{}.maximum_colour_difference;
            result.uncertainty=cv::Mat::zeros(grid.size,CV_8U);
            cv::parallel_for_(cv::Range(0,grid.size.height),[&](const cv::Range& rows){
                for (int y=rows.start;y<rows.end;++y) for (int x=0;x<grid.size.width;++x) {
                    const auto count=result.count.at<std::uint8_t>(y,x);
                    if (count==0) continue;
                    auto& state=result.uncertainty.at<std::uint8_t>(y,x);
                    state=count==1 ? 1 : 2;
                    if (count==1) continue;
                    const auto colour=result.colour.at<cv::Vec3b>(y,x);
                    for (std::size_t i=0;i<donors.size();++i) {
                        if (maps[i].at<cv::Point2f>(y,x).x<0) continue;
                        const auto candidate=layers[i].at<cv::Vec3b>(y,x);
                        bool disagrees=false;
                        for (int channel=0;channel<3;++channel)
                            disagrees|=std::abs(linear[colour[channel]]-linear[candidate[channel]])>tolerance;
                        if (disagrees) {state=3; break;}
                    }
                }
            });
        }
    }
    return result;
}

struct Features {std::vector<cv::KeyPoint> keys; cv::Mat descriptors;};

Features findFeatures(const cv::Mat& image, const cv::Mat& mask) {
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    Features out;
    cv::SIFT::create(2400)->detectAndCompute(gray, mask, out.keys, out.descriptors);
    return out;
}

Json pixelQuality(const cv::Mat& estimated, const cv::Mat& reference, const cv::Mat& common,
                  const cv::Mat& featureMask, const Features& anchors) {
    const int count = cv::countNonZero(common);
    if (!count) return {{"pixels", 0}, {"paired_controls", 0}};
    cv::Mat diff;
    cv::absdiff(estimated, reference, diff);
    const auto average = cv::mean(diff, common);
    const auto squared = cv::norm(estimated, reference, cv::NORM_L2SQR, common);
    Json report = {{"pixels",count}, {"mae_8bit",(average[0]+average[1]+average[2])/3.},
        {"psnr_db", squared > 0 ? Json(10. * std::log10(255. * 255. * 3. * count / squared)) : Json(nullptr)}};
    const auto candidates = findFeatures(estimated, featureMask);
    std::vector<double> errors;
    if (candidates.descriptors.rows >= 2 && anchors.descriptors.rows >= 2) {
        cv::BFMatcher matcher(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> forward, backward;
        matcher.knnMatch(candidates.descriptors, anchors.descriptors, forward, 2);
        matcher.knnMatch(anchors.descriptors, candidates.descriptors, backward, 2);
        const auto unique = [](const auto& pair) { return pair.size() == 2 && pair[0].distance < .75f * pair[1].distance; };
        for (const auto& pair : forward) {
            if (!unique(pair)) continue;
            const auto first = pair.front();
            const auto& reverse = backward[first.trainIdx];
            if (!unique(reverse) || reverse.front().trainIdx != first.queryIdx) continue;
            errors.push_back(cv::norm(candidates.keys[first.queryIdx].pt - anchors.keys[first.trainIdx].pt));
        }
    }
    std::ranges::sort(errors);
    report["paired_controls"] = errors.size();
    report["within_3px"] = std::ranges::upper_bound(errors, 3.) - errors.begin();
    report["median_control_error_px"] = errors.empty() ? Json(nullptr) : Json(errors[errors.size()/2]);
    report["p95_control_error_px"] = errors.empty() ? Json(nullptr) : Json(errors[(errors.size()-1)*95/100]);
    return report;
}

cv::Mat observedRgba(const Warp& render) {
    std::array<cv::Mat, 4> channels;
    std::vector<cv::Mat> bgr;
    cv::split(render.colour, bgr);
    std::copy(bgr.begin(), bgr.end(), channels.begin());
    channels[3] = render.count > 0;
    cv::Mat image;
    cv::merge(channels, image);
    return image;
}

cv::Mat coveragePanel(const Warp& render) {
    cv::Mat panel(render.count.size(), CV_8UC3, cv::Scalar(55, 52, 48));
    panel.setTo(cv::Scalar(78, 162, 232), render.count == 1);
    panel.setTo(cv::Scalar(131, 173, 67), render.count >= 2);
    return panel;
}

void imageWrite(const fs::path& name, const cv::Mat& image) {
    require(cv::imwrite(name.string(), image), "Image export failed");
}

void panel(const fs::path& path, const cv::Mat& reference, const std::array<Warp,3>& candidates, int selected) {
    const std::array labels{"WITHHELD ORIGINAL", "LINEAR POSE", "HERMITE POSE", "UNIFORM TURN", "SELECTED / OBSERVED"};
    const std::array images{reference, candidates[0].colour, candidates[1].colour, candidates[2].colour, coveragePanel(candidates[selected])};
    constexpr int width = 250, height = 375, header = 38, gap = 12;
    cv::Mat composition(header + height + 2*gap, 5*width + 6*gap, CV_8UC3, cv::Scalar(28, 24, 21));
    for (int i = 0; i < 5; ++i) {
        const int x = gap + i * (width + gap);
        cv::Mat scaled;
        cv::resize(images[i], scaled, {width, height}, 0, 0, cv::INTER_AREA);
        scaled.copyTo(composition(cv::Rect(x, header, width, height)));
        cv::putText(composition, labels[i], {x, 24}, cv::FONT_HERSHEY_SIMPLEX, .49, {243, 234, 224}, 1, cv::LINE_AA);
    }
    imageWrite(path, composition);
}

std::vector<fs::path> jpegFiles(const fs::path& directory) {
    std::vector<fs::path> result;
    for (const auto& entry : fs::directory_iterator(directory)) {
        const auto ext = entry.path().extension();
        if (entry.is_regular_file() && (ext == ".jpg" || ext == ".JPG")) result.push_back(entry.path());
    }
    std::ranges::sort(result);
    return result;
}

cv::Mat openPhoto(const fs::path& path, cv::Size size) {
    const auto photo = cv::imread(path.string(), cv::IMREAD_REDUCED_COLOR_2 | cv::IMREAD_IGNORE_ORIENTATION);
    require(!photo.empty() && std::abs(double(photo.cols)/photo.rows - double(size.width)/size.height) < .002,
            "Expected photographs with the calibrated image aspect ratio");
    cv::Mat prepared;
    cv::resize(photo, prepared, size, 0, 0, cv::INTER_AREA);
    return prepared;
}

int recoverAuto(const Json& request,const fs::path& inputDirectory,const fs::path& output) {
    const auto period=request.at("ring_slots").get<int>();
    const cv::Size size(request.at("output_width").get<int>(),request.at("output_height").get<int>());
    require(period>=4 && period<=10 && size.width>=2 && size.height>=2 &&
            size.width<=1500 && size.height<=2200,"Unsupported ring or target dimensions in this lab");
    require(fs::create_directory(output),"Choose a new output directory");
    const auto fit=missing::calibrate(request,inputDirectory);
    std::ofstream calibrationLog(output/"calibration.json");
    require(bool(calibrationLog),"Cannot write calibration evidence");
    calibrationLog << missing::calibrationEvidence(fit).dump(2) << '\n';

    std::vector<Donor> donors;
    std::vector<missing::Aperture> supports;
    std::vector<missing::PoseAnchor> anchors;
    Json donorSupport=Json::array();
    for (const auto& view:fit.views) {
        const auto support=missing::measureSupport(view.rgb);
        donorSupport.push_back({{"slot",view.slot+1},{"supported_pose",view.cameraToWorld.has_value()},
            {"aperture",support?missing::supportEvidence(*support):Json(nullptr)}});
        if (support) supports.push_back(*support);
        if (!view.cameraToWorld) continue;
        if (view.slot<period) anchors.push_back({view.slot,*view.cameraToWorld});
        if (!support) continue;
        const auto dimensions=view.rgb.size();
        const Sensor lens({std::size_t(dimensions.width),std::size_t(dimensions.height)},
            fit.focalPerShortSide*std::min(dimensions.width,dimensions.height),fit.projection);
        donors.push_back({view.slot,view.cameraToWorld->t(),view.rgb,lens,support});
    }
    std::vector<bool> present(period);
    for (const auto& view:fit.views) if (view.slot<period) present[view.slot]=true;
    int longestMissing=0,current=0;
    for (int i=0;i<2*period;++i) {
        current=present[i%period]?0:current+1;
        longestMissing=std::min(period,std::max(longestMissing,current));
    }
    int longestGeometricGap=0;
    Json verifiedSlots=Json::array(), missingSlots=Json::array();
    for (const auto& anchor:anchors) verifiedSlots.push_back(anchor.slot+1);
    for (int slot=0;slot<period;++slot) if (!present[slot]) missingSlots.push_back(slot+1);
    for (std::size_t i=0;i<anchors.size();++i) {
        const int next=i+1<anchors.size()?anchors[i+1].slot:anchors.front().slot+period;
        longestGeometricGap=std::max(longestGeometricGap,next-anchors[i].slot-1);
    }
    const auto ring=missing::fitRing(period,anchors);
    const auto choice=missing::checkTrajectories(period,anchors);
    const auto target=missing::inferSupport(size,supports);
    std::optional<Grid> grid;
    cv::Mat domain;
    if (target) {
        domain=cv::Mat::zeros(size,CV_8U);
        for (int y=0;y<size.height;++y) for (int x=0;x<size.width;++x)
            if (target->contains_interpolation_taps({double(x),double(y)})) domain.at<std::uint8_t>(y,x)=255;
    }
    if (!domain.empty() && fit.focalPerShortSide>0.) {
        const Sensor lens({std::size_t(size.width),std::size_t(size.height)},
            fit.focalPerShortSide*std::min(size.width,size.height),fit.projection);
        grid.emplace(size,lens,target);
        for (int i=0;i<size.area();++i)
            if (grid->rays[i].dot(grid->rays[i])==0.) domain.data[i]=0;
    }
    if (!domain.empty()) imageWrite(output/"target-domain.png",domain);
    Json frames=Json::array();
    for (int slot=0;slot<period;++slot) {
        if (present[slot]) continue;
        if (!ring) {
            frames.push_back({{"slot",slot+1},{"status","pose_indeterminate"},
                {"reason",anchors.size()<2?"not_enough_independently_located_ring_views":"ambiguous_rotation_progression"}});
            continue;
        }
        if (!grid || !grid->usable) {
            frames.push_back({{"slot",slot+1},{"status","optical_domain_indeterminate"},
                {"reason","no_compatible_sensor_aperture_confirmed_from_remaining_jpegs"}});
            continue;
        }
        const int chosen=choice ? choice->index : 0;
        const auto predictions=ring->predict(slot);
        const auto raster=project(*grid,predictions[chosen],donors,true,true);
        const auto suffix=std::to_string(slot+1)+".png";
        imageWrite(output/("recovered-"+suffix),observedRgba(raster));
        imageWrite(output/("owners-"+suffix),raster.owner);
        imageWrite(output/("support-"+suffix),raster.count);
        imageWrite(output/("uncertainty-"+suffix),raster.uncertainty);
        Json variants=Json::array();
        for (std::size_t i=0;i<predictions.size();++i) {
            const auto pose=predictions[i];
            variants.push_back({{"trajectory",missing::trajectoryLabels[i]},
                {"camera_to_world",std::vector<double>(std::begin(pose.val),std::end(pose.val))}});
        }
        int back=period, ahead=period;
        for (const auto& anchor:anchors) {
            back=std::min(back,(slot-anchor.slot+period)%period);
            ahead=std::min(ahead,(anchor.slot-slot+period)%period);
        }
        const auto unobserved=grid->usable-raster.visible;
        const auto agreement=cv::countNonZero(raster.uncertainty==2);
        Json reasons=Json::array();
        if (unobserved) reasons.push_back("no_donor_observes_part_of_predicted_frame");
        if (!choice) reasons.push_back("insufficient_independent_pose_checks");
        const bool verifiedTrajectory=choice && choice->medianDegrees[chosen]<=1.;
        if (choice && !verifiedTrajectory) reasons.push_back("trajectory_failed_survivor_holdout_1_degree");
        if (agreement==0) reasons.push_back("no_cross_donor_rgb_confirmation");
        if (!fit.consistentCaptureOrder) reasons.push_back("jpeg_time_conflicts_with_declared_slot_order");
        const char* status=!raster.visible?"no_donor_pixels":
            !verifiedTrajectory?"pose_unvalidated":!agreement?"donor_content_unvalidated":"approximation_unverified";
        frames.push_back({{"slot",slot+1},{"status",status},
            {"reasons",reasons},{"full_frame_observed_within_pose_model",unobserved==0},
            {"left_anchor_distance_slots",back},{"right_anchor_distance_slots",ahead},
            {"trajectory",missing::trajectoryLabels[chosen]},{"survivor_pose_validation_available",choice.has_value()},
            {"survivor_pose_gate_pass",verifiedTrajectory},
            {"visible_pct",100.*raster.visible/grid->usable},
            {"unseen_pixels",unobserved},{"photo_samples",raster.visible},
            {"single_donor_pixels",cv::countNonZero(raster.uncertainty==1)},
            {"multiple_donors_colour_agree_pixels",agreement},
            {"multiple_donors_colour_disagree_pixels",cv::countNonZero(raster.uncertainty==3)},
            {"image","recovered-"+suffix},{"owners","owners-"+suffix},{"support_count","support-"+suffix},
            {"uncertainty","uncertainty-"+suffix},{"variants",variants}});
    }
    std::ofstream report(output/"reconstruction.json");
    require(bool(report),"Cannot write automatic restoration report");
    report << Json({{"model","survivor_only_calibration_fixed_center_rotation"}, {"frames",frames},
        {"width",size.width},{"height",size.height},
        {"target_aperture",target?missing::supportEvidence(*target):Json(nullptr)},
        {"target_domain_pixels",domain.empty()?Json(nullptr):Json(cv::countNonZero(domain))},
        {"target_domain_mask",domain.empty()?Json(nullptr):Json("target-domain.png")},
        {"source_apertures",donorSupport},
        {"missing_slots",missingSlots},{"longest_consecutive_missing_run",longestMissing},
        {"verified_ring_anchors",verifiedSlots},{"longest_gap_without_verified_pose_anchor",longestGeometricGap},
        {"reference_slot",fit.views.at(fit.reference).slot+1},{"calibration","calibration.json"},
        {"projection",fit.projection==Projection::equisolid?"equisolid":"equidistant"},
        {"focal_per_short_side",fit.focalPerShortSide},
        {"phase_chart_max_deg",ring?Json(ring->maximumChartAngle):Json(nullptr)},
        {"spin_sign_margin_deg",ring?Json(ring->spinSignMargin):Json(nullptr)},
        {"spin_axis_median_residual_deg",ring?Json(ring->spinAxisMedianResidualDegrees):Json(nullptr)},
        {"trajectory_completed_holdout_folds",choice?choice->completedFolds:0},
        {"model_holdout_median_deg_linear_hermite_uniform",choice?Json(choice->medianDegrees):Json(nullptr)},
        {"owner_encoding","0 unknown, positive = one-based donor slot"},
        {"uncertainty_encoding","0 unseen, 1 single donor, 2 multiple donors colour agree, 3 multiple donors colour disagree"},
        {"agreement_linear_rgb_threshold",panorama::NativeBlendConfig{}.maximum_colour_difference},
        {"unknown_region","transparent; no invented pixels"},
        {"approximation_warning","Colour agreement and coverage do not certify the lost photo or the predicted pose."}}).dump(2) << '\n';
    std::cout << "Wrote " << frames.size() << " survivor-only missing-slot decisions.\n";
    return 0;
}

struct TruthFrame {
    std::filesystem::path jpeg;
    Rotation rotation;
};

Json readJsonFile(const fs::path& file) {
    std::ifstream input(file);
    return Json::parse(input);
}

Sensor referenceLens(cv::Size size,const Json& optics) {
    const panorama::SeriesFrame frame{std::size_t(size.width),std::size_t(size.height)};
    const auto scale=std::min(size.width,size.height);
    const panorama::Point2d center{scale*optics.value("optical_shift_x_per_short_side",0.),
                                  scale*optics.value("optical_shift_y_per_short_side",0.)};
    if (optics.contains("radial_profile")) {
        const auto p=optics.at("radial_profile").get<std::array<double,5>>();
        return Sensor(frame,panorama::FisheyeRadialProfile{p[0],{scale*p[1],scale*p[2],scale*p[3],scale*p[4]}},center);
    }
    const auto kind=optics.at("projection").get<std::string>()=="equisolid" ? Projection::equisolid:Projection::equidistant;
    return Sensor(frame,scale*optics.at("focal_per_short_side").get<double>(),kind,
                  optics.value("radial_bend",0.),center,optics.value("outer_radial_bend",0.));
}

void auditPlate(const fs::path& output,const cv::Mat& original,const cv::Mat& restored,const cv::Mat& uncertainty) {
    cv::Mat mask(uncertainty.size(),CV_8UC3,cv::Scalar(52,49,45));
    mask.setTo(cv::Scalar(75,163,231),uncertainty==1);
    mask.setTo(cv::Scalar(131,173,67),uncertainty==2);
    mask.setTo(cv::Scalar(63,80,224),uncertainty==3);
    const std::array images{original,restored,mask};
    const std::array titles{"WITHHELD ORIGINAL","SURVIVOR-ONLY RESTORATION","DONOR EVIDENCE"};
    const auto scale=std::min(400./original.cols,440./original.rows);
    const int width=cvRound(scale*original.cols),height=cvRound(scale*original.rows);
    constexpr int pad=11, header=37;
    cv::Mat plate(header+height+pad,3*width+4*pad,CV_8UC3,cv::Scalar(29,25,22));
    for (int i=0;i<3;++i) {
        const int x=pad+i*(width+pad);
        cv::Mat image;
        cv::resize(images[i],image,{width,height},0.,0.,cv::INTER_AREA);
        image.copyTo(plate(cv::Rect(x,header,width,height)));
        cv::putText(plate,titles[i],{x,24},cv::FONT_HERSHEY_SIMPLEX,.45,{243,234,225},1,cv::LINE_AA);
    }
    imageWrite(output,plate);
}

int repairCaptured(const fs::path& manifest,const fs::path& output) {
    const auto request=readJsonFile(manifest);
    const auto slot=request.at("repair_slot").get<int>()-1;
    const auto fit=missing::calibrate(request,manifest.parent_path());
    const auto target=std::ranges::find(fit.views,slot,&missing::Survivor::slot);
    require(target!=fit.views.end(),"Bad repair slot: expected a retained input photo");
    const auto captured=cv::imread(target->jpeg.string(),cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    require(!captured.empty(),"Cannot decode repair target");
    require(fs::create_directory(output),"Choose a new repair output directory");
    std::ofstream(output/"calibration.json") << missing::calibrationEvidence(fit).dump(2) << '\n';
    const auto makeLens=[](cv::Size size,const missing::Calibration& calibration) {
        return Sensor({std::size_t(size.width),std::size_t(size.height)},
            calibration.focalPerShortSide*std::min(size.width,size.height),calibration.projection);
    };
    const auto targetIndex=std::size_t(target-fit.views.begin());
    std::vector<Donor> donors;
    std::vector<missing::Aperture> supports;
    std::vector<std::optional<missing::Aperture>> apertures(fit.views.size());
    for (std::size_t i=0;i<fit.views.size();++i) {
        if (i==targetIndex) continue;
        apertures[i]=missing::measureSupport(fit.views[i].rgb);
        if (apertures[i]) supports.push_back(*apertures[i]);
    }
    for (const auto& pair:fit.controls) {
        if (!pair.global_holdout_supported || (pair.first!=targetIndex && pair.second!=targetIndex)) continue;
        const auto index=pair.first==targetIndex?pair.second:pair.first;
        const auto& donor=fit.views[index];
        if (donor.cameraToWorld && apertures[index])
            donors.push_back({donor.slot,donor.cameraToWorld->t(),donor.rgb,makeLens(donor.rgb.size(),fit),apertures[index]});
    }

    const auto photo=target->rgb;
    const auto support=missing::inferSupport(photo.size(),supports);
    cv::Mat repaired=captured.clone();
    cv::Mat owners=cv::Mat::zeros(captured.size(),CV_8U), states=owners.clone();
    const char* status="target_pose_unvalidated";
    bool fallback=false;
    bool triedPredictedPose=false;
    int predictedPosePixels=0;
    int blurSuspectPixels=0;
    cv::Mat domain=cv::Mat::zeros(photo.size(),CV_8U);
    if (support)
        for (int y=0;y<photo.rows;++y) for (int x=0;x<photo.cols;++x)
            if (support->contains_interpolation_taps({double(x),double(y)})) domain.at<std::uint8_t>(y,x)=255;
    const auto applyCorroborated=[&](const Warp& warped) {
        const auto decision=missing::locateDamage(photo,warped.colour,warped.uncertainty==2,domain);
        cv::Mat workStates=cv::Mat::zeros(photo.size(),CV_8U);
        workStates.setTo(3,decision.appearanceConflict);
        workStates.setTo(4,decision.blurSuspect);
        workStates.setTo(2,decision.suspect);
        workStates.setTo(1,decision.replace);
        cv::Mat workOwners=cv::Mat::zeros(photo.size(),CV_8U);
        warped.owner.copyTo(workOwners,decision.replace);
        cv::resize(workOwners,owners,captured.size(),0.,0.,cv::INTER_NEAREST);
        cv::resize(workStates,states,captured.size(),0.,0.,cv::INTER_NEAREST);
        const cv::Mat protectedPixel=~missing::clippedPixels(captured);
        owners.setTo(0,protectedPixel);
        states.setTo(0,protectedPixel & (states==1));
        blurSuspectPixels=cv::countNonZero(states==4);
        cv::Mat projected;
        cv::resize(warped.colour,projected,captured.size(),0.,0.,cv::INTER_NEAREST);
        projected.copyTo(repaired,owners>0);
    };
    const auto otherPhotos=[&] {
        auto absent=request;
        auto& survivors=absent.at("survivors").get_ref<Json::array_t&>();
        std::erase_if(survivors,[&](const auto& row){return row.at("slot")==slot+1;});
        return absent;
    };
    if (target->cameraToWorld && support) {
        const Grid grid(photo.size(),makeLens(photo.size(),fit),support);
        applyCorroborated(project(grid,*target->cameraToWorld,donors,true,true));
        status=cv::countNonZero(owners)>0?"locally_repaired":"no_corroborated_patch";
    } else if (target->cameraToWorld) {
        status="no_certified_optical_support_in_donors";
    } else {
        if (slot<request.at("ring_slots").get<int>() &&
            cv::countNonZero(missing::clippedPixels(photo))>.95*photo.size().area()) {
            const auto absent=otherPhotos();
            if (!absent.at("survivors").empty()) {
                recoverAuto(absent,manifest.parent_path(),output/"missing-frame-fallback");
                fallback=true;
            }
            states.setTo(2);
            status="whole_frame_unreadable";
        }
    }
    if (support && slot<request.at("ring_slots").get<int>() && std::string_view(status)!="whole_frame_unreadable"
        && cv::countNonZero(owners)==0) {
        const auto absent=otherPhotos();
        const auto independent=missing::calibrate(absent,manifest.parent_path());
        std::vector<missing::PoseAnchor> ringAnchors;
        std::vector<Donor> ringDonors;
        const auto period=request.at("ring_slots").get<int>();
        for (const auto& view:independent.views) {
            if (!view.cameraToWorld) continue;
            if (view.slot<period) ringAnchors.push_back({view.slot,*view.cameraToWorld});
            const auto measured=missing::measureSupport(view.rgb);
            if (measured) ringDonors.push_back({view.slot,view.cameraToWorld->t(),view.rgb,makeLens(view.rgb.size(),independent),measured});
        }
        const auto model=missing::fitRing(period,ringAnchors);
        const auto check=missing::checkTrajectories(period,ringAnchors);
        if (model && check && check->medianDegrees[check->index]<=1. && ringDonors.size()>=2) {
            const Grid grid(photo.size(),makeLens(photo.size(),independent),support);
            applyCorroborated(project(grid,model->predict(slot)[check->index],ringDonors,true,true));
            triedPredictedPose=true;
            predictedPosePixels=cv::countNonZero(owners);
            if (predictedPosePixels) status="locally_repaired";
        }
    }
    imageWrite(output/"repaired.png",repaired);
    imageWrite(output/"owners.png",owners);
    imageWrite(output/"state.png",states);
    const Json report{{"status",status},{"target",target->jpeg.filename().string()},
        {"capture_exif_time",target->captured?Json(*target->captured):Json(nullptr)},
        {"missing_frame_fallback",fallback?Json("missing-frame-fallback/reconstruction.json"):Json(nullptr)},
        {"tried_survivor_pose_proposal",triedPredictedPose},
        {"locally_accepted_pixels_from_survivor_pose_proposal",predictedPosePixels},
        {"checked_direct_donors",donors.size()},{"working_width",photo.cols},{"working_height",photo.rows},
        {"replaced_pixels",cv::countNonZero(owners)},{"suspect_without_proof_pixels",cv::countNonZero(states==2)},
        {"suspected_blur_preserved_pixels",blurSuspectPixels},
        {"unresolved_appearance_conflict_pixels",cv::countNonZero(states==3)},
        {"state_encoding","0 captured/untouched, 1 multiple compatible donors, 2 suspected clipping not repaired, 3 appearance conflict not overwritten, 4 suspected blur not overwritten"},
        {"owners_encoding","0 captured, positive = one-based donor slot"},
        {"sample_warning","Native-size PNG preserves all untouched decoded pixels. Inserted pixels cannot exceed donor working resolution."}};
    std::ofstream(output/"repair.json") << report.dump(2) << '\n';
    return 0;
}

int evaluateAuto(const fs::path& trial,const fs::path& reference,const fs::path& output) {
    const auto run=readJsonFile(trial/"reconstruction.json");
    const auto truth=readJsonFile(reference);
    std::map<int,TruthFrame> frames;
    for (const auto& item:truth.at("full")) {
        const auto values=item.at("camera_to_world").get<std::array<double,9>>();
        frames.emplace(item.at("slot").get<int>(),TruthFrame{item.at("jpeg").get<std::string>(),Rotation(values.data())});
    }
    const cv::Size size(truth.at("output_width").get<int>(),truth.at("output_height").get<int>());
    const auto& optics=truth.at("optics");
    const auto domain=run.at("target_domain_mask").is_null()?cv::Mat():
        cv::imread((trial/run.at("target_domain_mask").get<std::string>()).string(),cv::IMREAD_GRAYSCALE);
    std::optional<Grid> oracle;
    if (!domain.empty()) {
        require(domain.size()==size && cv::countNonZero(domain)==run.at("target_domain_pixels").get<int>(),
                "Invalid target-domain mask");
        oracle.emplace(size,referenceLens(size,optics),std::nullopt,domain);
    }
    std::vector<Donor> donors,localized;
    for (const auto& frame:run.at("source_apertures")) {
        if (frame.at("aperture").is_null()) continue;
        const auto slot=frame.at("slot").get<int>();
        const auto support=missing::readSupport(frame.at("aperture"));
        const cv::Size native(int(support.width),int(support.height));
        donors.push_back({slot-1,frames.at(slot).rotation.t(),{},referenceLens(native,optics),support});
        if (frame.at("supported_pose").get<bool>()) localized.push_back(donors.back());
    }
    const auto gauge=frames.at(run.at("reference_slot").get<int>()).rotation;
    require(fs::create_directory(output),"Choose a new evaluation directory");
    Json measured=Json::array();
    for (const auto& result:run.at("frames")) {
        const auto slot=result.at("slot").get<int>();
        const auto& witness=frames.at(slot);
        Json row={{"slot",slot},{"withheld",witness.jpeg.filename().string()},
            {"known_pose_coverage_pct",nullptr},{"status",result.at("status")},
            {"passes_partial_geometry",false}};
        if (oracle && cv::countNonZero(domain)) {
            const auto pixels=cv::countNonZero(domain);
            row["known_pose_coverage_pct"]=100.*project(*oracle,witness.rotation,donors,false).visible/pixels;
            row["known_pose_same_donors_pct"]=100.*project(*oracle,witness.rotation,localized,false).visible/pixels;
            row["reference_lens_domain_pct"]=100.*oracle->usable/pixels;
            const auto withheldSupport=missing::measureSupport(openPhoto(witness.jpeg,size));
            if (withheldSupport) {
                std::size_t missingActual=0,outsideActual=0;
                for (int y=0;y<size.height;++y) for (int x=0;x<size.width;++x) {
                    const bool predicted=domain.at<std::uint8_t>(y,x)!=0;
                    const bool actual=withheldSupport->contains_interpolation_taps({double(x),double(y)});
                    missingActual+=actual && !predicted;
                    outsideActual+=predicted && !actual;
                }
                row["withheld_aperture_not_in_predicted_domain_pixels"]=missingActual;
                row["predicted_domain_outside_withheld_aperture_pixels"]=outsideActual;
            }
        }
        if (!result.contains("image")) {
            row["reason"]=result.value("reason","no_render");
            measured.push_back(row);
            continue;
        }
        const auto suffix=std::to_string(slot);
        const auto encoded=cv::imread((trial/result.at("image").get<std::string>()).string(),cv::IMREAD_UNCHANGED);
        require(encoded.type()==CV_8UC4 && encoded.size()==size,"Invalid restoration raster");
        cv::Mat restored,alpha;
        cv::cvtColor(encoded,restored,cv::COLOR_BGRA2BGR);
        cv::extractChannel(encoded,alpha,3);
        const auto certainty=cv::imread((trial/result.at("uncertainty").get<std::string>()).string(),cv::IMREAD_GRAYSCALE);
        require(certainty.size()==size,"Invalid uncertainty raster");
        require(cv::countNonZero((alpha>0)!=(certainty>0))==0,"Coverage and uncertainty masks disagree");
        require(!domain.empty() && cv::countNonZero((alpha>0)&(domain==0))==0,"Restoration outside target domain");
        const auto original=openPhoto(witness.jpeg,size);
        cv::Mat featureMask;
        cv::erode(alpha,featureMask,cv::getStructuringElement(cv::MORPH_ELLIPSE,{17,17}));
        const auto quality=pixelQuality(restored,original,alpha,featureMask,findFeatures(original,featureMask));
        Json errors=Json::object();
        for (const auto& variant:result.at("variants")) {
            const auto coefficients=variant.at("camera_to_world").get<std::array<double,9>>();
            errors[variant.at("trajectory").get<std::string>()]=missing::angularError(gauge*Rotation(coefficients.data()),witness.rotation);
        }
        const auto trajectory=result.at("trajectory").get<std::string>();
        const auto angular=errors.at(trajectory).get<double>();
        const auto controls=quality.value("paired_controls",std::size_t{0});
        const auto median=quality.value("median_control_error_px",Json());
        row["trajectory"]=trajectory;
        row["pose_errors_deg"]=errors;
        row["selected_pose_error_deg"]=angular;
        row["actual_coverage_pct"]=result.at("visible_pct");
        row["unobserved_pct"]=100.-result.at("visible_pct").get<double>();
        row["cross_donor_colour_agreement_pct"]=100.*cv::countNonZero(certainty==2)/cv::countNonZero(domain);
        row["quality"]=quality;
        const bool passesWithheld=angular<=1. && controls>=20 && median.is_number() && median.get<double>()<=3.;
        const auto independentlyCheckable=result.value("survivor_pose_gate_pass",
            result.at("survivor_pose_validation_available").get<bool>() && result.at("status")!="pose_unvalidated");
        row["passes_withheld_geometry"]=passesWithheld;
        row["survivor_pose_validation_available"]=independentlyCheckable;
        row["passes_partial_geometry"]=passesWithheld && independentlyCheckable;
        if (!independentlyCheckable) row["reason"]="survivors_cannot_independently_check_pose";
        else if (!passesWithheld) row["reason"]="withheld_original_did_not_confirm_pose_or_control_points";
        auditPlate(output/("comparison-"+suffix+".jpg"),original,restored,certainty);
        measured.push_back(row);
    }
    std::ofstream out(output/"scores.json");
    require(bool(out),"Cannot write evaluation");
    out << Json({{"scene",truth.at("scene")},{"frames",measured},{"missing_slots",run.at("missing_slots")},
        {"longest_consecutive_missing_run",run.at("longest_consecutive_missing_run")},
        {"verified_ring_anchors",run.at("verified_ring_anchors")}}).dump(2) << '\n';
    return 0;
}

int recover(const fs::path& manifest, const fs::path& output) {
    std::ifstream input(manifest);
    const auto request = Json::parse(input);
    const auto ring = request.at("ring_slots").get<int>();
    const auto width = request.at("output_width").get<int>();
    const auto height = request.at("output_height").get<int>();
    const auto& optics = request.at("optics");
    const auto family = optics.at("projection").get<std::string>();
    require(ring >= 4 && ring <= 10 && width >= 2 && height >= 2 && width <= 1500 && height <= 2200,
            "Unsupported ring or target dimensions in this lab");
    require(family == "equisolid" || family == "equidistant", "Expected an equisolid or equidistant lens");
    const auto type = family == "equisolid" ? Projection::equisolid : Projection::equidistant;
    const Grid target({width,height}, optics.at("focal_per_short_side").get<double>(),
                      optics.at("radial_bend").get<double>(), type);
    std::vector<Donor> donors;
    std::vector<Knot> anchors;
    std::array<bool,255> seen{};
    for (const auto& frame : request.at("survivors")) {
        const auto slot = frame.at("slot").get<int>() - 1;
        require(slot >= 0 && slot < int(seen.size()) && !seen[slot], "Invalid or duplicate survivor slot");
        seen[slot] = true;
        const auto values = frame.at("camera_to_world").get<std::array<double,9>>();
        const Rotation pose(values.data());
        require(cv::norm(cv::Mat(pose * pose.t() - Rotation::eye())) < 1.e-5
                && cv::determinant(pose) > 0., "Survivor pose is not a rotation");
        const auto name = frame.at("jpeg").get<std::string>();
        donors.push_back({slot,pose.t(),openPhoto(manifest.parent_path()/name,target.size)});
        if (slot < ring) anchors.push_back({slot,toAngles(pose)});
    }
    std::ranges::sort(anchors,{},&Knot::slot);
    std::ranges::sort(donors,{},&Donor::slot);
    require(fs::create_directory(output), "Choose a new output directory");
    const auto choice = chooseModel(ring,anchors);
    Json frames = Json::array();
    for (int slot = 0; slot < ring; ++slot) {
        if (seen[slot]) continue;
        if (anchors.size() < 3) {
            frames.push_back({{"slot",slot+1},{"status","not_enough_pose_anchors"}});
            continue;
        }
        const int model = choice ? choice->selected : static_cast<int>(Trajectory::linear);
        const auto pose = interpolate(slot,ring,anchors);
        const auto reconstructed = project(target,rotationOf(pose,model),donors,true);
        const auto suffix = std::to_string(slot+1)+".png";
        imageWrite(output/("recovered-"+suffix),observedRgba(reconstructed));
        imageWrite(output/("owners-"+suffix),reconstructed.owner);
        imageWrite(output/("support-"+suffix),reconstructed.count);
        frames.push_back({{"slot",slot+1},{"status","approximation_unverified"},
            {"trajectory",trajectoryNames[model]},{"validation_available",choice.has_value()},
            {"visible_pct", 100. * reconstructed.visible/target.usable},
            {"unseen_pixels",target.usable-reconstructed.visible},
            {"image","recovered-"+suffix},{"owners","owners-"+suffix},{"support_count","support-"+suffix}});
    }
    std::ofstream report(output/"reconstruction.json");
    require(bool(report), "Cannot write restoration report");
    report << Json({{"model","calibrated_fixed_center_rotation"}, {"frames",frames},
        {"owner_encoding","0 unknown, positive = one-based donor slot"},
        {"unknown_region","transparent; no invented pixels"},
        {"quality_warning","Projection coverage is not a guarantee of photo accuracy. No missing photo is consulted."}}).dump(2) << '\n';
    std::cout << "Wrote " << frames.size() << " missing-slot decisions.\n";
    return 0;
}
}

int main(int argc, char** argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--repair-auto") {
        cv::setNumThreads(4);
        return repairCaptured(argv[2],argv[3]);
    }
    if (argc == 5 && std::string_view(argv[1]) == "--score-auto") {
        cv::setNumThreads(4);
        return evaluateAuto(argv[2],argv[3],argv[4]);
    }
    if (argc == 4 && std::string_view(argv[1]) == "--recover-auto") {
        cv::setNumThreads(4);
        const fs::path manifest(argv[2]);
        return recoverAuto(readJsonFile(manifest),manifest.parent_path(),argv[3]);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--estimate") {
        cv::setNumThreads(4);
        const fs::path file(argv[2]);
        std::ifstream input(file);
        std::cout << missing::calibrationEvidence(missing::calibrate(Json::parse(input),file.parent_path())).dump(2) << '\n';
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "--recover") {
        cv::setNumThreads(4);
        return recover(argv[2], argv[3]);
    }
    if (argc != 6) {
        std::cerr << "usage: missing_frame_lab JPEG_DIR POSES.csv OPTICS.json RING_SLOTS NEW_OUTPUT\n";
        return 2;
    }
    cv::setNumThreads(4);
    const auto originals = jpegFiles(argv[1]);
    const auto poses = readPoses(argv[2]);
    std::ifstream calibration(argv[3]);
    const auto optics = Json::parse(calibration);
    const int ring = std::stoi(argv[4]);
    require(ring >= 4 && ring <= 10 && originals.size() >= poses.size() &&
            poses.size() >= std::size_t(ring) && poses.size() < 255, "Invalid single-ring calibration");
    const auto family = optics.at("projection").get<std::string>();
    require(family == "equisolid" || family == "equidistant", "Expected an equisolid or equidistant lens");
    const auto lensType = family == "equisolid" ? Projection::equisolid : Projection::equidistant;
    const auto focal = optics.at("focal_per_short_side").get<double>();
    const auto bend = optics.at("radial_bend").get<double>();
    const fs::path output(argv[5]);
    require(fs::create_directory(output), "Choose a new output directory");
    const Grid sample({120, 180}, focal, bend, lensType), detail({600, 900}, focal, bend, lensType);

    std::ofstream csv(output/"coverage.csv");
    require(bool(csv), "Cannot write coverage report");
    csv << "removed,removed_slots,target_slot,pose_available,known_pose_observable_pct,"
           "linear_observable_pct,hermite_observable_pct,uniform_observable_pct,"
           "linear_pose_error_deg,hermite_pose_error_deg,uniform_pose_error_deg,selected_from_survivors\n";
    csv << std::setprecision(8) << std::fixed;
    Json singles = Json::array(), shapes = Json::array(), limits = Json::array();
    const auto full = (1u << ring) - 1;
    for (int missing = 1; missing <= ring; ++missing) {
        int scenarios = 0, located = 0;
        double worstOracle = 100., bestMinimumOracle = 0., worstLinear = 100., worstHermite = 100.;
        for (unsigned erased = 1; erased <= full; ++erased) {
            if (std::popcount(erased) != missing) continue;
            std::vector<Donor> donors;
            std::vector<Knot> anchors;
            std::string slots;
            for (int i = 0; i < int(poses.size()); ++i) {
                if (i < ring && (erased & (1u << i))) {
                    if (!slots.empty()) slots += '+';
                    slots += std::to_string(i + 1);
                    continue;
                }
                donors.push_back({i, poses[i].t(), missing == 1 ? openPhoto(originals[i], detail.size) : cv::Mat()});
                if (i < ring) anchors.push_back({i,toAngles(poses[i])});
            }
            const auto ratio = [](const Warp& render,const Grid& grid) {
                return double(render.visible) * 100. / double(grid.usable);
            };
            const bool canInterpolate = anchors.size() >= 3;
            const auto poseChoice = canInterpolate ? chooseModel(ring, anchors) : std::nullopt;
            ++scenarios;
            located += canInterpolate;
            double minOracle = 100.;
            for (int i = 0; i < ring; ++i) {
                if (!(erased & (1u << i))) continue;
                // The true pose is the benchmark's geometric oracle only.
                const auto oracle = ratio(project(sample, poses[i], donors, false), sample);
                minOracle = std::min(minOracle,oracle);
                csv << missing << ',' << slots << ',' << i+1 << ',' << canInterpolate << ',' << oracle;
                if (!canInterpolate) { csv << ",,,,,,,\n"; continue; }

                const auto estimate = interpolate(i, ring, anchors);
                const auto linear = ratio(project(sample, estimate.linear, donors, false),sample);
                const auto hermite = ratio(project(sample, estimate.hermite, donors, false),sample);
                const auto linearError = rotationError(estimate.linear, poses[i]);
                const auto hermiteError = rotationError(estimate.hermite, poses[i]);
                const auto uniform = ratio(project(sample, estimate.uniform, donors, false),sample);
                const auto uniformError = rotationError(estimate.uniform, poses[i]);
                worstLinear = std::min(worstLinear,linear);
                worstHermite = std::min(worstHermite,hermite);
                csv << ',' << linear << ',' << hermite << ',' << uniform << ',' << linearError << ',' << hermiteError << ','
                    << uniformError << ',' << (poseChoice ? trajectoryNames[poseChoice->selected] : "") << '\n';
                if (missing != 1) continue;

                const std::array choices{project(detail, estimate.linear, donors, true),
                    project(detail, estimate.hermite, donors, true), project(detail, estimate.uniform, donors, true)};
                const int winner = poseChoice->selected;
                const auto& chosen = choices[winner];
                // Open the withheld witness only after all predictions exist.
                const auto reference = openPhoto(originals[i], detail.size);
                const cv::Mat common = (choices[0].count > 0) & (choices[1].count > 0) & (choices[2].count > 0);
                cv::Mat featureMask;
                cv::erode(common, featureMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, {17,17}));
                const auto points = findFeatures(reference, featureMask);
                const auto stem = std::to_string(i+1);
                imageWrite(output/("recovered-"+stem+".png"), observedRgba(chosen));
                imageWrite(output/("owners-"+stem+".png"), chosen.owner);
                imageWrite(output/("support-"+stem+".png"), chosen.count);
                panel(output/("compare-"+stem+".jpg"),reference,choices,winner);
                const auto asJson=[](const Angles& a){return Json::array({a[0],a[1],a[2]});};
                singles.push_back({{"withheld",originals[i].filename().string()}, {"known_pose_visibility_pct",oracle},
                    {"linear_visibility_pct",ratio(choices[0],detail)}, {"hermite_visibility_pct",ratio(choices[1],detail)},
                    {"uniform_visibility_pct",ratio(choices[2],detail)}, {"selected_visibility_pct",ratio(chosen,detail)},
                    {"selected_two_or_more_sources_pct",100. * cv::countNonZero(chosen.count >= 2)/detail.usable},
                    {"linear_pose_error_deg",linearError}, {"hermite_pose_error_deg",hermiteError},
                    {"uniform_pose_error_deg",uniformError},{"selected_pose_error_deg",rotationError(rotationOf(estimate,winner),poses[i])},
                    {"selected_from_survivors",trajectoryNames[winner]},
                    {"survivor_pose_validation_medians_linear_hermite_uniform_deg",poseChoice->medians},
                    {"anchors_slot_zero_based_unwrapped",{estimate.leftSlot,estimate.rightSlot}},
                    {"derivative_before_deg_per_slot",asJson(estimate.leftVelocity)},
                    {"derivative_after_deg_per_slot",asJson(estimate.rightVelocity)},
                    {"linear_quality",pixelQuality(choices[0].colour,reference,common,featureMask,points)},
                    {"hermite_quality",pixelQuality(choices[1].colour,reference,common,featureMask,points)},
                    {"uniform_quality",pixelQuality(choices[2].colour,reference,common,featureMask,points)}});

            }
            worstOracle=std::min(worstOracle,minOracle);
            bestMinimumOracle=std::max(bestMinimumOracle,minOracle);
            shapes.push_back({{"removed",missing},{"slots",slots},{"lowest_target_oracle_visible_pct",minOracle}});
        }
        limits.push_back({{"removed",missing},{"scenarios",scenarios},{"pose_available_scenarios",located},
            {"worst_known_pose_visibility_pct",worstOracle},{"best_scenario_minimum_known_pose_visibility_pct",bestMinimumOracle},
            {"worst_linear_visibility_pct",located ? Json(worstLinear):Json(nullptr)},
            {"worst_hermite_visibility_pct",located ? Json(worstHermite):Json(nullptr)}});
    }
    std::ofstream report(output/"metrics.json");
    require(bool(report) && bool(csv), "Cannot finish report");
    report << Json({{"model","calibrated_fixed_center_rotation"}, {"ring_slots",ring},
        {"auxiliary_views_kept",poses.size()-ring},{"unused_uncalibrated_jpegs",originals.size()-poses.size()},
        {"lens",{{"projection",family},{"focal_per_short_side",focal},{"radial_bend",bend}}},
        {"coverage_grid",{sample.size.width,sample.size.height}}, {"pixel_comparison",{detail.size.width,detail.size.height}},
        {"limits",limits},{"patterns",shapes},{"single_losses",singles}}).dump(2) << '\n';
    std::cout << "Wrote " << singles.size() << " held-out comparisons and " << shapes.size() << " masks of losses.\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
