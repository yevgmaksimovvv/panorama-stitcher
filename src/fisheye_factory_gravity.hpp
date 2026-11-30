#pragma once

#include "fisheye_factory_projection.hpp"

#include <limits>

namespace capture_calibration {

struct FactoryImuWindow {
    std::size_t samples = 0, acceleration_outliers = 0;
    double acceleration_min_g = 0., acceleration_p95_g = 0., acceleration_max_g = 0.;
    double rate_p95_degrees_per_second = 0.;
};

struct FactoryGravity {
    std::string_view status = "capture_imu_missing";
    std::optional<Ray> down = {};
    std::size_t samples = 0;
    double acceleration_g = 0., direction_p95_degrees = 0., rate_p95_degrees_per_second = 0.;
};

// Check agreement of the signed stationary measurement with the opposite
// nominal vertical. The observed directional spread reserves part of the
// visual tolerance rather than allowing an uncertain fractional correction.
inline bool supports_inverted_nominal_vertical(const FactoryGravity &measurement,double tolerance_degrees) {
    if (!measurement.down || (*measurement.down)[1]>=0. ||
        !(measurement.direction_p95_degrees>=0.))
        return false;
    const auto &down=*measurement.down;
    const auto deviation=std::atan2(std::hypot(down[0],down[2]),-down[1])*180./pi;
    return deviation+measurement.direction_p95_degrees<=tolerance_degrees;
}

namespace detail {

struct ImuField {
    std::uint64_t number, wire, integer;
    std::span<const std::uint8_t> bytes;
};

inline ImuField next_imu_field(std::span<const std::uint8_t> &message) {
    const auto key=varint(message);
    ImuField field{key>>3,key&7,0,{}};
    expect(field.number && field.number<(std::uint64_t(1)<<29),"Invalid IMU metadata field");
    if (field.wire==0) {
        field.integer=varint(message);
    } else {
        expect(field.wire==1 || field.wire==2 || field.wire==5,"Invalid IMU metadata encoding");
        const auto size=field.wire==2 ? varint(message) : field.wire==1 ? 8 : 4;
        expect(size<=message.size(),"Truncated IMU metadata");
        field.bytes=message.first(static_cast<std::size_t>(size));
        message=message.subspan(field.bytes.size());
    }
    return field;
}

inline double measured_p95(std::vector<double> data) {
    const auto position=data.begin()+(data.size()*95-1)/100;
    std::ranges::nth_element(data,position);
    return *position;
}

} // namespace detail

inline FactoryGravity measure_capture_gravity(std::span<const std::uint8_t> metadata,
        std::span<const std::uint8_t> samples, const Calibration &calibration, FactoryImuWindow *window=nullptr) {
    if (window)
        *window={};
    if (samples.empty())
        return {"capture_imu_missing"};
    std::string_view camera;
    std::uint64_t timestamp=0, raw=0, acceleration_range=0, rate_range=0;
    std::array<bool,4> found{};
    while (!metadata.empty()) {
        const auto field=detail::next_imu_field(metadata);
        if (field.number==2) {
            detail::expect(field.wire==2 && !found[0],"Invalid IMU camera model field");
            found[0]=true;
            camera={reinterpret_cast<const char *>(field.bytes.data()),field.bytes.size()};
        } else if (field.number==24 || field.number==62) {
            const auto index=field.number==24 ? 1 : 2;
            detail::expect(field.wire==0 && !found[index],"Invalid IMU timestamp or sample encoding");
            found[index]=true;
            (index==1 ? timestamp : raw)=field.integer;
        } else if (field.number==65) {
            detail::expect(field.wire==2 && !found[3],"Invalid IMU scale field");
            found[3]=true;
            auto config=field.bytes;
            while (!config.empty()) {
                const auto scale=detail::next_imu_field(config);
                if (scale.number!=1 && scale.number!=2)
                    continue;
                auto &value=scale.number==1 ? acceleration_range : rate_range;
                detail::expect(scale.wire==0 && scale.integer && !value,"Invalid IMU sample scale");
                value=scale.integer;
            }
        }
    }
    // The One RS two-lens V3 profile uses the yXZ convention after the
    // lens-0 rotation. Other camera / calibration layouts need their own proof.
    if (camera!="Insta360 OneRS")
        return {"capture_imu_axes_unsupported"};
    constexpr std::uint64_t window_us=100'000;
    if (raw!=1 || timestamp<window_us || timestamp>std::uint64_t(std::numeric_limits<std::int64_t>::max()) ||
        !acceleration_range || !rate_range || samples.size()%20!=0)
        return {"capture_imu_format_unsupported"};

    const auto [yaw,pitch,roll]=calibration.lenses.front().angles;
    const auto to_lens=turn_z(roll*pi/180.)*turn_y(pitch*pi/180.)*turn_x(yaw*pi/180.);
    std::vector<Ray> observed;
    std::vector<double> rates, magnitudes;
    Ray acceleration{};
    std::array<std::size_t,4> bins{};
    std::uint64_t prior=0;
    for (std::size_t i=0;i<samples.size();i+=20) {
        const auto *record=samples.data()+i;
        const auto at=std::uint64_t(detail::le32(record)) | (std::uint64_t(detail::le32(record+4))<<32);
        if (i && at<=prior)
            return {"capture_imu_timestamps_unordered"};
        prior=at;
        if (at<timestamp-window_us || at>=timestamp+window_us)
            continue;
        ++bins[(at-(timestamp-window_us))/(window_us/2)];
        const auto channel=[&](std::size_t index) {
            const auto *bytes=record+8+2*index;
            return double(int(unsigned(bytes[0]) | (unsigned(bytes[1])<<8))-32768)/32768.;
        };
        const auto specific_force=to_lens*Ray(channel(0),channel(1),channel(2))*double(acceleration_range);
        const auto g=cv::norm(specific_force);
        const bool inconsistent=g<.9 || g>1.1;
        if (window) {
            magnitudes.push_back(g);
            window->acceleration_outliers+=inconsistent;
        } else if (inconsistent) {
            return {"capture_imu_acceleration_inconsistent"};
        }
        // Oppose specific force in the optical frame (x right, y down, z forward).
        const Ray down(specific_force[1],-specific_force[0],-specific_force[2]);
        if (!inconsistent) {
            acceleration+=down;
            observed.push_back(down/g);
        }
        rates.push_back(cv::norm(Ray(channel(3),channel(4),channel(5)))*double(rate_range));
    }
    if (window && !magnitudes.empty()) {
        window->samples=magnitudes.size();
        const auto [minimum,maximum]=std::ranges::minmax_element(magnitudes);
        window->acceleration_min_g=*minimum;
        window->acceleration_p95_g=detail::measured_p95(magnitudes);
        window->acceleration_max_g=*maximum;
        window->rate_p95_degrees_per_second=detail::measured_p95(rates);
        if (window->acceleration_outliers)
            return {"capture_imu_acceleration_inconsistent"};
    }
    if (std::ranges::any_of(bins,[](auto count) {return count<5;}))
        return {"capture_imu_exposure_not_bracketed"};

    const Ray mean=cv::normalize(acceleration);
    std::vector<double> errors;
    errors.reserve(observed.size());
    for (const auto &sample:observed)
        errors.push_back(std::atan2(cv::norm(sample.cross(mean)),sample.dot(mean))*180./pi);
    FactoryGravity proof;
    proof.samples=observed.size();
    proof.acceleration_g=cv::norm(acceleration)/observed.size();
    proof.direction_p95_degrees=detail::measured_p95(std::move(errors));
    proof.rate_p95_degrees_per_second=detail::measured_p95(std::move(rates));
    if (proof.acceleration_g<.9 || proof.direction_p95_degrees>1.5 || proof.rate_p95_degrees_per_second>3.) {
        proof.status="capture_imu_motion_during_exposure";
        return proof;
    }
    proof.down=mean;
    proof.status="capture_imu_stationary";
    return proof;
}

inline FactoryGravity read_capture_gravity(const std::filesystem::path &path, const Calibration &calibration,
                                          FactoryImuWindow *window=nullptr) {
    try {
        std::vector<std::uint8_t> imu;
        const auto metadata=detail::find_metadata(path,&imu);
        return measure_capture_gravity(metadata,imu,calibration,window);
    } catch (const std::runtime_error &) {
        return {"capture_imu_invalid"};
    }
}

} // namespace capture_calibration
