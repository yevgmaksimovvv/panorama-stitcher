#pragma once

#include "fisheye_factory_projection.hpp"

#include <limits>

namespace capture_calibration {

struct FactoryImuWindow {
    std::size_t samples = 0, acceleration_outliers = 0;
    double acceleration_min_g = 0., acceleration_p95_g = 0., acceleration_max_g = 0.;
    double rate_p95_degrees_per_second = 0.;
};

struct AdjacentGravityReference {
    int offset_ms;
    std::size_t samples;
    Ray down;
    double spread_degrees, travel_degrees;
    double uncertainty() const { return spread_degrees + travel_degrees; }
};

struct FactoryGravity {
    std::string_view status = "capture_imu_missing";
    std::optional<Ray> down = {};
    std::size_t samples = 0;
    double acceleration_g = 0., direction_p95_degrees = 0., rate_p95_degrees_per_second = 0.;
    std::vector<AdjacentGravityReference> adjacent{};
    std::optional<std::size_t> reference_index{};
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

struct TimedRate { std::int64_t relative_us; double degrees_per_second; bool clipped; };

inline FactoryGravity measure_imu_window(std::span<const std::uint8_t> metadata,
        std::span<const std::uint8_t> samples, const Calibration &calibration, FactoryImuWindow *window,
        int offset_ms, std::vector<TimedRate>* trace) {
    if (window)
        *window={};
    if (samples.empty())
        return {"capture_imu_missing"};
    std::string_view camera;
    std::uint64_t timestamp=0, raw=0, acceleration_range=0, rate_range=0;
    std::array<bool,4> found{};
    const bool v6=calibration.lenses[0].v6_distortion.has_value();
    std::array<std::optional<std::uint64_t>,2> photo_layout;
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
        } else if (v6 && (field.number==129 || field.number==130)) {
            auto &value=photo_layout[field.number-129];
            detail::expect(field.wire==0 && !value,"Invalid V6 photo IMU orientation field");
            value=field.integer;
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
    // The X6 photo mapping is in the unrotated packed JPEG's first lens.
    // A different encoded image rotation needs its own signed-axis proof.
    const bool x6_photo=camera=="Insta360 X6" && v6 && photo_layout[0]==2 && photo_layout[1]==1;
    const bool one_rs_v3=camera=="Insta360 OneRS" && !v6;
    if (!one_rs_v3 && !x6_photo)
        return {"capture_imu_axes_unsupported"};
    constexpr std::uint64_t window_us=100'000;
    if (raw!=1 || timestamp<window_us || timestamp>std::uint64_t(std::numeric_limits<std::int64_t>::max()) ||
        !acceleration_range || !rate_range || samples.size()%20!=0)
        return {"capture_imu_format_unsupported"};
    const auto offset_us=std::int64_t(offset_ms)*1000;
    if(offset_us<0 && timestamp<window_us+std::uint64_t(-offset_us))
        return {"capture_imu_exposure_not_bracketed"};
    const auto centre=offset_us<0 ? timestamp-std::uint64_t(-offset_us) : timestamp+std::uint64_t(offset_us);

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
        const auto channel=[&](std::size_t index) {
            const auto *bytes=record+8+2*index;
            return double(int(unsigned(bytes[0]) | (unsigned(bytes[1])<<8))-32768)/32768.;
        };
        const auto rate=[&]{return cv::norm(Ray(channel(3),channel(4),channel(5)))*double(rate_range);};
        if(trace && at<=timestamp+510'000 && (at>=timestamp || timestamp-at<=510'000)) {
            const auto clipped=[&](int axis){return channel(axis)<=-1. || channel(axis)>=32767./32768.;};
            trace->push_back({at>=timestamp ? std::int64_t(at-timestamp) : -std::int64_t(timestamp-at),rate(),
                              clipped(3)||clipped(4)||clipped(5)});
        }
        if (at<centre-window_us || at>=centre+window_us) continue;
        ++bins[(at-(centre-window_us))/(window_us/2)];
        const Ray raw_force(channel(0),channel(1),channel(2));
        const auto force=(x6_photo ? raw_force : to_lens*raw_force)*double(acceleration_range);
        // Oppose specific force in the output frame (x right, y down, z forward).
        const auto down=x6_photo ? Ray(force[2],-force[0],force[1])
                                 : Ray(force[1],-force[0],-force[2]);
        const auto g=cv::norm(force);
        const bool inconsistent=g<.9 || g>1.1;
        if (window) {
            magnitudes.push_back(g);
            window->acceleration_outliers+=inconsistent;
        } else if (inconsistent) {
            return {"capture_imu_acceleration_inconsistent"};
        }
        if (!inconsistent) {
            acceleration+=down;
            observed.push_back(down/g);
        }
        rates.push_back(rate());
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

// Estimate angular travel without assuming a gyro axis convention. Include
// the far edge of the reference window and require samples spanning both ends.
inline std::optional<double> gyro_travel(std::span<const TimedRate> trace,int offset_ms) {
    const std::int64_t end_us=std::int64_t(offset_ms+(offset_ms>0?100:-100))*1000;
    const auto lo=std::min<std::int64_t>(0,end_us), hi=std::max<std::int64_t>(0,end_us);
    if(trace.size()<2 || trace.front().relative_us>lo || trace.back().relative_us<hi) return {};
    double travel=0.;
    for(std::size_t i=1;i<trace.size();++i) {
        const auto& a=trace[i-1];const auto& b=trace[i];
        const auto dt=std::min(hi,b.relative_us)-std::max(lo,a.relative_us);
        if(dt<=0)continue;
        // A 50 ms source bin requires at least five observations.
        if(b.relative_us-a.relative_us>10'000 || a.clipped || b.clipped)return {};
        travel+=std::max(a.degrees_per_second,b.degrees_per_second)*double(dt)*1.e-6;
    }
    return travel;
}
} // namespace detail

inline FactoryGravity measure_capture_gravity(std::span<const std::uint8_t> metadata,
        std::span<const std::uint8_t> samples,const Calibration& calibration,FactoryImuWindow* window=nullptr,
        bool try_adjacent=false) {
    std::vector<detail::TimedRate> trace;
    auto shutter=detail::measure_imu_window(metadata,samples,calibration,window,0,try_adjacent?&trace:nullptr);
    if(!try_adjacent || shutter.status!="capture_imu_motion_during_exposure")return shutter;
    // Two consecutive, non-overlapping stationary intervals on at least one
    // side must support the exposure. Also check a lone witness on the other side.
    bool complete_pair=false;
    for(int sign:{-1,1}) {
        unsigned count=0;
        for(int distance:{200,400}) {
            const int offset=sign*distance;
            const auto ref=detail::measure_imu_window(metadata,samples,calibration,nullptr,offset,nullptr);
            if(!ref.down)continue;
            const auto travel=detail::gyro_travel(trace,offset);
            if(!travel || *travel+ref.direction_p95_degrees>1.5)return shutter;
            shutter.adjacent.push_back({offset,ref.samples,*ref.down,ref.direction_p95_degrees,*travel});
            ++count;
        }
        complete_pair |= count==2;
    }
    if(!complete_pair)return shutter;
    for(const auto& a:shutter.adjacent)for(const auto& b:shutter.adjacent){
        const double angle=std::atan2(cv::norm(a.down.cross(b.down)),a.down.dot(b.down))*180./pi;
        if(angle>1.5 || angle>a.uncertainty()+b.uncertainty())return shutter;
    }
    const auto best=std::ranges::min_element(shutter.adjacent,{},&AdjacentGravityReference::uncertainty);
    shutter.reference_index=std::size_t(best-shutter.adjacent.begin());
    return shutter;
}

inline FactoryGravity read_capture_gravity(const std::filesystem::path &path, const Calibration &calibration,
                                          FactoryImuWindow *window=nullptr,bool try_adjacent=false) {
    try {
        std::vector<std::uint8_t> imu;
        const auto metadata=detail::find_metadata(path,&imu);
        return measure_capture_gravity(metadata,imu,calibration,window,try_adjacent);
    } catch (const std::runtime_error &) {
        return {"capture_imu_invalid"};
    }
}

} // namespace capture_calibration
