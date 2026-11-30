#include "fisheye_factory_gravity.hpp"

#include <iostream>

namespace {
using namespace capture_calibration;

void require(bool condition,const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void append_varint(std::vector<std::uint8_t> &data,std::uint64_t value) {
    while (value>127) {
        data.push_back(static_cast<std::uint8_t>(value|128));
        value>>=7;
    }
    data.push_back(static_cast<std::uint8_t>(value));
}

std::vector<std::uint8_t> metadata(std::string_view camera,std::uint64_t timestamp) {
    std::vector<std::uint8_t> data{18,static_cast<std::uint8_t>(camera.size())};
    data.insert(data.end(),camera.begin(),camera.end());
    append_varint(data,24*8);
    append_varint(data,timestamp);
    append_varint(data,62*8);
    append_varint(data,1);
    append_varint(data,65*8+2);
    const std::array<std::uint8_t,6> config{5,8,32,16,208,15};
    data.insert(data.end(),config.begin(),config.end());
    return data;
}

std::vector<std::uint8_t> readings(int force_counts,int gyro_counts) {
    std::vector<std::uint8_t> data;
    for (std::uint64_t timestamp=900'000;timestamp<=1'100'000;timestamp+=2'000) {
        for (unsigned i=0;i<8;++i)
            data.push_back(static_cast<std::uint8_t>(timestamp>>(8*i)));
        for (const int value:{force_counts,0,0,gyro_counts,0,0}) {
            const unsigned wire=value+32768;
            data.push_back(static_cast<std::uint8_t>(wire));
            data.push_back(static_cast<std::uint8_t>(wire>>8));
        }
    }
    return data;
}
} // namespace

int main() try {
    Calibration profile{};
    profile.lenses[0].angles={0.,0.,180.};
    const auto info=metadata("Insta360 OneRS",1'000'000);
    const auto still=readings(-1024,0);
    const auto normal=measure_capture_gravity(info,still,profile);
    require(normal.down && normal.samples==100 && cv::norm(*normal.down-Ray(0.,-1.,0.))<1e-12,
            "Stationary gravity must preserve the signed lens-0 orientation");
    const auto flipped=measure_capture_gravity(info,readings(1024,0),profile);
    require(flipped.down && cv::norm(*flipped.down-Ray(0.,1.,0.))<1e-12,
            "The opposite physical orientation must produce the opposite axis");
    require(measure_capture_gravity(info,readings(-1024,500),profile).status=="capture_imu_motion_during_exposure",
            "A moving camera must not provide a gravity axis");
    require(measure_capture_gravity(info,readings(-512,0),profile).status=="capture_imu_acceleration_inconsistent",
            "Incorrect acceleration magnitude must fail");
    require(measure_capture_gravity(metadata("Unverified",1'000'000),still,profile).status=="capture_imu_axes_unsupported",
            "Unverified camera orientation must fail");
    require(measure_capture_gravity(metadata("Insta360 OneRS",10'000'000),still,profile).status=="capture_imu_exposure_not_bracketed",
            "Unrelated samples must not orient the exposure");
    auto time_reversal=still;
    std::copy_n(time_reversal.begin(),8,time_reversal.begin()+20);
    require(measure_capture_gravity(info,time_reversal,profile).status=="capture_imu_timestamps_unordered",
            "Repeated timestamps must fail");
    constexpr double visual_tolerance=1.5;
    require(supports_inverted_nominal_vertical(normal,visual_tolerance) &&
            !supports_inverted_nominal_vertical(flipped,visual_tolerance),
            "Only the signed inversion may retain the opposite nominal vertical");
    auto tilted=normal;
    tilted.down=turn_z(pi/180.)**normal.down;
    tilted.direction_p95_degrees=.25;
    require(supports_inverted_nominal_vertical(tilted,visual_tolerance),
            "The measured tilt and spread may jointly support the inverted vertical");
    tilted.direction_p95_degrees=.75;
    require(!supports_inverted_nominal_vertical(tilted,visual_tolerance),
            "The directional spread must consume part of the tolerance");
    tilted.down.reset();
    require(!supports_inverted_nominal_vertical(tilted,visual_tolerance),
            "A rejected gravity measurement cannot invert the visual axis");
    std::cout<<"Eleven gravity checks passed\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
