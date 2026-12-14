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

std::vector<std::uint8_t> readings(std::array<int,3> force,int gyro_counts) {
    std::vector<std::uint8_t> data;
    for (std::uint64_t timestamp=900'000;timestamp<=1'100'000;timestamp+=2'000) {
        for (unsigned i=0;i<8;++i)
            data.push_back(static_cast<std::uint8_t>(timestamp>>(8*i)));
        for (const int value:{force[0],force[1],force[2],gyro_counts,0,0}) {
            const unsigned wire=value+32768;
            data.push_back(static_cast<std::uint8_t>(wire));
            data.push_back(static_cast<std::uint8_t>(wire>>8));
        }
    }
    return data;
}
std::vector<std::uint8_t> readings(int force_counts,int gyro_counts) {
    return readings({force_counts,0,0},gyro_counts);
}

// The shutter is at one second. Motion of the acceleration direction makes
// the central window fail its ordinary stationary test.
template<class Adjust>
std::vector<std::uint8_t> nearby_readings(Adjust adjust) {
    std::vector<std::uint8_t> data;
    for (int delta=-510'000;delta<=510'000;delta+=2'000) {
        std::array<int,6> channels{-1024,delta<100'000?(delta/2000%2==0?64:-64):0,0,0,0,0};
        if(!adjust(delta,channels))continue;
        const auto timestamp=std::uint64_t(1'000'000+delta);
        for(unsigned i=0;i<8;++i)data.push_back(std::uint8_t(timestamp>>(8*i)));
        for(int channel:channels){
            const auto code=unsigned(channel+32768);
            data.push_back(std::uint8_t(code));data.push_back(std::uint8_t(code>>8));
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

    const auto near_reference=[&](auto adjust){
        return measure_capture_gravity(info,nearby_readings(adjust),profile,nullptr,true);
    };
    const auto nominal=near_reference([](int,auto&){return true;});
    require(nominal.status=="capture_imu_motion_during_exposure" && !nominal.down &&
            nominal.reference_index && nominal.adjacent.size()==2 &&
            cv::norm(nominal.adjacent[*nominal.reference_index].down-Ray{0,-1,0})<1.e-10,
            "Nearby evidence must be separate from a rejected shutter measurement");
    require(!measure_capture_gravity(info,nearby_readings([](int,auto&){return true;}),profile).reference_index,
            "Default route started transporting neighbouring measurements");
    require(!near_reference([](int t,auto&){return t<302'000;}).reference_index,
            "One stationary interval supplied a transported axis");
    require(!near_reference([](int t,auto&){return t<22'000||t>42'000;}).reference_index,
            "Missing angular rates authorised transport");
    require(!near_reference([](int t,auto& c){if(t>=0&&t<80'000)c[3]=3200;return true;}).reference_index,
            "Large angular travel between shutter and reference was ignored");
    require(!near_reference([](int t,auto& c){if(t==42'000)c[3]=32767;return true;}).reference_index,
            "Clipped gyro samples authorised transport");
    require(!near_reference([](int t,auto& c){if(t< -100'000){c[0]=1024;c[1]=0;}return true;}).reference_index,
            "Opposite signed references were accepted");
    const auto preceding=near_reference([](int t,auto& c){
        if(t< -100'000)c[1]=0;
        if(t>=100'000)c[1]=(t/2000%2==0?64:-64);
        c[0]=1024;
        return true;
    });
    require(preceding.reference_index && preceding.adjacent.size()==2 &&
            preceding.adjacent[*preceding.reference_index].offset_ms<0 &&
            cv::norm(preceding.adjacent[*preceding.reference_index].down-Ray{0,1,0})<1.e-10,
            "The same transport must work before the shutter and with opposite gravity");

    Calibration x6{};
    x6.lenses[0].v6_distortion.emplace();
    x6.lenses[0].angles={0.,0.,90.};
    auto x6_info=metadata("Insta360 X6",1'000'000);
    require(measure_capture_gravity(x6_info,still,x6).status=="capture_imu_axes_unsupported",
            "V6 requires a known photo layout");
    append_varint(x6_info,129*8);
    append_varint(x6_info,2);
    append_varint(x6_info,130*8);
    append_varint(x6_info,1);
    const auto x6_readings=readings({-960,320,160},0);
    const auto oblique=measure_capture_gravity(x6_info,x6_readings,x6);
    require(oblique.down && cv::norm(*oblique.down-cv::normalize(Ray(160.,960.,320.)))<1e-12,
            "V6 gravity axes and signs must match the unrotated first photo lens");
    require(!measure_capture_gravity(x6_info,readings({-960,320,160},500),x6).down,
            "V6 cannot bypass the motion gate");
    require(!measure_capture_gravity(x6_info,still,profile).down,
            "An X6 model name alone cannot authorize V6 axes");
    require(!measure_capture_gravity(info,still,x6).down,
            "The One RS V3 signing rule cannot be applied to V6 optics");
    x6_info.back()=2;
    require(measure_capture_gravity(x6_info,x6_readings,x6).status=="capture_imu_axes_unsupported",
            "An unverified encoded rotation cannot use the unrotated signing rule");
    std::cout<<"Factory gravity checks passed\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
