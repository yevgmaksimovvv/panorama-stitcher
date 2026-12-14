#pragma once

#include "../third_party/insta360-v1/polynomial.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace capture_calibration {
class MissingCameraTrailer final : public std::runtime_error {
public:
    MissingCameraTrailer() : std::runtime_error("JPEG lacks a supported camera trailer") {}
};

class LegacyCameraCalibration final : public std::runtime_error {
public:
    LegacyCameraCalibration(int width,int height)
        : std::runtime_error("Legacy Insta360 V1 lens calibration requires validation from image overlap"),
          canvas{width,height} {}
    std::array<int,2> canvas;
};

struct Lens {
    double xi,fx,fy,cx,cy;
    std::array<double,3> angles,translation,radial;
    std::array<double,2> tangential;
    int type;
    double angular_limit=0.;
    std::optional<std::array<double,13>> v6_distortion{};
    bool legacy_v1_polynomial=false;
};
struct Calibration {
    std::array<Lens,2> lenses;
    int width,height;
    std::uint32_t flags;
};

namespace detail {
inline void expect(bool condition,const char *message) {
    if (!condition) throw std::runtime_error(message);
}
inline void read(std::ifstream &in,std::uint64_t at,std::span<std::uint8_t> bytes) {
    in.seekg(static_cast<std::streamoff>(at));
    in.read(reinterpret_cast<char *>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
    expect(bool(in),"Truncated camera metadata");
}
inline std::uint32_t le32(const std::uint8_t *p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1])<<8) |
           (std::uint32_t(p[2])<<16) | (std::uint32_t(p[3])<<24);
}
inline std::uint64_t varint(std::span<const std::uint8_t> &data) {
    std::uint64_t result=0;
    for (unsigned shift=0;shift<=63;shift+=7) {
        expect(!data.empty(),"Truncated metadata varint");
        const auto byte=data.front();
        data=data.subspan(1);
        expect(shift<63 || byte<=1,"Metadata varint overflows");
        result|=std::uint64_t(byte&127)<<shift;
        if (!(byte&128)) return result;
    }
    throw std::runtime_error("Invalid metadata varint");
}
inline std::string_view active_calibration(std::span<const std::uint8_t> data,std::uint64_t requested) {
    std::string_view active;
    while (!data.empty()) {
        const auto key=varint(data);
        const auto field=key>>3;
        const auto wire=key&7;
        expect(field && field<(std::uint64_t(1)<<29),"Invalid metadata field");
        if (wire==0) {
            expect(field!=requested,"Invalid active calibration field");
            varint(data);
            continue;
        }
        expect(wire==1 || wire==2 || wire==5,"Unsupported metadata field encoding");
        const std::uint64_t size=wire==2 ? varint(data) : wire==1 ? 8 : 4;
        expect(size<=data.size(),"Truncated metadata field");
        if (field==requested) {
            expect(wire==2 && active.empty() && size>0,"Invalid active calibration field");
            active={reinterpret_cast<const char *>(data.data()),static_cast<std::size_t>(size)};
        }
        data=data.subspan(static_cast<std::size_t>(size));
    }
    return active;
}
inline std::vector<std::uint8_t> find_metadata(const std::filesystem::path &path,
                                              std::vector<std::uint8_t> *raw_imu = nullptr) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto end=in.tellg();
    constexpr std::uint64_t footer_size=72;
    expect(end>=std::streamoff(footer_size+4),"Input is too short for a camera JPEG");
    const auto size=static_cast<std::uint64_t>(end);
    std::array<std::uint8_t,footer_size> footer{};
    read(in,size-footer_size,footer);
    constexpr std::string_view signature="8db42d694ccc418790edff439fe026bf";
    if (std::string_view(reinterpret_cast<const char *>(footer.data()+40),32)!=signature)
        throw MissingCameraTrailer{};
    expect(le32(footer.data()+36)==3,"JPEG lacks a supported camera trailer");
    const auto extra=le32(footer.data()+32);
    expect(extra>=footer_size && extra<=size-4,"Invalid camera trailer size");
    const auto start=size-extra;
    std::array<std::uint8_t,2> marker{};
    read(in,0,marker);
    expect(marker==std::array<std::uint8_t,2>{255,216},"Expected a packed JPEG");
    read(in,start-2,marker);
    expect(marker==std::array<std::uint8_t,2>{255,217},"Camera trailer is outside the supported JPEG layout");

    std::vector<std::uint8_t> metadata;
    bool imu_seen=false;
    constexpr std::size_t limit=128;
    std::size_t records=0;
    for (auto at=size-footer_size; at>start;) {
        std::array<std::uint8_t,6> record{};
        expect(at-start>=record.size() && ++records<=limit,"Invalid camera record chain");
        const auto descriptor=at-record.size();
        read(in,descriptor,record);
        const auto length=le32(record.data()+2);
        expect(length<=descriptor-start,"Camera record exceeds its trailer");
        expect(record[1]!=0,"Indexed calibration trailers require a different reader");
        at=descriptor-length;
        if (raw_imu && record[1]==3) {
            if (!imu_seen && record[0]==0 && length>0 && length<=1024*1024 && length%20==0) {
                raw_imu->resize(length);
                read(in,at,*raw_imu);
            } else {
                raw_imu->clear();
            }
            imu_seen=true;
        }
        if (record[1]!=1) continue;
        expect(record[0]==1 && length>0 && length<=65536 && metadata.empty(),"Unsupported calibration record");
        metadata.resize(length);
        read(in,at,metadata);
    }
    expect(!metadata.empty(),"Camera calibration record is missing");
    return metadata;
}
template<class T>
T parse(std::string_view text) {
    T n{};
    const auto [next,status]=std::from_chars(text.data(),text.data()+text.size(),n);
    expect(status==std::errc{} && next==text.data()+text.size() && std::isfinite(n),"Invalid camera coefficient");
    return n;
}
}

template<std::size_t Size>
std::array<std::string_view,Size> calibration_fields(std::string_view payload) {
    std::array<std::string_view,Size> fields{};
    for (std::size_t i=0;i<fields.size();++i) {
        const auto separator=payload.find('_');
        const bool last=i+1==fields.size();
        detail::expect(last==(separator==std::string_view::npos),"Bad two-lens calibration layout");
        fields[i]=payload.substr(0,separator);
        if (!last) payload.remove_prefix(separator+1);
    }
    return fields;
}

inline Calibration parse_v3(std::string_view payload) {
    const auto fields=calibration_fields<40>(payload);
    detail::expect(detail::parse<unsigned>(fields[0])==2,"Calibration does not describe two lenses");
    Calibration result{};
    result.flags=detail::parse<std::uint32_t>(fields.back());
    detail::expect((result.flags>>16)==3 && ((result.flags>>8)&255)!=5,
                   "Unsupported calibration generation or mirror layout");
    for (std::size_t i=0;i<2;++i) {
        const auto part=std::span(fields).subspan(1+i*19,19);
        const int width=detail::parse<int>(part[16]),height=detail::parse<int>(part[17]);
        if (i==0) {result.width=width;result.height=height;}
        detail::expect(width>=2 && height>=2 && width==result.width && height==result.height && width%2==0,
                       "Packed sensor dimensions do not agree");
        auto &lens=result.lenses[i];
        lens={detail::parse<double>(part[0]),detail::parse<double>(part[1]),detail::parse<double>(part[2]),
              detail::parse<double>(part[3])-double(width/2)*i,detail::parse<double>(part[4]),{},{},{},{},
              detail::parse<int>(part[18])};
        for (std::size_t d=0;d<3;++d) {
            lens.angles[d]=detail::parse<double>(part[5+d]);
            lens.translation[d]=detail::parse<double>(part[8+d]);
            lens.radial[d]=detail::parse<double>(part[11+d]);
        }
        for (std::size_t d=0;d<2;++d) lens.tangential[d]=detail::parse<double>(part[14+d]);
        detail::expect(lens.xi>0. && lens.fx>0. && lens.fy>0. &&
                       lens.cx>0. && lens.cx<width/2 && lens.cy>0. && lens.cy<height &&
                       std::ranges::all_of(lens.angles,[](double n){return std::abs(n)<=360.;}),
                       "Camera parameters outside the packed sensor domain");
    }
    return result;
}

inline Calibration parse_v6(std::string_view payload) {
    const auto fields=calibration_fields<56>(payload);
    detail::expect(detail::parse<unsigned>(fields.front())==2,"V6 calibration does not describe two lenses");
    Calibration result{};
    result.flags=detail::parse<std::uint32_t>(fields.back());
    detail::expect((result.flags>>16)==6,"Unsupported V6 generation");
    for(std::size_t i=0;i<2;++i){
        const auto part=std::span(fields).subspan(1+i*27,27);
        const int width=detail::parse<int>(part[24]),height=detail::parse<int>(part[25]);
        if(i==0){result.width=width;result.height=height;}
        detail::expect(height>=2 && width>0 && width%2==0 && width/2==height &&
                       width==result.width && height==result.height,"Invalid V6 calibration canvas");
        auto &lens=result.lenses[i];
        lens={detail::parse<double>(part[0]),detail::parse<double>(part[1]),detail::parse<double>(part[2]),
              detail::parse<double>(part[3])-double(width/2)*i,detail::parse<double>(part[4]),{},{},{},{},
              detail::parse<int>(part[26])};
        for(std::size_t n=0;n<3;++n){
            lens.angles[n]=detail::parse<double>(part[5+n]);
            lens.translation[n]=detail::parse<double>(part[8+n]);
        }
        auto &distortion=lens.v6_distortion.emplace();
        for(std::size_t n=0;n<distortion.size();++n)distortion[n]=detail::parse<double>(part[11+n]);
        detail::expect(lens.xi>0. && lens.fx>0. && lens.fy>0. &&
                       lens.cx>0. && lens.cx<width/2 && lens.cy>0. && lens.cy<height &&
                       std::ranges::all_of(lens.angles,[](double n){return std::abs(n)<=360.;}),
                       "V6 camera parameters outside the packed sensor domain");
    }
    return result;
}

inline Calibration read_insta360_calibration(const std::filesystem::path &path,bool allow_legacy_v1=false) {
    const auto record=detail::find_metadata(path);
    if(const auto v3=detail::active_calibration(record,54);!v3.empty())
        return parse_v3(v3);
    if(const auto v6=detail::active_calibration(record,111);!v6.empty())
        return parse_v6(v6);
    if(const auto v1=detail::active_calibration(record,5);std::ranges::count(v1,'_')==15) {
        const auto fields=calibration_fields<16>(v1);
        const auto width=detail::parse<int>(fields[13]),height=detail::parse<int>(fields[14]);
        detail::expect(detail::parse<unsigned>(fields.front())==2 &&
                       width>0 && height>=2 && width%2==0 && width/2==height,
                       "Invalid V1 two-lens calibration canvas");
        std::array<double,12> values{};
        std::ranges::transform(std::span(fields).subspan(1,12),values.begin(),detail::parse<double>);
        const auto flags=detail::parse<std::uint32_t>(fields.back());
        if (allow_legacy_v1 && flags==0x913 &&
            detail::active_calibration(record,2)=="Insta360 One2") {
            Calibration result{{},width,height,flags};
            for (std::size_t f=0;f<2;++f) {
                const auto lens=std::span(values).subspan(6*f,6);
                const auto radius=lens[0],x=lens[1]-(width/2.)*f,y=lens[2];
                detail::expect(radius>0. && radius<=height && x>0. && x<width/2 && y>0. && y<height &&
                    std::ranges::all_of(lens.subspan(3),[](double value){return std::abs(value)<=360.;}),
                    "Legacy V1 lens geometry lies outside its stored sensor");
                result.lenses[f]={0.,radius,radius,x,y,{lens[3],lens[4],lens[5]},{},{},{},19,
                    panorama::third_party::insta360_v1::reference_half_angle*std::numbers::pi/180.,{},true};
            }
            return result;
        }
        throw LegacyCameraCalibration(width,height);
    }
    throw std::runtime_error("Active lens calibration V3 is absent");
}
}
