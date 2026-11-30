#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace capture_calibration {
class MissingCameraTrailer final : public std::runtime_error {
public:
    MissingCameraTrailer() : std::runtime_error("JPEG lacks a supported camera trailer") {}
};

struct Lens {
    double xi,fx,fy,cx,cy;
    std::array<double,3> angles,translation,radial;
    std::array<double,2> tangential;
    int type;
    double angular_limit=0.;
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
inline std::string_view active_v3(std::span<const std::uint8_t> data) {
    std::string_view active;
    while (!data.empty()) {
        const auto key=varint(data);
        const auto field=key>>3;
        const auto wire=key&7;
        expect(field && field<(std::uint64_t(1)<<29),"Invalid metadata field");
        if (wire==0) {
            varint(data);
            continue;
        }
        expect(wire==1 || wire==2 || wire==5,"Unsupported metadata field encoding");
        const std::uint64_t size=wire==2 ? varint(data) : wire==1 ? 8 : 4;
        expect(size<=data.size(),"Truncated metadata field");
        if (field==54) {
            expect(wire==2 && active.empty() && size>0,"Invalid active calibration field");
            active={reinterpret_cast<const char *>(data.data()),static_cast<std::size_t>(size)};
        }
        data=data.subspan(static_cast<std::size_t>(size));
    }
    expect(!active.empty(),"Active lens calibration V3 is absent");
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

inline Calibration read_v3(const std::filesystem::path &path) {
    const auto record=detail::find_metadata(path);
    auto payload=detail::active_v3(record);
    std::array<std::string_view,40> fields{};
    for (std::size_t i=0;i<fields.size();++i) {
        const auto separator=payload.find('_');
        const bool last=i+1==fields.size();
        detail::expect(last==(separator==std::string_view::npos),"Bad two-lens calibration layout");
        fields[i]=payload.substr(0,separator);
        if (!last) payload.remove_prefix(separator+1);
    }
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
}
