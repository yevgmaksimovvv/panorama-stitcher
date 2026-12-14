#include "panorama/fisheye_device_aperture.hpp"

#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <numbers>
#include <ranges>
#include <sstream>
#include <stdexcept>

namespace panorama {
namespace {
constexpr unsigned lens_count=6;
constexpr std::size_t sensor_width=4000,sensor_height=3000;
constexpr Point2d sensor_centre{(sensor_width-1)*.5,(sensor_height-1)*.5};
constexpr std::string_view ledger_version="insta360-pro2-aperture-v1";

struct CaptureStamp {
    std::string camera,time;
    unsigned slot;
};

std::optional<unsigned> original_lens_slot(const std::filesystem::path &file) {
    auto extension=file.extension().string();
    for (auto &letter:extension)
        if (letter>='A' && letter<='Z')
            letter=char(letter-'A'+'a');
    const auto stem=file.stem().string();
    if ((extension!=".jpg" && extension!=".jpeg") || !stem.starts_with("origin_"))
        return {};
    const auto suffix=std::string_view(stem).substr(7);
    const auto at=suffix.find('_');
    const auto frame=at==std::string_view::npos ? suffix : suffix.substr(at+1);
    if (frame.size()!=1 || frame[0]<'1' || frame[0]>'6')
        return {};
    if (at!=std::string_view::npos &&
        (!at || !std::ranges::all_of(suffix.substr(0,at),[](char c){return c>='0' && c<='9';})))
        return {};
    return unsigned(frame[0]-'1');
}

struct ExifFields {
    std::string make,model,software,time,capture_time;
    unsigned orientation=1;
};

std::optional<ExifFields> read_ifd(std::span<const std::uint8_t> data,bool read_capture_time) {
    // JPEG APP1 uses a TIFF directory. Every entry and indirect string is
    // bounded by the segment before it is read.
    if (data.size()<8 || !((data[0]=='I' && data[1]=='I') || (data[0]=='M' && data[1]=='M')))
        return {};
    const bool little=data[0]=='I';
    const auto integer=[&](std::size_t offset,unsigned bytes) {
        std::uint32_t value=0;
        for (unsigned i=0;i<bytes;++i)
            value=(value<<8)|data[offset+(little ? bytes-1-i : i)];
        return value;
    };
    const auto directory=integer(4,4);
    if (integer(2,2)!=42 || directory<8 || directory>data.size()-2)
        return {};
    const auto count=integer(directory,2);
    if (count>(data.size()-directory-2)/12)
        return {};
    const auto ascii=[&](std::size_t entry)->std::optional<std::string> {
        const auto type=integer(entry+2,2),length=integer(entry+4,4);
        if (type!=2 || !length || length>128)
            return {};
        const std::size_t offset=length<=4 ? entry+8 : integer(entry+8,4);
        if (offset>data.size() || length>data.size()-offset || data[offset+length-1]!=0)
            return {};
        const auto value=data.subspan(offset,length-1);
        if (!std::ranges::all_of(value,[](auto byte){return byte>=32 && byte<=126;}))
            return {};
        return std::string(value.begin(),value.end());
    };
    ExifFields fields;
    std::size_t exif_directory=0;
    for (std::size_t i=0;i<count;++i) {
        const auto entry=directory+2+12*i;
        const auto tag=integer(entry,2),type=integer(entry+2,2),length=integer(entry+4,4);
        std::string *target=nullptr;
        switch (tag) {
        case 0x010f: target=&fields.make; break;
        case 0x0110: target=&fields.model; break;
        case 0x0131: target=&fields.software; break;
        case 0x0132: target=&fields.time; break;
        case 0x8769:
            if (read_capture_time && type==4 && length==1)
                exif_directory=integer(entry+8,4);
            break;
        case 0x0112:
            if (type!=3 || length!=1)
                return {};
            fields.orientation=integer(entry+8,2);
            break;
        default: break;
        }
        if (!target)
            continue;
        const auto value=ascii(entry);
        if (!target->empty() || !value)
            return {};
        *target=*value;
    }
    if (exif_directory>=8 && exif_directory!=directory && exif_directory<=data.size()-2) {
        const auto entries=integer(exif_directory,2);
        if (entries<=(data.size()-exif_directory-2)/12) {
            for (std::size_t i=0;i<entries;++i) {
                const auto entry=exif_directory+2+12*i;
                if (integer(entry,2)==0x9003) {
                    fields.capture_time=ascii(entry).value_or(std::string{});
                    break;
                }
            }
        }
    }
    return fields;
}

template<class Visitor>
void visit_jpeg_app1(const std::filesystem::path &file,Visitor visit) {
    std::ifstream in(file,std::ios::binary);
    if (in.get()!=0xff || in.get()!=0xd8)
        return;
    std::size_t inspected=2;
    constexpr std::size_t header_budget=1024*1024;
    while (inspected<header_budget && in.get()==0xff) {
        ++inspected;
        int marker;
        do {
            marker=in.get();
            ++inspected;
        } while (marker==0xff && inspected<header_budget);
        if (marker<0xc0 || marker==0xda || marker==0xd9 || inspected>=header_budget)
            return;
        const int high=in.get(),low=in.get();
        if (high<0 || low<0)
            return;
        const int length=high*256+low;
        if (length<2 || std::size_t(length)>header_budget-inspected)
            return;
        inspected+=length;
        if (marker!=0xe1) {
            in.ignore(length-2);
            continue;
        }
        std::vector<std::uint8_t> segment(length-2);
        if (!in.read(reinterpret_cast<char *>(segment.data()),length-2))
            return;
        if (visit(std::span<const std::uint8_t>(segment)))
            return;
    }
}

std::optional<ExifFields> jpeg_exif(const std::filesystem::path &file,bool read_capture_time=false) {
    std::optional<ExifFields> fields;
    constexpr std::array<std::uint8_t,6> exif{'E','x','i','f',0,0};
    visit_jpeg_app1(file,[&](std::span<const std::uint8_t> segment) {
        if (segment.size()<exif.size() || !std::ranges::equal(segment.first(exif.size()),exif))
            return false;
        fields=read_ifd(segment.subspan(exif.size()),read_capture_time);
        return true;
    });
    return fields;
}

bool xml_space(char ch) {
    return ch==' ' || ch=='\r' || ch=='\n' || ch=='\t';
}

bool has_standard_xmp_projection(std::string_view xmp) {
    // Only the standard GPano spelling in JPEG's main XMP packet is used.
    // Unknown or malformed packets are left to ordinary sensor intake.
    struct Element {std::string_view name;bool gpano_namespace;};
    std::vector<Element> elements;
    bool saw_projection=false,equirectangular=true;
    const auto observe=[&](std::string_view value) {
        saw_projection=true;
        equirectangular &= value=="equirectangular";
    };
    for (std::size_t next; (next=xmp.find('<'))!=std::string_view::npos;) {
        xmp.remove_prefix(next+1);
        const auto skip=[&](std::string_view close) {
            const auto end=xmp.find(close);
            if(end==std::string_view::npos)return false;
            xmp.remove_prefix(end+close.size());
            return true;
        };
        if(xmp.starts_with("!--")) {
            if(!skip("-->"))return false;
            continue;
        }
        if(xmp.starts_with("?")) {
            if(!skip("?>"))return false;
            continue;
        }
        if(xmp.starts_with("!"))return false;
        if(xmp.starts_with("/")) {
            const auto close=xmp.find('>');
            if(close==std::string_view::npos || elements.empty())return false;
            auto closing_name=xmp.substr(1,close-1);
            while(!closing_name.empty() && xml_space(closing_name.back()))closing_name.remove_suffix(1);
            if(closing_name!=elements.back().name)return false;
            elements.pop_back();
            xmp.remove_prefix(close+1);
            continue;
        }
        const auto end_name=xmp.find_first_of(" \r\n\t/>");
        if(end_name==std::string_view::npos || end_name==0)return false;
        const auto element=xmp.substr(0,end_name);
        bool has_gpano=!elements.empty() && elements.back().gpano_namespace;
        std::optional<std::string_view> projection_attribute;
        xmp.remove_prefix(end_name);
        while (!xmp.empty() && xml_space(xmp.front()))xmp.remove_prefix(1);
        while(!xmp.empty() && xmp.front()!='/' && xmp.front()!='>') {
            const auto equals=xmp.find_first_of("=<>");
            if(equals==std::string_view::npos || xmp[equals]!='=')return false;
            auto key=xmp.substr(0,equals);
            while(!key.empty() && xml_space(key.back()))key.remove_suffix(1);
            if(key.empty() || key.find_first_of(" \r\n\t")!=std::string_view::npos)return false;
            xmp.remove_prefix(equals+1);
            while(!xmp.empty() && xml_space(xmp.front()))xmp.remove_prefix(1);
            if(xmp.empty() || (xmp.front()!='\'' && xmp.front()!='"'))return false;
            const auto quote=xmp.front();
            xmp.remove_prefix(1);
            const auto end=xmp.find(quote);
            if(end==std::string_view::npos)return false;
            const auto value=xmp.substr(0,end);
            if(key=="xmlns:GPano")
                has_gpano=value=="http://ns.google.com/photos/1.0/panorama/";
            if(key=="GPano:ProjectionType") {
                if(projection_attribute)return false;
                projection_attribute=value;
            }
            xmp.remove_prefix(end+1);
            while(!xmp.empty() && xml_space(xmp.front()))xmp.remove_prefix(1);
        }
        if(xmp.empty())return false;
        const auto self_closing=xmp.front()=='/';
        if(self_closing)xmp.remove_prefix(1);
        if(!xmp.starts_with(">"))return false;
        xmp.remove_prefix(1);
        if(!self_closing) elements.push_back({element,has_gpano});
        if(has_gpano && projection_attribute)observe(*projection_attribute);
        if(has_gpano && element=="GPano:ProjectionType" && !self_closing) {
            const auto close=xmp.find("<");
            if(close==std::string_view::npos || !xmp.substr(close).starts_with("</GPano:ProjectionType>"))
                return false;
            auto value=xmp.substr(0,close);
            while(!value.empty() && xml_space(value.front()))value.remove_prefix(1);
            while(!value.empty() && xml_space(value.back()))value.remove_suffix(1);
            observe(value);
        }
    }
    return elements.empty() && saw_projection && equirectangular;
}

std::optional<ExifFields> pro2_metadata(const std::filesystem::path &original) {
    const auto fields=jpeg_exif(original);
    if (!fields || fields->make!="Insta360" || fields->model!="Insta360 Pro2" ||
        !fields->software.starts_with("sn=") || fields->time.size()!=19 || fields->orientation!=1)
        return {};
    const auto suffix=fields->software.find('_',3);
    if (suffix==std::string::npos || suffix==3 ||
        !std::ranges::all_of(std::string_view(fields->software).substr(3,suffix-3),[](char c){
            return (c>='A' && c<='Z') || (c>='a' && c<='z') || (c>='0' && c<='9');
        }))
        return {};
    return fields;
}

std::optional<CaptureStamp> stamp(const std::filesystem::path &original) {
    const auto slot=original_lens_slot(original);
    if (!slot)
        return {};
    const auto fields=pro2_metadata(original);
    if (!fields)
        return {};
    // Match the entire device and firmware token, without logging its serial.
    return CaptureStamp{fields->software,fields->time,*slot};
}

std::optional<unsigned> bracket_number(const std::filesystem::path &file) {
    const auto stem=file.stem().string();
    const auto separator=stem.rfind('_');
    if (separator==std::string::npos || separator<=7)
        return {};
    const auto last=stem.data()+separator;
    unsigned bracket=0;
    const auto [end,error]=std::from_chars(stem.data()+7,last,bracket);
    return error==std::errc{} && end==last && bracket ? std::optional(bracket) : std::nullopt;
}

std::size_t disk_centres(const CircularFisheyeAperture &disk,const RgbImage &image) {
    std::size_t count=0;
    for (std::size_t y=0;y<image.height;++y) {
        const auto dy=double(y)-disk.centre.y;
        const auto dx2=disk.usable_radius*disk.usable_radius-dy*dy;
        if (dx2<0)
            continue;
        const auto dx=std::sqrt(dx2);
        const auto left=std::max(0.,std::ceil(disk.centre.x-dx));
        const auto right=std::min(double(image.width-1),std::floor(disk.centre.x+dx));
        if (left<=right)
            count+=std::size_t(right-left)+1;
    }
    return count;
}

std::optional<FisheyeAcquiredAperture> exposure_aperture(const RgbImage &image) {
    const auto measured=measure_fisheye_aperture(image,true,true);
    if (measured.aperture || measured.rectangular_corners)
        return FisheyeAcquiredAperture{image.width,image.height,measured.aperture};
    if (const auto inset=measure_rectangular_aperture_inset(image))
        return FisheyeAcquiredAperture{image.width,image.height,{},*inset};
    return {};
}

double luma(const RgbImage &image,int x,int y) {
    const auto p=3*(std::size_t(y)*image.width+x);
    return .2126*image.pixels[p]+.7152*image.pixels[p+1]+.0722*image.pixels[p+2];
}

double bracket_correlation(const RgbImage &primary,const RgbImage &other,int x,int y,int dx,int dy) {
    constexpr int radius=7,step=2,count=(2*radius+1)*(2*radius+1);
    double sa=0.,sb=0.,aa=0.,bb=0.,ab=0.;
    for (int j=-radius;j<=radius;++j)
        for (int i=-radius;i<=radius;++i) {
            const auto a=luma(primary,x+i*step,y+j*step);
            const auto b=luma(other,x+i*step+dx,y+j*step+dy);
            sa+=a;
            sb+=b;
            aa+=a*a;
            bb+=b*b;
            ab+=a*b;
        }
    const auto variance_a=aa-sa*sa/count,variance_b=bb-sb*sb/count;
    if (variance_a<count*9. || variance_b<count*9.)
        return -1.;
    return (ab-sa*sb/count)/std::sqrt(variance_a*variance_b);
}

bool bracket_identity_confirmed(const RgbImage &primary,const RgbImage &other) {
    const auto first=prepare_working_rgb(primary,750'000).image;
    const auto second=prepare_working_rgb(other,750'000).image;
    std::array<std::array<std::size_t,4>,2> matched{},shifted{};
    // Test image coordinates directly. The two disjoint grids have to
    // independently support zero displacement despite the change in exposure.
    constexpr int grid_start=80,grid_step=55,search=7;
    const auto mid_x=int(first.width)/2,mid_y=int(first.height)/2;
    for (int y=grid_start;y<int(first.height)-grid_start;y+=grid_step)
        for (int x=grid_start;x<int(first.width)-grid_start;x+=grid_step) {
            if (std::hypot(x-mid_x,y-mid_y)>first.height*.47)
                continue;
            const auto identity=bracket_correlation(first,second,x,y,0,0);
            auto outside=-1.;
            for (int dy=-search;dy<=search;++dy)
                for (int dx=-search;dx<=search;++dx)
                    if (dx*dx+dy*dy>4)
                        outside=std::max(outside,bracket_correlation(first,second,x,y,dx,dy));
            const auto fold=((x-grid_start)/grid_step+(y-grid_start)/grid_step)%2;
            const auto quadrant=2*(y>=mid_y)+(x>=mid_x);
            if (outside>=.85 && outside>identity+.05)
                ++shifted[fold][quadrant];
            else if (identity>=.85 && outside<identity-.05)
                ++matched[fold][quadrant];
        }
    for (std::size_t fold=0;fold<matched.size();++fold) {
        std::size_t support=0,contradictions=0,sectors=0;
        for (std::size_t quadrant=0;quadrant<matched[fold].size();++quadrant) {
            support+=matched[fold][quadrant];
            contradictions+=shifted[fold][quadrant];
            sectors+=matched[fold][quadrant]>=2;
            if (shifted[fold][quadrant]>matched[fold][quadrant])
                return false;
        }
        if (sectors<2 || support<8 || support<4*contradictions)
            return false;
    }
    return true;
}

DeviceApertureCalibration measure(std::vector<DeviceApertureReference> references,bool replay) {
    if (references.size()!=lens_count)
        throw std::runtime_error("Device aperture reference needs one original from each of six lenses");
    DeviceApertureCalibration result;
    std::array<bool,lens_count> slots{};
    double radius=std::hypot(sensor_centre.x,sensor_centre.y);
    for (auto &reference:references) {
        const auto source=stamp(reference.original);
        if (!source || slots[source->slot])
            throw std::runtime_error("Device aperture reference is missing an original camera slot");
        slots[source->slot]=true;
        if (result.camera.empty()) {
            result.camera=source->camera;
            result.capture_time=source->time;
        } else if (result.camera!=source->camera || result.capture_time!=source->time) {
            throw std::runtime_error("Device aperture reference combines different cameras or captures");
        }
        const auto rgb=read_rgb8(reference.original,maximum_resampling_source_pixels);
        if (rgb.width!=sensor_width || rgb.height!=sensor_height)
            throw std::runtime_error("Device aperture reference does not have the native sensor grid");
        const auto fingerprint=rgb8_fingerprint(rgb,maximum_resampling_source_pixels);
        if (replay && fingerprint!=reference.fingerprint)
            throw std::runtime_error("Device aperture reference original changed");
        if (std::ranges::any_of(result.references,[&](const auto &old){return old.fingerprint==fingerprint;}))
            throw std::runtime_error("Device aperture reference contains duplicate photos");
        reference.fingerprint=fingerprint;
        const auto aperture=measure_fisheye_aperture(rgb,true,true).aperture;
        if (!aperture)
            throw std::runtime_error("A reference JPEG did not independently confirm its aperture");
        // This centred disk lies inside every calibrated lens disk, so the
        // transferred support does not rely on matching its perimeter exactly.
        radius=std::min(radius,aperture->usable_radius-
            std::hypot(aperture->centre.x-sensor_centre.x,aperture->centre.y-sensor_centre.y));
        result.references.push_back(std::move(reference));
    }
    if (!(radius>0))
        throw std::runtime_error("Reference apertures do not share an acquired central disk");
    result.disk={sensor_centre,radius,radius};
    return result;
}

} // namespace

DeviceApertureCalibration measure_device_aperture(const std::filesystem::path &reference_directory) {
    std::vector<DeviceApertureReference> references;
    for (const auto &entry:std::filesystem::directory_iterator(reference_directory))
        if (entry.is_regular_file() && original_lens_slot(entry.path()))
            references.push_back({std::filesystem::canonical(entry.path()),0});
    std::ranges::sort(references,{},&DeviceApertureReference::original);
    return measure(std::move(references),false);
}

bool jpeg_declares_equirectangular(const std::filesystem::path &file) {
    constexpr std::string_view xmp_id{"http://ns.adobe.com/xap/1.0/\0",29};
    bool declared=false;
    visit_jpeg_app1(file,[&](std::span<const std::uint8_t> segment) {
        const std::string_view data(reinterpret_cast<const char *>(segment.data()),segment.size());
        if (!data.starts_with(xmp_id))
            return false;
        declared=has_standard_xmp_projection(data.substr(xmp_id.size()));
        return true;
    });
    return declared;
}

std::optional<std::string> jpeg_datetime_hint(const std::filesystem::path &original) {
    const auto fields=jpeg_exif(original,true);
    if (!fields)
        return std::nullopt;
    constexpr std::string_view format="0000:00:00 00:00:00";
    const auto valid=[&](const std::string &date) {
        return std::ranges::equal(format,date,[](char pattern,char byte) {
            return pattern=='0' ? byte>='0' && byte<='9' : pattern==byte;
        });
    };
    if (valid(fields->capture_time))
        return fields->capture_time;
    if (valid(fields->time))
        return fields->time;
    return std::nullopt;
}

namespace {
bool same_pro2_capture(std::span<const std::filesystem::path> originals) {
    const auto first=stamp(originals.front());
    if (!first)
        return false;
    std::array<bool,lens_count> lenses{};
    lenses[first->slot]=true;
    for (const auto &file:originals.subspan(1)) {
        const auto current=stamp(file);
        if (!current || current->time!=first->time || current->camera!=first->camera || lenses[current->slot])
            return false;
        lenses[current->slot]=true;
    }
    return true;
}
}

bool has_pro2_capture_signature(const std::filesystem::path &original) {
    return pro2_metadata(original).has_value();
}

bool is_single_pro2_capture(std::span<const std::filesystem::path> originals) {
    return originals.size()==lens_count && same_pro2_capture(originals);
}

bool is_incomplete_pro2_lens_ring(std::span<const std::filesystem::path> originals) {
    return originals.size()>=3 && originals.size()<lens_count && same_pro2_capture(originals);
}

bool is_pro2_exposure_input(std::span<const std::filesystem::path> originals) {
    if (originals.size()<2)
        return false;
    const auto first=bracket_number(originals.front());
    if (!first)
        return false;
    bool multiple_exposures=false;
    for (const auto &file:originals) {
        const auto exposure=bracket_number(file);
        if (!exposure || !original_lens_slot(file))
            return false;
        multiple_exposures|=*exposure!=*first;
    }
    return multiple_exposures && std::ranges::any_of(originals,[](const auto &file) {
        return stamp(file).has_value();
    });
}

DeviceExposureSelection select_pro2_exposures(std::span<const std::filesystem::path> originals,
                                              bool preserve_common_exposure,IncompleteBracketPolicy incomplete,
                                              std::vector<DeviceExposureSelection> *primary_recoveries) {
    if (originals.empty())
        throw std::invalid_argument("Exposure selection requires complete Insta360 Pro 2 exposure brackets");
    DeviceExposureSelection output;
    std::map<std::pair<std::string,std::string>,std::vector<std::size_t>> captures;
    for (const auto &file:originals) {
        const auto current=stamp(file);
        const auto exposure=bracket_number(file);
        if (!current || !exposure)
            throw std::invalid_argument("Invalid original exposure filename or capture metadata: "+file.filename().string());
        captures[{current->camera,current->time}].push_back(output.exposures.size());
        output.exposures.push_back({file,current->slot+1,*exposure,0,"unverified"});
    }
    if (captures.size()>1) {
        const auto size=[](const auto &entry) {return entry.second.size();};
        const auto largest=std::ranges::max_element(captures,{},size);
        const auto unique_largest=std::ranges::count_if(captures,[&](const auto &entry) {
            return size(entry)==size(*largest);
        })==1;
        std::string reason="Mixed capture in exposure originals:";
        for (auto group=captures.begin();group!=captures.end();++group) {
            if (unique_largest && group==largest)
                continue;
            for (const auto index:group->second)
                reason+=" "+output.exposures[index].original.string();
        }
        throw std::invalid_argument(reason);
    }
    std::map<unsigned,std::array<std::optional<std::size_t>,lens_count>> brackets;
    const bool recover_available=incomplete==IncompleteBracketPolicy::recover_available_lenses;
    const bool surviving_only=recover_available || incomplete==IncompleteBracketPolicy::surviving_lenses_only;
    std::array<bool,lens_count> participating{};
    participating.fill(!surviving_only);
    for (std::size_t i=0;i<output.exposures.size();++i) {
        const auto &entry=output.exposures[i];
        participating[entry.lens-1]=true;
        auto &slot=brackets[entry.bracket][entry.lens-1];
        if (slot)
            throw std::invalid_argument("Repeated lens slot in exposure originals: "+entry.original.filename().string());
        slot=i;
    }
    if (surviving_only && std::ranges::count(participating,true)<2)
        throw InsufficientLensPositions{};
    std::size_t complete_brackets=0;
    for (const auto &[exposure,slots]:brackets) {
        bool complete=true;
        if (std::ranges::any_of(slots,[](const auto &slot){return !slot;})) {
            std::string reason="Exposure bracket "+std::to_string(exposure)+" is missing";
            for (std::size_t lens=0;lens<lens_count;++lens) {
                if (slots[lens])
                    continue;
                const auto missing="origin_"+std::to_string(exposure)+"_"+std::to_string(lens+1)+".jpg";
                output.missing_originals.push_back(missing);
                reason+=" "+missing;
                complete&=!participating[lens];
            }
            if (incomplete==IncompleteBracketPolicy::reject)
                throw std::invalid_argument(reason);
        }
        complete_brackets+=complete;
    }
    if (brackets.size()<2)
        throw std::invalid_argument("Exposure selection requires at least two complete Insta360 Pro 2 exposure brackets");
    if (preserve_common_exposure && !complete_brackets && !recover_available) {
        std::string reason="No complete exposure bracket remains. Missing originals:";
        for (const auto &file:output.missing_originals)
            reason+=" "+file;
        throw std::invalid_argument(reason);
    }
    const auto middle=brackets.size()/2;
    std::array<std::size_t,lens_count> chosen{},distances{};
    chosen.fill(output.exposures.size());
    const decltype(brackets)::mapped_type *common_slots=nullptr;
    std::size_t common_distance=0;
    std::size_t rank=0;
    for (const auto &slots:brackets | std::views::values) {
        const auto distance=rank>middle ? rank-middle : middle-rank;
        bool complete=true;
        for (std::size_t lens=0;lens<lens_count;++lens) {
            if (!participating[lens]) continue;
            if (!slots[lens]) {
                complete=false;
                continue;
            }
            auto &entry=output.exposures[*slots[lens]];
            RgbImage image;
            try {
                image=read_rgb8(entry.original,maximum_resampling_source_pixels);
            } catch (const std::runtime_error &) {
                entry.evidence="jpeg_decode_failed";
                complete=false;
                continue;
            }
            if (image.width!=sensor_width || image.height!=sensor_height)
                throw std::invalid_argument("Exposure original does not have the native sensor grid: "+
                                            entry.original.filename().string());
            if (const auto aperture=exposure_aperture(image)) {
                if (aperture->circle) {
                    entry.supported_centres=disk_centres(*aperture->circle,image);
                    entry.evidence="circle";
                } else {
                    const auto trim=2*aperture->rectangular_inset;
                    entry.supported_centres=(image.width-trim)*(image.height-trim);
                    entry.evidence=trim ? "inset_rectangle" : "rectangle";
                }
            }
            const auto prior=chosen[lens];
            if (prior==output.exposures.size() || entry.supported_centres>output.exposures[prior].supported_centres ||
                (entry.supported_centres==output.exposures[prior].supported_centres && distance<distances[lens])) {
                chosen[lens]=*slots[lens];
                distances[lens]=distance;
            }
        }
        if (complete && (!common_slots || distance<common_distance)) {
            common_slots=&slots;
            common_distance=distance;
        }
        ++rank;
    }
    if (preserve_common_exposure && !common_slots && !recover_available) {
        std::string reason="No complete decodable exposure bracket remains. JPEG decode failed for";
        for (const auto &entry:output.exposures)
            if (entry.evidence=="jpeg_decode_failed")
                reason+=" "+entry.original.filename().string();
        throw std::invalid_argument(reason);
    }
    for (std::size_t lens=0;lens<lens_count;++lens)
        if (participating[lens] && chosen[lens]==output.exposures.size())
            throw std::invalid_argument("No decodable JPEG remains for lens "+std::to_string(lens+1));
    const auto assign=[&](DeviceExposureSelection &selection,const auto *slots) {
        for (std::size_t lens=0;lens<lens_count;++lens) {
            if (!participating[lens]) continue;
            const auto selected=slots ? *(*slots)[lens] : chosen[lens];
            auto &entry=selection.exposures[selected];
            entry.selected=true;
            selection.selected.push_back(entry.original);
            const auto &best=selection.exposures[chosen[lens]];
            if (selected!=chosen[lens] && best.supported_centres>entry.supported_centres)
                selection.aperture_pairs.push_back({entry.original,best.original});
        }
    };
    if (primary_recoveries && preserve_common_exposure && common_slots && common_distance!=0) {
        const auto &primary=std::next(brackets.begin(),static_cast<std::ptrdiff_t>(middle))->second;
        const auto unavailable=[&](const auto &slot) {
            return !slot || output.exposures[*slot].evidence=="jpeg_decode_failed";
        };
        // Replacing one raw slot keeps the remaining primary observations and avoids
        // trying a cross product of exposures. Every attempt still has to pass export verification.
        std::vector<std::size_t> unavailable_lenses;
        for (std::size_t lens=0;lens<lens_count;++lens)
            if (participating[lens] && unavailable(primary[lens]))
                unavailable_lenses.push_back(lens);
        if (unavailable_lenses.size()==1) {
            const auto lens=unavailable_lenses.front();
            std::vector<std::pair<std::size_t,std::size_t>> replacements;
            std::size_t order=0;
            for (const auto &slots:brackets | std::views::values) {
                if (!unavailable(slots[lens]))
                    replacements.emplace_back(order>middle ? order-middle : middle-order,*slots[lens]);
                ++order;
            }
            std::ranges::stable_sort(replacements,{},[](const auto &replacement){return replacement.first;});
            for (const auto &replacement:replacements) {
                auto slots=primary;
                slots[lens]=replacement.second;
                auto selection=output;
                assign(selection,&slots);
                primary_recoveries->push_back(std::move(selection));
            }
        }
    }
    assign(output,preserve_common_exposure ? common_slots : nullptr);
    return output;
}

std::optional<BracketAperture> bracket_aperture_for(const std::filesystem::path &original,const RgbImage &image,
                                                   const std::filesystem::path &witness) {
    const auto a=stamp(original),b=stamp(witness);
    const auto ea=bracket_number(original),eb=bracket_number(witness);
    if (!a || !b || !ea || !eb || ea==eb || a->camera!=b->camera || a->time!=b->time || a->slot!=b->slot ||
        image.width!=sensor_width || image.height!=sensor_height)
        return {};
    const auto other=read_rgb8(witness,maximum_resampling_source_pixels);
    if (other.width!=image.width || other.height!=image.height || !bracket_identity_confirmed(image,other))
        return {};
    auto aperture=exposure_aperture(other);
    if (!aperture)
        return {};
    if (aperture->circle)
        aperture->circle->measured_radius=aperture->circle->usable_radius;
    return BracketAperture{*aperture,{witness,rgb8_fingerprint(other,maximum_resampling_source_pixels),
                                              aperture->rectangular_inset}};
}

std::optional<FisheyeAcquiredAperture> replay_bracket_aperture(const std::filesystem::path &original,
                                                              const RgbImage &image,
                                                              const BracketApertureWitness &witness) {
    const auto measured=bracket_aperture_for(original,image,witness.original);
    if (!measured || measured->witness.fingerprint!=witness.fingerprint ||
        measured->witness.inset!=witness.inset)
        return {};
    return measured->aperture;
}

std::vector<std::optional<BracketApertureWitness>> read_bracket_apertures(const std::filesystem::path &ledger,
                                                                        std::size_t frames) {
    std::vector<std::optional<BracketApertureWitness>> result(frames);
    if (!std::filesystem::exists(ledger))
        return result;
    if (std::filesystem::file_size(ledger)>32*1024)
        throw std::runtime_error("Oversize bracket aperture evidence");
    std::ifstream in(ledger);
    std::string line;
    while (std::getline(in,line)) {
        std::istringstream row(line);
        std::size_t frame=0,inset=0;
        std::uint64_t fingerprint=0;
        std::string path,trailing;
        if (!(row>>frame>>inset>>fingerprint>>std::quoted(path)) || row>>trailing ||
            frame>=result.size() || result[frame] || !std::filesystem::path(path).is_absolute())
            throw std::runtime_error("Invalid bracket aperture evidence");
        result[frame]=BracketApertureWitness{std::move(path),fingerprint,inset};
    }
    if (!in.eof())
        throw std::runtime_error("Could not read bracket aperture evidence");
    return result;
}

void write_bracket_aperture(std::ostream &out,std::size_t frame,const BracketApertureWitness &witness) {
    out<<frame<<' '<<witness.inset<<' '<<witness.fingerprint<<' '<<std::quoted(witness.original.string())<<'\n';
}

void write_device_aperture_references(const std::filesystem::path &ledger,
                                      const DeviceApertureCalibration &calibration) {
    std::ofstream out(ledger);
    out<<ledger_version<<'\n';
    for (const auto &reference:calibration.references)
        out<<std::quoted(reference.original.string())<<' '<<reference.fingerprint<<'\n';
    out.close();
    if (!out)
        throw std::runtime_error("Could not write the reference-aperture ledger");
}

DeviceApertureCalibration replay_device_aperture(const std::filesystem::path &ledger) {
    if (std::filesystem::file_size(ledger)>32*1024)
        throw std::runtime_error("Oversize device-aperture ledger");
    std::ifstream in(ledger);
    std::string version;
    if (!(in>>version) || version!=ledger_version)
        throw std::runtime_error("Invalid device-aperture ledger version");
    std::vector<DeviceApertureReference> references(lens_count);
    for (auto &reference:references) {
        std::string path;
        if (!(in>>std::quoted(path)>>reference.fingerprint) || !std::filesystem::path(path).is_absolute())
            throw std::runtime_error("Incomplete reference-aperture ledger");
        reference.original=path;
    }
    if (in>>version)
        throw std::runtime_error("Unexpected records in the reference-aperture ledger");
    return measure(std::move(references),true);
}

std::optional<CircularFisheyeAperture> device_aperture_for(const DeviceApertureCalibration &calibration,
                         const std::filesystem::path &original,const RgbImage &image) {
    if (image.width!=sensor_width || image.height!=sensor_height)
        return {};
    const auto current=stamp(original);
    if (!current || current->camera!=calibration.camera || current->time==calibration.capture_time)
        return {};
    // A lens cap or flat camera output must not gain coverage from metadata.
    std::array<std::size_t,4> lit{};
    int low=255,high=0;
    for (unsigned i=0;i<24;++i) {
        const auto angle=(i+.5)*2*std::numbers::pi/24;
        for (const double scale:{.25,.5,.75}) {
            const auto radius=scale*calibration.disk.usable_radius;
            const Point2d p{sensor_centre.x+radius*std::cos(angle),sensor_centre.y+radius*std::sin(angle)};
            if (!illuminated_fisheye_footprint(image,p,2.))
                continue;
            ++lit[i/6];
            const auto off=3*(std::size_t(std::lround(p.y))*image.width+std::size_t(std::lround(p.x)));
            const auto code=std::max({image.pixels[off],image.pixels[off+1],image.pixels[off+2]});
            low=std::min(low,int(code));
            high=std::max(high,int(code));
        }
    }
    if (high-low<=8 || !std::ranges::all_of(lit,[](auto n){return n>=2;}))
        return {};
    return calibration.disk;
}
} // namespace panorama
