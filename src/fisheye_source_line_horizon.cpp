#include "fisheye_source_line_horizon.hpp"
#include "fisheye_duplicate_audit.hpp"
#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <set>
#include <stdexcept>
#include <tuple>

namespace panorama::fisheye_cli {
namespace {
using Vector=cv::Vec3d;
constexpr double rad=std::numbers::pi/180.;
constexpr double tolerance=1.5*rad;

struct Line {
    std::size_t frame;
    std::size_t fold;
    cv::Point2d first,second;
    Vector normal;
};
struct Score {
    std::set<std::size_t> frames;
    std::size_t lines=0;
    double loss=0.;
    auto order() const {return std::tuple{frames.size(),lines,-loss};}
};

double residual(Vector plane,Vector axis) {
    return std::asin(std::clamp(std::abs(plane.dot(axis)),0.,1.));
}

Score score(std::span<const Line> lines,Vector axis) {
    Score result;
    for (const auto &line:lines) {
        const auto error=residual(line.normal,axis);
        result.loss+=std::min(error,4*rad);
        if(error<=tolerance) {
            result.frames.insert(line.frame);
            ++result.lines;
        }
    }
    return result;
}

Vector fit(std::span<const Line> lines) {
    const Vector nominal{0,1,0};
    auto axis=nominal;
    auto best=score(lines,axis);
    for (std::size_t i=0;i<lines.size();++i)
        for (std::size_t j=i+1;j<lines.size();++j) {
            if (lines[i].frame==lines[j].frame) continue;
            auto candidate=lines[i].normal.cross(lines[j].normal);
            const auto norm=cv::norm(candidate);
            if(norm<=.25)continue;
            candidate*=std::copysign(1./norm,candidate[1]);
            if(candidate[1]<std::cos(45*rad))continue;
            auto measured=score(lines,candidate);
            if(measured.order()>best.order()) {
                axis=candidate;
                best=std::move(measured);
            }
        }
    return axis;
}

std::optional<Vector> world(const DuplicateAuditCamera &camera,cv::Point2d native) {
    const auto q=camera.sensor.direction({(native.x+.5)*camera.working_grid.width/camera.width-.5,
                                          (native.y+.5)*camera.working_grid.height/camera.height-.5});
    if(!q)return {};
    const auto &m=camera.world_to_camera;
    return Vector{m[0]*q->x+m[3]*q->y+m[6]*q->z,
                  m[1]*q->x+m[4]*q->y+m[7]*q->z,
                  m[2]*q->x+m[5]*q->y+m[8]*q->z};
}

std::vector<Line> measured_source_lines(const std::filesystem::path &source,const DuplicateAuditCamera &camera,
        std::size_t frame,std::size_t fold,cv::LineSegmentDetector &detector) {
    const auto rgb=read_rgb8(source,maximum_resampling_source_pixels);
    if(rgb.width!=camera.width || rgb.height!=camera.height ||
       rgb8_fingerprint(rgb,maximum_resampling_source_pixels)!=camera.fingerprint)
        throw std::runtime_error("Source horizon JPEG does not match the selected rig");
    const cv::Mat image(int(rgb.height),int(rgb.width),CV_8UC3,const_cast<std::uint8_t *>(rgb.pixels.data()));
    cv::Mat gray;
    cv::cvtColor(image,gray,cv::COLOR_RGB2GRAY);
    constexpr int detection_width=960;
    if(gray.cols>detection_width) {
        cv::Mat scaled;
        cv::resize(gray,scaled,{detection_width,std::max(1,int(std::lround(gray.rows*double(detection_width)/gray.cols)))},
                   0,0,cv::INTER_AREA);
        gray=std::move(scaled);
    }
    std::vector<cv::Vec4f> segments;
    detector.detect(gray,segments);
    std::stable_sort(segments.begin(),segments.end(),[](const auto &a,const auto &b) {
        return std::abs(a[3]-a[1])>std::abs(b[3]-b[1]);
    });
    std::vector<Line> lines;
    const auto native=[&](cv::Point2d p) {
        return cv::Point2d{(p.x+.5)*rgb.width/gray.cols-.5,(p.y+.5)*rgb.height/gray.rows-.5};
    };
    for (const auto &s:segments) {
        const cv::Point2d p{s[0],s[1]},q{s[2],s[3]};
        if(std::abs(p.y-q.y)<gray.rows/16. || std::abs(p.x-q.x)>std::tan(16*rad)*std::abs(p.y-q.y))
            continue;
        const auto a=native(p),b=native(q);
        const auto u=world(camera,a),v=world(camera,b);
        if(!u || !v)continue;
        const auto plane=u->cross(*v);
        if(cv::norm(plane)<1e-12)continue;
        const auto normal=cv::normalize(plane);
        if(std::ranges::any_of(lines,[&](const auto &line) {
            return std::abs(line.normal.dot(normal))>std::cos(tolerance);
        }))continue;
        lines.push_back({frame,fold,a,b,normal});
        if(lines.size()==5)break;
    }
    return lines;
}
} // namespace

namespace {
SourceLineHorizon review_source_lines(std::span<const std::uint8_t> rgba,std::size_t width,std::size_t height,
        std::span<const std::optional<DuplicateAuditCamera>> cameras,std::span<const std::filesystem::path> originals,
        std::span<const std::size_t> reference_slots,const std::filesystem::path &evidence,bool use_covered_headings) {
    if(cameras.size()!=reference_slots.size())
        throw std::runtime_error("Source horizon rig does not match the selected JPEGs");
    auto detector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    std::array<std::vector<Line>,2> folds;
    std::size_t located=0;
    for (std::size_t frame=0;frame<cameras.size();++frame) {
        if(!cameras[frame])continue;
        const auto index=reference_slots[frame];
        if(index>=originals.size())throw std::runtime_error("Invalid source horizon index");
        const auto fold=located++%2;
        auto lines=measured_source_lines(originals[index],*cameras[frame],index,fold,*detector);
        folds[fold].insert(folds[fold].end(),lines.begin(),lines.end());
    }
    std::ofstream log(evidence);
    log<<"source,fold,x1,y1,x2,y2,plane_x,plane_y,plane_z,nominal_error_deg,heldout_error_deg\n"<<std::setprecision(17);
    const auto a=fit(folds[0]),b=fit(folds[1]);
    const std::array<Vector,2> predicted{b,a};
    const Vector nominal{0.,1.,0.};
    SourceLineHorizon result;
    result.fold_axis_difference_degrees=std::atan2(cv::norm(a.cross(b)),a.dot(b))/rad;
    bool improves=located>=4;
    for(std::size_t fold=0;fold<2;++fold) {
        const auto before=score(folds[fold],nominal),after=score(folds[fold],predicted[fold]);
        result.before[fold]=before.lines;
        result.after[fold]=after.lines;
        result.supported_frames[fold]=after.frames.size();
        result.lines+=folds[fold].size();
        improves&=after.frames.size()>=2 && after.lines>before.lines && after.loss<before.loss;
        for(const auto &line:folds[fold])
            log<<line.frame<<','<<line.fold<<','<<line.first.x<<','<<line.first.y<<','<<line.second.x<<','<<line.second.y
               <<','<<line.normal[0]<<','<<line.normal[1]<<','<<line.normal[2]<<','<<residual(line.normal,nominal)/rad
               <<','<<residual(line.normal,predicted[fold])/rad<<'\n';
    }
    log.close();
    if(!log)throw std::runtime_error("Cannot save source horizon evidence");
    if(!improves)return result;
    if(*result.fold_axis_difference_degrees>tolerance/rad) {
        result.status="independent_axes_disagree";
        return result;
    }
    const auto down=cv::normalize(a+b);
    const Direction3d direction{down[0],down[1],down[2]};
    result.horizon=use_covered_headings ? verify_horizon_in_covered_headings(rgba,width,height,direction)
                                        : verify_horizon(rgba,width,height,direction,true);
    if (!result.horizon) {
        result.status="axis_not_confirmed_on_export";
        return result;
    }
    const auto final=horizon_down(*result.horizon);
    const Vector final_axis{final.x,final.y,final.z};
    for (std::size_t fold=0;fold<folds.size();++fold) {
        const auto verified=score(folds[fold],final_axis);
        if (verified.frames.size()<2 || verified.lines<=result.before[fold] ||
            verified.loss>=score(folds[fold],nominal).loss) {
            result.horizon.reset();
            result.status="export_axis_lost_original_support";
            return result;
        }
    }
    result.status="verified_on_export";
    return result;
}
} // namespace

SourceLineHorizon review_source_line_horizon(std::span<const std::uint8_t> rgba,std::size_t width,std::size_t height,
        const std::filesystem::path &rig,std::span<const std::filesystem::path> originals,
        std::span<const std::size_t> reference_slots,const std::filesystem::path &evidence) {
    const auto cameras=read_duplicate_audit_cameras(rig);
    return review_source_lines(rgba,width,height,cameras,originals,reference_slots,evidence,false);
}

SourceLineHorizon review_mixed_source_line_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,std::span<const std::optional<DuplicateAuditCamera>> cameras,
        std::span<const std::filesystem::path> originals,const std::filesystem::path &evidence) {
    if(cameras.size()!=originals.size())throw std::runtime_error("Mixed horizon source count changed");
    std::vector<std::size_t> slots(cameras.size());
    for(std::size_t i=0;i<slots.size();++i)slots[i]=i;
    return review_source_lines(rgba,width,height,cameras,originals,slots,evidence,true);
}
} // namespace panorama::fisheye_cli
