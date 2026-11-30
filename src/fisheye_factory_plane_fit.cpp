#include "fisheye_factory_plane.hpp"
#include "fisheye_factory_orientation.hpp"
#include "panorama/rotation_camera.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numbers>
#include <random>
#include <set>
#include <stdexcept>

namespace panorama::fisheye_cli {
namespace {
namespace fs = std::filesystem;
using capture_calibration::Calibration;
using capture_calibration::Ray;
using capture_calibration::Rotation;

void require(bool valid,const char *message) {
    if (!valid) throw std::runtime_error(message);
}
constexpr int cols=1536,rows=3072,wrap=16;
constexpr double step_x=1./768.,step_y=2.*std::numbers::pi/rows;
using capture_calibration::project;

struct EpipolarGrid {
    Ray baseline,axis0,axis1;
    double separation;
    explicit EpipolarGrid(const Calibration &c) {
        const auto& t0=c.lenses[0].translation;
        const auto& t1=c.lenses[1].translation;
        const Ray d{t1[0]-t0[0],t1[1]-t0[1],t1[2]-t0[2]};
        separation=cv::norm(d);
        require(separation>0.,"Calibration lacks a finite stereo baseline");
        baseline=d/separation;
        const Ray a=std::abs(baseline[0])<.9 ? Ray{1,0,0} : Ray{0,1,0};
        axis0=cv::normalize(a-baseline*baseline.dot(a));
        axis1=baseline.cross(axis0);
    }
    Ray ray(cv::Point2d pt) const {
        const auto phi=(pt.y+.5)*step_y;
        return std::cos(phi)*axis0+std::sin(phi)*axis1+
               ((pt.x+.5-cols*.5)*step_x)*baseline;
    }
    std::optional<cv::Point2d> pixel(Ray ray) const {
        const double h=ray.dot(baseline),x=ray.dot(axis0),y=ray.dot(axis1);
        const auto transverse=std::hypot(x,y);
        if (transverse<=1e-9) return {};
        const auto phi=std::atan2(y,x);
        return cv::Point2d{h/(transverse*step_x)+cols*.5-.5,
                           (phi<0. ? phi+2.*std::numbers::pi : phi)/step_y-.5};
    }
};
struct Layer {
    cv::Mat rgb,gray,mask,windows;
};

Layer rectify(const FactoryCapture &c,const EpipolarGrid &g,int sensor,const Rotation &camera) {
    Layer out;
    out.mask=cv::Mat(rows,cols,CV_8UC1,cv::Scalar(0));
    cv::Mat map(rows,cols,CV_32FC2);
    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x) {
        const auto source=project(c.calibration.lenses[sensor],camera*g.ray({double(x),double(y)}));
        const auto ok=source && c.aperture[sensor].contains_interpolation_taps({source->x,source->y});
        map.at<cv::Vec2f>(y,x)=ok ? cv::Vec2f{float(source->x),float(source->y)} : cv::Vec2f{-1,-1};
        if (ok) out.mask.at<std::uint8_t>(y,x)=255;
    }
    const auto &im=c.image[sensor];
    const cv::Mat raw(int(im.height),int(im.width),CV_8UC3,const_cast<std::uint8_t*>(im.pixels.data()));
    cv::remap(raw,out.rgb,map,{},cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    cv::cvtColor(out.rgb,out.rgb,cv::COLOR_RGB2BGR);
    cv::cvtColor(out.rgb,out.gray,cv::COLOR_BGR2GRAY);
    cv::Mat padded;
    cv::copyMakeBorder(out.mask,padded,4,4,0,0,cv::BORDER_WRAP);
    cv::erode(padded,padded,cv::getStructuringElement(cv::MORPH_RECT,{9,9}),{},1,cv::BORDER_CONSTANT,{0});
    out.windows=padded.rowRange(4,4+rows).clone();
    return out;
}

int search_extent(const Layer &a,const Layer &b) {
    int bound=0;
    for (int y=0;y<rows;++y) {
        const auto one=a.windows.ptr<std::uint8_t>(y),two=b.windows.ptr<std::uint8_t>(y);
        int left=0,right=cols-1;
        while (left<cols && two[left]==0) ++left;
        while (right>left && one[right]==0) --right;
        bound=std::max(bound,right-left);
    }
    const auto hypotheses=((bound+16)/16)*16;
    require(hypotheses>=16 && hypotheses<cols-16,"No bounded physical dual-fisheye overlap");
    return hypotheses;
}

cv::Mat disparities(const Layer &a,const Layer &b,int count,bool reverse) {
    cv::Mat left,right,l,r,raw,output;
    cv::copyMakeBorder(a.gray,l,wrap,wrap,0,0,cv::BORDER_WRAP);
    cv::copyMakeBorder(b.gray,r,wrap,wrap,0,0,cv::BORDER_WRAP);
    if (reverse) {
        cv::flip(l,l,1);
        cv::flip(r,r,1);
    }
    // Keep the full physical overlap. SGBM skips its first count columns
    // even where its solution would use an in-bounds, smaller disparity.
    const auto pad=std::max(0,count-cols/4);
    cv::copyMakeBorder(l,left,0,0,pad,0,cv::BORDER_CONSTANT,cv::Scalar(0));
    cv::copyMakeBorder(r,right,0,0,pad,0,cv::BORDER_CONSTANT,cv::Scalar(0));
    constexpr int block=5;
    const auto sgbm=cv::StereoSGBM::create(0,count,block,8*block*block,32*block*block,1,31,10,50,2,
                                          cv::StereoSGBM::MODE_SGBM_3WAY);
    sgbm->compute(left,right,raw);
    raw=raw(cv::Rect(pad,wrap,cols,rows));
    if (reverse) cv::flip(raw,raw,1);
    raw.convertTo(output,CV_32F,1./16.);
    return output;
}

bool supported(const cv::Mat &mask,int x,int y) {
    return x>=0 && x<cols && mask.at<std::uint8_t>((y+rows)%rows,x);
}
double check_patch(const Layer &left,const Layer &right,int x,int y,float d) {
    constexpr int radius=4;
    const auto u=x-d;
    const auto lo=int(std::floor(u)),hi=int(std::ceil(u));
    if (!supported(left.windows,x,y) || !supported(right.windows,lo,y) || !supported(right.windows,hi,y))
        return -1.;
    double aa=0.,bb=0.,ab=0.,a=0.,b=0.;
    for (int q=-radius;q<=radius;++q) {
        const auto row=(y+q+rows)%rows;
        for (int p=-radius;p<=radius;++p) {
            const double first=left.gray.at<std::uint8_t>(row,x+p);
            const double second=std::lerp(double(right.gray.at<std::uint8_t>(row,lo+p)),
                                          double(right.gray.at<std::uint8_t>(row,hi+p)),u-lo);
            aa+=first*first;
            bb+=second*second;
            ab+=first*second;
            a+=first;
            b+=second;
        }
    }
    constexpr double population=(2*radius+1)*(2*radius+1);
    const auto variance_a=aa-a*a/population,variance_b=bb-b*b/population;
    if (std::min(variance_a,variance_b)<population*4.) return -1.;
    return (ab-a*b/population)/std::sqrt(variance_a*variance_b);
}

struct Agreement {
    cv::Mat depth=cv::Mat(rows,cols,CV_32FC1,cv::Scalar(-1));
    cv::Mat certified=cv::Mat(rows,cols,CV_8UC1,cv::Scalar(0));
    std::size_t valid=0,positive=0,reciprocal=0,confirmed=0;
};
Agreement agree(const std::array<Layer,2> &layer,const cv::Mat &forward,const cv::Mat &reverse) {
    Agreement out;
    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x) {
        const auto f=forward.at<float>(y,x);
        if (f<0 || !supported(layer[0].windows,x,y)) continue;
        ++out.valid;
        const auto relative=int(std::lround(x-f));
        if (relative<0 || relative>=cols) continue;
        if (f>0) ++out.positive;
        const auto r=reverse.at<float>(y,relative);
        if (r<0 || std::abs(r-f)>1.) continue;
        ++out.reciprocal;
        if (check_patch(layer[0],layer[1],x,y,f)<.80) continue;
        // This keeps only actual support. Zero remains a measured far match.
        out.depth.at<float>(y,x)=f;
        out.certified.at<std::uint8_t>(y,x)=255;
        ++out.confirmed;
    }
    return out;
}
std::optional<double> displacement(const Agreement &field,cv::Point2d q) {
    // Nearest is used for examination; no interpolation across depth jumps.
    const auto x=cvRound(q.x),y=(cvRound(q.y)+rows)%rows;
    if (!supported(field.certified,x,y)) return {};
    return field.depth.at<float>(y,x);
}
struct PatchPeak {
    cv::Point2d position;
    double confidence;
};
std::optional<PatchPeak> locate(const Layer &a,const Layer &b,cv::Point p,cv::Point hint) {
    constexpr int patch=4,radius_x=8,radius_y=6;
    const cv::Rect world{0,0,cols,rows};
    const cv::Rect needle(p-cv::Point(patch,patch),cv::Size(2*patch+1,2*patch+1));
    const cv::Rect region(hint-cv::Point(patch+radius_x,patch+radius_y),
                         cv::Size(2*(patch+radius_x)+1,2*(patch+radius_y)+1));
    if ((needle&world)!=needle || (region&world)!=region || !supported(a.windows,p.x,p.y)) return {};
    cv::Mat scores;
    cv::matchTemplate(b.gray(region),a.gray(needle),scores,cv::TM_CCOEFF_NORMED);
    const auto origin=region.tl()+cv::Point(patch,patch);
    scores.setTo(-2,b.windows(cv::Rect(origin,scores.size()))==0);
    cv::Point best;
    double quality;
    cv::minMaxLoc(scores,nullptr,&quality,nullptr,&best);
    if (quality<.8 || best.x==0 || best.y==0 || best.x+1==scores.cols || best.y+1==scores.rows)
        return {};
    const auto offset=[&](cv::Point axis) {
        const double left=scores.at<float>(best-axis),right=scores.at<float>(best+axis);
        const auto second=left+right-2*quality;
        return left>-1. && right>-1. && second<0. ? std::clamp(.5*(left-right)/second,-.5,.5):0.;
    };
    const cv::Point2d refined(origin+best);
    const auto adjustment=cv::Point2d(offset({1,0}),offset({0,1}));
    const auto peak=cv::Rect(best-cv::Point(3,3),cv::Size(7,7))&cv::Rect(0,0,scores.cols,scores.rows);
    scores(peak).setTo(-2);
    double second;
    cv::minMaxLoc(scores,nullptr,&second);
    return quality-second>=.06 ? std::optional(PatchPeak{refined+adjustment,quality}) : std::nullopt;
}
struct Features {
    std::vector<cv::KeyPoint> keys;
    cv::Mat descriptors;
};
Features detect_rectified(const Layer &layer,const Layer &other,bool first) {
    // Restrict to rows/columns that could have a physical counterpart at
    // positive disparity. Camera borders never supply a feature.
    auto candidate=layer.windows.clone();
    for (int y=0;y<rows;++y) {
        const auto row=other.windows.ptr<std::uint8_t>(y);
        int bound=first ? 0 : cols-1;
        while (bound>=0 && bound<cols && !row[bound]) bound+=first ? 1 : -1;
        auto *p=candidate.ptr<std::uint8_t>(y);
        if (first) std::fill(p,p+std::clamp(bound-6,0,cols),0);
        else std::fill(p+std::clamp(bound+7,0,cols),p+cols,0);
    }
    Features result;
    const auto detector=cv::SIFT::create(2500);
    detector->detectAndCompute(layer.gray,candidate,result.keys,result.descriptors);
    return result;
}
std::vector<std::pair<cv::Point,cv::Point>> descriptor_matches(const std::array<Layer,2> &layer) {
    const auto a=detect_rectified(layer[0],layer[1],true),b=detect_rectified(layer[1],layer[0],false);
    if (a.descriptors.rows<2 || b.descriptors.rows<2) return {};
    cv::Mat allowed(a.descriptors.rows,b.descriptors.rows,CV_8UC1);
    for (int i=0;i<allowed.rows;++i) for (int j=0;j<allowed.cols;++j) {
        const auto delta=a.keys[i].pt-b.keys[j].pt;
        allowed.at<std::uint8_t>(i,j)=255*(delta.x>=-6.f && std::abs(delta.y)<=8.f);
    }
    const cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> forward,reverse;
    matcher.knnMatch(a.descriptors,b.descriptors,forward,2,allowed);
    cv::Mat backward=allowed.t();
    matcher.knnMatch(b.descriptors,a.descriptors,reverse,2,backward);
    const auto unique=[](const auto &m){return m.size()==2 && m[0].distance<.75f*m[1].distance;};
    std::vector<std::pair<cv::Point,cv::Point>> result;
    for (const auto &match:forward) {
        if (!unique(match)) continue;
        const auto &m=match[0];
        if (unique(reverse[m.trainIdx]) && reverse[m.trainIdx][0].trainIdx==m.queryIdx)
            result.emplace_back(a.keys[m.queryIdx].pt,b.keys[m.trainIdx].pt);
    }
    return result;
}

struct Phase {
    double fit_px=0.,before=0.,after=0.;
    std::size_t train=0,validation=0;
    int holdout_sectors=0;
    bool accepted=false;
};
struct PhaseObservation {
    cv::Point2d left,right;
    double score;
};

Phase measure_phase(const std::array<Layer,2> &layer,const Agreement &estimated,std::ostream &out,
                    std::vector<PhaseObservation> &descriptors) {
    constexpr int sectors=16,sector_height=rows/sectors,padding=16;
    std::array<std::vector<double>,sectors> offsets;
    std::array<std::vector<std::pair<cv::Point,cv::Point2d>>,sectors> used;
    out<<"sector,left_x,left_y,right_x,right_y,score,y_error,heldout,initial\n"<<std::setprecision(13);
    const auto retain=[&](int sector,cv::Point p,cv::Point hint,std::string_view initial) {
        const auto top=sector*sector_height+padding,bottom=(sector+1)*sector_height-padding;
        if (p.y<top || p.y>=bottom) return;
        const auto q=locate(layer[0],layer[1],p,hint);
        if (!q || q->position.y<top || q->position.y>=bottom) return;
        const auto back=locate(layer[1],layer[0],q->position,p);
        if (!back || cv::norm(back->position-cv::Point2d(p))>1.5) return;
        if (std::ranges::any_of(used[sector],[&](const auto &pair) {
            return cv::norm(p-pair.first)<9 || cv::norm(q->position-pair.second)<9;
        })) return;
        used[sector].emplace_back(p,q->position);
        const auto delta=q->position.y-p.y;
        offsets[sector].push_back(delta);
        if (initial=="descriptor")
            descriptors.push_back({p,q->position,std::min(q->confidence,back->confidence)});
        out<<sector<<','<<p.x<<','<<p.y<<','<<q->position.x<<','<<q->position.y<<','
           <<std::min(q->confidence,back->confidence)<<','<<delta<<','<<sector%2<<','<<initial<<'\n';
    };
    for (int sector=0;sector<sectors;++sector) {
        const auto strip=cv::Rect(0,sector*sector_height+padding,cols,sector_height-2*padding);
        std::vector<cv::Point2f> features;
        cv::goodFeaturesToTrack(layer[0].gray(strip),features,120,.02,20,estimated.certified(strip));
        for (const auto &feature:features) {
            const auto p=cv::Point(feature)+strip.tl();
            const auto observed=displacement(estimated,p);
            if (!observed) continue;
            retain(sector,p,{int(std::lround(p.x-*observed)),p.y},"stereo");
        }
    }
    for (const auto &[a,b]:descriptor_matches(layer))
        if (a.y>=0 && a.y<rows) retain(a.y/sector_height,a,b,"descriptor");
    Phase result;
    const auto median=[](std::vector<double> values) {
        std::ranges::sort(values);
        return values[values.size()/2];
    };
    std::vector<double> training,all_validation;
    for (int sector=0;sector<sectors;++sector) {
        if (!(sector%2) && offsets[sector].size()>=3) {
            training.push_back(median(offsets[sector]));
            result.train+=offsets[sector].size();
        }
        if (sector%2 && offsets[sector].size()>=3) {
            ++result.holdout_sectors;
            for (double value:offsets[sector]) all_validation.push_back(value);
        }
    }
    if (training.size()<3 || result.holdout_sectors<3) return result;
    result.fit_px=median(training);
    result.validation=all_validation.size();
    std::vector<double> before,after;
    for(double value:all_validation) {
        before.push_back(std::abs(value));
        after.push_back(std::abs(value-result.fit_px));
    }
    result.before=median(before);
    result.after=median(after);
    result.accepted=result.after<result.before &&
        std::ranges::count_if(after,[](double e){return e<=1.;})>
        std::ranges::count_if(before,[](double e){return e<=1.;});
    return result;
}

Rotation baseline_turn(Ray axis,double angle) {
    // Rodrigues with the calibrated baseline as the invariant axis.
    const auto x=axis[0],y=axis[1],z=axis[2];
    const Rotation cross(0.,-z,y,z,0.,-x,-y,x,0.);
    const auto c=std::cos(angle);
    return c*Rotation::eye()+std::sin(angle)*cross+(1.-c)*(axis*axis.t());
}

struct Sample {
    Ray q;
    cv::Point2d view;
    double disparity;
};
struct Surface {
    Ray equation;
    std::size_t training=0,inliers=0,heldout=0,heldout_inliers=0,heldout_cells=0;
    double p95=-1.;
};
constexpr int cell=18,border=4;
using Tiles=std::map<std::pair<int,int>,std::vector<Sample>>;
Surface fit(const Tiles &tiles,std::ostream &log) {
    std::vector<Sample> training,validation;
    for (const auto &[tile,points]:tiles) {
        auto &target=(tile.first+tile.second)%2 ? validation : training;
        // Cap contribution from any single heavily textured patch.
        const auto stride=std::max<std::size_t>(1,(points.size()+127)/128);
        for (std::size_t i=0;i<points.size();i+=stride) target.push_back(points[i]);
    }
    Surface result;
    result.training=training.size();
    result.heldout=validation.size();
    if (training.size()<3 || validation.size()<3) return result;
    constexpr double max_dist=1.;
    std::mt19937 random(190872);
    std::uniform_int_distribution<std::size_t> index(0,training.size()-1);
    for (int step=0;step<400;++step) {
        const auto &a=training[index(random)],&b=training[index(random)],&c=training[index(random)];
        const Rotation matrix(a.q[0],a.q[1],a.q[2],b.q[0],b.q[1],b.q[2],c.q[0],c.q[1],c.q[2]);
        Ray equation;
        if (!cv::solve(matrix,Ray(a.disparity,b.disparity,c.disparity),equation,cv::DECOMP_LU)) continue;
        const auto count=std::ranges::count_if(training,[&](const auto &s) {
            return std::abs(equation.dot(s.q)-s.disparity)<=max_dist;
        });
        if (std::size_t(count)>result.inliers) {
            result.equation=equation;
            result.inliers=count;
        }
    }
    if (result.inliers<3) return result;
    // Refit using only the retained training plane.
    auto normal=Rotation::zeros();
    Ray right{};
    for (const auto &p:training) {
        if (std::abs(result.equation.dot(p.q)-p.disparity)>max_dist) continue;
        normal+=p.q*p.q.t();
        right+=p.disparity*p.q;
    }
    if (!cv::solve(normal,right,result.equation,cv::DECOMP_CHOLESKY)) return {};
    std::vector<double> errors;
    std::set<std::pair<int,int>> cells;
    log<<"view_x,view_y,d_world,plane_d,abs_error,heldout\n"<<std::setprecision(10);
    for (bool held:{false,true}) for (const auto &p:held ? validation : training) {
        const auto prediction=result.equation.dot(p.q);
        const auto error=std::abs(prediction-p.disparity);
        log<<p.view.x<<','<<p.view.y<<','<<p.disparity<<','<<prediction<<','<<error<<','<<held<<'\n';
        if (held) {
            errors.push_back(error);
            if (error<=max_dist) {
                ++result.heldout_inliers;
                cells.emplace(int(p.view.x)/cell,int(p.view.y)/cell);
            }
        }
    }
    result.heldout_cells=cells.size();
    std::ranges::sort(errors);
    result.p95=errors[(errors.size()-1)*95/100];
    return result;
}

// The two folds contain separated source windows even when texture occupies
// only a few broad azimuth sectors.
Phase spatial_phase(std::span<const PhaseObservation> observations,std::ostream &out) {
    constexpr int block=48,separation=24;
    using Cell=std::pair<int,int>;
    std::map<Cell,std::vector<PhaseObservation>> cells;
    for (const auto &p:observations)
        cells[{int(p.left.x)/block,int(p.left.y)/block}].push_back(p);
    for (auto &[cell,points]:cells)
        std::ranges::stable_sort(points,std::ranges::greater{},&PhaseObservation::score);
    const auto overlaps=[](const auto &a,const auto &b) {
        return std::max(std::abs(a.left.x-b.left.x),std::abs(a.left.y-b.left.y))<separation ||
               std::max(std::abs(a.right.x-b.right.x),std::abs(a.right.y-b.right.y))<separation;
    };
    std::array<std::vector<PhaseObservation>,2> fold;
    out<<"x_cell,y_cell,heldout,left_x,left_y,right_x,right_y,confidence,phase_px_at_3072\n"
       <<std::setprecision(17);
    for (int i=0;i<2;++i) for (const auto &[cell,points]:cells) {
        if ((cell.first+cell.second)%2!=i) continue;
        const auto chosen=std::ranges::find_if(points,[&](const auto &value) {
            return std::ranges::none_of(fold[0],[&](const auto &p){return overlaps(p,value);}) &&
                   (i==0 || std::ranges::none_of(fold[1],[&](const auto &p){return overlaps(p,value);}));
        });
        if (chosen==points.end())continue;
        fold[i].push_back(*chosen);
        out<<cell.first<<','<<cell.second<<','<<i<<','<<chosen->left.x<<','<<chosen->left.y<<','
           <<chosen->right.x<<','<<chosen->right.y<<','<<chosen->score<<','<<chosen->right.y-chosen->left.y<<'\n';
    }
    Phase proof;
    proof.train=fold[0].size();
    proof.validation=fold[1].size();
    if (proof.train<3 || proof.validation<3) return proof;
    const auto median=[](std::vector<double> value) {
        std::ranges::sort(value);
        return value[value.size()/2];
    };
    std::array<std::vector<double>,2> offsets;
    for (std::size_t i=0;i<2;++i)
        for (const auto &p:fold[i]) offsets[i].push_back(p.right.y-p.left.y);
    proof.fit_px=median(offsets[0]);
    const auto reverse=median(offsets[1]);
    const auto residual=[&](std::span<const double> values,double shift) {
        std::vector<double> errors;
        std::size_t accurate=0;
        for (double value:values) {
            errors.push_back(std::abs(value-shift));
            accurate+=errors.back()<=1.;
        }
        return std::pair{median(std::move(errors)),accurate};
    };
    const auto before=residual(offsets[1],0.);
    const auto after=residual(offsets[1],proof.fit_px);
    const auto mirror_before=residual(offsets[0],0.);
    const auto mirror_after=residual(offsets[0],reverse);
    proof.before=before.first;
    proof.after=after.first;
    proof.accepted=std::abs(reverse-proof.fit_px)<=1. && after.first<before.first && after.second>before.second &&
        mirror_after.first<mirror_before.first && mirror_after.second>mirror_before.second;
    return proof;
}

constexpr double scale=2.*std::numbers::pi/2048.;
constexpr double chart_extent=32.*scale;

struct Site {
    std::size_t seed;
    std::vector<std::size_t> points;
};

Ray pano_ray(std::size_t p,std::size_t width) {
    const auto ray=equirectangular_direction({double(p%width),double(p/width)},width,width/2);
    return {ray.x,ray.y,ray.z};
}

std::vector<Site> sites(std::span<const FactorySeamEdge> edges,std::span<const std::size_t> colour,
                        std::size_t width,const EpipolarGrid &grid,const cv::Mat &support) {
    std::set<std::size_t> suspect;
    const auto add=[&](std::size_t p) {
        const auto at=grid.pixel(pano_ray(p,width));
        if (at && supported(support,cvRound(at->x),(cvRound(at->y)+rows)%rows)) suspect.insert(p);
    };
    for (const auto &edge:edges) if (edge.primary==FactoryEdgeStatus::displaced) {
        add(edge.from);
        add(edge.to);
    }
    for (const auto pixel:colour) add(pixel);
    const std::vector<std::size_t> points(suspect.begin(),suspect.end());
    std::vector<Ray> rays;
    for (const auto p:points) rays.push_back(pano_ray(p,width));
    const auto neighbourhood=std::cos(chart_extent);
    std::vector<bool> covered(points.size());
    std::vector<Site> groups;
    for (;;) {
        std::size_t best=points.size(),count=0;
        for (std::size_t i=0;i<points.size();++i) {
            if (covered[i]) continue;
            std::size_t nearby=0;
            for (std::size_t j=0;j<points.size();++j)
                nearby+=!covered[j] && rays[i].dot(rays[j])>=neighbourhood;
            if (nearby>count) {best=i;count=nearby;}
        }
        if (best==points.size()) break;
        Site choice{points[best],{}};
        for (std::size_t j=0;j<points.size();++j) {
            if (rays[best].dot(rays[j])<neighbourhood) continue;
            covered[j]=true;
            choice.points.push_back(points[j]);
        }
        groups.push_back(std::move(choice));
    }
    return groups;
}

Tiles neighbourhood(const EpipolarGrid &grid,cv::Point2d centre,const Agreement &field) {
    const auto half_columns=int(std::ceil(chart_extent/step_x)),half_rows=int(std::ceil(chart_extent/step_y));
    Tiles tiles;
    for (int dy=-half_rows;dy<=half_rows;dy+=2) for (int dx=-half_columns;dx<=half_columns;dx+=2) {
        const int x=cvRound(centre.x)+dx,y=(cvRound(centre.y)+dy+rows)%rows;
        if (!supported(field.certified,x,y)) continue;
        const auto value=field.depth.at<float>(y,x);
        if (!(value>0.))continue;
        const int u=dx+half_columns,v=dy+half_rows;
        if (u%cell<border || u%cell>=cell-border || v%cell<border || v%cell>=cell-border)continue;
        tiles[{u/cell,v/cell}].push_back({grid.ray({double(x),double(y)}),{double(u),double(v)},value});
    }
    return tiles;
}

std::optional<FactoryPlane> bounded_plane(const FactoryCapture &capture,const EpipolarGrid &grid,
        const Rotation &phase,Ray normal,std::span<const Ray> observed,std::size_t seed) {
    FactoryPlane plane{};
    plane.seed=seed;
    plane.cameras={capture.camera[0],capture.camera[1]*phase*(Rotation::eye()-grid.baseline*(normal*step_x).t())};
    plane.normal=normal;
    if (cv::determinant(plane.cameras[1])<=0.) return {};
    plane.full_depth=std::numeric_limits<double>::infinity();
    Ray horizontal{},centre{};
    for (const auto &ray:observed) {
        plane.full_depth=std::min(plane.full_depth,normal.dot(ray));
        horizontal+=Ray(ray[0],0.,ray[2]);
        centre+=ray;
    }
    if (!(plane.full_depth>0.) || cv::norm(horizontal)<=0. || cv::norm(centre)<=0.) return {};
    plane.bearing=cv::normalize(horizontal);
    plane.centre=cv::normalize(centre);
    plane.full_bearing=1.;
    for (const auto &ray:observed) {
        plane.full_bearing=std::min(plane.full_bearing,plane.bearing.dot(ray));
        plane.radius=std::max(plane.radius,std::atan2(cv::norm(plane.centre.cross(ray)),plane.centre.dot(ray)));
    }
    if (!(plane.full_bearing>0.)) return {};
    const auto deviation=cv::norm(capture.camera[1].t()*plane.cameras[1]-Rotation::eye());
    plane.derivative_bound=deviation*(1.+1.5*cv::norm(normal)/plane.full_depth+1.5/plane.full_bearing);
    if (!(plane.derivative_bound<1.)) return {};
    // Include the whole validation chart around each physical source witness.
    const auto window=std::atan(std::hypot(18.,30.)*scale);
    plane.radius+=window;
    plane.feather=std::max(window,3.*deviation/(1.-plane.derivative_bound));
    plane.derivative_bound+=1.5*deviation/plane.feather;
    return plane.derivative_bound<1. ? std::optional(plane) : std::nullopt;
}

} // namespace

Ray FactoryPlane::apply(const FactoryCapture &capture,std::size_t sensor,Ray ray) const {
    const auto unit=ray/cv::norm(ray);
    const auto weight=[](double progress) {
        progress=std::clamp(progress,0.,1.);
        return progress*progress*(3.-2.*progress);
    };
    const auto depth=weight(normal.dot(unit)/full_depth);
    const auto view=weight(bearing.dot(unit)/full_bearing);
    const auto angle=std::atan2(cv::norm(centre.cross(unit)),centre.dot(unit));
    const auto blend=depth*view*weight((radius+feather-angle)/feather);
    return (1.-blend)*(capture.camera[sensor]*ray)+blend*(cameras[sensor]*ray);
}

FactoryPlaneSearch fit_factory_planes(const FactoryCapture &capture,std::size_t width,
        std::span<const FactorySeamEdge> edges,std::span<const std::size_t> colour_centres,const fs::path &logs) {
    if (colour_centres.empty() && std::ranges::none_of(edges,[](const auto &e) {
            return e.primary==FactoryEdgeStatus::displaced;
        })) return {{},"no_measured_candidate_sites"};
    const EpipolarGrid grid(capture.calibration);
    std::array layers{rectify(capture,grid,0,capture.camera[0]),rectify(capture,grid,1,capture.camera[1])};
    const auto stereo=[&] {
        const auto extent=search_extent(layers[0],layers[1]);
        return agree(layers,disparities(layers[0],layers[1],extent,false),
                            disparities(layers[1],layers[0],extent,true));
    };
    std::ofstream observations(logs/"factory-phase-windows.csv");
    require(bool(observations),"Could not open factory phase evidence");
    std::vector<PhaseObservation> descriptors;
    auto phase=measure_phase(layers,stereo(),observations,descriptors);
    observations.close();
    require(bool(observations),"Could not write factory phase evidence");
    const bool spatial=!phase.accepted;
    if (spatial) {
        std::ofstream blocks(logs/"factory-phase-blocks.csv");
        phase=spatial_phase(descriptors,blocks);
        blocks.close();
        require(bool(blocks),"Could not write phase block evidence");
    }
    std::ofstream phase_report(logs/"factory-plane-phase.json");
    phase_report<<std::setprecision(17)<<std::boolalpha<<"{\"accepted\":"<<phase.accepted
                <<",\"phase_px_at_2048\":"<<phase.fit_px*2048./3072.<<",\"spatial_folds\":"<<spatial
                <<",\"training\":"<<phase.train<<",\"heldout\":"<<phase.validation
                <<",\"median_before\":"<<phase.before<<",\"median_after\":"<<phase.after<<"}\n";
    phase_report.close();
    require(bool(phase_report),"Could not write factory phase report");
    if (!phase.accepted) return {{},"phase_not_verified"};
    const auto turn=baseline_turn(grid.baseline,phase.fit_px*step_y);
    layers[1]=rectify(capture,grid,1,capture.camera[1]*turn);
    const auto field=stereo();
    std::ofstream report(logs/"factory-plane-fit.csv");
    std::ofstream witnesses(logs/"factory-plane-witnesses.csv");
    report<<"seed,training,inliers,heldout,heldout_inliers,heldout_cells,p95,checked_points,positive,selected,normal_x,normal_y,normal_z\n"
          <<std::setprecision(17);
    witnesses<<"seed,pixel,measured_disparity,predicted_disparity,before,after,accepted\n"<<std::setprecision(17);
    FactoryPlaneSearch outputs{{},"no_plane_supported"};
    for (const auto &site:sites(edges,colour_centres,width,grid,field.certified)) {
        Ray average{};
        for (const auto p:site.points)average+=pano_ray(p,width);
        const auto centre=grid.pixel(cv::normalize(average));
        if (!centre) continue;
        std::ofstream window(logs/("factory-plane-"+std::to_string(site.seed)+"-fit.csv"));
        const auto model=fit(neighbourhood(grid,*centre,field),window);
        std::vector<Ray> observed;
        for (const auto p:site.points) {
            const auto ray=pano_ray(p,width);
            const auto at=grid.pixel(ray);
            if (!at) continue;
            const auto x=cvRound(at->x),y=(cvRound(at->y)+rows)%rows;
            if (!supported(field.certified,x,y))continue;
            const auto actual=field.depth.at<float>(y,x);
            const auto predicted=model.equation.dot(grid.ray({double(x),double(y)}));
            const auto before=check_patch(layers[0],layers[1],x,y,0.);
            const auto after=predicted>0. && predicted<cols ? check_patch(layers[0],layers[1],x,y,float(predicted)) : -1.;
            const bool accepted=actual>0. && std::abs(predicted-actual)<=1. && after>=.80 && after>before &&
                                model.equation.dot(ray)>0.;
            witnesses<<site.seed<<','<<p<<','<<actual<<','<<predicted<<','<<before<<','<<after<<','<<accepted<<'\n';
            if (accepted) observed.push_back(ray);
        }
        const bool checked=model.heldout_cells>=3 && model.heldout_inliers*4>=model.heldout*3 && observed.size()>=3;
        const auto plane=checked ? bounded_plane(capture,grid,turn,model.equation,observed,site.seed) : std::nullopt;
        if (plane) outputs.planes.push_back(*plane);
        report<<site.seed<<','<<model.training<<','<<model.inliers<<','<<model.heldout<<','<<model.heldout_inliers<<','
              <<model.heldout_cells<<','<<model.p95<<','<<site.points.size()<<','<<observed.size()<<','<<bool(plane)<<','
              <<model.equation[0]<<','<<model.equation[1]<<','<<model.equation[2]<<'\n';
    }
    report.close();
    witnesses.close();
    require(bool(report) && bool(witnesses),"Could not write measured plane evidence");
    if (!outputs.planes.empty()) outputs.reason="verified_planes_available";
    return outputs;
}

} // namespace panorama::fisheye_cli
