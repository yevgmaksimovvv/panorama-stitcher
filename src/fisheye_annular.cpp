#include "fisheye_annular.hpp"
#include "fisheye_commands.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_rotation.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <numeric>

namespace panorama::fisheye_cli::sift {
cv::Mat support(const cv::Mat &gray) {
    // Same detector mask in both arms. Only low-code pixels linked to the
    // image exterior are suppressed. This is not a physical aperture proof.
    cv::Mat dark,border,mask;
    cv::compare(gray,fisheye_rim_black_level_limit,dark,cv::CMP_LE);
    cv::copyMakeBorder(dark,border,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(255));
    panorama::vendor::opencv_features::fill_equal_region_8(border,{0,0},128);
    cv::compare(border(cv::Rect(1,1,gray.cols,gray.rows)),128,mask,cv::CMP_NE);
    return mask;
}

std::vector<std::pair<int,int>> reciprocal_sift_matches(std::span<const SiftNeighbours> ab,
                                                        std::span<const SiftNeighbours> ba) {
    const auto unique=[](const SiftNeighbours &x){ return x[1].index>=0 && x[0].distance < .8*x[1].distance; };
    std::vector<std::pair<int,int>> out;
    for(std::size_t i=0;i<ab.size();++i) if(unique(ab[i])){
        const auto j=ab[i][0].index;
        if(unique(ba[j]) && ba[j][0].index==int(i)) out.emplace_back(i,j);
    }
    return out;
}

std::vector<std::pair<int,int>> match(const Features &a,const Features &b) {
    if(a.descriptors.rows<2 || b.descriptors.rows<2) return {};
    using panorama::vendor::opencv_features::two_neighbours;
    return reciprocal_sift_matches(two_neighbours(a.descriptors,b.descriptors),two_neighbours(b.descriptors,a.descriptors));
}

double circular_chart_distance(Point2d a,Point2d b,double period) {
    return std::hypot(std::remainder(a.x-b.x,period),a.y-b.y);
}

std::vector<std::pair<int,int>> match_in_circular_neighbourhood(const Features &a,const Features &b,
                                                               double period,double radius) {
    constexpr SiftNeighbours empty{{{-1,0.f},{-1,0.f}}};
    std::vector<SiftNeighbours> ab(a.positions.size(),empty),ba(b.positions.size(),empty);
    const auto offer=[](SiftNeighbours &nearest,int index,float distance) {
        if(nearest[0].index<0 || distance<nearest[0].distance) {
            nearest[1]=nearest[0];
            nearest[0]={index,distance};
        } else if(nearest[1].index<0 || distance<nearest[1].distance) {
            nearest[1]={index,distance};
        }
    };
    for(std::size_t i=0;i<a.positions.size();++i)
        for(std::size_t j=0;j<b.positions.size();++j) {
            if(circular_chart_distance(a.positions[i],b.positions[j],period)>radius) continue;
            const auto distance=float(cv::norm(a.descriptors.row(int(i)),b.descriptors.row(int(j)),cv::NORM_L2));
            offer(ab[i],int(j),distance);
            offer(ba[j],int(i),distance);
        }
    return reciprocal_sift_matches(ab,ba);
}

namespace {
// A sector is used either to estimate the angular translation or to look for
// correspondences with that estimate. Opposite parities have disjoint support.
constexpr int sectors = 8;
constexpr int feature_budget = 1600;
constexpr int coarse_period = 2048;

struct AnnularChart {
    int period;
    int margin;
    int radial_samples;
    bool reverse;
    double radius;
    cv::Point2d center;
    cv::Mat intensity, mask, distance;

    cv::Point2f native(Point2d p) const {
        const double azimuth=(p.x+.5-margin)*(2.*std::numbers::pi/period);
        const double r=(reverse?radial_samples-1-p.y:p.y)*radius/(period/4);
        return {float(center.x+(reverse?-r:r)*std::cos(azimuth)),float(center.y+r*std::sin(azimuth))};
    }
};

AnnularChart make_annulus(const RgbImage& image, bool reverse, int period) {
    const double radius=.5*std::min(image.width,image.height);
    const int height=1+int(std::ceil((period/4)*.5*std::hypot(image.width,image.height)/radius));
    AnnularChart chart{period,period/32,height,reverse,radius,{(image.width-1)*.5,(image.height-1)*.5},{},{},{}};
    cv::Mat gray;
    cv::cvtColor(cv::Mat(int(image.height),int(image.width),CV_8UC3,
                         const_cast<std::uint8_t*>(image.pixels.data())),gray,cv::COLOR_RGB2GRAY);
    cv::Mat map(height,period+2*chart.margin,CV_32FC2);
    for (int y=0;y<height;++y)
        for (int x=0;x<map.cols;++x)
            map.at<cv::Vec2f>(y,x)=cv::Vec2f(chart.native({double(x),double(y)}));
    cv::remap(gray,chart.intensity,map,{},cv::INTER_LINEAR);
    cv::remap(support(gray),chart.mask,map,{},cv::INTER_LINEAR);
    chart.mask=(chart.mask==255);
    cv::Mat padded;
    cv::copyMakeBorder(chart.mask,padded,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(0));
    chart.distance=vendor::opencv_features::precise_mask_distance(padded);
    return chart;
}

struct ScaleFeatures {
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;
};

ScaleFeatures extract(const AnnularChart& chart, int count) {
    ScaleFeatures result;
    vendor::opencv_features::detect_sift(chart.intensity,chart.mask,count,result.points,result.descriptors);
    return result;
}

Features choose_features(const AnnularChart& chart, const ScaleFeatures& detected,
                         const cv::Mat& opposite={}, Point2d shift={}, int parity=-1) {
    std::vector<std::size_t> order(detected.points.size());
    std::iota(order.begin(),order.end(),0);
    // Upstream SIFT applies nfeatures before its ROI mask. Enforce the budget
    // inside the acquired common region so unrelated image centres cannot use it up.
    if (!opposite.empty())
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return detected.points[a].response>detected.points[b].response;});
    Features result;
    for (auto index:order) {
        const auto& key=detected.points[index];
        const auto p=key.pt;
        if (p.x<chart.margin || p.x>=chart.margin+chart.period ||
            chart.distance.at<float>(cvRound(p.y)+1,cvRound(p.x)+1)<2*key.size)
            continue;
        if (!opposite.empty()) {
            const int x=cvRound(p.x)-chart.margin;
            const int other_x=(x+cvRound(chart.reverse?-shift.x:shift.x)+chart.period)%chart.period;
            const int other_y=cvRound(p.y)+cvRound(chart.reverse?-shift.y:shift.y);
            const int sector=(chart.reverse?other_x:x)/(chart.period/sectors);
            if (other_y<0 || other_y>=opposite.rows || sector%2!=parity ||
                !opposite.at<std::uint8_t>(other_y,other_x+chart.margin))
                continue;
            if (result.positions.size()>=feature_budget/2)
                break;
        }
        result.positions.push_back({p.x,p.y});
        result.descriptors.push_back(detected.descriptors.row(int(index)));
    }
    return result;
}

std::optional<Point2d> estimate_shift(const Features& left,const Features& right,
                                     std::span<const std::pair<int,int>> seeds,int period,int query_parity) {
    std::vector<Point2d> observations;
    for (auto [i,j]:seeds) {
        const auto a=left.positions[i],b=right.positions[j];
        const int sector=(int(a.x)-period/32)/(period/sectors);
        if (sector%2!=query_parity)
            observations.push_back({std::remainder(b.x-a.x,double(period)),b.y-a.y});
    }
    if (observations.size()<2) return {};
    const double radius=period/32.;
    Point2d center{};
    std::size_t best=0;
    double error=std::numeric_limits<double>::infinity();
    for (auto candidate:observations) {
        std::size_t count=0;
        double residual=0.;
        for (auto point:observations) {
            const double distance=circular_chart_distance(candidate,point,period);
            if (distance<=radius) {++count;residual+=distance;}
        }
        if (count>best || (count==best && residual<error)) {
            center=candidate;best=count;error=residual;
        }
    }
    if (best<2) return {};
    std::vector<double> dx,dy;
    for (auto point:observations)
        if (circular_chart_distance(center,point,period)<=radius) {
            dx.push_back(std::remainder(point.x-center.x,double(period)));dy.push_back(point.y);
        }
    std::ranges::sort(dx);std::ranges::sort(dy);
    return Point2d{center.x+dx[dx.size()/2],dy[dy.size()/2]};
}

std::vector<SeriesFitMatch> search_scale(std::span<const RgbImage> images,int period) {
    const auto left=make_annulus(images[0],false,period),right=make_annulus(images[1],true,period);
    auto a=choose_features(left,extract(left,feature_budget));
    auto b=choose_features(right,extract(right,feature_budget));
    const auto seeds=match(a,b);
    std::array<std::optional<Point2d>,2> shift={estimate_shift(a,b,seeds,period,0),estimate_shift(a,b,seeds,period,1)};
    if (!shift[0] && !shift[1]) return {};
    const auto all_left=extract(left,0),all_right=extract(right,0);
    std::vector<SeriesFitMatch> result;
    for (int parity:{0,1}) {
        if (!shift[parity]) continue;
        const auto translation=*shift[parity];
        const auto first=choose_features(left,all_left,right.mask,translation,parity);
        auto second=choose_features(right,all_right,left.mask,translation,parity);
        const auto original_positions=second.positions;
        for (auto& point:second.positions) {point.x-=translation.x;point.y-=translation.y;}
        for (auto [i,j]:match_in_circular_neighbourhood(first,second,period,period/32.)) {
            const auto p=left.native(first.positions[i]),q=right.native(original_positions[j]);
            result.push_back({0,1,{{p.x,p.y},{q.x,q.y}},1.});
        }
    }
    return result;
}

std::vector<SeriesFitMatch> merge_scales(std::span<const SeriesFitMatch> fine,std::span<const SeriesFitMatch> coarse) {
    std::vector<SeriesFitMatch> result;
    std::vector<bool> conflicted(fine.size());
    const auto near=[](Point2d a,Point2d b){return std::hypot(a.x-b.x,a.y-b.y)<=GeometryConfig{}.inlier_threshold;};
    for (const auto& candidate:coarse) {
        bool related=false;
        for (std::size_t i=0;i<fine.size();++i) {
            bool left=near(fine[i].points.left,candidate.points.left),right=near(fine[i].points.right,candidate.points.right);
            if (left || right) {
                related=true;
                if (left!=right) conflicted[i]=true;
            }
        }
        if (!related) result.push_back(candidate);
    }
    for (std::size_t i=0;i<fine.size();++i) if(!conflicted[i]) result.push_back(fine[i]);
    return result;
}
} // namespace

void verify_annular_recovery() {
    Features a,b;
    a.positions={{65.,10.},{315.,11.},{325.,12.},{585.,13.},{851.,14.}};
    b.positions={{80.,90.},{328.,41.},{338.,42.},{600.,93.},{864.,44.}};
    const std::array<std::pair<int,int>,5> seeds{{{0,0},{1,1},{2,2},{3,3},{4,4}}};
    const auto shift=estimate_shift(a,b,seeds,2048,0);
    if (!shift || shift->x!=13. || shift->y!=30.)throw std::runtime_error("Queried sectors leaked into the shift estimate");
    const std::array<SeriesFitMatch,2> fine{{{0,1,{{5,5},{10,10}},1.},{0,1,{{55,5},{60,10}},1.}}};
    const std::array<SeriesFitMatch,3> coarse{{fine[0],{0,1,{{56,5},{9,70}},1.},{0,1,{{88,6},{90,11}},1.}}};
    auto unified=merge_scales(fine,coarse);
    if(unified.size()!=2 || unified[0].points.left.x!=88 || unified[1].points.left.x!=5)
        throw std::runtime_error("Repeated or incompatible cross-scale track counted as independent");
}
} // namespace panorama::fisheye_cli::sift

std::vector<panorama::SeriesFitMatch> panorama::fisheye_cli::match_opencv_sift_dual_annular(std::span<const RgbImage> images) {
    if(images.size()!=2)throw std::invalid_argument("Annular matching needs one simultaneous lens pair");
    auto previous=match_opencv_sift_dual_neighbourhood(images);
    const std::array frames={SeriesFrame{images[0].width,images[0].height},SeriesFrame{images[1].width,images[1].height}};
    if(review_fisheye_rotations(frames,previous).training_graph_connected) return previous;
    const auto side=std::min({images[0].width,images[0].height,images[1].width,images[1].height});
    const int period=32*std::max(1,int(std::lround(std::numbers::pi*side/32.)));
    auto claims=sift::search_scale(images,period);
    if(period!=sift::coarse_period)claims=sift::merge_scales(claims,sift::search_scale(images,sift::coarse_period));
    const auto fit=review_fisheye_rotations(frames,claims);
    std::cout<<"Annular overlap: "<<previous.size()<<" seed correspondences, "<<claims.size()<<" cross-sector correspondences; training "
             <<fit.training_graph_connected<<", held-out "<<fit.heldout_graph_connected<<'\n';
    for (const auto& pair:fit.pairs)
        std::cout<<"Annular pair "<<pair.first<<"-"<<pair.second<<" training "<<pair.training_inliers<<"/"<<pair.training
                 <<" ("<<pair.training_support.status<<"), independent "<<pair.pair_holdout_inliers<<"/"<<pair.held_out
                 <<" ("<<pair.local_holdout_support.status<<"), p95 "<<pair.global_holdout_inlier_p95<<'\n';
    // The pose is estimated from training data alone. Refuse publication if
    // independent geometry does not corroborate a recovery.
    if(fit.training_graph_connected && fit.heldout_graph_connected) return claims;
    return previous;
}
