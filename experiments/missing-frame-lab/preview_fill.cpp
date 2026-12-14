#include "preview_fill.hpp"
#include "opencv_inpaint.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace preview {
namespace {

cv::Mat nearestObserved(const cv::Mat& pixels,const cv::Mat& observed,cv::Mat& distances) {
    cv::Mat labels;
    cv::distanceTransform(255-observed,distances,labels,cv::DIST_L2,cv::DIST_MASK_5,cv::DIST_LABEL_PIXEL);
    std::vector<cv::Vec3b> colours(cv::countNonZero(observed)+1,cv::Vec3b(127,127,127));
    for (int y=0;y<pixels.rows;++y) for (int x=0;x<pixels.cols;++x)
        if (observed.at<std::uint8_t>(y,x))
            colours.at(labels.at<int>(y,x))=pixels.at<cv::Vec3b>(y,x);
    cv::Mat result(pixels.size(),CV_8UC3);
    for (int y=0;y<pixels.rows;++y) for (int x=0;x<pixels.cols;++x)
        result.at<cv::Vec3b>(y,x)=colours.at(labels.at<int>(y,x));
    return result;
}

struct Chart {
    cv::Mat pixels, observed;
    cv::Mat destinationToChart;

    cv::Mat toImage(const cv::Mat& layer,int interpolation) const {
        if (destinationToChart.empty()) return layer;
        cv::Mat image;
        cv::remap(layer,image,destinationToChart,{},interpolation,cv::BORDER_REPLICATE);
        return image;
    }
};

std::optional<Chart> perspectiveChart(const cv::Mat& pixels,const cv::Mat& observed,
                                      cv::Rect roi,const cv::Mat& holes,cv::Point2d center,
                                      const panorama::FisheyeSensor& lens) {
    const auto at=lens.direction({center.x,center.y});
    if (!at) return {};
    const cv::Vec3d forward(at->x,at->y,at->z);
    auto east=cv::Vec3d(0,1,0).cross(forward);
    if (cv::norm(east)<.05) east=cv::Vec3d(1,0,0).cross(forward);
    east/=cv::norm(east);
    const auto south=forward.cross(east);
    cv::Mat mapping(roi.size(),CV_32FC2,cv::Scalar(-1.e4,-1.e4));
    double uMin=std::numeric_limits<double>::infinity(),vMin=uMin;
    double uMax=-uMin,vMax=-vMin;
    for (int y=0;y<roi.height;++y) for (int x=0;x<roi.width;++x) {
        const bool needed=holes.at<std::uint8_t>(y,x)!=0;
        if (!needed && !observed.at<std::uint8_t>(roi.y+y,roi.x+x)) continue;
        const auto ray=lens.direction({double(roi.x+x),double(roi.y+y)});
        const auto direction=ray?cv::Vec3d(ray->x,ray->y,ray->z):cv::Vec3d();
        const auto depth=direction.dot(forward);
        if (depth<.3) {
            if (needed) return {};
            continue;
        }
        const auto u=direction.dot(east)/depth,v=direction.dot(south)/depth;
        mapping.at<cv::Vec2f>(y,x)={float(u),float(v)};
        uMin=std::min(uMin,u); vMin=std::min(vMin,v);
        uMax=std::max(uMax,u); vMax=std::max(vMax,v);
    }
    const auto span=std::max(uMax-uMin,vMax-vMin);
    if (!std::isfinite(span) || span<=0.) return {};
    constexpr int maxSide=380;
    const double samples=std::min(maxSide,std::max(roi.width,roi.height))/span;
    const cv::Size size(int(std::ceil((uMax-uMin)*samples))+3,int(std::ceil((vMax-vMin)*samples))+3);
    cv::Mat source(size,CV_32FC2,cv::Scalar(-10,-10));
    for (int y=0;y<size.height;++y) for (int x=0;x<size.width;++x) {
        const auto ray=forward+east*(uMin+(x-1)/samples)+south*(vMin+(y-1)/samples);
        const double length=cv::norm(ray);
        const auto at=lens.coordinate({ray[0]/length,ray[1]/length,ray[2]/length});
        if (at && at->x>=roi.x && at->y>=roi.y && at->x<roi.br().x-1 && at->y<roi.br().y-1)
            source.at<cv::Vec2f>(y,x)={float(at->x),float(at->y)};
    }
    for (int y=0;y<mapping.rows;++y) for (int x=0;x<mapping.cols;++x) {
        auto& p=mapping.at<cv::Vec2f>(y,x);
        if (p[0]<=-1.e3) continue;
        p={float(1+(p[0]-uMin)*samples),float(1+(p[1]-vMin)*samples)};
    }
    Chart chart{{},{},mapping};
    cv::remap(pixels,chart.pixels,source,{},cv::INTER_LINEAR);
    cv::Mat observedFloat,support;
    observed.convertTo(observedFloat,CV_32F,1./255.);
    cv::remap(observedFloat,support,source,{},cv::INTER_LINEAR);
    chart.observed=support>=1.;
    if (cv::countNonZero(chart.observed)<64) return {};
    return chart;
}

Chart flatChart(const cv::Mat& pixels,const cv::Mat& observed,cv::Rect roi) {
    constexpr int maxSide=380;
    if (std::max(roi.width,roi.height)<=maxSide) return {pixels(roi),observed(roi),{}};
    const float scale=float(maxSide)/std::max(roi.width,roi.height);
    const cv::Size size(std::max(2,cvRound(roi.width*scale)),std::max(2,cvRound(roi.height*scale)));
    Chart chart;
    cv::resize(pixels(roi),chart.pixels,size,0.,0.,cv::INTER_AREA);
    cv::Mat fractional,support;
    observed(roi).convertTo(fractional,CV_32F,1./255.);
    cv::resize(fractional,support,size,0.,0.,cv::INTER_AREA);
    chart.observed=support>=1.-1.e-6;
    chart.destinationToChart.create(roi.size(),CV_32FC2);
    for (int y=0;y<roi.height;++y) for (int x=0;x<roi.width;++x)
        chart.destinationToChart.at<cv::Vec2f>(y,x)=
            {float((x+.5)*size.width/roi.width-.5),float((y+.5)*size.height/roi.height-.5)};
    return chart;
}

struct Tip {
    cv::Point2f position,direction;
    float length;
    std::array<cv::Vec3b,3> sample;
    std::vector<cv::Point2f> curveSupport;
};

bool inside(const cv::Mat& image,cv::Point p) {
    return cv::Rect({},image.size()).contains(p);
}

std::vector<Tip> tips(const Chart& chart) {
    cv::Mat gray,edges,interior,edgeDistance;
    cv::cvtColor(chart.pixels,gray,cv::COLOR_BGR2GRAY);
    cv::Canny(gray,edges,45.,120.,3,true);
    cv::erode(chart.observed,interior,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    edges&=interior;
    cv::distanceTransform(255-edges,edgeDistance,cv::DIST_L2,cv::DIST_MASK_3);
    std::vector<cv::Vec4i> segments;
    cv::HoughLinesP(edges,segments,1.,CV_PI/180,14,16.,3.);
    std::vector<Tip> output;
    for (const auto& segment:segments) {
        const cv::Point2f a(segment[0],segment[1]),b(segment[2],segment[3]);
        const float length=cv::norm(a-b);
        if (length<16) continue;
        for (const auto endpoint:{a,b}) {
            const auto v=(endpoint==a?a-b:b-a)/length;
            const cv::Point2f n(-v.y,v.x);
            int holeDistance=0, supported=0;
            const int limit=std::min(28,cvRound(length));
            for (int distance=1;distance<=limit;++distance) {
                const cv::Point next(endpoint+v*distance);
                if (!inside(chart.observed,next)) break;
                if (!chart.observed.at<std::uint8_t>(next)) { holeDistance=distance; break; }
                supported+=edgeDistance.at<float>(next)<=2.f;
            }
            // Hough segments need not end at the mask. Only extend one along
            // observed edges, allowing a few pixels for the eroded safety rim.
            if (!holeDistance || supported+4<holeDistance) continue;
            const auto entrance=endpoint+v*float(holeDistance-1);
            Tip tip{entrance,v,length,{},{}};
            bool valid=true;
            for (int i=0;i<3;++i) {
                const cv::Point sample(entrance-v*5.f+n*float(2*(i-1)));
                if (!inside(chart.observed,sample) || !chart.observed.at<std::uint8_t>(sample)) { valid=false; break; }
                tip.sample[i]=chart.pixels.at<cv::Vec3b>(sample);
            }
            if (valid && output.size()<192) output.push_back(tip);
        }
    }
    return output;
}

unsigned contourGuides(Chart& chart,cv::Mat& guide) {
    const auto endpoints=tips(chart);
    struct Pair { std::size_t a,b; float cost; };
    std::vector<Pair> candidates;
    for (std::size_t i=0;i<endpoints.size();++i) for (std::size_t j=0;j<i;++j) {
        const auto& a=endpoints[i]; const auto& b=endpoints[j];
        const auto delta=b.position-a.position;
        const float distance=cv::norm(delta);
        if (distance<8 || distance>std::min(120.f,.8f*(a.length+b.length))) continue;
        const auto heading=delta/distance;
        if (heading.dot(a.direction)<.98 || heading.dot(-b.direction)<.98 || a.direction.dot(b.direction)>-.98) continue;
        const auto lateral=[](cv::Point2f direction,cv::Point2f offset) { return std::abs(direction.cross(offset)); };
        if (lateral(a.direction,delta)>3. || lateral(b.direction,delta)>3.) continue;
        float difference=0.;
        for (int k=0;k<3;++k) difference+=cv::norm(cv::Vec3f(a.sample[k])-cv::Vec3f(b.sample[2-k]),cv::NORM_INF);
        if (difference>93) continue;
        const int steps=std::max(1,int(distance));
        int unknown=0;
        for (int step=0;step<steps;++step)
            unknown+=!chart.observed.at<std::uint8_t>(cv::Point(a.position+delta*float(step)/steps));
        if (unknown*3>=steps*2) candidates.push_back({i,j,difference+distance*.2f});
    }
    std::ranges::sort(candidates,{},&Pair::cost);
    std::vector<bool> used(endpoints.size());
    guide=cv::Mat::zeros(chart.pixels.size(),CV_8U);
    unsigned count=0;
    for (const auto [i,j,cost]:candidates) {
        if (used[i] || used[j]) continue;
        const auto& a=endpoints[i]; const auto& b=endpoints[j];
        const auto delta=b.position-a.position;
        const int steps=std::max(1,cvRound(cv::norm(delta)));
        const cv::Point2f normal(-delta.y/steps,delta.x/steps);
        for (int step=0;step<=steps;++step) for (int k=0;k<3;++k) {
            const float t=float(step)/steps;
            const cv::Point pixel(a.position+delta*t+normal*float(k-1));
            if (!inside(guide,pixel) || chart.observed.at<std::uint8_t>(pixel)) continue;
            chart.pixels.at<cv::Vec3b>(pixel)=cv::Vec3b((1.f-t)*cv::Vec3f(a.sample[k])+t*cv::Vec3f(b.sample[2-k]));
            guide.at<std::uint8_t>(pixel)=255;
        }
        used[i]=used[j]=true;
        ++count;
    }
    chart.observed |= guide;
    return count;
}

std::vector<Tip> measuredBoundaryTangents(const cv::Mat& pixels,const cv::Mat& observed) {
    cv::Mat grey,edge,interior,distance,dx,dy;
    cv::cvtColor(pixels,grey,cv::COLOR_BGR2GRAY);
    cv::erode(observed,interior,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    cv::Sobel(grey,dx,CV_16S,1,0,3);
    cv::Sobel(grey,dy,CV_16S,0,1,3);
    // Hide the artificial alpha/black edge before Canny's suppression and
    // hysteresis, not after: only gradients with a fully observed stencil count.
    dx.setTo(0,255-interior);
    dy.setTo(0,255-interior);
    cv::Canny(dx,dy,edge,20.,52.,true);
    edge &= interior;
    cv::distanceTransform(observed,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    std::vector<cv::Point> points;
    cv::findNonZero(edge&(distance<=7.),points);
    std::vector<Tip> result;
    for (const auto p:points) {
        std::vector<cv::Point2f> neighbours;
        cv::Point2f center;
        for (int dy=-8;dy<=8;++dy) for (int dx=-8;dx<=8;++dx) {
            const auto q=p+cv::Point(dx,dy);
            if (dx*dx+dy*dy>64 || !inside(edge,q) || !edge.at<std::uint8_t>(q)) continue;
            const cv::Point2f pt(q);
            neighbours.push_back(pt);
            center+=pt;
        }
        if (neighbours.size()<8) continue;
        center*=1.f/neighbours.size();
        double xx=0.,xy=0.,yy=0.;
        for (const auto q:neighbours) {
            const auto d=q-center;
            xx+=d.x*d.x; xy+=d.x*d.y; yy+=d.y*d.y;
        }
        const auto spread=std::hypot(xx-yy,2.*xy);
        if (spread<.78*(xx+yy)) continue;
        const double angle=.5*std::atan2(2.*xy,xx-yy);
        const cv::Point2f tangent(std::cos(angle),std::sin(angle));
        if (std::abs(tangent.cross(cv::Point2f(p)-center))>1.5) continue;
        const cv::Point2f normal(-tangent.y,tangent.x),origin(p);
        // Fit the visible local arc in its principal-axis coordinates. Taking
        // the derivative at the lip avoids using the average slope deeper in
        // the observed region as the endpoint slope of a curved boundary.
        constexpr float radius=8.f;
        cv::Matx33d gram=cv::Matx33d::zeros();
        cv::Vec3d rhs{};
        for (const auto q:neighbours) {
            const auto delta=q-origin;
            const double arc=tangent.dot(delta)/radius;
            const cv::Vec3d basis(1.,arc,arc*arc);
            gram+=basis*basis.t();
            rhs+=basis*normal.dot(delta);
        }
        cv::Vec3d coefficients{};
        if (!cv::solve(gram,rhs,coefficients,cv::DECOMP_CHOLESKY)) continue;
        const auto location=[&](float arc) {
            const double t=arc/radius;
            return origin+tangent*arc+normal*float(coefficients[0]+t*(coefficients[1]+t*coefficients[2]));
        };
        for (const auto sign:{1.f,-1.f}) {
            float lip=0.;
            bool crosses=false;
            for (float step=.5f;step<=radius;step+=.5f) {
                const cv::Point at(location(sign*step));
                if (!inside(observed,at)) break;
                if (!observed.at<std::uint8_t>(at)) {crosses=true;break;}
                lip=sign*step;
            }
            if (!crosses || lip==0.) continue;
            const auto entrance=location(lip);
            const float slope=(coefficients[1]+2.*coefficients[2]*lip/radius)/radius;
            const auto direction=(tangent+slope*normal)*(sign/std::hypot(1.f,slope));
            if (std::ranges::any_of(result,[&](const Tip& tip) {
                return cv::norm(tip.position-entrance)<4. && tip.direction.dot(direction)>.94;
            })) continue;
            const cv::Point2f across(-direction.y,direction.x);
            Tip tip{entrance,direction,16.f,{},neighbours};
            bool valid=true;
            for (int i=0;i<3;++i) {
                const cv::Point sample(entrance-4.f*direction+across*float(2*(i-1)));
                if (!inside(observed,sample) || !observed.at<std::uint8_t>(sample)) {valid=false;break;}
                tip.sample[i]=pixels.at<cv::Vec3b>(sample);
            }
            if (valid) result.push_back(tip);
        }
        if (result.size()>=192) break;
    }
    return result;
}

struct BoundaryCurve {
    cv::Point2f start,end,startSlope,endSlope;

    cv::Point2f position(float t) const {
        const float u=1.f-t;
        return (u*u*(1.f+2.f*t))*start+(t*u*u)*startSlope+
            (t*t*(3.f-2.f*t))*end+(-t*t*u)*endSlope;
    }
    cv::Point2f derivative(float t) const {
        return (6.f*t*(1.f-t))*(end-start)+(1.f-4.f*t+3.f*t*t)*startSlope+
            (3.f*t*t-2.f*t)*endSlope;
    }
};

struct TangentPair {
    std::size_t first,second;
    BoundaryCurve curve;
    double cost;
};

bool crossesHole(const BoundaryCurve& curve,cv::Point2f axis,float span,const cv::Mat& observed) {
    int masked=0;
    constexpr int checks=16;
    for (int k=0;k<=checks;++k) {
        const float t=float(k)/checks;
        const auto d=curve.derivative(t);
        const auto forward=axis.dot(d);
        if (forward<.5f*span || std::abs(axis.cross(d))>forward) return false;
        const cv::Point p(curve.position(t));
        if (!inside(observed,p)) return false;
        masked+=!observed.at<std::uint8_t>(p);
    }
    return masked*3>=2*(checks+1);
}

std::optional<BoundaryCurve> sharedQuadratic(const Tip& a,const Tip& b,const cv::Mat& observed) {
    const auto chord=b.position-a.position;
    const float span=cv::norm(chord);
    const auto axis=chord/span;
    const cv::Point2f normal(-axis.y,axis.x);
    // Fit one arc in the chord coordinates to both measured wings. The
    // separate, noisy endpoint slopes are not two independent curvatures.
    std::array<std::vector<cv::Point2d>,2> wings;
    for (int i=0;i<2;++i) {
        for (const auto p:(i==0?a:b).curveSupport) {
            const auto delta=p-a.position;
            const double t=axis.dot(delta)/span;
            if ((i==0 && t<0.) || (i==1 && t>1.)) wings[i].emplace_back(t,normal.dot(delta));
        }
        if (wings[i].size()<6) return {};
        std::ranges::sort(wings[i],{},&cv::Point2d::x);
    }
    const auto fit=[&](int heldOut) -> std::optional<cv::Vec3d> {
        cv::Matx33d gram=cv::Matx33d::zeros();
        cv::Vec3d data{};
        for (const auto& wing:wings)
            for (std::size_t i=0;i<wing.size();++i) {
                if (int(i>=wing.size()/2)==heldOut) continue;
                const auto [t,y]=wing[i];
                const cv::Vec3d row(1.,t,t*t);
                gram+=row*row.t();
                data+=row*y;
            }
        cv::Vec3d result{};
        if (!cv::solve(gram,data,result,cv::DECOMP_CHOLESKY)) return {};
        return result;
    };
    const auto at=[](const cv::Vec3d& q,double t){return q[0]+t*(q[1]+t*q[2]);};
    for (int fold=0;fold<2;++fold) {
        const auto model=fit(fold);
        if (!model) return {};
        for (const auto& wing:wings) {
            double residual=0.;
            int samples=0;
            for (std::size_t i=0;i<wing.size();++i) {
                if (int(i>=wing.size()/2)!=fold) continue;
                const auto [t,y]=wing[i];
                residual+=std::abs(y-at(*model,t));
                ++samples;
            }
            if (residual>samples) return {};
        }
    }
    const auto model=fit(-1);
    if (!model || std::abs(at(*model,0.))>2. || std::abs(at(*model,1.))>2.) return {};
    const BoundaryCurve curve{
        a.position+normal*float(at(*model,0.)),b.position+normal*float(at(*model,1.)),
        chord+normal*float((*model)[1]),chord+normal*float((*model)[1]+2.*(*model)[2])};
    return crossesHole(curve,axis,span,observed)?std::optional(curve):std::nullopt;
}

std::optional<TangentPair> matchTangents(const std::vector<Tip>& tips,std::size_t i,std::size_t j,
                                         const cv::Mat& observed) {
    const auto& a=tips[i];
    const auto& b=tips[j];
    const auto chord=b.position-a.position;
    const float span=cv::norm(chord);
    if (span<7.f || span>90.f) return {};
    const auto axis=chord/span;
    const auto first=axis.dot(a.direction),last=axis.dot(-b.direction);
    if (first<=0. || last<=0.) return {};
    double colour=0.;
    for (int k=0;k<3;++k)
        colour+=cv::norm(cv::Vec3f(a.sample[k])-cv::Vec3f(b.sample[2-k]),cv::NORM_INF);
    if (colour>93.) return {};
    const BoundaryCurve curve{a.position,b.position,a.direction*span,-b.direction*span};
    if (!crossesHole(curve,axis,span,observed)) return {};
    const auto cost=colour+55.*(2.-first-last)+.1*span;
    return TangentPair{i,j,curve,cost};
}

void drawCurve(const TangentPair& pair,const std::vector<Tip>& tips,const cv::Mat& observed,
               cv::Mat& guided,cv::Mat& mask) {
    const auto& a=tips[pair.first];
    const auto& b=tips[pair.second];
    const int steps=std::max(1,2*cvRound(cv::norm(b.position-a.position)));
    for (int i=0;i<=steps;++i) {
        const float t=float(i)/steps;
        const auto d=pair.curve.derivative(t);
        const cv::Point2f normal=cv::Point2f(-d.y,d.x)/float(cv::norm(d));
        for (int k=0;k<3;++k) {
            const cv::Point p(pair.curve.position(t)+normal*float(k-1));
            if (!inside(observed,p) || observed.at<std::uint8_t>(p)) continue;
            guided.at<cv::Vec3b>(p)=cv::Vec3b((1.f-t)*cv::Vec3f(a.sample[k])+t*cv::Vec3f(b.sample[2-k]));
            mask.at<std::uint8_t>(p)=255;
        }
    }
}
} // namespace

unsigned continueVisibleContours(const cv::Mat& bgr,const cv::Mat& observed,cv::Mat& guided,cv::Mat& guideMask) {
    Chart chart{bgr.clone(),observed.clone(),{}};
    const auto count=contourGuides(chart,guideMask);
    guided=std::move(chart.pixels);
    return count;
}

unsigned continueBoundaryTangents(const cv::Mat& bgr,const cv::Mat& observed,cv::Mat& guided,cv::Mat& guideMask,
                                  BoundaryInterpolation interpolation) {
    const auto tips=measuredBoundaryTangents(bgr,observed);
    auto guidedPixels=bgr.clone();
    cv::Mat syntheticGuide=cv::Mat::zeros(observed.size(),CV_8U);
    std::vector<TangentPair> pairs;
    for (std::size_t i=0;i<tips.size();++i)
        for (std::size_t j=0;j<i;++j)
            if (const auto candidate=matchTangents(tips,i,j,observed)) pairs.push_back(*candidate);
    std::ranges::sort(pairs,{},&TangentPair::cost);
    std::vector<std::vector<std::size_t>> choices(tips.size());
    for (std::size_t i=0;i<pairs.size();++i) {
        choices[pairs[i].first].push_back(i);
        choices[pairs[i].second].push_back(i);
    }
    unsigned matched=0;
    const auto unique=[&](std::size_t endpoint,std::size_t pair) {
        const auto& ranked=choices[endpoint];
        return ranked.front()==pair && (ranked.size()==1 || pairs[ranked[1]].cost>1.15*pairs[pair].cost+2.);
    };
    for (std::size_t i=0;i<pairs.size();++i) {
        auto pair=pairs[i];
        if (!unique(pair.first,i) || !unique(pair.second,i)) continue;
        if (interpolation==BoundaryInterpolation::Chord) {
            const auto chord=pair.curve.end-pair.curve.start;
            pair.curve.startSlope=chord;
            pair.curve.endSlope=chord;
        } else if (interpolation==BoundaryInterpolation::SharedQuadratic) {
            const auto curve=sharedQuadratic(tips[pair.first],tips[pair.second],observed);
            if (!curve) continue;
            pair.curve=*curve;
        }
        drawCurve(pair,tips,observed,guidedPixels,syntheticGuide);
        ++matched;
    }
    guided=std::move(guidedPixels);
    guideMask=std::move(syntheticGuide);
    return matched;
}

Filled fill(const cv::Mat& strictBgr,const cv::Mat& observed,const cv::Mat& holes,
            const std::optional<panorama::FisheyeSensor>& lens) {
    cv::Mat empty=cv::Mat::zeros(holes.size(),CV_8U);
    Filled result{strictBgr.clone(),strictBgr.clone(),strictBgr.clone(),empty.clone(),empty.clone()};
    if (!cv::countNonZero(holes)) return result;
    if (!cv::countNonZero(observed)) {
        for (auto* image:{&result.boundary,&result.contour,&result.texture}) image->setTo(cv::Scalar::all(127),holes);
        result.uncertainty.setTo(3,holes);
        return result;
    }
    cv::Mat distance;
    const auto boundary=nearestObserved(strictBgr,observed,distance);
    boundary.copyTo(result.boundary,holes);
    boundary.copyTo(result.contour,holes);
    boundary.copyTo(result.texture,holes);
    result.uncertainty.setTo(1,holes);
    result.uncertainty.setTo(2,(distance>12.)&holes);
    result.uncertainty.setTo(3,(distance>40.)&holes);
    cv::Mat labels,stats,centers;
    const int count=cv::connectedComponentsWithStats(holes,labels,stats,centers,8,CV_32S);
    const cv::Rect bounds({},holes.size());
    for (int label=1;label<count;++label) {
        const cv::Rect box(stats.at<int>(label,0),stats.at<int>(label,1),stats.at<int>(label,2),stats.at<int>(label,3));
        if (stats.at<int>(label,cv::CC_STAT_AREA)<4) continue;
        const int halo=std::clamp(std::max(box.width,box.height)/2,32,144);
        const auto roi=(box+cv::Size(2*halo,2*halo)-cv::Point(halo,halo))&bounds;
        const cv::Mat component=labels(roi)==label;
        auto chart=lens?perspectiveChart(strictBgr,observed,roi,component,
            {centers.at<double>(label,0),centers.at<double>(label,1)},*lens):std::nullopt;
        if (chart) ++result.tangentCharts;
        else { chart=flatChart(strictBgr,observed,roi); ++result.flatTextureCharts; }
        const auto known=cv::countNonZero(chart->observed);
        if (known<16 || known==chart->observed.size().area()) { ++result.textureFallbacks; continue; }
        chart->pixels=chart->pixels.clone();
        chart->observed=chart->observed.clone();
        cv::Mat guide,contour;
        result.linkedContours+=contourGuides(*chart,guide);
        opencv_port::inpaint(chart->pixels,255-chart->observed,contour,3.,opencv_port::INPAINT_NS);
        chart->toImage(contour,cv::INTER_LINEAR).copyTo(result.contour(roi),component);
        chart->toImage(guide,cv::INTER_NEAREST).copyTo(result.guide(roi),component);
        try {
            cv::Mat lab,textureLab,texture;
            // ShiftMap is reused from the earlier floor experiment. Synthetic
            // guides are composited later, never admitted to its source pool.
            cv::cvtColor(chart->pixels,lab,cv::COLOR_BGR2Lab);
            const cv::Mat textureSource=chart->observed & ~guide;
            opencv_port::shiftMap(lab,textureSource,textureLab);
            cv::cvtColor(textureLab,texture,cv::COLOR_Lab2BGR);
            chart->pixels.copyTo(texture,guide);
            chart->toImage(texture,cv::INTER_LINEAR).copyTo(result.texture(roi),component);
        } catch (const cv::Exception&) {
            ++result.textureFallbacks;
            result.contour(roi).copyTo(result.texture(roi),component);
        }
    }
    return result;
}

} // namespace preview
