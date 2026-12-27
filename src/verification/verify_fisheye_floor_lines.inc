// Tangent-chart floor transforms and measured line support.
namespace floor_replay {
constexpr int n=720;
constexpr double floor_line_margin=12.;
struct ObservedFloorPlane {
    cv::Vec3d normal,right,down;
    cv::Matx33d transform;
    std::vector<cv::Point2f> support;
    double scale=0,taper=24.;
    static constexpr double centre=359.5;
    static constexpr double chart_size=720.;

    double weight(cv::Point2d p,double acquired_margin=std::numeric_limits<double>::infinity()) const {
        const auto margin=std::min(cv::pointPolygonTest(support,cv::Point2f(p),true),acquired_margin);
        const auto t=std::clamp(margin/taper,0.,1.);
        return t*t*(3.-2.*t);
    }

    cv::Point2d unweighted(cv::Point2d p) const {
        const auto target=transform*cv::Vec3d{p.x,p.y,1.};
        require(target[2]>0.,"Plane projects from behind its verified half-axis");
        return {target[0]/target[2],target[1]/target[2]};
    }

    cv::Point2d adjusted(cv::Point2d p) const {
        const auto amount=weight(p);
        return amount>0. ? p+(unweighted(p)-p)*amount : p;
    }

    std::optional<cv::Point2d> chart(Vector ray) const {
        const cv::Vec3d point{ray[0],ray[1],ray[2]};
        const auto depth=point.dot(normal);
        if (depth<=0.) return {};
        return cv::Point2d{centre+point.dot(right)/(depth*scale),centre+point.dot(down)/(depth*scale)};
    }

    Vector world(cv::Point2d q) const {
        const auto world=normal+(q.x-centre)*scale*right+(q.y-centre)*scale*down;
        return {world[0],world[1],world[2]};
    }

    Vector shift(Vector ray) const {
        const auto p=chart(ray);
        if (!p) return ray;
        const auto q=adjusted(*p);
        return *p==q ? ray : world(q);
    }
};

struct FloorObservationFence {
    cv::Mat distance;

    double margin(cv::Point2d point) const {
        if (point.x<0. || point.y<0. || point.x>=distance.cols-1 || point.y>=distance.rows-1) return 0.;
        const int x=int(point.x),y=int(point.y);
        const auto dx=point.x-x,dy=point.y-y;
        const auto supported=std::lerp(std::lerp(distance.at<float>(y,x),distance.at<float>(y,x+1),dx),
                                       std::lerp(distance.at<float>(y+1,x),distance.at<float>(y+1,x+1),dx),dy);
        return std::max(0.,supported-std::numbers::sqrt2);
    }
};

template<class Project>
Point2d keep_line_normal(const cv::Mat &field,cv::Point2d p,Point2d original,Point2d proposed,const Project &project,
                         double support=1.) {
    if (field.empty() || p.x<0. || p.y<0. || p.x>=field.cols-1 || p.y>=field.rows-1) return proposed;
    const int x=int(p.x),y=int(p.y);
    const auto dx=p.x-x,dy=p.y-y;
    cv::Point2d direction;
    double weight=0.;
    for (int iy=0;iy<2;++iy) for (int ix=0;ix<2;++ix) {
        const auto v=field.at<cv::Vec<std::uint16_t,3>>(y+iy,x+ix);
        const double w=(ix?dx:1.-dx)*(iy?dy:1.-dy)*v[2]/65535.;
        direction+=cv::Point2d{v[0]/32767.5-1.,v[1]/32767.5-1.}*w;
        weight+=w;
    }
    if (weight<=0.) return proposed;
    const auto norm=cv::norm(direction);
    if (norm<=1e-12) return proposed;
    direction/=norm;
    cv::Point2d inverse=p;
    // Recover the proposed sample in the same plane chart before removing
    // its normal displacement. A native-coordinate tangent is only a
    // first-order approximation once the seed warp bends near its support.
    for (int iteration=0;iteration<8;++iteration) {
        const auto centre=project(inverse);
        if (!centre) break;
        const cv::Point2d error{proposed.x-centre->x,proposed.y-centre->y};
        if (cv::norm(error)<1e-7) {
            const auto movement=inverse-p;
            const auto normal=movement-direction*movement.dot(direction);
            const auto exact=project(inverse-normal*(weight*support));
            if (exact) return *exact;
            break;
        }
        const auto right=project(inverse+cv::Point2d(1,0)),down=project(inverse+cv::Point2d(0,1));
        if (!right || !down) break;
        const cv::Point2d a{right->x-centre->x,right->y-centre->y},b{down->x-centre->x,down->y-centre->y};
        const auto determinant=a.cross(b);
        if (std::abs(determinant)<=1e-12 || !std::isfinite(determinant)) break;
        const cv::Point2d step{error.cross(b)/determinant,a.cross(error)/determinant};
        inverse+=step;
        if (cv::norm(inverse-p)>24.) break;
    }
    const auto left=project(p-direction),right=project(p+direction);
    if (!left || !right) return proposed;
    const cv::Point2d difference{right->x-left->x,right->y-left->y};
    const auto length=cv::norm(difference);
    if (length<=1e-12) return proposed;
    const auto tangent=difference/length;
    const cv::Point2d delta{proposed.x-original.x,proposed.y-original.y};
    const auto normal_motion=(delta-tangent*delta.dot(tangent))*(weight*support);
    return {proposed.x-normal_motion.x,proposed.y-normal_motion.y};
}

template<class Observed>
FloorObservationFence floor_observation_fence(const Observed &observed) {
    constexpr int side=int(ObservedFloorPlane::chart_size);
    cv::Mat mask(side,side,CV_8UC1,cv::Scalar(0));
    for (int y=1;y+1<side;++y)
        for (int x=1;x+1<side;++x)
            mask.at<std::uint8_t>(y,x)=observed(cv::Point2d(x,y)) ? 255 : 0;
    FloorObservationFence fence;
    cv::distanceTransform(mask,fence.distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    return fence;
}

ObservedFloorPlane inverse_observed_floor(ObservedFloorPlane plane) {
    for (auto &point:plane.support) point=plane.unweighted(point);
    plane.transform=plane.transform.inv();
    return plane;
}

template<class SourceAt>
cv::Mat observed_floor_seam(const ObservedFloorPlane &plane,const SourceAt &source_at,std::uint8_t a,std::uint8_t b) {
    constexpr int side=int(ObservedFloorPlane::chart_size);
    cv::Mat labels(side,side,CV_8UC1),boundary(side,side,CV_8UC1,cv::Scalar(0));
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto point=plane.world({double(x),double(y)});
        labels.at<std::uint8_t>(y,x)=source_at(Direction3d{point[0],point[1],point[2]});
    }
    for (int y=0;y+1<side;++y) for (int x=0;x+1<side;++x) {
        const cv::Point p{x,y};
        const auto first=labels.at<std::uint8_t>(p);
        for (const auto q:{p+cv::Point(1,0),p+cv::Point(0,1)}) {
            const auto second=labels.at<std::uint8_t>(q);
            if ((first==a && second==b) || (first==b && second==a))
                boundary.at<std::uint8_t>(p)=boundary.at<std::uint8_t>(q)=255;
        }
    }
    return boundary;
}

ObservedFloorPlane load_observed_floor_plane(const fs::path &path) {
    ObservedFloorPlane plane;
    std::ifstream stream(path);
    for (auto *axis:{&plane.normal,&plane.right,&plane.down})
        for (double &v:axis->val)
            require(bool(stream>>v) && std::isfinite(v),"Malformed nadir axes");
    require(bool(stream>>plane.scale) && plane.scale>0.,"Malformed nadir chart scale");
    for (double &v:plane.transform.val)
        require(bool(stream>>v) && std::isfinite(v),"Malformed floor homography");
    std::size_t corners=0;
    require(bool(stream>>corners) && corners>=3 && corners<=256,"Invalid observed floor hull");
    for (std::size_t i=0;i<corners;++i) {
        cv::Point2f p;
        require(bool(stream>>p.x>>p.y) && p.x>=0 && p.x<plane.chart_size &&
                p.y>=0 && p.y<plane.chart_size,"Ground evidence falls outside chart");
        plane.support.push_back(p);
    }
    const auto extent=cv::boundingRect(plane.support);
    const auto regular=[&]{
        for (int y=extent.y;y<=extent.br().y;++y)
            for (int x=extent.x;x<=extent.br().x;++x) {
                const cv::Point2d p{x*1.,y*1.};
                const auto u=plane.adjusted(p),v=plane.adjusted(p+cv::Point2d{1,0}),
                           w=plane.adjusted(p+cv::Point2d{0,1});
                if (!((v-u).cross(w-u)>0.)) return false;
            }
        return true;
    };
    while (plane.taper<=plane.chart_size && !regular())
        plane.taper*=2.;
    require(plane.taper<=plane.chart_size,"Floor homography would fold its supported chart");
    return plane;
}

struct FloorSegment {
    cv::Point2d start,axis;
    double length;
};
struct ConfirmedLine {FloorSegment segment;std::vector<cv::Point> positions;};

std::vector<FloorSegment> floor_segments(const cv::Mat &gray) {
    std::vector<cv::Vec4f> lines;
    cv::createLineSegmentDetector(cv::LSD_REFINE_STD)->detect(gray,lines);
    std::vector<FloorSegment> output;
    for (const auto &line:lines) {
        const cv::Point2d start(line[0],line[1]),end(line[2],line[3]);
        const auto length=cv::norm(end-start);
        if (length>=2*floor_line_margin) output.push_back({start,(end-start)/length,length});
    }
    return output;
}

cv::Mat observed(const SphericalView &view) {
    cv::Mat mask(n,n,CV_8UC1);
    for (std::size_t p=0;p<view.coverage.size();++p)
        mask.at<std::uint8_t>(p/n,p%n)=255*(view.coverage[p]>=1.);
    return mask;
}

bool supports(const FloorSegment &b,const FloorSegment &a,cv::Point2d p,double buffer=NativeImageGeometryConfig{}.maximum_p95_drift) {
    const auto delta=p-b.start;
    const auto along=delta.dot(b.axis);
    const auto max_error=NativeImageGeometryConfig{}.maximum_p95_drift;
    return along>=0. && along<=b.length && std::abs(delta.cross(b.axis))<=buffer &&
           std::abs(a.axis.cross(b.axis))*(2*floor_line_margin)<=max_error;
}

bool connected_line(const FloorSegment &a,const FloorSegment &b) {
    const auto max_error=NativeImageGeometryConfig{}.maximum_p95_drift;
    if (std::abs(a.axis.cross(b.axis))*(2*floor_line_margin)>max_error) return false;
    for (const auto p:{a.start,a.start+a.axis*a.length}) {
        const auto d=p-b.start;
        const auto along=d.dot(b.axis);
        if (along>=-2*floor_line_margin && along<=b.length+2*floor_line_margin &&
            std::abs(d.cross(b.axis))<=floor_line_margin) return true;
    }
    return false;
}

cv::Mat photo_gray(const SphericalView &view) {
    cv::Mat output;
    cv::cvtColor(cv::Mat(n,n,CV_8UC3,const_cast<std::uint8_t*>(view.rgb.pixels.data())),output,cv::COLOR_RGB2GRAY);
    return output;
}

cv::Mat warp_grid(const ObservedFloorPlane &plane) {
    cv::Mat output(n,n,CV_32FC2);
    for (int y=0;y<n;++y) for (int x=0;x<n;++x) {
        const auto p=plane.unweighted({double(x),double(y)});
        output.at<cv::Vec2f>(y,x)={float(p.x),float(p.y)};
    }
    return output;
}

std::vector<ConfirmedLine> verified_continuations(const ObservedFloorPlane &next,const SphericalView &fixed,
                                             const SphericalView &moving,const cv::Mat &labels,std::size_t b,std::size_t c) {
    const auto sample=warp_grid(inverse_observed_floor(next));
    const auto right=photo_gray(fixed);
    auto left=photo_gray(moving),coverage=observed(moving);
    cv::remap(left,left,sample,{},cv::INTER_LINEAR);
    cv::erode(coverage,coverage,cv::getStructuringElement(cv::MORPH_RECT,{3,3}),{},1,cv::BORDER_CONSTANT,{0});
    cv::remap(coverage,coverage,sample,{},cv::INTER_NEAREST);
    const auto left_segments=floor_segments(left),right_segments=floor_segments(right);
    const auto right_support=observed(fixed);
    const cv::Rect bounds(0,0,n,n);
    std::vector<ConfirmedLine> output;
    for (const auto &line:right_segments) {
        std::vector<cv::Point> across;
        std::size_t owned=0;
        for (int i=0;i<=int(line.length);++i) {
            const auto v=line.start+line.axis*i;
            const cv::Point p(v);
            if (!bounds.contains(p) || !right_support.at<std::uint8_t>(p) || !coverage.at<std::uint8_t>(p)) continue;
            const auto owner=labels.at<std::uint8_t>(p);
            owned+=owner==c+1;
            if (owner==b+1 && std::ranges::any_of(left_segments,[&](const auto &other) {return supports(other,line,v);}))
                across.push_back(p);
        }
        if (across.size()>=std::size_t(floor_line_margin) && owned>=std::size_t(floor_line_margin))
            output.push_back({line,std::move(across)});
    }
    return output;
}

void stamp_direction(cv::Mat &field,const FloorSegment &line,std::span<const cv::Point> points,int core_radius) {
    const auto axis=(line.axis.x<0 || (line.axis.x==0 && line.axis.y<0)) ? -line.axis : line.axis;
    const int radius=core_radius+int(floor_line_margin);
    const cv::Rect bounds(0,0,n,n);
    for (const auto p:points) {
        for (int dy=-radius;dy<=radius;++dy) for (int dx=-radius;dx<=radius;++dx) {
            const auto q=p+cv::Point(dx,dy);
            if (!bounds.contains(q)) continue;
            const auto w=std::clamp((radius-std::hypot(dx,dy))/floor_line_margin,0.,1.);
            const auto code=std::uint16_t(std::lround(65535*w*w*(3.-2.*w)));
            auto &current=field.at<cv::Vec<std::uint16_t,3>>(q);
            if (code>current[2]) {
                current={std::uint16_t(std::lround(32767.5*(1.+axis.x))),
                         std::uint16_t(std::lround(32767.5*(1.+axis.y))),code};
            }
        }
    }
}
} // namespace floor_replay
