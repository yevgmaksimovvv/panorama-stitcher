constexpr int window = 21;
constexpr int search = 40;
constexpr int pad = search + window;
constexpr double scale=1./step;


struct FlowMatch {
    Ray first, second;
};

double raw_correlation(const cv::Mat& first, const cv::Mat& second, cv::Point2f a, cv::Point2f b) {
    cv::Mat x, y;
    cv::getRectSubPix(first, {window, window}, a, x, CV_32F);
    cv::getRectSubPix(second, {window, window}, b, y, CV_32F);
    cv::Scalar ax, sx, ay, sy;
    cv::meanStdDev(x, ax, sx);
    cv::meanStdDev(y, ay, sy);
    if (sx[0] < 3. || sy[0] < 3. || ax[0] < 5. || ax[0] > 250. || ay[0] < 5. || ay[0] > 250.)
        return -1.;
    x -= ax[0];
    y -= ay[0];
    return x.dot(y) / (window * window * sx[0] * sy[0]);
}

std::vector<FlowMatch> match(const FactoryRingCharts& charts, std::span<const cv::Point2f> seeds) {
    std::array<cv::Mat, 2> images, valid;
    for (int lens : {0, 1}) {
        const auto& gray=charts.gray[lens];
        cv::copyMakeBorder(gray, images[lens], 0, 0, pad, pad, cv::BORDER_WRAP);
        cv::Mat mask;
        cv::copyMakeBorder(charts.mask[lens], mask, 0, 0, pad, pad, cv::BORDER_WRAP);
        cv::erode(mask, valid[lens], cv::Mat::ones(window + 2, window + 2, CV_8U),
                  {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    }
    std::vector<cv::Point2f> padded(seeds.begin(), seeds.end()), partner, returned;
    for (auto& point : padded) point.x += pad;
    if (padded.empty()) return {};
    std::vector<uchar> forward, backward;
    std::vector<float> errors;
    cv::calcOpticalFlowPyrLK(images[0], images[1], padded, partner, forward, errors, {window, window}, 2);
    cv::calcOpticalFlowPyrLK(images[1], images[0], partner, returned, backward, errors, {window, window}, 2);
    const auto in_mask = [](const cv::Mat& mask, cv::Point2f point) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) return false;
        const cv::Point offset(cvRound(point.x), cvRound(point.y));
        return cv::Rect(0, 0, mask.cols, mask.rows).contains(offset) && mask.at<uchar>(offset);
    };
    const auto ray = [&](cv::Point2f x) {
        const auto angle = (x.x + .5 - pad) * 2. * std::numbers::pi / charts.gray[0].cols;
        const auto latitude = (x.y + .5 - charts.gray[0].rows * .5) * 2. * std::numbers::pi / charts.gray[0].cols;
        return Ray(std::cos(angle) * std::cos(latitude), std::sin(angle) * std::cos(latitude), std::sin(latitude));
    };
    std::vector<FlowMatch> pairs;
    for (std::size_t i = 0; i < padded.size(); ++i) {
        const auto a = padded[i], b = partner[i];
        if (!forward[i] || !backward[i] || !in_mask(valid[0], a) || !in_mask(valid[1], b) ||
            cv::norm(a - returned[i]) > 1. || cv::norm(a - b) >= search)
            continue;
        const auto corr = raw_correlation(images[0], images[1], a, b);
        if (corr >= .85)
            pairs.push_back({ray(a), ray(b)});
    }
    return pairs;
}

struct PhysicalPair {
    FlowMatch match;
    double depth;
    double angular_offset;
};

std::vector<PhysicalPair> triangulate(std::span<const FlowMatch> matches, Ray baseline,
                                     std::span<const Ray> axes, double radius) {
    std::vector<PhysicalPair> accepted;
    for (const auto& pair : matches) {
        const auto a = pair.first, b = pair.second;
        double max_dot = -1.;
        for (const auto& axis : axes) max_dot = std::max(max_dot, axis.dot(a));
        const auto offset = std::acos(std::clamp(max_dot, -1., 1.));
        if (offset > radius) continue;
        const auto cosine = a.dot(b), denominator = 1. - cosine * cosine;
        const auto normal = baseline.cross(a);
        const auto magnitude = cv::norm(normal);
        if (denominator < 1e-12 || magnitude < 1e-12) continue;
        const auto exact = scale * std::asin(std::min(1., std::abs(normal.dot(b)) / magnitude));
        const auto d0 = (baseline.dot(a) - cosine * baseline.dot(b)) / denominator;
        const auto d1 = (cosine * baseline.dot(a) - baseline.dot(b)) / denominator;
        if (exact <= 2. && d0 > 0. && d1 > 0.)
            accepted.push_back({pair, d0, offset * scale});
    }
    return accepted;
}



constexpr double tau=2.*std::numbers::pi;
std::vector<PhysicalPair> independent_wall_points(const FactoryCapture& capture,Ray baseline,
    std::span<const Ray> axes,double support_radius) {
    const auto charts=project_factory_overlap(capture);
    cv::Mat mask;
    cv::bitwise_and(charts.mask[0],charts.mask[1],mask);
    cv::erode(mask,mask,cv::Mat::ones(window+2,window+2,CV_8U));
    std::vector<cv::Point2f> seeds;
    cv::goodFeaturesToTrack(charts.gray[0],seeds,4096,.01,8.,mask);
    const auto pairs=match(charts,seeds);
    auto physical=triangulate(pairs,baseline,axes,2.*support_radius);
    std::ranges::stable_sort(physical,{},&PhysicalPair::angular_offset);
    const auto minimum=std::cos(window*std::numbers::sqrt2*tau/charts.gray[0].cols);
    std::vector<PhysicalPair> independent;
    for(const auto& point:physical)if(std::ranges::none_of(independent,[&](const auto& kept){
        return kept.match.first.dot(point.match.first)>=minimum || kept.match.second.dot(point.match.second)>=minimum;
    }))independent.push_back(point);
    return independent;
}

Ray fit_wall(std::span<const PhysicalPair> samples,Ray u,Ray v,int holdout) {
    cv::Mat lhs,rhs,solution;
    for(std::size_t i=0;i<samples.size();++i) if(int(i%2)!=holdout){
        const auto& item=samples[i];
        lhs.push_back(cv::Mat(cv::Matx12d(item.match.first.dot(u),item.match.first.dot(v))));
        rhs.push_back(1./item.depth);
    }
    require(lhs.rows>=2&&cv::solve(lhs,rhs,solution,cv::DECOMP_SVD),"Unconstrained focal plane");
    return u*solution.at<double>(0)+v*solution.at<double>(1);
}


struct LineArc {
    Ray a,b;
};

struct LocalChart {
    Ray forward,right,down;
    int side;
    double zoom;
    Ray ray(cv::Point2d uv) const {
        return cv::normalize(forward+zoom*((uv.x+.5-side*.5)*right+(uv.y+.5-side*.5)*down));
    }
};

std::vector<LineArc> native_arcs(const FactoryCapture& capture, const LocalChart& chart,
                                 std::size_t lens,const FactoryRayMap& map) {
    const auto& im=capture.image[lens];
    cv::Mat source(int(im.height),int(im.width),CV_8UC3,const_cast<unsigned char*>(im.pixels.data())),gray;
    cv::cvtColor(source,gray,cv::COLOR_RGB2GRAY);
    cv::Mat coordinates(chart.side,chart.side,CV_32FC2,cv::Scalar(-1,-1));
    cv::Mat mask=cv::Mat::zeros(chart.side,chart.side,CV_8U),view;
    for(int y=0;y<chart.side;++y)for(int x=0;x<chart.side;++x) {
        const auto d=map(lens,chart.ray({double(x),double(y)}));
        const auto tap=capture_calibration::project(capture.calibration.lenses[lens],d);
        if(tap&&capture.aperture[lens].contains_interpolation_taps({tap->x,tap->y})) {
            coordinates.at<cv::Vec2f>(y,x)={float(tap->x),float(tap->y)};
            mask.at<unsigned char>(y,x)=255;
        }
    }
    cv::remap(gray,view,coordinates,{},cv::INTER_LINEAR);
    cv::erode(mask,mask,cv::Mat::ones(5,5,CV_8U));
    std::vector<cv::Vec4f> segments;
    cv::createLineSegmentDetector(cv::LSD_REFINE_STD)->detect(view,segments);
    std::vector<LineArc> arcs;
    for(const auto& segment:segments) {
        const cv::Point2d a(segment[0],segment[1]), b(segment[2],segment[3]);
        if(cv::norm(a-b)*chart.zoom<21.*tau/2048.)continue;
        bool valid=true;
        for(int i=0;i<5;++i){
            const auto v=a+(b-a)*(.25*i);
            const cv::Point p(cvRound(v.x),cvRound(v.y));
            valid=valid&&cv::Rect(0,0,chart.side,chart.side).contains(p)&&mask.at<unsigned char>(p);
        }
        if(valid)arcs.push_back({chart.ray(a),chart.ray(b)});
    }
    return arcs;
}

double arc_distance(const LineArc& arc, Ray p) {
    const auto along=cv::normalize(arc.b-arc.a*arc.a.dot(arc.b));
    const auto span=std::atan2(arc.b.dot(along),arc.b.dot(arc.a));
    const auto angle=std::clamp(std::atan2(p.dot(along),p.dot(arc.a)),0.,span);
    const auto nearest=std::cos(angle)*arc.a+std::sin(angle)*along;
    return std::atan2(cv::norm(nearest.cross(p)),nearest.dot(p));
}

std::vector<LineArc> confirmed_wall_lines(const FactoryCapture& capture,Ray forward,
    std::span<const PhysicalPair> samples,Ray normal,Ray baseline,double support_radius) {
    const auto yaw=std::atan2(forward[0],forward[2]);
    const Ray right(std::cos(yaw),0.,-std::sin(yaw));
    constexpr int side=640;
    const LocalChart frame{forward,right,forward.cross(right),side,2.*std::tan(3.*support_radius)/side};
    const FactoryRayMap planes=[&](std::size_t lens,Ray ray){
        return capture.camera[lens]*(lens?cv::normalize(ray-baseline*normal.dot(ray)):ray);
    };
    const auto a=native_arcs(capture,frame,0,planes),b=native_arcs(capture,frame,1,planes);
    std::vector<LineArc> matched;
    constexpr double tolerance=2.*tau/2048.;
    for(const auto& arc:b) {
        if(std::ranges::none_of(samples,[&](const PhysicalPair& sample){
            return arc_distance(arc,sample.match.first)<=support_radius;
        }))continue;
        const auto best=std::ranges::min_element(a,{},[&](const auto& reference){
            return std::max(arc_distance(reference,arc.a),arc_distance(reference,arc.b));
        });
        if(best==a.end())continue;
        const auto error=std::max(arc_distance(*best,arc.a),arc_distance(*best,arc.b));
        if(error<=tolerance)matched.push_back(arc);
    }
    return matched;
}


struct LineDeflection {
    std::size_t visited=0, measured=0, opened=0;
    double worst=0.;
    std::size_t already_unmeasurable=0;
};

LineDeflection measure_direction(const FactoryCapture& capture,const RgbImage& owners,Ray center,
                                const FactoryRayMap& map,std::size_t lens,const FactoryRayMap* before_map=nullptr,
                                const std::function<Ray(Ray)>* domain=nullptr) {
    constexpr double rad=std::numbers::pi/180.;
    const auto yaw=std::atan2(center[0],center[2]);
    const Ray right(std::cos(yaw),0.,-std::sin(yaw));
    constexpr int side=1200;
    const LocalChart chart{center,right,center.cross(right),side,2.*std::tan(34.*rad)/side};
    const FactoryRayMap nominal=[&](std::size_t index,Ray ray){return before_map?(*before_map)(index,ray):capture.camera[index]*ray;};
    const auto moved=[&](Ray ray){return domain?(*domain)(ray):capture.camera[lens].t()*map(lens,ray);};
    const auto observed=[&](Ray ray) {
        const auto xy=equirectangular_coordinate({ray[0],ray[1],ray[2]},owners.width,owners.height);
        const auto x=(std::lround(xy.x)+long(owners.width))%long(owners.width);
        const auto y=std::clamp(std::lround(xy.y),0L,long(owners.height-1));
        return owners.pixels[3*(std::size_t(y)*owners.width+std::size_t(x))+1]==lens+1;
    };
    LineDeflection stats;
    const auto arcs=native_arcs(capture,chart,lens,nominal);
    for(const auto& arc:arcs){
        const auto radians=std::atan2(cv::norm(arc.a.cross(arc.b)),arc.a.dot(arc.b));
        const auto count=std::size_t(std::ceil(radians/(.5*21.*step)));
        if(count<4)continue;
        std::vector<Ray> projected;
        bool active=false, missing=false;
        std::size_t baseline_owned=0;
        for(std::size_t i=0;i<=count;++i){
            const auto v=cv::normalize(arc.a+(arc.b-arc.a)*(double(i)/count));
            if(!observed(v))continue;
            ++baseline_owned;
            const auto change=cv::norm(v-moved(v));
            active|=change>1.e-9;
            const auto corrected=change>1.e-12?inverse(v,moved):std::optional<Ray>(v);
            if(!corrected){missing=true;break;}
            if(observed(*corrected))projected.push_back(*corrected);
        }
        if(!active)continue;
        ++stats.visited;
        // Short unchanged ownership fragments were not line witnesses
        // before this relative warp either.
        if(domain&&baseline_owned<4&&!missing&&projected.size()==baseline_owned){
            ++stats.already_unmeasurable;
            continue;
        }
        if(missing||projected.size()<4){++stats.opened;continue;}
        ++stats.measured;
        cv::Mat rows;
        for(const auto& ray:projected)rows.push_back(cv::Mat(cv::Matx13d(ray[0],ray[1],ray[2])));
        cv::SVD svd(rows,cv::SVD::FULL_UV);
        const Ray normal(svd.vt.at<double>(2,0),svd.vt.at<double>(2,1),svd.vt.at<double>(2,2));
        for(const auto& ray:projected)
            stats.worst=std::max(stats.worst,std::asin(std::min(1.,std::abs(normal.dot(ray))))/step);
    }
    return stats;
}
