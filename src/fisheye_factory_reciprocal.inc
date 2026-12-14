constexpr int reciprocal_chart_radius=template_radius+2*maximum_shift+validation_offset;
constexpr int reciprocal_chart_width=2*reciprocal_chart_radius+1;

struct ReciprocalChart {
    cv::Mat pixels, valid_integral;

    bool valid(cv::Rect area) const {
        if (area.x<0 || area.y<0 || area.br().x>pixels.cols || area.br().y>pixels.rows)
            return false;
        const auto top_left=valid_integral.at<int>(area.y,area.x);
        const auto top_right=valid_integral.at<int>(area.y,area.br().x);
        const auto bottom_left=valid_integral.at<int>(area.br().y,area.x);
        const auto bottom_right=valid_integral.at<int>(area.br().y,area.br().x);
        return top_left+bottom_right-top_right-bottom_left==area.area();
    }
};

std::array<ReciprocalChart,2> sample_reciprocal_charts(const std::array<cv::Mat,2>& gray,Ray centre,
        const SeamSourceProjection& project,double angle) {
    const auto longitude=std::atan2(centre[0],centre[2]);
    const Ray east{std::cos(longitude),0.,-std::sin(longitude)};
    const auto south=centre.cross(east);
    const auto c=std::cos(angle),s=std::sin(angle);
    const auto right=c*east+s*south,down=c*south-s*east;
    std::array<ReciprocalChart,2> result;
    for (std::size_t source=0;source<result.size();++source) {
        cv::Mat map(reciprocal_chart_width,reciprocal_chart_width,CV_32FC2,cv::Scalar(-1,-1));
        cv::Mat valid=cv::Mat::zeros(reciprocal_chart_width,reciprocal_chart_width,CV_8U);
        constexpr int horizontal_extent=template_radius+2*maximum_shift;
        for (int y=-reciprocal_chart_radius;y<=reciprocal_chart_radius;++y)
            for (int x=-horizontal_extent;x<=horizontal_extent;++x) {
                const auto ray=cv::normalize(centre+angular_step*(x*right+y*down));
                const auto native=project(source,ray);
                if (!native) continue;
                const auto row=y+reciprocal_chart_radius,col=x+reciprocal_chart_radius;
                map.at<cv::Vec2f>(row,col)={float(native->x),float(native->y)};
                valid.at<std::uint8_t>(row,col)=1;
            }
        cv::remap(gray[source],result[source].pixels,map,{},cv::INTER_LINEAR);
        cv::integral(valid,result[source].valid_integral,CV_32S);
    }
    return result;
}

struct ReciprocalPeak {
    cv::Point integer;
    cv::Point2d refined;
};

std::optional<ReciprocalPeak> locate_reciprocal_peak(const ReciprocalChart& from,const ReciprocalChart& to,
        cv::Point query) {
    constexpr int side=2*template_radius+1,range=template_radius+maximum_shift;
    const cv::Rect tile(query.x-template_radius,query.y-template_radius,side,side);
    const cv::Rect search(query.x-range,query.y-range,2*range+1,2*range+1);
    if (!from.valid(tile) || (search&cv::Rect(0,0,to.pixels.cols,to.pixels.rows))!=search)
        return {};
    const auto target=from.pixels(tile);
    cv::Scalar mean,texture;
    cv::meanStdDev(target,mean,texture);
    if (texture[0]<3. || mean[0]<5. || mean[0]>250.) return {};

    cv::Mat correlations;
    cv::matchTemplate(to.pixels(search),target,correlations,cv::TM_CCOEFF_NORMED);
    for (int y=0;y<correlations.rows;++y) for (int x=0;x<correlations.cols;++x)
        if (!to.valid({search.x+x,search.y+y,side,side})) correlations.at<float>(y,x)=-2.f;
    cv::Point best;
    double score;
    cv::minMaxLoc(correlations,nullptr,&score,nullptr,&best);
    if (score<.85 || best.x==0 || best.y==0 || best.x+1==correlations.cols || best.y+1==correlations.rows)
        return {};

    double runner=-2.;
    for (int y=0;y<correlations.rows;++y) for (int x=0;x<correlations.cols;++x)
        if (std::max(std::abs(x-best.x),std::abs(y-best.y))>2)
            runner=std::max(runner,double(correlations.at<float>(y,x)));
    if (score-runner<.03) return {};

    const auto v=[&](int x,int y){return double(correlations.at<float>(best.y+y,best.x+x));};
    const auto dxx=v(1,0)+v(-1,0)-2.*score,dyy=v(0,1)+v(0,-1)-2.*score;
    const auto dxy=(v(1,1)-v(1,-1)-v(-1,1)+v(-1,-1))*.25;
    const auto gx=(v(1,0)-v(-1,0))*.5,gy=(v(0,1)-v(0,-1))*.5;
    const auto determinant=dxx*dyy-dxy*dxy;
    cv::Point2d correction;
    if (dxx<0. && dyy<0. && determinant>1.e-12 &&
        v(1,0)>-1. && v(-1,0)>-1. && v(0,1)>-1. && v(0,-1)>-1. &&
        v(1,1)>-1. && v(-1,1)>-1. && v(1,-1)>-1. && v(-1,-1)>-1.) {
        const cv::Point2d sub{(dxy*gy-dyy*gx)/determinant,(dxy*gx-dxx*gy)/determinant};
        if (std::abs(sub.x)<=.5 && std::abs(sub.y)<=.5) correction=sub;
    }
    const auto integer=best+search.tl()+cv::Point(template_radius,template_radius);
    return ReciprocalPeak{integer,cv::Point2d(integer)+correction};
}

struct ReciprocalWindow {
    cv::Point2d displacement;
    double round_trip;
};

std::optional<ReciprocalWindow> measure_reciprocal_window(const std::array<ReciprocalChart,2>& chart,int offset) {
    const cv::Point query{reciprocal_chart_radius,reciprocal_chart_radius+offset};
    const auto forward=locate_reciprocal_peak(chart[0],chart[1],query);
    if (!forward) return {};
    // The reverse search starts at the partner actually found in the second lens.
    const auto reverse=locate_reciprocal_peak(chart[1],chart[0],forward->integer);
    if (!reverse) return {};
    return ReciprocalWindow{forward->refined-cv::Point2d(query),cv::norm(reverse->refined-cv::Point2d(query))};
}

// Local observability in angular chart pixels. If moving across the
// tested disparity range barely crosses a strong observed contour, the
// contour constrains the perpendicular coordinate but not stereo depth.
std::optional<double> directional_depth_motion(const std::array<ReciprocalChart,2>& charts,
                                               cv::Point2d epipolar) {
    constexpr int size=2*template_radius+1;
    double upper=0.;
    for(const auto& chart:charts)for(int offset:{-validation_offset,validation_offset}) {
        const cv::Rect tile(reciprocal_chart_radius-template_radius,
                            reciprocal_chart_radius+offset-template_radius,size,size);
        if(!chart.valid(tile))return {};
        const auto texture=chart.pixels(tile);
        cv::Scalar mean,sigma;
        cv::meanStdDev(texture,mean,sigma);
        if(sigma[0]<3.||mean[0]<5.||mean[0]>250.)return {};
        cv::Mat gx,gy;
        cv::Sobel(texture,gx,CV_32F,1,0,3);
        cv::Sobel(texture,gy,CV_32F,0,1,3);
        const auto xx=gx.dot(gx),yy=gy.dot(gy),xy=gx.dot(gy),trace=xx+yy;
        if(trace<=0.||3.*std::hypot(xx-yy,2.*xy)<trace)return {};
        const auto orientation=.5*std::atan2(2.*xy,xx-yy);
        const cv::Point2d normal(std::cos(orientation),std::sin(orientation));
        upper=std::max(upper,double(maximum_shift)*std::abs(normal.dot(epipolar)));
    }
    return upper;
}

struct ReciprocalWitness {
    Evidence status=Evidence::unmeasured;
    std::string_view reason="no_reliable_paired_windows";
    cv::Point2d fit{}, heldout{};
    double maximum_round_trip=0.;
    double angle=0.;
};

ReciprocalWitness reciprocal_witness(const std::array<cv::Mat,2>& gray,Ray centre,
                                    const SeamSourceProjection& project,
                                    std::optional<cv::Point2d> epipolar={},std::optional<double>* line_motion=nullptr) {
    ReciprocalWitness result;
    for (const double angle:{0.,std::numbers::pi/2,std::numbers::pi/4,-std::numbers::pi/4}) {
        const auto charts=sample_reciprocal_charts(gray,centre,project,angle);
        if(angle==0.&&epipolar&&line_motion)
            *line_motion=directional_depth_motion(charts,*epipolar);
        const auto fit=measure_reciprocal_window(charts,-validation_offset);
        const auto heldout=measure_reciprocal_window(charts,validation_offset);
        if (!fit || !heldout) continue;
        const auto cycle=std::max(fit->round_trip,heldout->round_trip);
        const auto a=cv::norm(fit->displacement)<=maximum_aligned_displacement;
        const auto b=cv::norm(heldout->displacement)<=maximum_aligned_displacement;
        if (cycle>1. || cv::norm(fit->displacement-heldout->displacement)>1. || a!=b) {
            if (result.status==Evidence::unmeasured) result.reason="paired_windows_disagree";
            continue;
        }
        const auto rotate=[&](cv::Point2d p) {
            const auto c=std::cos(angle),s=std::sin(angle);
            return cv::Point2d(c*p.x-s*p.y,s*p.x+c*p.y);
        };
        const auto fit_shift=rotate(fit->displacement),heldout_shift=rotate(heldout->displacement);
        const auto status=a?Evidence::aligned:Evidence::displaced;
        if (result.status!=Evidence::unmeasured) {
            if (result.status!=status || cv::norm(result.fit-fit_shift)>1. || cv::norm(result.heldout-heldout_shift)>1.)
                return {Evidence::unmeasured,"chart_angles_disagree"};
            continue;
        }
        result={status,"",fit_shift,heldout_shift,cycle,angle};
    }
    return result;
}
