#pragma once

namespace {
Ray unproject_native(const Rig &rig,std::size_t source,cv::Point2d p) {
    const auto &camera=rig.cameras[source];
    const auto &frame=rig.decoded[source];
    const auto work=camera.model.working;
    const auto local=camera.sensor.direction({(p.x+.5)*work.width/frame.width-.5,
                                               (p.y+.5)*work.height/frame.height-.5});
    if (!local) throw std::runtime_error("Expected a calibrated native camera coordinate");
    const auto &m=*camera.model.optical_to_reference;
    return cv::normalize(Ray{m[0]*local->x+m[1]*local->y+m[2]*local->z,
                             m[3]*local->x+m[4]*local->y+m[5]*local->z,
                             m[6]*local->x+m[7]*local->y+m[8]*local->z});
}

std::optional<cv::Point2d> selected_pixel(const GroundProjection &ground,const Rig &rig,
        Ray ray,const SphericalComposition &composition,ProjectionWeights &weights) {
    const auto f=ground.moving();
    const auto original=rig.project(f,ray);
    if (!original) return {};
    const auto next=ground.project(ray,original,&weights);
    if (!next || next==original) return next;
    const auto &gain=composition.applied_gains[f];
    const auto &jpeg=rig.decoded[f];
    const auto lut=detail::native_fisheye::linear_table();
    using detail::native_fisheye::native_rgb;
    const auto original_rgb=native_rgb(jpeg,{original->x,original->y},lut);
    const auto code=[](double linear) {
        return std::lround(255*linear_to_srgb(std::clamp(linear,0.,1.)));
    };
    const auto &aperture=rig.cameras[f].aperture;
    auto candidate=*next;
    for (int step=0;step<8;++step) {
        if (aperture.contains_interpolation_taps({candidate.x,candidate.y})) {
            const auto rgb=native_rgb(jpeg,{candidate.x,candidate.y},lut);
            bool safe=true;
            for (std::size_t c=0;c<3;++c) {
                const auto next_code=code(rgb[c]*gain[c]), old_code=code(original_rgb[c]*gain[c]);
                safe &= (next_code!=0 && next_code!=255) || next_code==old_code;
            }
            if (safe) return candidate;
        }
        candidate=(*original+candidate)*.5;
    }
    return original;
}

Model inverse_model(const Model &model) {
    Model inverse{model.mapping.inv(),{},model.inliers};
    for (const auto &point:model.hull) {
        const auto mapped=model.mapping*cv::Vec3d(point.x,point.y,1.);
        if (!std::isfinite(mapped[2]) || mapped[2]<=0.) throw std::runtime_error("Projective support crosses infinity");
        inverse.hull.emplace_back(float(mapped[0]/mapped[2]),float(mapped[1]/mapped[2]));
    }
    return inverse;
}

struct SeparateInputs {
    cv::Mat fit,held;
    std::size_t shared_taps_removed=0;
};

SeparateInputs mark_disjoint_acquisition(const Rig &rig,const Chart &chart,
        std::pair<std::size_t,std::size_t> sources,Ray centre) {
    const auto side=2*chart.half+1;
    const auto inside=std::cos(mixed_seam_chart_radius());
    const auto raw_mask=[&](std::size_t f) {
        return cv::Mat(int(rig.decoded[f].height),int(rig.decoded[f].width),CV_8U,cv::Scalar(0));
    };
    std::array marked{raw_mask(sources.first),raw_mask(sources.second)};
    SeparateInputs map{cv::Mat(side,side,CV_8U,cv::Scalar(0)),cv::Mat(side,side,CV_8U,cv::Scalar(0))};
    using NativePair=std::array<std::optional<cv::Point2d>,2>;
    const auto coords=[&](Ray ray) -> NativePair {return {rig.project(sources.first,ray),rig.project(sources.second,ray)};};
    const auto extent=[](const cv::Mat &mask,cv::Point2d p) {
        // Include the neighbouring tap used when OpenCV rounds the bilinear fraction.
        const auto x=int(std::floor(p.x)),y=int(std::floor(p.y));
        return cv::Rect(x,y,3,3)&cv::Rect(0,0,mask.cols,mask.rows);
    };
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto ray=chart.ray({double(x),double(y)});
        if (centre.dot(ray)<inside) continue;
        const auto px=coords(ray);
        if (!px[0] || !px[1]) continue;
        map.held.at<std::uint8_t>(y,x)=255;
        for (std::size_t f=0;f<marked.size();++f)
            marked[f](extent(marked[f],*px[f])).setTo(255);
    }
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto ray=chart.ray({double(x),double(y)});
        if (centre.dot(ray)>=inside) continue;
        const auto px=coords(ray);
        if (!px[0] || !px[1]) continue;
        bool disjoint=true;
        for (std::size_t f=0;f<marked.size();++f)
            disjoint&=cv::countNonZero(marked[f](extent(marked[f],*px[f])))==0;
        if (disjoint) map.fit.at<std::uint8_t>(y,x)=255;
        else ++map.shared_taps_removed;
    }
    return map;
}

void validate_local_closure(const std::filesystem::path &directory,const Rig &rig,const Chart &chart,
        const GroundProjection &deployed,const SphericalComposition &composition,
        std::span<const Track> matches,std::span<const Edge> residuals,std::span<const Ray> centers,
        std::pair<std::size_t,std::size_t> sources,bool strict) {
    std::ofstream output(directory/"local-closure.csv"),tracks(directory/"local-tracks.csv");
    output<<"from,to,training,training_inliers,local_heldout,heldout_predicted,heldout_both_within_2,"
            "inside_heldout_hull,selected_within_2,selected_motion_nonzero,shared_training_taps_removed,"
            "selected_independent_inliers,inside_selected_hull\n";
    tracks<<"from,to,source0_x,source0_y,source3_x,source3_y,before_px,fit_forward_px,fit_backward_px,selected_error_px,selected_motion_px,local_weight,hull_weight,geometry_weight,colour_weight\n"
          <<std::setprecision(17);
    const auto radius=mixed_seam_chart_radius();
    for (std::size_t i=0;i<residuals.size();++i) {
        const auto center=centers[i];
        std::vector<Track> training,held;
        std::size_t shared_taps_removed=0;
        if (strict) {
            const auto masks=mark_disjoint_acquisition(rig,chart,sources,center);
            const auto filtered=[&](const cv::Mat &allowed) {
                return match(extract(rig,sources.first,sources.second,chart,"--strict-normalize",allowed),
                             extract(rig,sources.second,sources.first,chart,"--strict-normalize",allowed),chart);
            };
            training=filtered(masks.fit);
            held=filtered(masks.held);
            shared_taps_removed=masks.shared_taps_removed;
        } else for (const auto &match:matches) {
            const auto margin=[&](const cv::KeyPoint &k) {return std::atan(2*k.size*chart.step)+3*chart_step;};
            const auto first=angle(chart.ray(match.from.pt),center),second=angle(chart.ray(match.to.pt),center);
            if (first>radius+margin(match.from) && second>radius+margin(match.to)) training.push_back(match);
            if (first+margin(match.from)<radius && second+margin(match.to)<radius) held.push_back(match);
        }
        const auto model=estimate(training,chart,"homography");
        const auto backwards=model ? std::optional(inverse_model(*model)) : std::nullopt;
        const auto [p,q]=residuals[i];
        std::size_t predicted=0,validated=0,applied=0,in_budget=0;
        std::vector<cv::Point2f> independent_points,selected_points;
        for (const auto &match:held) {
            const auto a=chart.ray(match.from.pt),b=chart.ray(match.to.pt);
            const auto forward=model ? mapped(chart,*model,match.from.pt) : std::nullopt;
            const auto reverse=backwards ? mapped(chart,*backwards,match.to.pt) : std::nullopt;
            bool independently_verified=false;
            if (forward && reverse) {
                ++predicted;
                if (angle(*forward,b)<=2*chart_step && angle(*reverse,a)<=2*chart_step) {
                    ++validated;
                    independent_points.push_back(match.to.pt);
                    independently_verified=true;
                }
            }
            ProjectionWeights weights;
            const auto actual=selected_pixel(deployed,rig,b,composition,weights);
            const auto selected=actual?std::optional(unproject_native(rig,deployed.moving(),*actual)):std::nullopt;
            if (selected) {
                applied+=angle(*selected,b)>1e-8;
                in_budget+=angle(*selected,a)<=2*chart_step;
                if (independently_verified && angle(*selected,a)<=2*chart_step)
                    selected_points.push_back(match.to.pt);
            }
            tracks<<p<<','<<q<<','<<match.from.pt.x<<','<<match.from.pt.y<<','<<match.to.pt.x<<','<<match.to.pt.y
                  <<','<<angle(a,b)/chart_step<<',';
            if (forward) tracks<<angle(*forward,b)/chart_step;
            tracks<<',';
            if (reverse) tracks<<angle(*reverse,a)/chart_step;
            tracks<<',';
            if (selected) tracks<<angle(*selected,a)/chart_step;
            tracks<<',';
            if (selected) tracks<<angle(*selected,b)/chart_step;
            tracks<<','<<weights.local<<','<<weights.hull<<','<<weights.geometry<<','<<weights.colour<<'\n';
        }
        const auto surrounds=[&](const std::vector<cv::Point2f> &points) {
            if (points.size()<3) return false;
            std::vector<cv::Point2f> hull;
            cv::convexHull(points,hull);
            return hull.size()>=3 && cv::pointPolygonTest(hull,chart.pixels(center),false)>=0.;
        };
        output<<p<<','<<q<<','<<training.size()<<','<<(model?model->inliers:0)<<','<<held.size()<<','
              <<predicted<<','<<validated<<','<<surrounds(independent_points)<<','<<in_budget<<','<<applied<<','
              <<shared_taps_removed<<','<<selected_points.size()<<','<<surrounds(selected_points)<<'\n';
    }
}
}
