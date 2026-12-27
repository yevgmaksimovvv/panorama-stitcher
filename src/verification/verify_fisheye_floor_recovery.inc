#ifdef PANORAMA_HAVE_OPENCV_BLENDING
#include "verify_fisheye_floor_lines.inc"

namespace floor_replay {
using panorama::fisheye_cli::DuplicateAuditCamera;
using panorama::fisheye_cli::FloorSeamChain;
using panorama::detail::native_fisheye::NativeTrial;
using panorama::detail::native_fisheye::audit_patch;
using panorama::detail::native_fisheye::patch_config;
using panorama::detail::native_fisheye::disjoint_crop_centres;
using panorama::detail::native_fisheye::native_rgb;
using panorama::detail::native_fisheye::linear_table;

struct Source {
    RgbImage rgb;
};
using CameraSet=std::vector<std::optional<DuplicateAuditCamera>>;

Direction3d direction(Vector ray) {return {ray[0],ray[1],ray[2]};}
Vector components(Direction3d ray) {return {ray.x,ray.y,ray.z};}
std::optional<Direction3d> acquired_ray(const DuplicateAuditCamera &camera,Point2d p) {
    const auto &g=camera.working_grid;
    const auto d=camera.sensor.direction({(p.x+.5)*g.width/camera.width-.5,(p.y+.5)*g.height/camera.height-.5});
    if (!d)
        return {};
    const auto &m=camera.world_to_camera;
    return Direction3d{m[0]*d->x+m[3]*d->y+m[6]*d->z,
                       m[1]*d->x+m[4]*d->y+m[7]*d->z,
                       m[2]*d->x+m[5]*d->y+m[8]*d->z};
}

NativeCoordinateMap original_transfer(const CameraSet &cameras,std::size_t a,std::size_t b) {
    return [&cameras,a,b](Point2d p)->std::optional<Point2d> {
        const auto ray=acquired_ray(*cameras.at(a),p);
        return ray ? cameras.at(b)->native_coordinate(*ray) : std::nullopt;
    };
}

bool supported(const Source &source,const std::optional<Point2d> &p) {
    // The current recovery candidate is sampled only on certified rectangles.
    return p && FisheyeAcquiredAperture{source.rgb.width,source.rgb.height,{}}.contains_interpolation_taps(*p);
}

struct BoundWindows {
    std::vector<Point2d> centres;
    static constexpr double radius=NativeImageGeometryConfig{}.patch_radius+
        NativeImageGeometryConfig{}.search_radius+panorama::detail::native_descriptor_filter_radius+1;

    double distance(Point2d p) const {
        double nearest=std::numeric_limits<double>::infinity();
        for (const auto q:centres)
            nearest=std::min(nearest,std::max(std::abs(p.x-q.x),std::abs(p.y-q.y)));
        return nearest;
    }
    double weight(Point2d p) const {
        const auto t=std::clamp((2*radius-distance(p))/radius,0.,1.);
        return t*t*(3.-2.*t);
    }
};

Point2d mix(Point2d a,Point2d b,double weight) {
    return {std::lerp(a.x,b.x,weight),std::lerp(a.y,b.y,weight)};
}

struct RecoveryMap {
    std::span<const Source> sources;
    const CameraSet &cameras;
    const CameraSet &old;
    const FloorSeamChain &chain;
    const LocalDeformation &field;
    const ObservedFloorPlane &seed;
    const ObservedFloorPlane *following=nullptr;
    const FloorObservationFence *fence=nullptr;
    const cv::Mat *line_direction=nullptr,*continuation_direction=nullptr;
    const BoundWindows *prior_windows=nullptr;

    std::optional<Point2d> nominal(std::size_t source,Direction3d ray) const {
        return cameras[source]->native_coordinate(ray);
    }

    std::optional<Point2d> pixel(std::size_t source,Direction3d ray) const {
        auto point=nominal(source,ray);
        if (!supported(sources[source],point))
            return {};
        if (source==chain.continuation) {
            const auto &rgb=sources[source].rgb;
            point=undeform_image_coordinate(&field,rgb.width,rgb.height,*point);
        }
        if (source==chain.moving) {
            point=nominal(source,direction(seed.shift(components(ray))));
            if (following && supported(sources[source],point)) {
                const auto chart=following->chart(components(ray));
                const auto weight=chart ? following->weight(*chart,fence->margin(*chart)) : 0.;
                if (weight>0.) {
                    const auto continuation=[&](cv::Point2d p) {
                        const auto q=nominal(source,direction(following->world(following->unweighted(p))));
                        return supported(sources[source],q) ? q : std::nullopt;
                    };
                    if (const auto next=continuation(*chart)) {
                        const auto blended=mix(*point,*next,weight);
                        const auto aligned=keep_line_normal(*continuation_direction,*chart,*next,blended,continuation,weight);
                        const auto first=[&](cv::Point2d p) {
                            const auto q=nominal(source,direction(seed.shift(following->world(p))));
                            return supported(sources[source],q) ? q : std::nullopt;
                        };
                        const auto adjusted=keep_line_normal(*line_direction,*chart,*point,aligned,first);
                        if (supported(sources[source],adjusted))
                            point=adjusted;
                    }
                }
            }
            if (prior_windows && !prior_windows->centres.empty() && supported(sources[source],point)) {
                const auto anchor=pixel(chain.continuation,ray);
                if (anchor) {
                    const auto preserved=original_transfer(old,chain.continuation,source)(*anchor);
                    if (supported(sources[source],preserved))
                        point=mix(*point,*preserved,prior_windows->weight(*preserved));
                }
            }
        }
        return supported(sources[source],point) ? point : std::nullopt;
    }

    std::optional<Direction3d> ray(std::size_t source,Point2d p) const {
        if (!supported(sources[source],p))
            return {};
        const auto &rgb=sources[source].rgb;
        const auto initial=acquired_ray(*cameras[source],source==chain.continuation
            ? deform_image_coordinate(&field,rgb.width,rgb.height,p) : p);
        if (!initial || source!=chain.moving)
            return initial;
        const auto projected=seed.chart(components(*initial));
        if (!projected)
            return initial;
        auto chart=*projected;
        constexpr double step=.125;
        for (int i=0;i<12;++i) {
            const auto q=pixel(source,direction(seed.world(chart)));
            if (!q)
                return {};
            const cv::Point2d error{q->x-p.x,q->y-p.y};
            if (cv::norm(error)<=1e-7)
                return direction(seed.world(chart));
            const auto x=pixel(source,direction(seed.world(chart+cv::Point2d{step,0})));
            const auto y=pixel(source,direction(seed.world(chart+cv::Point2d{0,step})));
            if (!x || !y)
                return {};
            const cv::Point2d u{x->x-q->x,x->y-q->y},v{y->x-q->x,y->y-q->y};
            const auto determinant=u.cross(v);
            if (!std::isfinite(determinant) || std::abs(determinant)<1e-12)
                return {};
            chart-=cv::Point2d{error.cross(v),u.cross(error)}*(step/determinant);
        }
        return {};
    }

    NativeCoordinateMap transfer(std::size_t a,std::size_t b) const {
        return [this,a,b](Point2d p)->std::optional<Point2d> {
            const auto world=ray(a,p);
            return world ? pixel(b,*world) : std::nullopt;
        };
    }
};

struct FloorCellCheck {
    std::size_t changed=0,checked=0,unmeasured=0,folds=0;
    double minimum_area=std::numeric_limits<double>::infinity();
};
FloorCellCheck check_cells(const RecoveryMap &seed,const RecoveryMap &candidate) {
    FloorCellCheck evidence;
    const auto source=candidate.chain.moving;
    const auto measure=[&](int y) {
        std::vector<std::array<std::optional<Point2d>,2>> row(n);
        for (int x=0;x<n;++x) {
            const auto ray=direction(seed.seed.world({double(x),double(y)}));
            row[x]={seed.pixel(source,ray),candidate.pixel(source,ray)};
        }
        return row;
    };
    const auto area=[](const auto &p) {
        const cv::Point2d u{p[1]->x-p[0]->x,p[1]->y-p[0]->y},v{p[2]->x-p[0]->x,p[2]->y-p[0]->y};
        return u.cross(v);
    };
    auto top=measure(0);
    for (int y=1;y<n;++y) {
        auto bottom=measure(y);
        for (int x=1;x<n;++x) {
            const std::array a{top[x-1][0],top[x][0],bottom[x-1][0]};
            const std::array b{top[x-1][1],top[x][1],bottom[x-1][1]};
            bool changed=false,full=true;
            for (std::size_t k=0;k<a.size();++k) {
                changed|=bool(a[k])!=bool(b[k]) || (a[k] && b[k] && std::hypot(a[k]->x-b[k]->x,a[k]->y-b[k]->y)>1e-7);
                full&=a[k].has_value() && b[k].has_value();
            }
            if (!changed)
                continue;
            ++evidence.changed;
            if (!full) {
                ++evidence.unmeasured;
                continue;
            }
            ++evidence.checked;
            const auto old=area(a),now=area(b);
            evidence.folds+=!std::isfinite(now) || now*old<=0.;
            if (old!=0.)
                evidence.minimum_area=std::min(evidence.minimum_area,now/old);
        }
        top=std::move(bottom);
    }
    return evidence;
}

struct LineDirections {
    cv::Mat seed,following;
};
LineDirections measure_line_directions(const RecoveryMap &map,const ObservedFloorPlane &following,const RgbImage &owners) {
    const auto project=[&](std::size_t f) {
        SphericalView view{RgbImage{n,n,std::vector<std::uint8_t>(3*n*n)},std::vector<double>(n*n),{},{}};
        const auto table=linear_table();
        const auto &source=map.sources[f];
        for (std::size_t i=0;i<view.coverage.size();++i) {
            const auto ray=direction(map.seed.world({double(i%n),double(i/n)}));
            const auto p=map.nominal(f,ray);
            if (!supported(source,p))
                continue;
            const auto colour=encode(native_rgb(source.rgb,*p,table));
            std::copy(colour.begin(),colour.end(),view.rgb.pixels.begin()+3*i);
            view.coverage[i]=1.;
        }
        return view;
    };
    const auto owner_at=[&](Direction3d r) {
        const auto p=equirectangular_coordinate(r,owners.width,owners.height);
        const auto w=int(owners.width),h=int(owners.height);
        const auto i=std::size_t(std::clamp(cvRound(p.y),0,h-1))*w+(cvRound(p.x)+w)%w;
        return owners.pixels[3*i+1];
    };
    const auto &chain=map.chain;
    const auto fixed=project(chain.fixed),moving=project(chain.moving),last=project(chain.continuation);
    cv::Mat warp(n,n,CV_32FC2);
    cv::Mat labels(n,n,CV_8UC1);
    for (int y=0;y<n;++y) for (int x=0;x<n;++x) {
        const cv::Point2d q{double(x),double(y)};
        const auto p=map.seed.adjusted(q);
        warp.at<cv::Vec2f>(y,x)={float(p.x),float(p.y)};
        labels.at<std::uint8_t>(y,x)=owner_at(direction(map.seed.world(q)));
    }
    auto before=photo_gray(fixed),after=photo_gray(moving);
    cv::remap(after,after,warp,{},cv::INTER_LINEAR);
    const auto coverage_a=observed(fixed);
    auto coverage_b=observed(moving);
    cv::erode(coverage_b,coverage_b,cv::getStructuringElement(cv::MORPH_RECT,{3,3}),{},1,cv::BORDER_CONSTANT,{0});
    cv::remap(coverage_b,coverage_b,warp,{},cv::INTER_NEAREST);
    const auto fixed_lines=floor_segments(before),moving_lines=floor_segments(after);
    const auto continuations=verified_continuations(following,last,moving,labels,chain.moving,chain.continuation);
    LineDirections result{cv::Mat(n,n,CV_16UC3,cv::Scalar(0,0,0)),cv::Mat(n,n,CV_16UC3,cv::Scalar(0,0,0))};
    const int core=int(NativeImageGeometryConfig{}.maximum_p95_drift)+int(floor_line_margin)/2;
    for (const auto &line:continuations)
        stamp_direction(result.following,line.segment,line.positions,core);
    const cv::Rect bounds(0,0,n,n);
    for (const auto &line:fixed_lines) {
        std::size_t a=0,b=0;
        std::vector<cv::Point> points;
        for (int i=0;i<=int(line.length);++i) {
            const auto v=line.start+line.axis*i;
            const cv::Point p(v);
            if (!bounds.contains(p) || !coverage_a.at<std::uint8_t>(p) || !coverage_b.at<std::uint8_t>(p))
                continue;
            const auto owner=labels.at<std::uint8_t>(p);
            a+=owner==chain.fixed+1;
            b+=owner==chain.moving+1;
            if (owner==chain.moving+1 && std::ranges::any_of(moving_lines,[&](const auto &s){return supports(s,line,v);}))
                points.push_back(p);
        }
        if (a && b && points.size()>=std::size_t(floor_line_margin) &&
            std::ranges::none_of(continuations,[&](const auto &other){return connected_line(line,other.segment);}))
            stamp_direction(result.seed,line,points,core);
    }
    return result;
}

struct FloorTraining {
    std::size_t left,right;
    Point2d a,b,prediction;
};
LocalDeformation fit_recovery_field(std::span<const FloorTraining> training,const CameraSet &cameras,
                                    const FloorSeamChain &chain) {
    const auto a=chain.moving,b=chain.continuation;
    const auto pair=std::minmax(a,b);
    const auto transfer=original_transfer(cameras,a,b);
    const auto &camera=*cameras[b];
    const std::array<CoupledDeformationFrame,2> frames{{
        {camera.width,camera.height,identity_homography,{},true},{camera.width,camera.height,identity_homography,{},false}
    }};
    std::vector<CoupledDeformationObservation> observations;
    for (const auto &sample:training) {
        if (sample.left!=pair.first || sample.right!=pair.second)
            continue;
        const auto predicted=transfer(a==pair.first?sample.a:sample.b);
        require(predicted.has_value(),"Floor field training position is outside the source lens");
        observations.push_back({0,1,*predicted,a==pair.first?sample.b:sample.a});
    }
    CoupledDeformationConfig settings;
    settings.huber_native_threshold=GeometryConfig{}.inlier_threshold;
    settings.fitting_error=CoupledFittingError::geometric_reprojection;
    const auto fitted=refine_coupled_deformations(frames,observations,0,settings);
    require(fitted.available && fitted.proposed[1].has_value(),"Floor chain has no independently replayable source field");
    return *fitted.proposed[1];
}

struct Query {
    std::size_t from,to;
    Point2d p;
    bool prior,independent;
};
using TrainingFootprints=std::vector<std::vector<Point2d>>;
NativeTrial measure_floor_window(const RecoveryMap &map,const CameraSet &frozen,const Query &query,
                                const TrainingFootprints &training,const std::array<double,256> &linear) {
    const auto forward=map.transfer(query.from,query.to);
    const auto projected=forward(query.p);
    if (query.independent && projected && std::ranges::any_of(training[query.to],[&](Point2d q) {
        return std::max(std::abs(projected->x-q.x),std::abs(projected->y-q.y))<=disjoint_crop_centres;
    }))
        return {.status="overlaps_training_footprint"};
    const auto reference=original_transfer(frozen,query.from,query.to);
    return audit_patch(map.sources[query.from].rgb,map.sources[query.to].rgb,query.p,forward,
                       map.transfer(query.to,query.from),linear,patch_config(),&reference);
}

void bind_prior_window(const RecoveryMap &map,const Query &query,const std::array<double,256> &linear,
                       BoundWindows &locks) {
    const auto a=map.chain.moving,b=map.chain.continuation;
    if (query.from==a && query.to==b) {
        locks.centres.push_back(query.p);
        return;
    }
    require(query.from==b && query.to==a,"Lost prior windows span more sources than the proposed floor chain");
    const auto forward=original_transfer(map.old,b,a);
    const auto reverse=original_transfer(map.old,a,b);
    const auto predicted=forward(query.p);
    const auto trial=audit_patch(map.sources[b].rgb,map.sources[a].rgb,query.p,forward,reverse,linear,patch_config());
    require(predicted && trial.pass && trial.matched,"Reversed prior window could not be rebound to the original JPEG");
    locks.centres.push_back(*predicted);
    locks.centres.push_back(*trial.matched);
}

FloorObservationFence continuation_fence(const RecoveryMap &map,const ObservedFloorPlane &plane,const RgbImage &owners,
                                         const BoundWindows &locks) {
    const auto edge=observed_floor_seam(plane,[&](Direction3d ray) {
        const auto p=equirectangular_coordinate(ray,owners.width,owners.height);
        const auto w=int(owners.width),h=int(owners.height);
        const auto i=std::size_t(std::clamp(cvRound(p.y),0,h-1))*w+(cvRound(p.x)+w)%w;
        return owners.pixels[3*i+1];
    },std::uint8_t(map.chain.fixed+1),std::uint8_t(map.chain.moving+1));
    return floor_observation_fence([&](cv::Point2d p) {
        if (edge.at<std::uint8_t>(int(p.y),int(p.x)))
            return false;
        const auto a=map.chain.moving,b=map.chain.continuation;
        const auto ray=direction(plane.world(p));
        const auto old=map.pixel(a,ray);
        if (old && locks.distance(*old)<=BoundWindows::radius)
            return false;
        const auto moved=direction(plane.world(plane.unweighted(p)));
        return supported(map.sources[b],map.nominal(b,ray)) && supported(map.sources[a],map.nominal(a,ray)) &&
               supported(map.sources[a],map.nominal(a,moved));
    });
}

struct GeometryReview {
    std::size_t retained_prior=0,lost_prior=0,retained_seed=0,lost_seed=0,accepted=0;
};
GeometryReview review_floor_windows(const RecoveryMap &candidate,const CameraSet &frozen,
                                    std::span<const Query> queries,const TrainingFootprints &training,
                                    std::span<const NativeTrial> before,const fs::path &out) {
    const auto table=linear_table();
    std::ofstream report(out/"original-windows.csv");
    report<<std::setprecision(17)<<"from,to,x,y,independent,prior_pass,seed_pass,candidate_pass,status,drift_px\n";
    GeometryReview review;
    for (std::size_t i=0;i<queries.size();++i) {
        const auto &q=queries[i];
        const auto now=measure_floor_window(candidate,frozen,q,training,table);
        review.retained_prior+=q.prior && now.pass;
        review.lost_prior+=q.prior && !now.pass;
        review.retained_seed+=before[i].pass && now.pass;
        review.lost_seed+=before[i].pass && !now.pass;
        review.accepted+=now.pass;
        report<<q.from<<','<<q.to<<','<<q.p.x<<','<<q.p.y<<','<<q.independent<<','<<q.prior<<','<<before[i].pass
              <<','<<now.pass<<','<<now.status<<','<<now.drift<<'\n';
    }
    finish(report);
    return review;
}

auto render_recovery(std::ostream &diagnostics,const RecoveryMap &map,const fs::path &seams,const fs::path &out) {
    const auto owner=read_rgb8(seams/"seam-source-map.png");
    const auto w=owner.width,h=owner.height,area=w*h;
    auto seam=load_seam(seams,map.sources.size(),int(w),int(h));
    RgbImage direct{w,h,std::vector<std::uint8_t>(3*area)},coverage=direct,warp_sources=direct;
    SeamSamples samples(area*map.sources.size());
    std::vector<std::uint8_t> labels(area,255);
    const auto table=linear_table();
    std::size_t rooted=0,base_difference=0;
    for (std::size_t f=0;f<map.sources.size();++f) {
        const auto &source=map.sources[f];
        require(seam.gains[f].has_value(),"Missing gain for original captured owner");
        const auto adjusted_colour=[&](Vector p) {
            for (std::size_t c=0;c<p.size();++c)
                p[c]*=(*seam.gains[f])[c];
            return encode(p);
        };
        for (std::size_t p=0;p<area;++p) {
            const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
            const auto centre=map.nominal(f,ray);
            const auto native=map.pixel(f,ray);
            const bool owns=owner.pixels[3*p+1]==f+1;
            if (!native) {
                require(!owns,"The reprojected owner has no acquired JPEG taps");
                continue;
            }
            const auto value=native_rgb(source.rgb,*native,table);
            samples.set(f*area+p,{value,1,-1.});
            if (!owns)
                continue;
            require(centre && seam.rgba.get()[4*p+3]==255,"Frozen owner loses direct capture");
            const auto old=adjusted_colour(native_rgb(source.rgb,*centre,table));
            for (std::size_t c=0;c<old.size();++c)
                base_difference=std::max(base_difference,std::size_t(std::abs(int(old[c])-int(seam.rgba.get()[4*p+c]))));
            auto colour=adjusted_colour(value);
            std::copy(colour.begin(),colour.end(),direct.pixels.begin()+3*p);
            std::copy(colour.begin(),colour.end(),seam.rgba.get()+4*p);
            std::fill_n(coverage.pixels.begin()+3*p,3,255);
            if (std::hypot(native->x-centre->x,native->y-centre->y)>1e-9)
                warp_sources.pixels[3*p+1]=std::uint8_t(f+1);
            labels[p]=std::uint8_t(f);
            ++rooted;
        }
    }
    require(rooted==area && base_difference<=1,"The full proposal does not reproduce 100% direct JPEG ownership");
    write_coverage_png(out/"primary.png",direct,coverage);
    const auto render=out/"render";
    render_full_multiband_view(render,out/"primary.png",seam,samples,w,h,false,false,true);
    const auto encoded=render/"transition-preview.png";
    auto colour=audit_colour_png(diagnostics, encoded,seam,samples,w,h,{},{},{},true);
    const auto restored=colour.safe ? 0 : restore_selected_details(encoded,seam,samples,w,h,{},{},{});
    if (restored)
        colour=audit_colour_png(diagnostics, encoded,seam,samples,w,h,{},{},{},true);
    std::ofstream audit(out/"colour.json");
    audit<<"{\"measured_edges\":"<<colour.measured_cross_edges<<",\"conflicts\":"<<colour.conflicts_after
         <<",\"unmeasured\":"<<colour.unmeasured_cross_edges.size()<<",\"worsened_internal\":"
         <<colour.worsened_internal_edges.size()<<",\"detail_restorations\":"<<restored<<"}\n";
    finish(audit);
    if (!colour.safe || colour.conflicts_after || !colour.unmeasured_cross_edges.empty() ||
        !colour.worsened_internal_edges.empty())
        return std::pair<std::size_t,std::vector<std::uint8_t>>{};
    int width=0,height=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load(encoded.string().c_str(),&width,&height,&channels,4),stbi_image_free);
    require(rgba && width==int(w) && height==int(h) && channels==4,"Missing encoded output from the recovered floor");
    for (std::size_t i=0;i<area;++i)
        require(rgba.get()[4*i+3]==255,"Recovered floor renderer lost opaque coverage");
    fs::rename(encoded,out/"panorama.png");
    write_rgb_png(out/"coverage.png",coverage);
    write_rgb_png(out/"source-map.png",owner);
    write_rgb_png(out/"reprojected-sources.png",warp_sources);
    return std::pair{colour.measured_cross_edges,std::move(labels)};
}
} // namespace floor_replay
#endif
