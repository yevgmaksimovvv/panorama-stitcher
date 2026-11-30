// Included by fisheye_review.cpp after the original calibration helpers.
Homography interpolate_bearing_pose(const Homography &a,const Homography &b,double t) {
    if (t==1 || a==b)
        return b;
    const auto column=[&](std::size_t j) {
        return std::array{std::lerp(a[j],b[j],t),std::lerp(a[j+3],b[j+3],t),std::lerp(a[j+6],b[j+6],t)};
    };
    auto x=column(0),y=column(1);
    const auto normalize=[](auto &v) {
        const auto norm=std::hypot(v[0],v[1],v[2]);
        if (norm<1e-10)
            return false;
        for (auto &u:v)
            u/=norm;
        return true;
    };
    if (!normalize(x))
        return a;
    const auto projection=x[0]*y[0]+x[1]*y[1]+x[2]*y[2];
    for (std::size_t k=0;k<3;++k)
        y[k]-=projection*x[k];
    if (!normalize(y))
        return a;
    const std::array z{x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]};
    return {x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2]};
}

std::optional<OriginalCalibrationReview> review_bearing_profile(const fs::path &root,
        std::span<const BoundPhoto> input,const FisheyeRotationReview &working,std::span<const SeriesFitMatch> claims,
        std::span<const std::optional<SeriesFitMatch>> observed,const OriginalCalibrationReview &prior,
        const std::array<double,256> &table,std::size_t width,
        std::optional<FisheyeOriginalRig> *full_proposal=nullptr) {
    const auto out=root/"bearing-profile";
    fs::create_directories(out);
    const auto refuse=[&](const char *reason)->std::optional<OriginalCalibrationReview> {
        std::ofstream decision(out/"selection.json");
        decision<<"{\"status\":\""<<reason<<"\",\"selected_for_aperture_and_plane_diagnostics\":false}\n";
        finish(decision);
        return {};
    };
    const auto &baseline=prior.rig;
    if (input.size()>default_fisheye_source_limit)
        return refuse("joint_camera_parameter_budget_exceeded");
    if (baseline.lens!=FisheyeProjection::equidistant || baseline.radial_profile || baseline.outer_radial_bend ||
        std::ranges::any_of(baseline.poses,[](const auto &pose){return !pose;}))
        return refuse("unsupported_seed");

    std::vector<RgbImage> originals;
    std::vector<FisheyeImageGrid> grids;
    std::vector<FisheyeAcquiredAperture> apertures;
    double angle=0.;
    std::size_t original_pixels=0;
    for (const auto &photo:input) {
        const auto pixels=checked_area(photo.original.width,photo.original.height);
        if (pixels>maximum_original_series_pixels-original_pixels)
            return refuse("native_rgb_budget_exceeded");
        original_pixels+=pixels;
        auto original=read_bound(photo);
        if (!measure_fisheye_aperture(original).rectangular_corners)
            return refuse("rectangular_optical_support_unconfirmed");
        grids.push_back({photo.work,photo.original});
        apertures.push_back({photo.original.width,photo.original.height,{}});
        const auto sensor=baseline.sensor(photo.original);
        for (double x:{0.,double(photo.original.width-1)})
            for (double y:{0.,double(photo.original.height-1)}) {
                const auto ray=sensor.direction({x,y});
                if (!ray)
                    return refuse("unobservable_seed_corner");
                angle=std::max(angle,std::atan2(std::hypot(ray->x,ray->y),ray->z));
            }
        originals.push_back(std::move(original));
    }
    angle=std::min(angle+std::numbers::pi/1024,std::numbers::pi-1e-6);
    auto seed=baseline;
    seed.radial_bend=0.;
    seed.radial_profile=FisheyeRadialProfile{angle,{baseline.focal*angle,0.,
        baseline.focal*baseline.radial_bend*angle*angle*angle/(std::numbers::pi*std::numbers::pi),0.}};

    OriginalWindows windows(input.size());
    std::vector<SeriesFitMatch> training;
    std::vector<std::size_t> heldout;
    std::ofstream fitted(out/"profile-training.csv");
    fitted<<std::setprecision(17)<<"source,target,ax,ay,bx,by,seed_x,seed_y\n";
    for (std::size_t i=0;i<observed.size();++i) {
        if (!observed[i])
            continue;
        const auto &m=*observed[i];
        if (working.claims[i].held_out) {
            heldout.push_back(i);
            continue;
        }
        const auto hypothesis=project(input[m.target].to_original,claims[i].points.right);
        if (!hypothesis)
            continue;
        training.push_back(m);
        windows[m.source].push_back(m.points.left);
        windows[m.target].push_back(m.points.right);
        windows[m.target].push_back(*hypothesis);
        fitted<<m.source<<','<<m.target<<','<<m.points.left.x<<','<<m.points.left.y<<','
              <<m.points.right.x<<','<<m.points.right.y<<','<<hypothesis->x<<','<<hypothesis->y<<'\n';
    }
    finish(fitted);
    if (training.size()>4096)
        return refuse("original_training_budget_exceeded");
    if (heldout.size()<GeometryConfig{}.minimum_inliers)
        return refuse("insufficient_protected_anchors");
    const auto fit=refine_fisheye_originals(grids,seed,training,FisheyeCentrePolicy::shared,
                                           FisheyeRadialPolicy::bearing_cubic);
    if (!fit.steps)
        return refuse(fit.status.data());
    if (full_proposal) {
        *full_proposal=fit.rig;
        if (!fs::create_directory(out/"prior-optics"))
            throw std::runtime_error("Cannot preserve the prior optical model");
        for (const auto *name:{"poses.csv","sources.csv","metrics.json","original-rgb.csv"})
            fs::copy_file(prior.ledger/name,out/"prior-optics"/name);
    }

    struct Witness { std::size_t source,target; Point2d point; bool prior; };
    std::vector<Witness> witnesses;
    const auto baseline_sensors=original_sensors(input,baseline);
    // Select locations using one source at a time, outside the complete native
    // training footprints. Match neither the seed nor a proposal during detection.
    for (std::size_t a=0;a<input.size();++a) {
        auto config=patch_config();
        config.query_placement=NativeQueryPlacement::source_harris_positive;
        const auto queries=panorama::detail::native_harris_queries(originals[a],config,
            [&](Point2d p){return !conflicts_at(p,windows[a]);});
        for (std::size_t b=0;b<input.size();++b) {
            if (a==b)
                continue;
            const auto maps=original_maps(input,baseline_sensors,baseline,a,b);
            for (const auto &p:queries) {
                if (!p)
                    continue;
                const auto q=maps[0](*p);
                if (!q || !apertures[b].contains_interpolation_taps(*q) || conflicts_at(*q,windows[b]))
                    continue;
                const auto measured=audit_patch(originals[a],originals[b],*p,maps[0],maps[1],table,patch_config());
                witnesses.push_back({a,b,*p,measured.pass});
            }
        }
    }
    if (full_proposal) {
        // Recovery can still use the rejected full model to propose a
        // local repair. Keep the prior model's verified windows available.
        std::ofstream baseline_windows(out/"baseline-independent.csv");
        baseline_windows<<std::setprecision(17)<<"source,target,x,y,prior_pass,pass\n";
        for (const auto &window:witnesses)
            baseline_windows<<window.source<<','<<window.target<<','<<window.point.x<<','<<window.point.y
                           <<','<<window.prior<<','<<window.prior<<'\n';
        finish(baseline_windows);
    }
    const auto percentile=[](std::vector<double> errors) {
        const auto k=(errors.size()-1)*95/100;
        std::nth_element(errors.begin(),errors.begin()+k,errors.end());
        return errors[k];
    };
    std::vector<double> old_errors;
    for (const auto id:heldout)
        old_errors.push_back(fisheye_original_error(grids,baseline,*observed[id]));
    std::vector<double> comparable_old_errors;
    std::ranges::copy_if(old_errors,std::back_inserter(comparable_old_errors),
                        [](double error){return std::isfinite(error);});
    if (comparable_old_errors.size()<GeometryConfig{}.minimum_inliers)
        return refuse("insufficient_measurable_protected_anchors");
    // Compare the same ray population. A ray unavailable in the prior rig is
    // neither evidence of a regression nor a substitute for an existing ray.
    const auto old_p95=percentile(comparable_old_errors);
    const auto coverage=[&](const FisheyeOriginalRig &rig,std::span<const FisheyeSensor> sensors) {
        std::vector<bool> mask(width*(width/2));
        for (std::size_t i=0;i<mask.size();++i) {
            const auto ray=equirectangular_direction({double(i%width),double(i/width)},width,width/2);
            for (std::size_t f=0;f<input.size();++f) {
                const auto p=sensors[f].coordinate(rotate(transpose(*rig.poses[f]),ray));
                const auto q=p ? project(input[f].to_original,*p) : std::nullopt;
                if (q && apertures[f].contains_interpolation_taps(*q)) {
                    mask[i]=true;
                    break;
                }
            }
        }
        return mask;
    };
    std::optional<std::vector<bool>> baseline_coverage;
    std::ofstream attempts(out/"attempts.csv");
    attempts<<"fraction,lost_anchors,lost_original_rgb,independent_lost,independent_gained,coverage_lost,coverage_gained,adopted,previously_unmeasurable_anchors,newly_measurable_anchors\n";
    // Backtrack a single training-only proposal. Each retest uses the same
    // acquisition rules, fixed native footprint and independent source windows.
    for (std::size_t step=0;step<SeriesRefinementConfig{}.maximum_damping_trials;++step) {
        const auto t=std::ldexp(1.,-int(step));
        auto candidate=fit.rig;
        for (std::size_t j=0;j<4;++j)
            candidate.radial_profile->coefficients[j]=std::lerp(seed.radial_profile->coefficients[j],
                                                               fit.rig.radial_profile->coefficients[j],t);
        candidate.centre_shift_per_short_side={std::lerp(baseline.centre_shift_per_short_side.x,
            fit.rig.centre_shift_per_short_side.x,t),std::lerp(baseline.centre_shift_per_short_side.y,
            fit.rig.centre_shift_per_short_side.y,t)};
        for (std::size_t f=0;f<input.size();++f)
            candidate.poses[f]=interpolate_bearing_pose(*baseline.poses[f],*fit.rig.poses[f],t);
        std::vector<double> errors,comparable_errors;
        std::size_t newly_measurable=0;
        std::size_t anchor_loss=0,rgb_loss=0,independent_loss=0,independent_gain=0,covered_loss=0,covered_gain=0;
        for (std::size_t i=0;i<heldout.size();++i) {
            const auto error=fisheye_original_error(grids,candidate,*observed[heldout[i]]);
            errors.push_back(error);
            if (std::isfinite(old_errors[i])) {
                comparable_errors.push_back(error);
                anchor_loss+=!std::isfinite(error) || (old_errors[i]<=2. && error>2.);
            } else {
                newly_measurable+=std::isfinite(error);
            }
        }
        const auto sensors=original_sensors(input,candidate);
        std::vector<NativeTrial> trials(claims.size());
        std::vector<bool> independent_after(witnesses.size());
        for (std::size_t a=0;a<input.size();++a)
            for (std::size_t b=0;b<input.size();++b) {
                if (a==b)
                    continue;
                const auto maps=original_maps(input,sensors,candidate,a,b);
                const auto frozen=original_maps(input,baseline_sensors,baseline,a,b);
                for (std::size_t i=0;i<claims.size();++i) {
                    if (claims[i].source!=a || claims[i].target!=b || !working.claims[i].held_out)
                        continue;
                    const auto p=*project(input[a].to_original,claims[i].points.left);
                    trials[i]=audit_patch(originals[a],originals[b],p,maps[0],maps[1],table,patch_config(),&frozen[0]);
                    rgb_loss+=prior.trials[i].pass && !trials[i].pass;
                }
                for (std::size_t i=0;i<witnesses.size();++i) {
                    const auto &window=witnesses[i];
                    if (window.source!=a || window.target!=b)
                        continue;
                    const auto q=maps[0](window.point);
                    const bool after=q && apertures[b].contains_interpolation_taps(*q) && !conflicts_at(*q,windows[b]) &&
                        audit_patch(originals[a],originals[b],window.point,maps[0],maps[1],table,patch_config(),&frozen[0]).pass;
                    independent_after[i]=after;
                    independent_loss+=window.prior && !after;
                    independent_gain+=!window.prior && after;
                }
            }
        const auto p95=percentile(comparable_errors);
        if (full_proposal && step==0) {
            std::ofstream record(out/"full-proposal-windows.csv");
            record<<std::setprecision(17)<<"source,target,x,y,prior_pass,pass\n";
            for (std::size_t i=0;i<witnesses.size();++i) {
                const auto &w=witnesses[i];
                record<<w.source<<','<<w.target<<','<<w.point.x<<','<<w.point.y<<','<<w.prior<<','<<independent_after[i]<<'\n';
            }
            finish(record);
        }
        const bool geometry_ok=!anchor_loss && !rgb_loss && !independent_loss && independent_gain && p95<=old_p95;
        if (geometry_ok) {
            if (!baseline_coverage)
                baseline_coverage=coverage(baseline,baseline_sensors);
            const auto next=coverage(candidate,sensors);
            for (std::size_t p=0;p<next.size();++p) {
                covered_loss+=(*baseline_coverage)[p] && !next[p];
                covered_gain+=!(*baseline_coverage)[p] && next[p];
            }
        }
        const bool adopted=geometry_ok && !covered_loss && covered_gain;
        attempts<<t<<','<<anchor_loss<<','<<rgb_loss<<','<<independent_loss<<','<<independent_gain<<','
                <<covered_loss<<','<<covered_gain<<','<<adopted<<','
                <<old_errors.size()-comparable_old_errors.size()<<','<<newly_measurable<<'\n';
        if (!adopted)
            continue;
        finish(attempts);
        copy_native_reference(root,out,prior.ledger);
        const auto path=out/"refit";
        fs::create_directory(path);
        std::ofstream anchors(path/"fixed-original-anchors.csv"),rgb(path/"original-rgb.csv"),
            poses(path/"poses.csv"),metrics(path/"metrics.json"),report(out/"selection.json"),independent(out/"independent.csv");
        anchors<<std::setprecision(17)<<"claim,source,target,before_px,after_px\n";
        for (std::size_t i=0;i<heldout.size();++i) {
            const auto id=heldout[i];
            const auto &m=*observed[id];
            const auto before=std::isfinite(old_errors[i]) ? old_errors[i] : -1.;
            const auto after=std::isfinite(errors[i]) ? errors[i] : -1.;
            anchors<<id<<','<<m.source<<','<<m.target<<','<<before<<','<<after<<'\n';
        }
        rgb<<std::setprecision(17)<<trial_header;
        // Keep the pair-major ordering used by every original-rgb ledger.
        for (const auto &pair:working.pairs)
            for (std::size_t i=0;i<claims.size();++i) {
                const auto &m=claims[i];
                if (m.source==pair.first && m.target==pair.second && working.claims[i].held_out)
                    write_trial(rgb,m.source,m.target,i,*project(input[m.source].to_original,m.points.left),trials[i]);
            }
        independent<<std::setprecision(17)<<"source,target,x,y,prior_pass,pass\n";
        for (std::size_t i=0;i<witnesses.size();++i) {
            const auto &w=witnesses[i];
            independent<<w.source<<','<<w.target<<','<<w.point.x<<','<<w.point.y<<','<<w.prior<<','<<independent_after[i]<<'\n';
        }
        fs::copy_file(out/"sources.csv",path/"sources.csv");
        fs::copy_file(out/"claims.csv",path/"claims.csv");
        write_poses(poses,candidate.poses);
        metrics<<std::setprecision(17)<<"{\"projection\":\"equidistant\",\"focal_per_short_side\":"<<candidate.focal
               <<",\"optical_shift_x_per_short_side\":"<<candidate.centre_shift_per_short_side.x
               <<",\"optical_shift_y_per_short_side\":"<<candidate.centre_shift_per_short_side.y
               <<",\"joint_radial_profile\":true,\"bearing_profile\":true,\"radial_profile\":["<<angle;
        for (const auto coefficient:candidate.radial_profile->coefficients)
            metrics<<','<<coefficient;
        metrics<<"],\"panorama_permitted\":false}\n";
        report<<std::setprecision(17)<<"{\"status\":\"adopted\",\"training\":"<<training.size()
              <<",\"fraction\":"<<t<<",\"independent_windows\":"<<witnesses.size()
              <<",\"independent_gained\":"<<independent_gain<<",\"coverage_gained\":"<<covered_gain
              <<",\"selected_for_aperture_and_plane_diagnostics\":true}\n";
        for (auto *stream:{&anchors,&rgb,&poses,&metrics,&report,&independent})
            finish(*stream);
        return OriginalCalibrationReview{std::move(candidate),std::move(trials),true,path};
    }
    finish(attempts);
    return refuse("no_nonregressing_step");
}
