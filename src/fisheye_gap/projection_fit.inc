void write_render_poses(const fs::path& path,std::span<const MixedOpticsCamera> cameras) {
    std::ofstream selected(path);
    selected<<std::setprecision(17)
            <<"sensor,work_width,work_height,projection,focal,cubic_coefficient_per_rad2,"
              "shift_x,shift_y,located,r00,r01,r02,r10,r11,r12,r20,r21,r22\n";
    std::size_t id=0;
    for(const auto& camera:cameras) {
        selected<<id++<<','<<camera.working.width<<','<<camera.working.height
                <<(camera.projection==FisheyeProjection::equisolid?",equisolid,":",equidistant,")
                <<camera.focal<<','<<camera.cubic<<','<<camera.centre.x<<','<<camera.centre.y<<",1";
        for(const auto x:*camera.optical_to_reference)selected<<','<<x;
        selected<<'\n';
    }
    selected.close();
    if(!selected)throw std::runtime_error("Cannot save rendering poses");
}

// Compare a fixed equal-area projection against a failed or incomplete
// mixed fit. No JPEG, focal profile or direction external to this run.
std::vector<MixedOpticsCamera> recover_equal_area(const fs::path& out,
        std::span<const SeriesFrame> frames,std::span<const MixedOpticsCamera> base,
        std::span<const SeriesFitMatch> primary,std::span<const SeriesFitMatch> spatial) {
    using namespace projection_retry;
    fs::create_directories(out);
    const auto reject=[&](std::string_view reason){
        std::ofstream record(out/"refused.txt");
        record<<reason<<'\n';
        record.close();
        if(!record)throw std::runtime_error("Cannot record projection retry rejection");
        return std::vector<MixedOpticsCamera>{};
    };
    if(primary.empty()||spatial.empty()||base.size()!=frames.size())return reject("no_matching_support");
    const auto prior=partition_matches(primary);
    std::vector<SeriesFitMatch> reserved;
    for(const auto& pair:prior.final_fit) {
        if(!base[pair.from].optical_to_reference||!base[pair.to].optical_to_reference)continue;
        for(auto id:pair.validation)reserved.push_back(primary[id]);
    }
    auto joined=distinct_matches(primary,spatial);
    const auto distinct=joined.size();
    auto points=exclude_reserved(std::move(joined),reserved);
    if(points.empty())return reject("no_separate_training_observations");
    const auto split=partition_matches(points);
    std::vector<SeriesFitMatch> training;
    for(const auto& pair:split.final_fit)for(auto i:pair.training)training.push_back(points[i]);
    if(training.empty()||training.size()>4096)return reject("rotation_seed_unavailable");
    const auto seed=review_fisheye_rotations(frames,training);
    std::ofstream ledger(out/"training-split.csv");
    ledger<<std::setprecision(17)
          <<"native,spatial,distinct,prior_holdout,separate,training,seed,focal\n"
          <<primary.size()<<','<<spatial.size()<<','<<distinct<<','<<reserved.size()<<','
          <<points.size()<<','<<training.size()<<','
          <<(seed.projection==FisheyeProjection::equisolid?"equisolid":"other")<<','
          <<seed.focal_per_short_side<<'\n';
    ledger.close();
    if(!ledger)throw std::runtime_error("Cannot save projection evidence split");
    if(seed.projection!=FisheyeProjection::equisolid||!(seed.focal_per_short_side>0.))
        return reject("no_equal_area_seed");
    std::array<Lens,2> initial{};
    initial.fill({seed.focal_per_short_side,0.,{},seed.projection});
    auto proposed=fit_bundle(out/"fit",frames,points,split.final_fit,initial,false,true,true,
                             nullptr,FisheyeProjection::equisolid);
    if(!proposed.solver_converged)return reject("fit_not_converged");
    if(!std::ranges::all_of(proposed.cameras,[](const auto& c){return c.optical_to_reference.has_value();}))
        return reject("incomplete_heldout_graph");
    // Score both models at the original reserved positions. No average
    // over the new area can compensate for a lost supporting camera pair.
    const auto measure=[&](const auto& cameras,const Pair& p) {
        const auto& l=cameras[p.from];const auto& r=cameras[p.to];
        const auto a=l.sensor(),b=r.sensor();
        const auto rot=product(transpose(*r.optical_to_reference),*l.optical_to_reference);
        const auto inv=transpose(rot);
        std::vector<PointPair> held;
        double cost=0.;
        for(auto id:p.validation){
            const auto m=primary[id].points;
            const auto residual=detail::symmetric_fisheye_pair_error(rot,inv,m,a,b);
            if(residual<=acceptance.inlier_threshold)held.push_back(m);
            cost+=std::min(residual,acceptance.inlier_threshold);
        }
        const bool ok=measure_fisheye_pair_support(held,p.validation.size(),frames[p.from],frames[p.to]).accepted();
        return std::tuple(held.size(),ok,cost);
    };
    std::ofstream checks(out/"old-controls.csv");
    checks<<std::setprecision(17)<<"from,to,reserved,before,after,old_cost,new_cost,supported\n";
    bool lost=false,improved=false;
    for(const auto& p:prior.final_fit) {
        if(!base[p.from].optical_to_reference||!base[p.to].optical_to_reference)continue;
        const auto [b,verified,cost]=measure(base,p);
        if(!verified)continue;
        const auto [a,valid,trial]=measure(proposed.cameras,p);
        checks<<p.from<<','<<p.to<<','<<p.validation.size()<<','<<b<<','<<a<<','<<cost<<','<<trial<<','<<valid<<'\n';
        if(!valid||a<b||!(trial<=cost))lost=true;
        improved|=a>b||trial<cost;
    }
    checks.close();
    if(!checks)throw std::runtime_error("Cannot record protected controls");
    RotationMatrix sum=RotationMatrix::zeros();
    std::size_t anchors=0;
    for(std::size_t i=0;i<base.size();++i) {
        if(!base[i].optical_to_reference)continue;
        ++anchors;
        sum+=RotationMatrix(base[i].optical_to_reference->data())*
             RotationMatrix(proposed.cameras[i].optical_to_reference->data()).t();
    }
    if(anchors>=2) {
        if(lost||!improved)return reject("prior_checks_not_improved");
        const cv::SVD svd(cv::Mat(sum),cv::SVD::FULL_UV);
        if(svd.w.at<double>(2)<1.e-8)return reject("ambiguous_orientation");
        const RotationMatrix u(svd.u.ptr<double>()),vt(svd.vt.ptr<double>());
        auto parity=RotationMatrix::eye();
        if(cv::determinant(u*vt)<0.)parity(2,2)=-1.;
        const auto gauge=u*parity*vt;
        for(auto& c:proposed.cameras)
            c.optical_to_reference=pose_array(gauge*RotationMatrix(c.optical_to_reference->data()));
    }
    write_render_poses(out/"render-cameras.csv",proposed.cameras);
    return std::move(proposed.cameras);
}
