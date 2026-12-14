// Included inside panorama::fisheye_cli, next to the existing LensBundle
// objective. The primary evidence and its split are never regenerated.
namespace loop_guard {
namespace {
struct Evaluation {
    std::vector<std::size_t> inliers;
    bool supported = false;
};

Evaluation measure(const Pair& pair, std::span<const SeriesFitMatch> points,
                   std::span<const SeriesFrame> frames, const CameraBundle& fit) {
    const auto a=pair.from, b=pair.to;
    const auto rotation=product(transpose(fit.poses[b]),fit.poses[a]);
    const auto inverse=transpose(rotation);
    Evaluation result;
    std::vector<PointPair> held;
    for (auto id:pair.validation) {
        const auto& p=points[id].points;
        const auto error=detail::symmetric_fisheye_pair_error(rotation,inverse,p,fit.sensors[a],fit.sensors[b]);
        if (error<=acceptance.inlier_threshold) {
            result.inliers.push_back(id);
            held.push_back(p);
        }
    }
    result.supported=measure_fisheye_pair_support(held,pair.validation.size(),frames[a],frames[b]).accepted();
    return result;
}

// Aliases in either sensor or a chain through a third one must stay on the
// same side of the split. Old controls have priority over new observations.
bool separate(std::span<const SeriesFitMatch> all, std::size_t offset,
              std::span<const Pair> primary, std::span<Pair> extra) {
    const auto groups=detail::group_match_endpoints(all,3,200'000);
    if (!groups.completed) return false;
    const auto group=[&](auto i){return groups.endpoint_groups[groups.match_endpoints[i][0]];};
    std::vector<bool> trained(groups.count), held(groups.count);
    for (const auto& pair:primary) {
        for (auto i:pair.training) trained[group(i)]=true;
        for (auto i:pair.validation) held[group(i)]=true;
    }
    for (auto& pair:extra) {
        std::erase_if(pair.training,[&](auto i){return held[group(offset+i)];});
        std::erase_if(pair.validation,[&](auto i){return trained[group(offset+i)] || held[group(offset+i)];});
    }
    return true;
}
} // namespace

std::vector<MixedOpticsCamera> proposal(const std::filesystem::path& out,
        std::span<const SeriesFrame> frames, std::span<const SeriesFitMatch> original,
        std::span<const MixedOpticsCamera> current, const Matcher& match, nlohmann::json& audit) {
    const auto stop=[&](const char* reason) {
        audit["status"]=reason;
        return std::vector<MixedOpticsCamera>{};
    };
    if (frames.size()!=current.size() || frames.size()<3 || original.empty())
        return stop("insufficient_anchors");
    CameraBundle previous{};
    PoseSet start;
    const auto& first=current.front();
    previous.lenses.fill({first.focal,first.cubic,first.centre,first.projection});
    for (const auto& c:current) {
        if (!c.optical_to_reference || c.projection!=FisheyeProjection::equidistant || c.quintic!=0.)
            return stop("incompatible_model");
        previous.lenses[c.working.width>c.working.height]={c.focal,c.cubic,c.centre,c.projection};
        previous.poses.push_back(*c.optical_to_reference);
        previous.centres.push_back(c.centre);
        previous.sensors.push_back(c.sensor());
        start.push_back(c.optical_to_reference);
    }
    const auto primary=partition_matches(original).final_fit;
    std::vector<std::set<std::size_t>> neighbours(frames.size());
    std::vector<std::size_t> training;
    for (const auto& p:primary) {
        const auto r=product(transpose(previous.poses[p.to]),previous.poses[p.from]);
        const auto good=pair_witnesses(p,r,original,previous.sensors);
        if (!supported_group(p,good,original,frames)) continue;
        neighbours[p.from].insert(p.to);
        neighbours[p.to].insert(p.from);
        training.insert(training.end(),good.begin(),good.end());
    }
    if (training.empty()) return stop("no_anchor_training");
    std::vector<SeriesFitMatch> additional;
    std::vector<bool> sift;
    // Only missing sides of a triangle, not a quadratic scan of all JPEG pairs.
    std::set<std::pair<std::size_t,std::size_t>> pending;
    for (const auto& links:neighbours)
        for (auto a:links) for (auto b:links)
            if (a<b && !neighbours[a].contains(b)) pending.emplace(a,b);
    audit["candidate_pairs"]=pending.size();
    if (pending.empty()) return stop("no_open_cycle");
    for (auto [a,b]:pending) {
        for (const auto& m:match(a,b)) {
            additional.push_back(m.observation);
            sift.push_back(m.sift);
        }
    }
    audit["new_matches"]=additional.size();
    if (additional.empty()) return stop("no_matching_overlap");
    auto extra=partition_matches(additional).final_fit;
    std::vector<SeriesFitMatch> all(original.begin(),original.end());
    all.insert(all.end(),additional.begin(),additional.end());
    if (!separate(all,original.size(),primary,extra)) return stop("holdouts_not_separable");
    const auto anchors=training.size();
    std::vector<Pair> used;
    for (const auto& pair:extra) {
        if (pair.training.size()<acceptance.minimum_inliers ||
            pair.validation.size()<acceptance.minimum_inliers) continue;
        const auto local=fit_fisheye_pair_rotation(pair,frames,additional,previous.sensors);
        if (!local.rotation || !local.support.accepted()) continue;
        const auto good=pair_witnesses(pair,*local.rotation,additional,previous.sensors);
        std::vector<std::size_t> clean;
        for (auto j:good) if (sift[j]) clean.push_back(j);
        if (clean.size()<acceptance.minimum_inliers) continue;
        for (auto j:clean) training.push_back(j+original.size());
        used.push_back(pair);
    }
    audit["new_sift_trained"]=training.size()-anchors;
    if (used.empty()) return stop("no_independent_closing_points");
    // RootSIFT and DISK/LightGlue establish pair support; refine using only
    // the subpixel SIFT inliers plus the surviving primary anchors. Preserve
    // shared focal length and radial shape within each optical group.
    auto objective=cv::makePtr<LensBundle>(frames,all,training,previous.lenses,start,0,true,previous.centres);
    auto parameters=objective->start();
    const auto loss=[&]{return cv::norm(*objective->residual(parameters),cv::NORM_L2SQR);};
    const auto before=loss();
    const auto steps=cv::LMSolver::create(objective,100,1.e-7)->run(parameters);
    const auto result=objective->decode(parameters);
    audit["iterations"]=steps;
    if (steps<=0 || !result || !(loss()<before)) return stop("no_converged_improvement");
    bool added=false, lost=false;
    const auto compare=[&](const Pair& p,auto points,bool closing) {
        const auto a=measure(p,points,frames,previous);
        const auto b=measure(p,points,frames,*result);
        audit["pairs"].push_back({{"first",p.from},{"second",p.to},{"closure",closing},
            {"held",p.validation.size()},{"prior_inliers",a.inliers.size()},
            {"new_inliers",b.inliers.size()},{"previously_supported",a.supported},{"supported",b.supported}});
        if (closing && !a.supported && b.supported) added=true;
        if (closing && !b.supported) lost=true;
        if (a.supported && (!b.supported ||
            !std::ranges::includes(b.inliers,a.inliers))) lost=true;
    };
    for (const auto& pair:primary) compare(pair,original,false);
    for (const auto& pair:used) compare(pair,std::span<const SeriesFitMatch>(additional),true);
    audit["new_verified_edge"]=added;
    if (!added) return stop("no_verified_new_edge");
    if (lost) return stop("inconsistent_controls");
    fs::create_directory(out);
    auto verified=verify_bundle(out,*result,frames,original,primary,start,0);
    if (!std::ranges::all_of(verified.cameras,[](const auto& c){return c.optical_to_reference.has_value();}))
        return stop("lost_camera_support");
    return verified.cameras;
}
} // namespace loop_guard
