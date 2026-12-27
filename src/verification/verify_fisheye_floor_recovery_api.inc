std::optional<panorama::fisheye_cli::FloorRecoveryResult> panorama::fisheye_cli::recover_floor_seams(
        std::ostream &diagnostics,std::span<const fs::path> originals,const fs::path &proposal,const fs::path &prior,
        std::span<const FloorSeamChain> chains,const fs::path &output,FloorDuplicateReview review_duplicates) {
#ifndef PANORAMA_HAVE_OPENCV_BLENDING
    (void)diagnostics;
    (void)originals;
    (void)proposal;
    (void)prior;
    (void)chains;
    (void)output;
    (void)review_duplicates;
    return {};
#else
    using namespace floor_replay;
    if (chains.empty())
        return {};
    const auto profile=proposal.parent_path();
    const auto aperture_dir=proposal/"aperture";
    const auto seams=aperture_dir/"seams";
    const auto owners=read_rgb8(seams/"seam-source-map.png");
    require(owners.height && owners.width==2*owners.height,"Floor recovery needs an equirectangular candidate");
    for (std::size_t p=0;p<owners.width*owners.height;++p)
        if (!owners.pixels[3*p+1])
            return {};
    const auto full=read_duplicate_audit_cameras(proposal),old=read_duplicate_audit_cameras(prior),
               frozen=read_duplicate_audit_cameras(profile/"prior-optics");
    require(full.size()==originals.size() && old.size()==full.size() && frozen.size()==full.size(),"Floor replay camera inventory disagrees with the original JPEGs");
    const auto aperture=load_aperture(aperture_dir,full.size(),int(owners.width),int(owners.height));
    std::vector<Source> photos;
    for (std::size_t i=0;i<full.size();++i) {
        require(full[i] && old[i] && frozen[i],"The candidate or prior calibration has an unlocated source");
        const auto &camera=*full[i];
        auto rgb=read_rgb8(originals[i],maximum_resampling_source_pixels);
        const auto fingerprint=rgb8_fingerprint(rgb,maximum_resampling_source_pixels);
        require(camera.width==rgb.width && camera.height==rgb.height && camera.fingerprint==fingerprint &&
                old[i]->fingerprint==fingerprint && frozen[i]->fingerprint==fingerprint,
                "Floor recovery input RGB changed between camera models");
        const auto optical=verify_optical_rim(aperture,i,rgb,originals[i],true);
        require(optical && optical->rectangle,"Floor recovery requires a verified rectangular source");
        photos.push_back({std::move(rgb)});
    }
    std::vector<FloorTraining> training;
    TrainingFootprints used(full.size());
    for (const auto &row:csv(profile/"profile-training.csv",8)) {
        const FloorTraining sample{index(row[0]),index(row[1]),{number(row[2]),number(row[3])},
                                   {number(row[4]),number(row[5])},{number(row[6]),number(row[7])}};
        used.at(sample.left).push_back(sample.a);
        used.at(sample.right).push_back(sample.b);
        used.at(sample.right).push_back(sample.prediction);
        training.push_back(sample);
    }
    std::vector<Query> queries;
    std::map<std::tuple<std::size_t,std::size_t,double,double>,bool> independent;
    for (const auto *name:{"baseline-independent.csv","independent.csv"}) {
        const auto record=profile/name;
        if (!fs::is_regular_file(record))
            continue;
        for (const auto &row:csv(record,6))
            independent[{index(row[0]),index(row[1]),number(row[2]),number(row[3])}]|=row[5]=="1";
    }
    for (const auto &[key,pass]:independent) {
        const auto [from,to,x,y]=key;
        queries.push_back({from,to,{x,y},pass,true});
    }
    for (const auto &row:csv(prior/"original-rgb.csv",9))
        queries.push_back({index(row[0]),index(row[1]),{number(row[3]),number(row[4])},row[7]=="1",false});
    require(!queries.empty() && std::ranges::all_of(queries,[&](const Query &q) {
        return q.from<photos.size() && q.to<photos.size() && q.from!=q.to;
    }),"Missing independently replayable floor queries");
    if (!std::ranges::any_of(queries,[](const auto &q){return q.prior;}))
        return {};
    const auto table=linear_table();
    require(fs::create_directory(output),"Use a new floor recovery output");
    std::ofstream attempts(output/"attempts.csv");
    attempts<<"rank,fixed,moving,continuation,status,changed_cells,verified_cells,missing_cells,folds,"
              "retained_prior,lost_prior,retained_seed,lost_seed,total_verified,seam_edges,duplicates\n";
    const auto limit=std::min(chains.size(),GeometryConfig{}.stability_trials);
    for (std::size_t i=0;i<limit;++i) {
        const auto &chain=chains[i];
        const auto &a=chain.moving;
        const auto attempt=output/("trial-"+std::to_string(i+1));
        require(fs::create_directory(attempt),"Floor renderer candidate already exists");
        attempts<<i+1<<','<<chain.fixed<<','<<a<<','<<chain.continuation<<',';
        FloorCellCheck cells;
        GeometryReview control;
        std::size_t seams_checked=0,duplicates=0;
        std::string_view status="unavailable_candidate";
        std::optional<FloorRecoveryResult> result;
        try {
            require(chain.fixed<photos.size() && a<photos.size() && chain.continuation<photos.size() &&
                    a!=chain.fixed && a!=chain.continuation && chain.fixed!=chain.continuation,
                    "Floor trial has invalid camera roles");
            const auto field=fit_recovery_field(training,full,chain);
            const auto seed=load_observed_floor_plane(chain.seed_plane);
            const auto next=load_observed_floor_plane(chain.continuation_plane);
            require(seed.normal==next.normal && seed.right==next.right && seed.down==next.down && seed.scale==next.scale,
                    "Floor trial joins different tangent charts");
            const auto continuation=inverse_observed_floor(next);
            const RecoveryMap starting{photos,full,old,chain,field,seed};
            std::vector<NativeTrial> before;
            BoundWindows seed_locks,prior_locks;
            for (const auto &q:queries) {
                const auto measured=measure_floor_window(starting,frozen,q,used,table);
                before.push_back(measured);
                if (q.prior && !measured.pass)
                    bind_prior_window(starting,q,table,prior_locks);
                if (!measured.pass)
                    continue;
                if (q.from==a)
                    seed_locks.centres.push_back(q.p);
                if (q.to==a) {
                    const auto p=starting.transfer(q.from,q.to)(q.p);
                    if (p) seed_locks.centres.push_back(*p);
                    if (measured.matched) seed_locks.centres.push_back(*measured.matched);
                }
            }
            const auto lines=measure_line_directions(starting,next,owners);
            const auto fence=continuation_fence(starting,continuation,owners,seed_locks);
            auto candidate=starting;
            candidate.following=&continuation;
            candidate.fence=&fence;
            candidate.line_direction=&lines.seed;
            candidate.continuation_direction=&lines.following;
            candidate.prior_windows=&prior_locks;
            cells=check_cells(starting,candidate);
            status="unverified_or_folded_floor_cells";
            if (cells.changed && !cells.unmeasured && !cells.folds) {
                control=review_floor_windows(candidate,frozen,queries,used,before,attempt);
                status="lost_original_windows";
                if (!control.lost_prior && !control.lost_seed) {
                    auto [edges,labels]=render_recovery(diagnostics,candidate,seams,attempt);
                    seams_checked=edges;
                    status="encoded_colour_seams_unverified";
                    if (edges) {
                        const auto w=owners.width,h=owners.height;
                        int rw=0,rh=0,native_channels=0;
                        const auto file=attempt/"panorama.png";
                        const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> bytes(
                            stbi_load(file.string().c_str(),&rw,&rh,&native_channels,4),stbi_image_free);
                        require(bytes && rw==int(w) && rh==int(h),"Encoded floor sphere changed dimensions");
                        const auto duplicate=review_duplicates({bytes.get(),4*w*h},w,h,labels,originals,full,attempt);
                        duplicates=duplicate.witnesses;
                        std::ofstream checked(attempt/"duplicate-audit.json");
                        checked<<"{\"charts\":"<<duplicate.charts<<",\"charts_with_originals\":"<<duplicate.charts_with_sources
                               <<",\"displaced_candidates\":"<<duplicate.tested_pairs<<",\"duplicates\":"<<duplicates<<"}\n";
                        finish(checked);
                        status="visible_duplicate_or_insufficient_audit";
                        if (duplicate.charts && duplicate.charts_with_sources==duplicate.charts && !duplicates) {
                            status="verified_full_reprojection";
                            result=FloorRecoveryResult{file,edges,duplicate.charts};
                        }
                    }
                }
            }
        } catch (const std::exception &e) {
            std::ofstream refused(attempt/"failure.txt");
            refused<<e.what()<<'\n';
            finish(refused);
        }
        attempts<<status<<','<<cells.changed<<','<<cells.checked<<','<<cells.unmeasured<<','<<cells.folds<<','
                <<control.retained_prior<<','<<control.lost_prior<<','<<control.retained_seed<<','<<control.lost_seed<<','
                <<control.accepted<<','<<seams_checked<<','<<duplicates<<'\n'<<std::flush;
        if (result) {
            finish(attempts);
            return result;
        }
    }
    finish(attempts);
    return {};
#endif
}
