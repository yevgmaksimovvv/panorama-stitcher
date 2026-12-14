std::optional<panorama::fisheye_cli::ColourAudit> try_aligned_tone(const fs::path &out,const fs::path &selected,const SeamProjectionEvidence &seam,
        const SeamSamples &samples,std::size_t w,std::size_t h,const std::optional<fs::path> &local,
        const panorama::fisheye_cli::ColourAudit &base_audit,std::span<const RepairEdge> observations,
        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured,
        std::span<const std::size_t> protected_centres={}) {
    const auto area=w*h;
    const auto source_map=selected.parent_path()/"source-repair-map.png";
    SeamProjectionEvidence frozen{fs::is_regular_file(source_map) ? read_rgb8(source_map) : seam.sources,
                                   {nullptr,stbi_image_free},seam.gains};
    int a,b,c;
    frozen.rgba.reset(stbi_load(selected.string().c_str(),&a,&b,&c,4));
    require(frozen.rgba && w==std::size_t(a) && h==std::size_t(b) && c==4,"Cannot stage aligned tone");
    require(fs::create_directory(out),"Aligned tone output exists");
    const ColourRasterSamples sample{frozen,samples,area};
    auto locked=colour_locks(w,h,local,{},measured);
    for(const auto pixel:protected_centres)locked.at(pixel)=true;
    for(const auto &mask_path:{selected.parent_path()/"saturated-tone-changes.png",
                               selected.parent_path()/"source-repair-changes.png"}) {
        if(!fs::is_regular_file(mask_path))continue;
        const auto mask=read_rgb8(mask_path);
        require(mask.width==w && mask.height==h,"Tone mask differs from selected PNG");
        for(std::size_t p=0;p<area;++p)locked[p]=locked[p] || mask.pixels[3*p]!=0;
    }
    const auto split=base_audit.encoded_split_witnesses
        ? std::span<const panorama::fisheye_cli::SeamWitness>(*base_audit.encoded_split_witnesses)
        : std::span<const panorama::fisheye_cli::SeamWitness>{};
    for (const auto &edge:split)
        locked.at(edge.from)=locked.at(edge.to)=true;
    std::vector<std::uint8_t> rgba(frozen.rgba.get(),frozen.rgba.get()+4*area);
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)},alpha=rgb,delta=rgb;
    std::vector<std::uint8_t> observed(area),fixed(area);
    for(std::size_t p=0;p<area;++p)observed[p]=fixed[p]=sample.owner(p) && rgba[4*p+3]==255;
    std::array<std::vector<GradientOffsetEdge>,3> forcing;
    std::ofstream operations(out/"edges.csv");
    operations<<"from,to,status,measured_step_red,measured_step_green,measured_step_blue\n";
    const auto max_distance=w*10/2048;
    const auto meridian=[&](std::size_t p) {return p%w==0 || p%w==w-1;};
    for(const auto &[from,to]:observations) {
        const auto f=sample.owner(from),g=sample.owner(to);
        if(!f||!g||f==g || (locked.at(from) && locked.at(to)))continue;
        const auto fa=sample.measured(f,from),fb=sample.measured(f,to);
        const auto ga=sample.measured(g,from),gb=sample.measured(g,to);
        if(!fa || !fb || !ga || !gb){
            operations<<from<<','<<to<<",missing_native_edge,,,"<<"\n";
            continue;
        }
        // The gradient solver has a nonperiodic grid. Keep the meridian
        // columns frozen while the encoded audit still checks their seam.
        if(meridian(from) || meridian(to) || !observed[from] || !observed[to])continue;
        const auto geometry=sample.gradients(from,to,f,g).value();
        if(sample.excess(rgba.data(),from,to,geometry)<=local_rgb_limit)continue;
        Vector step{},adjustment{};
        bool consistent=true;
        for(std::size_t channel=0;channel<3;++channel) {
            const auto first=(*fb)[channel]-(*fa)[channel],second=(*gb)[channel]-(*ga)[channel];
            step[channel]=(first+second)/2;
            const auto actual=sample.linear[rgba[4*to+channel]]-sample.linear[rgba[4*from+channel]];
            adjustment[channel]=step[channel]-actual;
            consistent&=std::abs(first-second)<=local_rgb_limit && std::abs(adjustment[channel])<=.5;
        }
        operations<<from<<','<<to<<','<<(consistent?"forcing":"source_gradients_disagree");
        for(auto v:step)operations<<','<<v;
        operations<<'\n';
        if(!consistent)continue;
        for(std::size_t channel=0;channel<3;++channel)
            forcing[channel].push_back({from,to,adjustment[channel]});
        std::map<std::size_t,std::size_t> distance;
        std::vector<std::size_t> pending;
        for(auto start:{from,to})if(!locked[start]) {
            pending.push_back(start);
            distance.emplace(start,0);
        }
        for(std::size_t i=0;i<pending.size();++i) {
            const auto p=pending[i];
            fixed[p]=0;
            if(distance.at(p)>=max_distance)continue;
            visit_display_neighbors(p,w,area,[&](std::size_t q) {
                if(!observed[q] || locked[q] || distance.contains(q) ||
                    (sample.owner(q)!=f && sample.owner(q)!=g) ||
                    !sample.measured(f,q) || !sample.measured(g,q) || meridian(q))return;
                distance.emplace(q,distance.at(p)+1);
                pending.push_back(q);
            });
        }
    }
    finish(operations);
    if (forcing[0].empty()) {
        std::ofstream report(out/"audit.json");
        report<<"{\"status\":\"no_agreed_native_gradient\",\"edits\":0}\n";
        finish(report);
        return {};
    }
    std::array<ScreenedGradientResult,3> solved;
    for(std::size_t i=0;i<3;++i)
        solved[i]=solve_screened_gradient(w,h,observed,fixed,forcing[i]);
    const bool converged=std::ranges::all_of(solved,[](const auto &channel){return channel.converged;});
    std::size_t edits=0;
    if(converged)
        for(std::size_t p=0;p<area;++p) {
            if(!observed[p] || fixed[p])continue;
            Vector colour;
            for(std::size_t channel=0;channel<3;++channel) {
                const auto before=sample.linear[rgba[4*p+channel]];
                colour[channel]=std::clamp(before+solved[channel].offset[p],0.,1.);
            }
            const auto codes=encode(colour);
            if(std::equal(codes.begin(),codes.end(),rgba.begin()+4*p))continue;
            std::ranges::copy(codes,rgba.begin()+4*p);
            std::fill_n(delta.pixels.begin()+3*p,3,255);
            ++edits;
        }
    for(std::size_t p=0;p<area;++p) {
        std::copy_n(rgba.begin()+4*p,3,rgb.pixels.begin()+3*p);
        std::fill_n(alpha.pixels.begin()+3*p,3,rgba[4*p+3]);
    }
    const auto candidate=out/"candidate.png";
    write_coverage_png(candidate,rgb,alpha);
    write_rgb_png(out/"tone-mask.png",delta);
    auto checks=audit_colour_png(candidate,frozen,samples,w,h,local,{},measured,true,split);
    const auto new_conflict=[&](const auto &edge) {
        return std::ranges::none_of(base_audit.residuals,[&](const auto &before) {
            return edge.from==before.from && edge.to==before.to;
        });
    };
    const bool adopted=checks.safe && checks.worsened_internal_edges.empty() &&
                       checks.conflicts_before==base_audit.conflicts_after &&
                       checks.conflicts_after<checks.conflicts_before &&
                       checks.unmeasured_cross_edges==base_audit.unmeasured_cross_edges &&
                       std::ranges::none_of(checks.residuals,new_conflict);
    std::ofstream report(out/"audit.json");
    report<<"{\"status\":\""<<(adopted?"adopted":"encoded_verification_rejected")<<"\",\"converged\":"<<std::boolalpha<<converged
          <<",\"forcing\":"<<forcing[0].size()<<",\"edits\":"<<edits<<",\"decoded_safe\":"<<checks.safe
          <<",\"admissible\":"<<adopted<<",\"conflicts_before\":"<<checks.conflicts_before
          <<",\"conflicts_after\":"<<checks.conflicts_after<<",\"worse_interior\":"<<checks.worsened_internal_edges.size()
          <<",\"unmeasured\":"<<checks.unmeasured_cross_edges.size()<<",\"prior_conflicts\":"<<base_audit.conflicts_after<<"}\n";
    finish(report);
    if(!adopted)return {};
    checks.restored_detail_pixels=base_audit.restored_detail_pixels;
    checks.followup_seam_pixels=base_audit.followup_seam_pixels;
    checks.encoded_split_witnesses=base_audit.encoded_split_witnesses;
    return checks;
}
