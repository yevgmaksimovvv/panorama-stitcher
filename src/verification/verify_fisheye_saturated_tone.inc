// Tone repair uses only the established owners and recorded original taps.
// The offset field leaves the underlying image gradients as the default.
panorama::fisheye_cli::ColourAudit repair_saturated_seam_tone(std::ostream &diagnostics,
        const fs::path &logs,const fs::path &selected,const SeamProjectionEvidence &seam,
        const SeamSamples &samples,std::size_t width,std::size_t height,
        const std::optional<fs::path> &local,std::span<const panorama::fisheye_cli::RimCell> rim,
        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured,
        panorama::fisheye_cli::ColourAudit before) {
    require(fs::create_directory(logs),"Tone repair output already exists");
    std::ofstream report(logs/"saturated-tone.json");
    const auto area=width*height;
    const auto decline=[&](std::string_view reason) {
        report<<"{\"status\":\""<<reason<<"\",\"changed_rgb\":0}\n";
        finish(report);
        return before;
    };
    if (!before.safe || before.residuals.empty() || !rim.empty())
        return decline(!rim.empty()?"verified_rim_protected":before.safe?"no_conflicts":"base_unsafe");

    int w=0,h=0,c=0;
    SeamProjectionEvidence basis{seam.sources,{nullptr,stbi_image_free},seam.gains};
    basis.rgba.reset(stbi_load(selected.string().c_str(),&w,&h,&c,4));
    require(basis.rgba && c==4 && std::size_t(w)==width && std::size_t(h)==height,
            "Saturated tone repair requires a valid selected raster");
    const auto locked=colour_locks(width,height,local,rim,measured);
    const ColourRasterSamples source{basis,samples,area};
    const auto white=[](const Vector &rgb) {
        return std::ranges::all_of(rgb,[](double x){return x>=1.-1e-12;});
    };
    const auto white_pixel=[&](std::size_t p) {
        const auto *x=basis.rgba.get()+4*p;
        return x[0]==255 && x[1]==255 && x[2]==255 && x[3]==255;
    };
    using SourcePair=std::pair<std::uint8_t,std::uint8_t>;
    struct Constraint {std::size_t first,second;Vector donor_gradient;};
    std::map<SourcePair,std::vector<std::size_t>> seeds;
    std::vector<Constraint> constraints;
    for (const auto &edge:before.residuals) {
        const auto a=edge.from,b=edge.to;
        const auto f=source.owner(a),g=source.owner(b);
        if (!f || !g || f==g || white_pixel(a)==white_pixel(b))
            continue;
        const bool white_first=white_pixel(a);
        const auto p=white_first?a:b;
        const SourcePair pair=white_first?SourcePair{f,g}:SourcePair{g,f};
        const auto original=source.measured(pair.first,p);
        const auto x=source.measured(pair.second,a),y=source.measured(pair.second,b);
        if (!original || !white(*original) || !x || !y || white(*x) || white(*y))
            continue;
        seeds[pair].push_back(p);
        Vector gradient;
        for (std::size_t ch=0;ch<gradient.size();++ch)
            gradient[ch]=(*y)[ch]-(*x)[ch];
        constraints.push_back({a,b,gradient});
    }
    if (constraints.empty())
        return decline("no_unclipped_overlap");

    const int bands=int(std::ceil(std::log2(std::sqrt(double(area))*.05)))-1;
    const std::size_t radius=std::size_t(1)<<std::max(0,bands);
    std::vector<std::uint8_t> movable(area),seen(area);
    for (const auto &[pair,initial]:seeds) {
        std::ranges::fill(seen,0);
        std::queue<std::pair<std::size_t,std::size_t>> pending;
        const auto add=[&](std::size_t p,std::size_t depth) {
            if (seen[p])
                return;
            seen[p]=1;
            if (locked[p] || source.owner(p)!=pair.first || !white_pixel(p))
                return;
            const auto a=source.measured(pair.first,p),b=source.measured(pair.second,p);
            if (!a || !b || !white(*a) || white(*b))
                return;
            movable[p]=1;
            pending.emplace(p,depth);
        };
        for (const auto p:initial)
            add(p,0);
        while (!pending.empty()) {
            const auto [p,depth]=pending.front();
            pending.pop();
            if (depth<radius)
                visit_display_neighbors(p,width,area,[&](std::size_t q) { add(q,depth+1); });
        }
    }

    std::vector<std::uint8_t> columns(width);
    std::size_t first_row=height,last_row=0;
    for (std::size_t p=0;p<area;++p)
        if (movable[p]) {
            columns[p%width]=1;
            first_row=std::min(first_row,p/width);
            last_row=std::max(last_row,p/width);
        }
    if (first_row==height)
        return decline("verified_pixels_protected");
    std::size_t length=0,gap=0,last=0;
    for (std::size_t i=0;i<2*width;++i) {
        length=columns[i%width]?0:length+1;
        if (length>gap) {
            gap=length;
            last=i;
        }
    }
    if (gap<2 || gap>=width)
        return decline("no_safe_meridian_for_solver");
    const auto origin=last%width,w0=width-gap+2;
    if (first_row)
        --first_row;
    last_row=std::min(height-1,last_row+1);
    const auto h0=last_row-first_row+1;
    const auto original_pixel=[&](std::size_t p) {
        return (first_row+p/w0)*width+(origin+p%w0)%width;
    };
    const auto local_pixel=[&](std::size_t p)->std::optional<std::size_t> {
        const auto x=(p%width+width-origin)%width,y=p/width;
        if (x>=w0 || y<first_row || y>last_row)
            return {};
        return (y-first_row)*w0+x;
    };
    const auto size=w0*h0;
    std::vector<std::uint8_t> observed(size),fixed(size);
    for(std::size_t i=0;i<size;++i) {
        const auto p=original_pixel(i);
        observed[i]=source.owner(p)!=0 && basis.rgba.get()[4*p+3]==255;
        fixed[i]=observed[i] && !movable[p];
    }
    std::array<std::vector<GradientOffsetEdge>,3> forcing;
    std::size_t measured_constraints=0;
    for (const auto &edge:constraints) {
        if(!movable[edge.first] && !movable[edge.second])
            continue;
        const auto a=local_pixel(edge.first),b=local_pixel(edge.second);
        require(a && b && ((*b==*a+1 && *a/w0==*b/w0) || *b==*a+w0),
                "Observed tone edge crossed a fixed meridian");
        if(!observed[*a] || !observed[*b])
            continue;
        ++measured_constraints;
        const auto *x=basis.rgba.get()+4*edge.first,*y=basis.rgba.get()+4*edge.second;
        for(std::size_t ch=0;ch<forcing.size();++ch) {
            const auto d=edge.donor_gradient[ch]-(source.linear[y[ch]]-source.linear[x[ch]]);
            if(std::abs(d)<=.5 && d!=0.)
                forcing[ch].push_back({*a,*b,d});
        }
    }
    if(!measured_constraints)
        return decline("no_supported_tone_edges");

    std::array<ScreenedGradientResult,3> solution;
    for(std::size_t ch=0;ch<solution.size();++ch) {
        solution[ch]=solve_screened_gradient(w0,h0,observed,fixed,forcing[ch]);
        if(!solution[ch].converged)
            return decline("unverified_gradient_solution");
    }
    RgbImage rgb{width,height,std::vector<std::uint8_t>(3*area)};
    RgbImage alpha=rgb,changes=rgb;
    for(std::size_t p=0;p<area;++p) {
        const auto *old=basis.rgba.get()+4*p;
        std::copy_n(old,3,rgb.pixels.data()+3*p);
        std::fill_n(alpha.pixels.data()+3*p,3,old[3]);
    }
    std::size_t changed=0;
    for(std::size_t i=0;i<size;++i) {
        if(!observed[i] || fixed[i])
            continue;
        const auto p=original_pixel(i);
        Vector adjusted;
        for(std::size_t c=0;c<adjusted.size();++c)
            adjusted[c]=1.+solution[c].offset[i];
        if(!std::ranges::all_of(adjusted,[](double v){return v>=0. && v<=1.;}))
            continue;
        const auto code=encode(adjusted);
        if(std::ranges::all_of(code,[](auto x){return x==255;}) ||
           std::ranges::any_of(code,[](auto x){return x==0;}))
            continue;
        std::copy(code.begin(),code.end(),rgb.pixels.data()+3*p);
        std::fill_n(changes.pixels.data()+3*p,3,255);
        ++changed;
    }
    if(!changed)
        return decline("no_encodable_tone_gain");
    const auto candidate=logs/"candidate.png";
    write_coverage_png(candidate,rgb,alpha);
    const auto split=before.encoded_split_witnesses.value_or(std::vector<panorama::fisheye_cli::SeamWitness>{});
    auto after=audit_colour_png(diagnostics, candidate,basis,samples,width,height,local,rim,measured,true,split);
    const bool accepted=after.safe && after.conflicts_after<before.conflicts_after &&
        after.seam_energy_after<after.seam_energy_before;
    report<<"{\"status\":\""<<(accepted?"adopted":"encoded_verification_rejected")
          <<"\",\"changed_rgb\":"<<changed<<",\"measured_constraints\":"<<measured_constraints
          <<",\"conflicts_before\":"<<before.conflicts_after<<",\"conflicts_after\":"<<after.conflicts_after
          <<",\"worsened_internal_edges\":"<<after.worsened_internal_edges.size()<<"}\n";
    finish(report);
    write_rgb_png(logs/"candidate-changes.png",changes);
    if (!accepted)
        return before;
    fs::copy_file(candidate,selected,fs::copy_options::overwrite_existing);
    fs::copy_file(logs/"candidate-changes.png",selected.parent_path()/"saturated-tone-changes.png");
    fs::copy_file(logs/"saturated-tone.json",selected.parent_path()/"saturated-tone.json");
    after.encoded_split_witnesses=std::move(before.encoded_split_witnesses);
    after.restored_detail_pixels=before.restored_detail_pixels;
    after.followup_seam_pixels=before.followup_seam_pixels;
    return after;
}
