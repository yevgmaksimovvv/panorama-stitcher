// All alternatives correspond to an acquired RGB sample at the same spherical ray.
struct SourceEdit {
    std::size_t pixel;
    std::uint8_t frame;
    auto operator<=>(const SourceEdit &) const = default;
};
using SourcePatch=std::vector<SourceEdit>;
using RepairEdge=std::pair<std::size_t,std::size_t>;
using SourceRepairApertureDistance=std::function<std::optional<double>(std::size_t,std::size_t)>;

struct RepairOrder {
    bool operator()(const SourcePatch &a,const SourcePatch &b) const {
        return a.size()!=b.size()?a.size()>b.size():a>b;
    }
};

class SourcePatchSearch {
public:
    SourcePatchSearch(RepairEdge edge,const ColourRasterSamples &source,std::span<const std::uint8_t> rgba,
                      const std::vector<bool> &locked,std::size_t width,
                      const SourceRepairApertureDistance &distance)
        : edge_(std::minmax(edge.first,edge.second)),source_(source),rgba_(rgba),locked_(locked),width_(width),
          first_(source.owner(edge_.first)),second_(source.owner(edge_.second)),distance_(distance) {}

    SourcePatch solve() {
        auto left=domain(edge_.first),right=domain(edge_.second);
        left.push_back(0);
        right.push_back(0);
        for (const auto a:left) {
            for (const auto b:right) {
                if (!a && !b)
                    continue;
                SourcePatch patch;
                if (a) patch.push_back({edge_.first,a});
                if (b) patch.push_back({edge_.second,b});
                if (valid(edge_,patch))
                    submit(std::move(patch));
            }
        }
        while (!queue_.empty()) {
            auto patch=queue_.top();
            queue_.pop();
            ++visited;
            Frontier conflicts;
            for (const auto &edit:patch)
                refresh_neighbors(conflicts, patch, edit.pixel);
            auto next=conflicts.next();
            // Adding a forced edit changes only its incident transitions.
            // Keep the previous ordering among all other violations.
            while (next && next->size()==1) {
                if (visited>=max_states || patch.size()==max_queued_edits) {
                    ++budget_refusals;
                    return {};
                }
                const auto required=next->front();
                patch.insert(std::ranges::lower_bound(patch,required),required);
                ++visited;
                refresh_neighbors(conflicts, patch, required.pixel);
                next=conflicts.next();
            }
            if (!next)
                continue;
            if (next->empty()) {
                // Retain the existing size and lexicographic priority when
                // a forced chain skipped ahead of another possible patch.
                if (queue_.empty() || !RepairOrder{}(patch,queue_.top()))
                    return patch;
                submit(std::move(patch));
                continue;
            }
            for (const auto &edit:*next) {
                auto proposed=patch;
                proposed.insert(std::ranges::lower_bound(proposed,edit),edit);
                submit(std::move(proposed));
            }
        }
        return {};
    }
    std::size_t visited=0, budget_refusals=0;

private:
    static constexpr std::size_t max_states=32768;
    static constexpr std::size_t max_queued_edits=262144;
    struct Value {Color rgb;std::uint8_t owner;};
    struct Constraints {Vector first_step{},second_step{},gradient{};bool first=false,second=false;};

    Value value(std::size_t p,std::uint8_t replacement) const {
        if (replacement)
            return {encode(source_.measured(replacement,p).value()),replacement};
        const auto *rgb=rgba_.data()+4*p;
        return {{rgb[0],rgb[1],rgb[2]},source_.owner(p)};
    }

    bool peripheral_dark_sample(std::size_t p,std::uint8_t previous,std::uint8_t next,const Vector &proposed) const {
        if (!distance_ || previous==next)
            return false;
        const auto observed=source_.measured(previous,p);
        if (!observed)
            return false;
        const auto light=[](const Vector &rgb){return .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];};
        const auto current=light(*observed),replacement=light(proposed);
        // A one-stop loss with a known better-interior observation indicates
        // a dark optical edge or local obstruction, even short of clipping.
        if (replacement>.5*current || current-replacement<=local_rgb_limit)
            return false;
        const auto a=distance_(previous-1,p),b=distance_(next-1,p);
        return a && b && *b<*a;
    }

    const std::vector<std::uint8_t> &domain(std::size_t p) {
        const auto [it,inserted]=domains_.try_emplace(p);
        auto &choices=it->second;
        if (!inserted || locked_[p] || rgba_[4*p+3]!=255)
            return choices;
        const auto old=value(p,0);
        const auto dx=std::max(p%width_,edge_.first%width_)-std::min(p%width_,edge_.first%width_);
        const auto dy=std::max(p/width_,edge_.first/width_)-std::min(p/width_,edge_.first/width_);
        const bool extended=std::min(dx,width_-dx)+dy>
                            panorama::detail::native_fisheye::original_crop_radius;
        if (!old.owner || (extended && ((old.owner!=first_ && old.owner!=second_) ||
                         !source_.measured(first_,p) || !source_.measured(second_,p))))
            return choices;
        for (std::size_t f=1;f<=source_.base.gains.size();++f) {
            if (!source_.base.gains[f-1] || (extended && f!=first_ && f!=second_))
                continue;
            const auto native=source_.measured(f,p);
            if (!native || peripheral_dark_sample(p,old.owner,std::uint8_t(f),*native))
                continue;
            const auto next=encode(*native);
            bool clips=false;
            for (std::size_t c=0;c<next.size();++c)
                clips|=next[c]!=old.rgb[c] && (next[c]==0 || next[c]==255);
            if (!clips && next!=old.rgb)
                choices.push_back(f);
        }
        return choices;
    }

    static std::uint8_t choice(const SourcePatch &patch,std::size_t p) {
        const auto it=std::ranges::lower_bound(patch,p,{},&SourceEdit::pixel);
        return it!=patch.end() && it->pixel==p?it->frame:0;
    }

    Constraints constraints(RepairEdge e,std::uint8_t f,std::uint8_t g) const {
        const auto sides=[&](std::uint8_t frame,Vector &step) {
            const auto a=source_.measured(frame,e.first),b=source_.measured(frame,e.second);
            if (!a || !b)
                return false;
            for (std::size_t c=0;c<step.size();++c)
                step[c]=(*b)[c]-(*a)[c];
            return true;
        };
        Constraints out;
        out.first=sides(f,out.first_step);
        out.second=f!=g && sides(g,out.second_step);
        for (std::size_t c=0;c<out.gradient.size();++c)
            out.gradient[c]=std::max(std::abs(out.first_step[c]),std::abs(out.second_step[c]));
        return out;
    }

    bool valid(RepairEdge e,const SourcePatch &patch,std::optional<SourceEdit> extra={}) const {
        const auto selected=[&](std::size_t p) {return extra && extra->pixel==p?extra->frame:choice(patch,p);};
        const auto a=value(e.first,selected(e.first)),b=value(e.second,selected(e.second));
        const auto old_a=value(e.first,0),old_b=value(e.second,0);
        if (!a.owner || !b.owner)
            return false;
        const auto next=constraints(e,a.owner,b.owner),old=constraints(e,old_a.owner,old_b.owner);
        if ((!next.first&&!next.second) || (!old.first&&!old.second))
            return false;
        for (std::size_t c=0;c<a.rgb.size();++c) {
            const auto before=source_.linear[old_b.rgb[c]]-source_.linear[old_a.rgb[c]];
            const auto after=source_.linear[b.rgb[c]]-source_.linear[a.rgb[c]];
            const auto max_excess=e==edge_?local_rgb_limit:
                std::max(local_rgb_limit,std::abs(before)-old.gradient[c]);
            if (std::abs(after)>next.gradient[c]+max_excess+1e-12)
                return false;
            const auto sign=std::copysign(1.,before);
            if (old.first && old.second && sign*old.first_step[c]>local_rgb_limit &&
                sign*old.second_step[c]>local_rgb_limit &&
                sign*after+local_rgb_limit<std::min({std::abs(before),sign*old.first_step[c],sign*old.second_step[c]}))
                return false;
        }
        return true;
    }

    struct Frontier {
        // The old scan preferred the fewest options, then ascending
        // edited pixel and left/right/up/down neighbor order.
        using Priority=std::tuple<std::size_t,std::size_t,std::size_t>;
        std::map<Priority,SourcePatch> rejected;
        std::map<RepairEdge,decltype(rejected)::iterator> index;

        void remove(RepairEdge edge) {
            if (const auto it=index.find(edge); it!=index.end()) {
                rejected.erase(it->second);
                index.erase(it);
            }
        }

        std::optional<SourcePatch> next() const {
            if (rejected.empty())
                return SourcePatch{};
            if (rejected.begin()->second.empty())
                return std::nullopt;
            return rejected.begin()->second;
        }
    };

    void refresh_neighbors(Frontier &conflicts,const SourcePatch &patch,std::size_t pixel) {
        std::size_t order=0;
        visit_display_neighbors(pixel,width_,source_.area,[&](std::size_t neighbor) {
            const auto priority=order++;
            const RepairEdge edge=std::minmax(pixel,neighbor);
            conflicts.remove(edge);
            if (valid(edge,patch))
                return;
            SourcePatch options;
            if (!choice(patch,neighbor)) {
                for (const auto frame:domain(neighbor)) {
                    const SourceEdit alternative{neighbor,frame};
                    if (valid(edge,patch,alternative))
                        options.push_back(alternative);
                }
            }
            const Frontier::Priority key{options.size(),pixel,priority};
            const auto it=conflicts.rejected.emplace(key,std::move(options)).first;
            conflicts.index.emplace(edge,it);
        });
    }

    void submit(SourcePatch patch) {
        if (seen_.size()>=max_states || patch.size()>max_queued_edits-seen_edits_) {
            ++budget_refusals;
            return;
        }
        if (seen_.insert(patch).second) {
            seen_edits_+=patch.size();
            queue_.push(std::move(patch));
        }
    }

    RepairEdge edge_;
    const ColourRasterSamples &source_;
    std::span<const std::uint8_t> rgba_;
    const std::vector<bool> &locked_;
    std::size_t width_;
    std::uint8_t first_,second_;
    const SourceRepairApertureDistance &distance_;
    std::size_t seen_edits_=0;
    std::priority_queue<SourcePatch,std::vector<SourcePatch>,RepairOrder> queue_;
    std::set<SourcePatch> seen_;
    std::map<std::size_t,std::vector<std::uint8_t>> domains_;
};

panorama::fisheye_cli::ColourAudit repair_selected_sources(std::ostream &diagnostics,
    const fs::path &output,const fs::path &selected,const SeamProjectionEvidence &seam,
    const SeamSamples &samples,std::size_t width,std::size_t height,
    const std::optional<fs::path> &local,
    std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured,
    panorama::fisheye_cli::ColourAudit before,const SourceRepairApertureDistance &distance={},
    const std::optional<fs::path> &protected_rgb={}) {
    require(fs::create_directory(output),"Source repair output already exists");
    std::ofstream report(output/"source-repair.json");
    if (before.residuals.empty() || !before.safe) {
        report<<"{\"status\":\""<<(before.residuals.empty()?"no_residuals":"base_unsafe")<<"\",\"changed_rgb\":0}\n";
        return before;
    }
    const auto area=width*height;
    int w,h,c;
    SeamProjectionEvidence basis{seam.sources,{nullptr,stbi_image_free},seam.gains};
    basis.rgba.reset(stbi_load(selected.string().c_str(),&w,&h,&c,4));
    require(basis.rgba && std::size_t(w)==width && std::size_t(h)==height && c==4,"Invalid source repair PNG");
    auto locked=colour_locks(width,height,local,{},measured);
    if (protected_rgb) {
        const auto mask=read_rgb8(*protected_rgb);
        require(mask.width==width && mask.height==height,"Protected tone mask has a different sphere size");
        for (std::size_t p=0;p<area;++p)
            locked[p]=locked[p] || mask.pixels[3*p]!=0;
    }
    for (std::size_t p=0;p<area;++p)
        locked[p]=locked[p] || basis.rgba.get()[4*p+3]!=255 || !basis.sources.pixels[3*p+1];
    const auto splits=before.encoded_split_witnesses.value_or(std::vector<panorama::fisheye_cli::SeamWitness>{});
    for (const auto &entry:splits)
        locked[entry.from]=locked[entry.to]=true;
    const auto pin=[&](std::size_t p) {locked[p]=true;};
    for (const auto &edge:before.unmeasured_cross_edges) {
        pin(edge[0]);
        pin(edge[1]);
    }
    std::vector<std::uint8_t> rgba(basis.rgba.get(),basis.rgba.get()+4*area);
    RgbImage rgb{width,height,std::vector<std::uint8_t>(3*area)};
    auto alpha=rgb,changes=rgb;
    std::ofstream ledger(output/"source-edits.csv"),attempts(output/"search.csv");
    ledger<<"pixel,source_slot,first,second\n";
    attempts<<"first,second,states,budget_refusals,changes\n";
    std::size_t changed=0, skipped_protected=0;
    for (const auto &residual:before.residuals) {
        if (locked[residual.from] && locked[residual.to]) {
            ++skipped_protected;
            continue;
        }
        ColourRasterSamples observed{basis,samples,area};
        SourcePatchSearch search({residual.from,residual.to},observed,rgba,locked,width,distance);
        const auto patch=search.solve();
        attempts<<residual.from<<','<<residual.to<<','<<search.visited<<','<<search.budget_refusals<<','<<patch.size()<<'\n';
        for (const auto &edit:patch) {
            const auto original=observed.measured(edit.frame,edit.pixel);
            require(original && rgba[4*edit.pixel+3]==255 && !locked[edit.pixel],"Unverified source repair pixel");
            const auto colour=encode(*original);
            std::ranges::copy(colour,rgba.begin()+4*edit.pixel);
            basis.sources.pixels[3*edit.pixel+1]=edit.frame;
            locked[edit.pixel]=true;
            std::fill_n(changes.pixels.begin()+3*edit.pixel,3,255);
            ledger<<edit.pixel<<','<<unsigned(edit.frame-1)<<','<<residual.from<<','<<residual.to<<'\n';
            ++changed;
        }
    }
    finish(ledger);
    finish(attempts);
    if (!changed) {
        report<<"{\"status\":\"no_admissible_source_patch\",\"changed_rgb\":0,\"conflicts_before\":"
              <<before.conflicts_after<<",\"protected_transitions\":"<<skipped_protected<<"}\n";
        return before;
    }
    for (std::size_t p=0;p<area;++p) {
        std::copy_n(rgba.begin()+4*p,3,rgb.pixels.begin()+3*p);
        std::fill_n(alpha.pixels.begin()+3*p,3,rgba[4*p+3]);
    }
    const auto candidate=output/"candidate.png";
    write_coverage_png(candidate,rgb,alpha);
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> checked(
        stbi_load(candidate.string().c_str(),&w,&h,&c,4),stbi_image_free);
    require(checked && std::size_t(w)==width && std::size_t(h)==height && c==4 &&
            std::equal(rgba.begin(),rgba.end(),checked.get()),"Encoded source repair failed exact replay");
    auto after=audit_colour_png(diagnostics, candidate,basis,samples,width,height,local,{},measured,true,splits);
    const auto introduces_edge=[&](const auto &e) {
        return std::ranges::none_of(before.residuals,[&](const auto &old) {return e.from==old.from && e.to==old.to;});
    };
    const auto new_unknown=std::ranges::any_of(after.unmeasured_cross_edges,[&](const auto &e) {
        return std::ranges::find(before.unmeasured_cross_edges,e)==before.unmeasured_cross_edges.end();
    });
    const bool adopted=after.safe && after.worsened_internal_edges.empty() && !new_unknown &&
        after.conflicts_after<before.conflicts_after && !std::ranges::any_of(after.residuals,introduces_edge);
    report<<"{\"status\":\""<<(adopted?"adopted":"encoded_verification_rejected")<<"\",\"changed_rgb\":"<<changed
          <<",\"conflicts_before\":"<<before.conflicts_after<<",\"conflicts_after\":"<<after.conflicts_after
          <<",\"unmeasured_before\":"<<before.unmeasured_cross_edges.size()<<",\"unmeasured_after\":"
          <<after.unmeasured_cross_edges.size()<<",\"worsened_internal\":"<<after.worsened_internal_edges.size()
          <<",\"protected_transitions\":"<<skipped_protected<<"}\n";
    write_rgb_png(output/"source-map.png",basis.sources);
    write_rgb_png(output/"changed.png",changes);
    if (!adopted)
        return before;
    fs::copy_file(candidate,selected,fs::copy_options::overwrite_existing);
    after.encoded_split_witnesses=std::move(before.encoded_split_witnesses);
    after.restored_detail_pixels=before.restored_detail_pixels;
    after.followup_seam_pixels=before.followup_seam_pixels;
    write_rgb_png(selected.parent_path()/"source-repair-map.png",basis.sources);
    fs::copy_file(output/"changed.png",selected.parent_path()/"source-repair-changes.png");
    fs::copy_file(output/"source-edits.csv",selected.parent_path()/"source-repair-edits.csv");
    return after;
}
