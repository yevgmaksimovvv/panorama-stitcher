using DisplaySeamEdge=std::pair<std::size_t,std::size_t>;
using VerifyDisplayBoundary=std::function<std::vector<std::uint8_t>(std::span<const DisplaySeamEdge>)>;
struct DisplaySeamAudit {
    std::size_t measured=0,conflicts_before=0,conflicts_after=0,new_conflicts=0,worsened=0,protected_conflicts_after=0,steps=0;
    double before=0.,after=0.;
};

template<class Visit>
void visit_display_neighbors(std::size_t p,std::size_t w,std::size_t size,Visit visit) {
    const auto x=p%w,row=p-x;
    visit(row+(x+w-1)%w);
    visit(row+(x+1)%w);
    if (p>=w) visit(p-w);
    if (p+w<size) visit(p+w);
}

// Correct residual jumps only toward a recorded colour at the same ray.
// Floor coverage, its measured boundary and donor windows can be pinned.
DisplaySeamAudit repair_display_seams(RgbImage &rgb,std::span<const std::uint8_t> prior,
        const SeamProjectionEvidence &seam,const SeamSamples &samples,
        std::span<const std::uint8_t> floor={},std::span<const std::uint8_t> pinned={},
        std::span<const VerifiedLocalColourSample> local_colours={},
        std::vector<std::size_t> *regressions=nullptr,bool coupled=false,
        std::vector<DisplaySeamEdge> *residuals=nullptr) {
    const auto w=rgb.width,size=w*rgb.height;
    constexpr double limit=NativeBlendConfig{}.maximum_colour_difference;
    const auto table=panorama::detail::native_fisheye::linear_table();
    const auto owner=[&](std::size_t p) {
        return !floor.empty() && floor[3*p] ? -1 : int(seam.sources.pixels[3*p+1])-1;
    };
    const auto original=[&](std::size_t f,std::size_t p) {
        auto value=samples[f*size+p].linear;
        if (!local_colours.empty()) {
            const auto sample=std::ranges::lower_bound(local_colours,p,{},&VerifiedLocalColourSample::pixel);
            if (sample!=local_colours.end() && sample->pixel==p && sample->owner==f)
                value=sample->raw;
        }
        for (std::size_t c=0;c<value.size();++c)
            value[c]*=(*seam.gains[f])[c];
        return value;
    };
    const auto witness=[&](std::size_t p,std::size_t q)->std::optional<Vector> {
        const auto f=owner(p),g=owner(q);
        if (f<0 || g<0)
            return {};
        const bool left=samples[std::size_t(f)*size+q].validity==1;
        const bool right=samples[std::size_t(g)*size+p].validity==1;
        if (!left && !right)
            return {};
        const auto a=original(f,p),b=original(g,q);
        const auto l=left?original(f,q):Vector{},r=right?original(g,p):Vector{};
        Vector bound;
        for (std::size_t c=0;c<3;++c)
            bound[c]=std::max(left?std::abs(a[c]-l[c]):0.,right?std::abs(b[c]-r[c]):0.);
        return bound;
    };
    const auto visit_edges=[&](auto visit) {
        for (std::size_t p=0;p<size;++p) {
            const std::array next{p-p%w+(p%w+1)%w,p+w};
            for (const auto q:next)
                if (q<size && owner(p)!=owner(q))
                    if (const auto measured=witness(p,q))
                        visit(p,q,*measured);
        }
    };
    DisplaySeamAudit audit;
    const auto adjust=[&](std::size_t p,std::size_t target,std::size_t c,int direction) {
        if (!pinned.empty() && pinned[p])
            return false;
        const auto peer=owner(target);
        if (peer<0 || samples[std::size_t(peer)*size+p].validity!=1)
            return false;
        auto &code=rgb.pixels[3*p+c];
        if (code==0 || code==255)
            return false;
        const auto alternate=encode(original(peer,p))[c];
        const auto move=int(code)+direction;
        if (move<=0 || move>=255)
            return false;
        if (direction*(int(alternate)-int(code))<=0) {
            if (!coupled)
                return false;
            const auto witness_owner=owner(p);
            if (witness_owner<0 || samples[std::size_t(witness_owner)*size+p].validity!=1)
                return false;
            const auto acquired=encode(original(witness_owner,p))[c];
            if (direction*(int(acquired)-int(code))<=0)
                return false;
        }
        bool supported=true;
        visit_display_neighbors(p,w,size,[&](std::size_t q) {
            if (!supported || q==target)
                return;
            const auto edge=witness(p,q);
            if (!edge) {
                supported=false;
                return;
            }
            const auto other=table[rgb.pixels[3*q+c]];
            const auto before=std::abs(table[code]-other);
            supported=std::abs(table[move]-other)<=std::max(before,(*edge)[c]+limit);
        });
        if (supported) {
            code=std::uint8_t(move);
            ++audit.steps;
        }
        return supported;
    };
    visit_edges([&](std::size_t p,std::size_t q,const Vector &edge) {
        for (std::size_t c=0;c<3;++c) {
            const bool first=rgb.pixels[3*p+c]>=rgb.pixels[3*q+c];
            const auto upper=first?p:q,lower=first?q:p;
            while (table[rgb.pixels[3*upper+c]]-table[rgb.pixels[3*lower+c]]>edge[c]+limit)
                if (!adjust(upper,lower,c,-1) && !adjust(lower,upper,c,1))
                    break;
        }
    });
    // Project a small connected group onto the bounds of its measured
    // gradients. A change in one sample may have to move its neighbour too.
    // The two acquired views limit every output code in that group.
    const auto coupled_patch=[&](std::size_t p,std::size_t q,std::size_t channel,const Vector &gradient) {
        const auto f=owner(p),g=owner(q);
        if(f<0 || g<0) return;
        const auto peak=[&](std::size_t i){return int(rgb.pixels[3*i+channel]);};
        if(std::abs(table[peak(p)]-table[peak(q)])<=gradient[channel]+limit) return;
        using Patch=std::map<std::size_t,int>;
        const auto attempt=[&](std::size_t point,std::size_t other,int direction)->std::optional<Patch> {
            Patch patch;
            std::vector<std::size_t> pending;
            // The existing native crop bounds the support of a local correction.
            constexpr std::size_t patch_budget=panorama::detail::native_fisheye::original_crop_radius;
            const auto current=[&](std::size_t i) {
                const auto v=patch.find(i);
                return v==patch.end() ? peak(i) : v->second;
            };
            const auto push=[&](std::size_t i,int next) {
                const auto code=peak(i);
                if(code<1 || code>254 || next<1 || next>254 || (!pinned.empty() && pinned[i]) ||
                   samples[std::size_t(f)*size+i].validity!=1 || samples[std::size_t(g)*size+i].validity!=1)
                    return false;
                const auto a=encode(original(f,i))[channel],b=encode(original(g,i))[channel];
                if(next<std::min(a,b) || next>std::max(a,b)) return false;
                if(!patch.contains(i) && patch.size()==patch_budget) return false;
                patch[i]=next;
                pending.push_back(i);
                return true;
            };
            const auto toward=[&](int value,int reference,double allowed) {
                while(value>=1 && value<=254 && std::abs(table[value]-table[reference])>allowed) {
                    if(direction*(reference-value)<=0) return 0;
                    value+=direction;
                }
                return value;
            };
            if(!push(point,toward(peak(point),peak(other),gradient[channel]+limit))) return {};
            for(std::size_t i=0;i<pending.size();++i) {
                bool valid=true;
                const auto u=pending[i];
                const auto code=current(u);
                visit_display_neighbors(u,w,size,[&](std::size_t v) {
                    if(!valid) return;
                    const auto edge=witness(u,v);
                    if(!edge) {valid=false; return;}
                    const bool target=(u==p && v==q) || (u==q && v==p);
                    const auto bound=(*edge)[channel]+limit;
                    const auto allowed=target ? bound : std::max(bound,std::abs(table[peak(u)]-table[peak(v)]));
                    const auto value=current(v);
                    if(std::abs(table[code]-table[value])<=allowed) return;
                    const auto next=toward(value,code,allowed);
                    valid=direction*(next-value)>0 && push(v,next);
                });
                if(!valid) return {};
            }
            return patch;
        };
        const bool first_hot=peak(p)>peak(q);
        const auto hot=first_hot ? p:q,cold=first_hot ? q:p;
        const auto lower=attempt(hot,cold,-1),raise=attempt(cold,hot,1);
        const auto cost=[&](const std::optional<Patch> &patch) {
            std::size_t sum=0;
            if(!patch) return std::numeric_limits<std::size_t>::max();
            for(const auto &[i,value]:*patch) sum+=std::size_t(std::abs(value-peak(i)));
            return sum;
        };
        const auto &winner=cost(lower)<=cost(raise) ? lower:raise;
        if(!winner) return;
        for(const auto &[i,value]:*winner) {
            audit.steps+=std::size_t(std::abs(value-peak(i)));
            rgb.pixels[3*i+channel]=std::uint8_t(value);
        }
    };
    if (coupled)
        visit_edges([&](std::size_t p,std::size_t q,const Vector &edge) {
            for(std::size_t c=0;c<3;++c) coupled_patch(p,q,c,edge);
        });
    visit_edges([&](std::size_t p,std::size_t q,const Vector &edge) {
        double old_peak=0.,new_peak=0.;
        for (std::size_t c=0;c<3;++c) {
            const auto old=std::max(0.,std::abs(table[prior[4*p+c]]-table[prior[4*q+c]])-edge[c]);
            const auto value=std::max(0.,std::abs(table[rgb.pixels[3*p+c]]-table[rgb.pixels[3*q+c]])-edge[c]);
            audit.before+=old;
            audit.after+=value;
            old_peak=std::max(old_peak,old);
            new_peak=std::max(new_peak,value);
        }
        audit.conflicts_before+=old_peak>limit;
        audit.conflicts_after+=new_peak>limit;
        if (residuals && new_peak>limit) residuals->emplace_back(p,q);
        audit.protected_conflicts_after+=new_peak>limit && !pinned.empty() && pinned[p] && pinned[q];
        audit.new_conflicts+=old_peak<=limit && new_peak>limit;
        if (new_peak>limit && new_peak>old_peak) {
            ++audit.worsened;
            if (regressions) {
                regressions->push_back(p);
                regressions->push_back(q);
            }
        }
        ++audit.measured;
    });
    return audit;
}

void write_display_seam_view(const fs::path &output,std::string_view report_name,const RgbImage &rgb,
        std::span<const std::uint8_t> prior,const DisplaySeamAudit &audit,bool allow_partial=false,bool private_proposal=false) {
    const auto w=rgb.width,h=rgb.height,size=w*h;
    RgbImage mask{w,h,std::vector<std::uint8_t>(3*size)};
    std::size_t changed=0;
    for (std::size_t p=0;p<size;++p) {
        const auto out=rgb.pixels.begin()+3*p;
        const bool tinted=!std::equal(out,out+3,prior.begin()+4*p);
        require(!allow_partial || !tinted || prior[4*p+3]==255,"Partial blend changed unverified pixels");
        changed+=tinted;
        std::fill_n(mask.pixels.begin()+3*p,3,255*tinted);
    }
    require(fs::create_directory(output),"Display seam output must be new");
    const bool accepted=changed && audit.measured && audit.after<audit.before && !audit.worsened;
    std::ofstream report(output/report_name);
    report<<std::setprecision(17)<<std::boolalpha<<"{\"accepted\":"<<accepted<<",\"measured_edges\":"<<audit.measured
          <<",\"rgb_seam_excess_before\":"<<audit.before<<",\"rgb_seam_excess_after\":"<<audit.after
          <<",\"conflicts_before\":"<<audit.conflicts_before<<",\"conflicts_after\":"<<audit.conflicts_after
          <<",\"new_conflicts\":"<<audit.new_conflicts<<",\"worsened_conflicts\":"<<audit.worsened
          <<",\"protected_conflicts_after\":"<<audit.protected_conflicts_after
          <<",\"local_repair_steps\":"<<audit.steps<<",\"changed_pixels\":"<<changed
          <<",\"coverage_unchanged\":true}\n";
    finish(report);
    // A private proposal must pass the decoded PNG guard before export.
    if (accepted || (private_proposal && changed && audit.measured && audit.after<audit.before)) {
        std::vector<double> alpha(size,1.);
        if (allow_partial)
            for (std::size_t p=0;p<size;++p)
                alpha[p]=prior[4*p+3]/255.;
        write_fractional_coverage_png(output/"transition-preview.png",rgb,alpha);
        write_rgb_png(output/"observed-transition-mask.png",mask);
    }
}

void finish_selected_boundaries(std::ostream &diagnostics, const fs::path &selected,const SeamProjectionEvidence &reference,
        const SeamSamples &samples,std::size_t w,std::size_t h,const std::optional<fs::path> &local,
        std::span<const panorama::fisheye_cli::RimCell> rim,
        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> witnesses,
        panorama::fisheye_cli::ColourAudit &current) {
    if (!current.safe || !current.conflicts_after)
        return;
    int width=0,height=0,channels=0;
    SeamProjectionEvidence accepted{reference.sources,{nullptr,stbi_image_free},reference.gains};
    accepted.rgba.reset(stbi_load(selected.string().c_str(),&width,&height,&channels,4));
    require(accepted.rgba && channels==4 && std::size_t(width)==w && std::size_t(height)==h,
            "Seam follow-up requires the exact selected RGBA grid");
    const auto size=w*h;
    const std::span<const std::uint8_t> pixels(accepted.rgba.get(),4*size);
    const auto locked=colour_locks(w,h,local,rim,witnesses);
    std::vector<std::uint8_t> pinned(size);
    std::vector<double> opacity(size);
    RgbImage candidate{w,h,std::vector<std::uint8_t>(3*size)};
    for (std::size_t p=0;p<size;++p) {
        const auto rgba=pixels.data()+4*p;
        std::copy_n(rgba,3,candidate.pixels.begin()+3*p);
        pinned[p]=locked[p] || rgba[3]!=255;
        opacity[p]=rgba[3]/255.;
    }
    const auto repair=repair_display_seams(candidate,pixels,accepted,samples,{},pinned,{},nullptr,true);
    if (!repair.steps || repair.worsened || repair.new_conflicts || repair.conflicts_after>=repair.conflicts_before)
        return;
    const auto proposal=selected.parent_path()/"followup-seam-trial.png";
    write_fractional_coverage_png(proposal,candidate,opacity);
    const auto local_check=audit_colour_png(diagnostics, proposal,accepted,samples,w,h,local,rim,witnesses,true);
    if (local_check.safe && local_check.conflicts_after<current.conflicts_after) {
        auto final_check=audit_colour_png(diagnostics, proposal,reference,samples,w,h,local,rim,witnesses,true);
        if (final_check.safe && final_check.conflicts_after<current.conflicts_after) {
            fs::copy_file(proposal,selected,fs::copy_options::overwrite_existing);
            final_check.restored_detail_pixels=current.restored_detail_pixels;
            final_check.followup_seam_pixels=local_check.changed_pixels;
            current=std::move(final_check);
        }
    }
    fs::remove(proposal);
}
