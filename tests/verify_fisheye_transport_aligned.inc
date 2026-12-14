#ifdef PANORAMA_HAVE_OPENCV_BLENDING
using NativePairColours = std::array<Color,2>;

std::vector<Color> native_colour_steps(const ColourRasterSamples &source,Color original,
                                       std::size_t p,std::size_t q,std::optional<RepairEdge> common={}) {
    std::set<Color> steps{original};
    Vector start{};
    for(std::size_t c=0;c<3;++c)start[c]=source.linear[original[c]];
    const auto not_clipped=[](const SeamSample &sample){
        const auto code=encode(sample.linear);
        return sample.validity==1 && std::ranges::all_of(code,[](auto x){return x>8 && x<247;});
    };
    for(std::size_t camera=0;camera<source.base.gains.size();++camera){
        if(!not_clipped(source.samples[camera*source.area+p])||
           !not_clipped(source.samples[camera*source.area+q]) ||
           (common && (!not_clipped(source.samples[camera*source.area+common->first]) ||
                       !not_clipped(source.samples[camera*source.area+common->second]))))continue;
        const auto end=*source.measured(std::uint8_t(camera+1),p);
        std::vector<double> events{0.,1.};
        double stop=1.;
        for(std::size_t c=0;c<3;++c){
            const auto delta=end[c]-start[c];
            if (std::abs(delta)<=1e-12)continue;
            stop=std::min(stop,local_rgb_limit/std::abs(delta));
            const auto first=std::min(original[c],encode(end)[c]);
            const auto last=std::max(original[c],encode(end)[c]);
            for(int code=first;code<=std::min(254,int(last));++code){
                const auto t=(srgb_to_linear((code+.5)/255.)-start[c])/delta;
                if(t>0. && t<1.)events.push_back(t);
            }
        }
        // Each interval between sRGB rounding events has one distinct
        // encoded RGB. Testing its midpoint searches the ray without a step-size parameter.
        events.push_back(stop);
        std::ranges::sort(events);
        const auto add=[&](double t){
            Vector rgb{};
            for(std::size_t c=0;c<3;++c)rgb[c]=std::lerp(start[c],end[c],t);
            const auto value=encode(rgb);
            for(std::size_t c=0;c<3;++c)
                if((value[c]==0 || value[c]==255) && value[c]!=original[c])return;
            steps.insert(value);
        };
        for(std::size_t i=1;i<events.size() && events[i-1]<stop;++i)
            add((events[i-1]+std::min(events[i],stop))*.5);
        add(stop);
    }
    return {steps.begin(),steps.end()};
}

std::optional<NativePairColours> paired_native_colour(const ColourRasterSamples &source,
        std::span<const std::uint8_t> rgba,RepairEdge edge,std::span<const std::size_t> locked,std::size_t width) {
    constexpr auto detail_limit=NativeBlendConfig{}.maximum_native_gradient;
    const auto [p,q]=edge;
    const auto read=[&](std::size_t pixel){
        const auto *c=rgba.data()+4*pixel;
        return Color{c[0],c[1],c[2]};
    };
    using Range=std::pair<Vector,Vector>;
    const auto interval=[&](std::size_t a,std::size_t b) ->std::optional<Range> {
        std::optional<Range> measured;
        for(const auto owner:{source.owner(a),source.owner(b)}){
            const auto x=source.measured(owner,a),y=source.measured(owner,b);
            if(!x||!y)continue;
            const Vector difference{(*x)[0]-(*y)[0],(*x)[1]-(*y)[1],(*x)[2]-(*y)[2]};
            if(!measured)measured=Range{difference,difference};
            else for(std::size_t k=0;k<3;++k){
                measured->first[k]=std::min(measured->first[k],difference[k]);
                measured->second[k]=std::max(measured->second[k],difference[k]);
            }
        }
        return measured;
    };
    const auto gradient=[&](Color a,Color b){
        return Vector{source.linear[a[0]]-source.linear[b[0]],source.linear[a[1]]-source.linear[b[1]],
                      source.linear[a[2]]-source.linear[b[2]]};
    };
    const auto excess=[](const Range& measured,Vector proposed){
        double worst=0.;
        for(std::size_t k=0;k<3;++k)
            worst=std::max({worst,measured.first[k]-proposed[k],proposed[k]-measured.second[k]});
        return worst;
    };
    const auto options=[&](std::size_t a,std::size_t b){
        const auto original=read(a);
        if(std::ranges::binary_search(locked,a))return std::vector{original};
        auto choices=native_colour_steps(source,original,a,b);
        const auto x=a%width;
        const std::array adjacent{a-x+(x+1)%width,a-x+(x+width-1)%width,a>=width?a-width:source.area,
                                  a+width<source.area?a+width:source.area};
        for(const auto other:adjacent){
            if(other==b||other==source.area||!source.owner(other))continue;
            const auto fixed=read(other);
            const auto before=gradient(original,fixed);
            const auto allowed=interval(a,other);
            std::erase_if(choices,[&](Color proposal){
                if(proposal==original)return false;
                if(!allowed)return true;
                const auto after=gradient(proposal,fixed);
                const auto violation=excess(*allowed,after);
                if(violation>local_rgb_limit&&violation>excess(*allowed,before)+1e-12)return true;
                for(std::size_t k=0;k<3;++k)
                    if(std::abs(before[k])>=detail_limit&&after[k]*before[k]<=0.)return true;
                return false;
            });
        }
        return choices;
    };
    const auto measured=interval(p,q);
    if(!measured)return {};
    const auto a=read(p),b=read(q);
    const auto first=options(p,q),second=options(q,p);
    if(first.size()==1&&second.size()==1)return {};
    const auto cost=[&](Color previous,Color proposed){
        const auto delta=gradient(previous,proposed);
        return delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2];
    };
    double best=std::numeric_limits<double>::infinity();
    std::optional<NativePairColours> selected;
    for(const auto x:first)for(const auto y:second)
        if((x!=a||y!=b)&&excess(*measured,gradient(x,y))<=local_rgb_limit){
            const auto score=cost(x,a)+cost(y,b);
            if(score<best){
                best=score;
                selected=NativePairColours{x,y};
            }
        }
    return selected;
}

using JointColourPatch=std::vector<std::pair<std::size_t,Color>>;

// Keep the samples on their registered rays. The domains contain colours
// between the encoded incumbent and observations shared by both seam ends.
std::optional<JointColourPatch> joint_native_colours(const ColourRasterSamples &source,
        std::span<const std::uint8_t> rgba,RepairEdge edge,std::span<const std::size_t> locked,std::size_t width) {
    constexpr std::size_t max_states=3000;
    constexpr auto detail_limit=NativeBlendConfig{}.maximum_native_gradient;
    const auto [p,q]=edge;
    const auto read=[&](std::size_t pixel){
        const auto *c=rgba.data()+4*pixel;
        return Color{c[0],c[1],c[2]};
    };
    const auto adjacent=[&](std::size_t a){
        const auto x=a%width;
        return std::array{a-x+(x+1)%width,a-x+(x+width-1)%width,a>=width?a-width:source.area,
                          a+width<source.area?a+width:source.area};
    };
    std::set<std::size_t> region{p,q};
    for(int ring=0;ring<2;++ring) {
        auto expanded=region;
        for(const auto a:region)for(const auto b:adjacent(a))
            if(b!=source.area && source.owner(b) && !std::ranges::binary_search(locked,b))
                expanded.insert(b);
        region=std::move(expanded);
    }
    const auto gradient=[&](Color a,Color b){
        return Vector{source.linear[a[0]]-source.linear[b[0]],source.linear[a[1]]-source.linear[b[1]],
                      source.linear[a[2]]-source.linear[b[2]]};
    };
    const auto cost=[&](Color a,Color b){
        const auto g=gradient(a,b);
        return g[0]*g[0]+g[1]*g[1]+g[2]*g[2];
    };
    struct Node {std::size_t pixel;std::vector<Color> colours;};
    std::vector<Node> nodes;
    for(const auto pixel:region) {
        const auto original=read(pixel);
        auto colours=std::ranges::binary_search(locked,pixel) ? std::vector{original}
            : native_colour_steps(source,original,pixel,p,edge);
        std::ranges::stable_sort(colours,[&](Color a,Color b){return cost(a,original)<cost(b,original);});
        nodes.push_back({pixel,std::move(colours)});
    }
    const auto count=nodes.size();
    const auto index=[&](std::size_t p){
        const auto at=std::ranges::lower_bound(nodes,p,{},&Node::pixel);
        return at==nodes.end()||at->pixel!=p ? count : std::size_t(at-nodes.begin());
    };
    struct Constraint {
        std::size_t first,second,cols;
        std::vector<std::uint8_t> valid;
    };
    std::vector<Constraint> constraints;
    using Domains=std::vector<std::vector<std::size_t>>;
    Domains initial(count);
    for(std::size_t i=0;i<count;++i) {
        auto &domain=initial[i];
        const auto &[pixel,colours]=nodes[i];
        domain.resize(colours.size());
        for(std::size_t k=0;k<domain.size();++k)domain[k]=k;
        for(const auto b:adjacent(pixel)) {
            if(b==source.area||!source.owner(b))continue;
            const auto j=index(b);
            if(j<=i)continue;
            Vector lo{},hi{};
            bool supported=false;
            for(const auto owner:{source.owner(pixel),source.owner(b)}){
                const auto a=source.measured(owner,pixel),c=source.measured(owner,b);
                if(!a||!c)continue;
                for(std::size_t k=0;k<3;++k){
                    const auto value=(*a)[k]-(*c)[k];
                    lo[k]=supported?std::min(lo[k],value):value;
                    hi[k]=supported?std::max(hi[k],value):value;
                }
                supported=true;
            }
            const auto a0=read(pixel),b0=read(b);
            const auto prior=gradient(a0,b0);
            const bool target=std::minmax(pixel,b)==std::minmax(p,q);
            double maximum=local_rgb_limit;
            if(!target)for(std::size_t k=0;k<3;++k)
                maximum=std::max({maximum,lo[k]-prior[k],prior[k]-hi[k]});
            const auto allows=[&](Color a,Color b){
                if(!target && a==a0 && b==b0)return true;
                if(!supported)return false;
                const auto next=gradient(a,b);
                for(std::size_t k=0;k<3;++k)
                    if(lo[k]-next[k]>maximum+1e-12||next[k]-hi[k]>maximum+1e-12||
                       (!target&&std::abs(prior[k])>=detail_limit&&next[k]*prior[k]<=0.))
                        return false;
                return true;
            };
            if(j==count) {
                std::erase_if(domain,[&](std::size_t k){return !allows(colours[k],b0);});
            } else {
                const auto &others=nodes[j].colours;
                Constraint c{i,j,others.size(),{}};
                c.valid.reserve(colours.size()*others.size());
                for(const auto a:colours)for(const auto b:others)c.valid.push_back(allows(a,b));
                constraints.push_back(std::move(c));
            }
        }
        if(domain.empty())return {};
    }
    const auto propagate=[&](Domains &domains){
        bool edited;
        do {
            edited=false;
            for(const auto &c:constraints){
                auto &a=domains[c.first],&b=domains[c.second];
                const auto valid=[&](std::size_t i,std::size_t j){return c.valid[i*c.cols+j];};
                const auto removed_a=std::erase_if(a,[&](std::size_t i){
                    return std::ranges::none_of(b,[&](std::size_t j){return valid(i,j);});
                });
                const auto removed_b=std::erase_if(b,[&](std::size_t j){
                    return std::ranges::none_of(a,[&](std::size_t i){return valid(i,j);});
                });
                if(a.empty()||b.empty())return false;
                edited|=removed_a||removed_b;
            }
        }while(edited);
        return true;
    };
    std::size_t states=0;
    const auto search=[&](const auto &self,Domains &domains)->bool{
        if(states>=max_states)return false;
        ++states;
        if(!propagate(domains))return false;
        auto next=count;
        for(std::size_t i=0;i<count;++i)
            if(domains[i].size()>1&&(next==count||domains[i].size()<domains[next].size()))
                next=i;
        if(next==count)return true;
        for(const auto value:domains[next]){
            auto trial=domains;
            trial[next]={value};
            if(self(self,trial)){domains=std::move(trial);return true;}
            if(states>=max_states)break;
        }
        return false;
    };
    if(!search(search,initial))return {};
    JointColourPatch selected;
    for(std::size_t i=0;i<count;++i){
        const auto pixel=nodes[i].pixel;
        const auto colour=nodes[i].colours[initial[i].front()];
        if(colour!=read(pixel))selected.emplace_back(pixel,colour);
    }
    return selected.empty()?std::nullopt:std::optional(std::move(selected));
}

struct TransportedToneUpdate {
    fs::path raster;
    panorama::fisheye_cli::ColourAudit audit;
    std::size_t details;
};

template<class CheckDetails>
std::optional<TransportedToneUpdate> improve_transported_tone(
        const fs::path &scratch,const fs::path &guarded,const SeamProjectionEvidence &physical,
        const SeamSamples &samples,std::size_t w,std::size_t h,
        const panorama::fisheye_cli::FactorySeamGeometry &geometry,
        const panorama::fisheye_cli::ColourAudit &before,
        const panorama::fisheye_cli::MixedRasterCheck &orientation,
        const CheckDetails &check_details) {
    using namespace panorama::fisheye_cli;
    const auto area=w*h;
    const auto read_rgba=[&](const fs::path &path) {
        int rw=0,rh=0,channels=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> bytes(
            stbi_load(path.string().c_str(),&rw,&rh,&channels,4),stbi_image_free);
        require(bytes && rw==int(w) && rh==int(h) && channels==4,"Transport follow-up needs the exact RGBA raster");
        return bytes;
    };
    std::set<RepairEdge> aligned;
    for(const auto &edge:geometry.edges)
        if(edge.primary==FactoryEdgeStatus::aligned)
            aligned.insert(std::minmax(edge.from,edge.to));
    std::vector<RepairEdge> eligible;
    std::vector<std::size_t> locked;
    std::set<RepairEdge> before_edges;
    for(const auto &edge:before.residuals) {
        const auto key=std::minmax(edge.from,edge.to);
        before_edges.insert(key);
        if(!edge.subpixel_witness && !edge.clipped_owner_mask && aligned.contains(key))
            eligible.emplace_back(key);
        else
            locked.insert(locked.end(),{edge.from,edge.to});
    }
    std::ranges::sort(eligible);
    auto report_status=std::string_view("no_confirmed_residual");
    std::size_t full_conflicts=before.conflicts_after,accepted_patches=0,isolated_trials=0,isolated_accepted=0;
    std::optional<TransportedToneUpdate> result;
    std::size_t paired_steps=0,joint_steps=0;
    if(!eligible.empty()) {
        const auto stage=scratch/"transport-aligned-followup";
        const auto full=stage/"candidate.png";
        const SeamProjectionEvidence prior{physical.sources,read_rgba(guarded),physical.gains};
        const auto audit=[&](const fs::path &path)->std::optional<TransportedToneUpdate> {
            const auto relative=audit_colour_png(path,prior,samples,w,h,{},{},{},true);
            if(!relative.safe || relative.conflicts_before!=before.conflicts_after ||
                    relative.conflicts_after>=before.conflicts_after ||
                    relative.unmeasured_cross_edges!=before.unmeasured_cross_edges ||
                    relative.seam_energy_after>=before.seam_energy_after)
                return {};
            const auto pixels=read_rgba(path);
            if(std::ranges::any_of(locked,[&](auto p) {
                return !std::equal(pixels.get()+4*p,pixels.get()+4*p+4,prior.rgba.get()+4*p);
            }))return {};
            auto cumulative=audit_colour_png(path,physical,samples,w,h,{},{},{},true);
            const auto [raw_checks,raw_weakened]=check_details(path,physical);
            if(!cumulative.safe || raw_weakened || check_details(path,prior).second ||
                    cumulative.conflicts_after!=relative.conflicts_after ||
                    cumulative.unmeasured_cross_edges!=before.unmeasured_cross_edges)
                return {};
            std::set<RepairEdge> after_edges;
            for(const auto &edge:relative.residuals) {
                const auto k=std::minmax(edge.from,edge.to);
                if(!before_edges.contains(k))return {};
                after_edges.insert(k);
            }
            for(const auto &edge:before_edges)
                if(!after_edges.contains(edge)&&!std::ranges::binary_search(eligible,edge))return {};
            return TransportedToneUpdate{path,std::move(cumulative),raw_checks};
        };
        (void)try_aligned_tone(stage,guarded,prior,samples,w,h,{},before,eligible,{},locked);
        report_status="raster_guard_refused";
        if(fs::is_regular_file(full)) {
            constrain_factory_blend_edges(full,prior,samples,w,h,true);
            if(auto verified=audit(full)) {
                full_conflicts=verified->audit.conflicts_after;
                if(orientation(guarded,full)) {
                    result=std::move(verified);
                    report_status="adopted";
                } else {
                    report_status="orientation_guard_refused";
                    const auto full_bytes=read_rgba(full);
                    cv::Mat difference=cv::Mat::zeros(int(h),int(w),CV_8UC1);
                    bool touches_meridian=false;
                    for(std::size_t p=0;p<area;++p)
                        if(!std::equal(full_bytes.get()+4*p,full_bytes.get()+4*p+3,prior.rgba.get()+4*p)){
                            difference.ptr<std::uint8_t>()[p]=255;
                            touches_meridian|=p%w==0||p%w==w-1;
                        }
                    // A periodic component must be treated as one unit. The
                    // aligned solver already pins the meridian, so only
                    // consider splitting if the decoded output confirms it.
                    if(!touches_meridian) {
                        cv::Mat components;
                        const int count=cv::connectedComponents(difference,components,8,CV_32S);
                        std::vector<std::vector<std::size_t>> pixels(std::size_t(count),std::vector<std::size_t>{});
                        for(std::size_t p=0;p<area;++p)
                            if(const auto label=components.ptr<int>()[p])pixels[label].push_back(p);
                        std::set<RepairEdge> remaining;
                        for(const auto &edge:verified->audit.residuals)remaining.insert(std::minmax(edge.from,edge.to));
                        std::map<int,std::vector<RepairEdge>> useful;
                        for(const auto &[p,q]:eligible)
                            if(!remaining.contains({p,q})) {
                                const auto label=std::max(components.ptr<int>()[p],components.ptr<int>()[q]);
                                if(label)useful[label].emplace_back(p,q);
                            }
                        std::vector<int> order;
                        for(const auto &[label,value]:useful)order.push_back(label);
                        std::ranges::sort(order,[&](auto a,auto b){
                            const auto first=useful.at(a).size(),second=useful.at(b).size();
                            return first!=second?first>second:a<b;
                        });
                        const auto restricted=stage/"restricted.png";
                        RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)},alpha=rgb;
                        for(std::size_t p=0;p<area;++p) {
                            std::copy_n(prior.rgba.get()+4*p,3,rgb.pixels.data()+3*p);
                            std::fill_n(alpha.pixels.data()+3*p,3,prior.rgba.get()[4*p+3]);
                        }
                        const auto test_raster=[&] {
                            write_coverage_png(restricted,rgb,alpha);
                            auto verified_part=audit(restricted);
                            if(!verified_part || (result && verified_part->audit.conflicts_after>=result->audit.conflicts_after) ||
                                    !orientation(guarded,restricted))return false;
                            const auto accepted=stage/("accepted-"+std::to_string(accepted_patches)+".png");
                            fs::copy_file(restricted,accepted);
                            verified_part->raster=accepted;
                            result=std::move(verified_part);
                            ++accepted_patches;
                            return true;
                        };
                        const auto copy_component=[&](int label,const std::uint8_t *rgba) {
                            for(const auto p:pixels[label])std::copy_n(rgba+4*p,3,rgb.pixels.data()+3*p);
                        };
                        std::vector<int> deferred;
                        for(const auto label:order) {
                            copy_component(label,full_bytes.get());
                            if(test_raster())continue;
                            copy_component(label,prior.rgba.get());
                            if(useful.at(label).size()>1)deferred.push_back(label);
                        }
                        for(const auto label:deferred) {
                            for(const auto &edge:useful.at(label)) {
                                ++isolated_trials;
                                const auto proposal=stage/("edge-"+std::to_string(edge.first)+"-"+std::to_string(edge.second));
                                try {
                                    (void)try_aligned_tone(proposal,guarded,prior,samples,w,h,{},before,
                                                           std::span(&edge,std::size_t{1}),{},locked);
                                    const auto file=proposal/"candidate.png";
                                    if(!fs::is_regular_file(file))continue;
                                    constrain_factory_blend_edges(file,prior,samples,w,h,true);
                                    const auto isolated=read_rgba(file);
                                    copy_component(label,isolated.get());
                                    if(test_raster()) {
                                        ++isolated_accepted;
                                        break;
                                    }
                                    copy_component(label,prior.rgba.get());
                                } catch(const std::exception &error) {
                                    copy_component(label,prior.rgba.get());
                                    std::cerr<<"Isolated tone trial retained the verified raster: "<<error.what()<<'\n';
                                    break;
                                }
                            }
                        }
                        if(result)report_status="adopted_with_orientation_guard";
                    }
                }
            }
        }
        // Try the closest encodable colours on verified adjacent rays after
        // the wider solver. Leave every adopted or unproved endpoint pinned.
        fs::create_directories(stage);
        auto incumbent=read_rgba(result?result->raster:guarded);
        const ColourRasterSamples observed{prior,samples,area};
        RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)},alpha=rgb;
        for(std::size_t i=0;i<area;++i)
            std::fill_n(alpha.pixels.begin()+3*i,3,incumbent.get()[4*i+3]);
        auto selection_locked=locked;
        std::ranges::sort(selection_locked);
        for(const auto &edge:eligible) {
            const auto bytes=std::span<const std::uint8_t>(incumbent.get(),4*area);
            const auto paired=paired_native_colour(observed,bytes,edge,selection_locked,w);
            if(!paired)continue;
            for(std::size_t i=0;i<area;++i)std::copy_n(incumbent.get()+4*i,3,rgb.pixels.data()+3*i);
            std::copy_n((*paired)[0].begin(),3,rgb.pixels.data()+3*edge.first);
            std::copy_n((*paired)[1].begin(),3,rgb.pixels.data()+3*edge.second);
            const auto staged=stage/"paired.png";
            write_coverage_png(staged,rgb,alpha);
            auto checked=audit(staged);
            if(!checked || (result && checked->audit.conflicts_after>=result->audit.conflicts_after) ||
               !orientation(guarded,staged))continue;
            const auto output=stage/"paired-selected.png";
            fs::copy_file(staged,output,fs::copy_options::overwrite_existing);
            checked->raster=output;
            incumbent=read_rgba(output);
            result=std::move(checked);
            selection_locked.insert(selection_locked.end(),{edge.first,edge.second});
            std::ranges::sort(selection_locked);
            ++paired_steps;
        }
        if(paired_steps)report_status="adopted_with_encoded_pair";
        for(const auto &edge:eligible) {
            if(result&&!std::ranges::any_of(result->audit.residuals,[&](const auto &remaining){
                return std::minmax(remaining.from,remaining.to)==std::minmax(edge.first,edge.second);
            }))continue;
            const auto bytes=std::span<const std::uint8_t>(incumbent.get(),4*area);
            const auto patch=joint_native_colours(observed,bytes,edge,selection_locked,w);
            if(!patch)continue;
            for(std::size_t i=0;i<area;++i)std::copy_n(incumbent.get()+4*i,3,rgb.pixels.data()+3*i);
            for(const auto &[point,code]:*patch)std::copy_n(code.begin(),3,rgb.pixels.data()+3*point);
            const auto staging=stage/"joint.png";
            write_coverage_png(staging,rgb,alpha);
            auto checked=audit(staging);
            if(!checked || (result && checked->audit.conflicts_after>=result->audit.conflicts_after) ||
               !orientation(guarded,staging))continue;
            const auto output=stage/"joint-selected.png";
            fs::copy_file(staging,output,fs::copy_options::overwrite_existing);
            checked->raster=output;
            incumbent=read_rgba(output);
            result=std::move(checked);
            for(const auto &[point,code]:*patch)selection_locked.push_back(point);
            std::ranges::sort(selection_locked);
            ++joint_steps;
        }
        if(joint_steps)report_status="adopted_with_encoded_patch";
    }
    std::ofstream ledger(scratch/"transport-followup.json");
    ledger<<"{\"status\":\""<<report_status<<"\",\"eligible\":"<<eligible.size()
          <<",\"before\":"<<before.conflicts_after<<",\"full_candidate\":"<<full_conflicts
          <<",\"after\":"<<(result?result->audit.conflicts_after:before.conflicts_after)
          <<",\"retained_patches\":"<<accepted_patches;
    if(isolated_trials)ledger<<",\"isolated_trials\":"<<isolated_trials<<",\"isolated_accepted\":"<<isolated_accepted;
    if(paired_steps) ledger<<",\"paired_steps\":"<<paired_steps;
    if(joint_steps) ledger<<",\"joint_steps\":"<<joint_steps;
    ledger<<"}\n";
    finish(ledger);
    return result;
}
#endif
