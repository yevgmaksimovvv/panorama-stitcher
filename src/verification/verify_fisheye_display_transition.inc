panorama::fisheye_cli::DisplayTransitionAudit render_display_transition(std::ostream &diagnostics,
        const panorama::fisheye_cli::DisplayTransitionRequest &request,const fs::path &verified_base,
        const panorama::fisheye_cli::ColourAudit &proof,const SeamProjectionEvidence &base,
        const SeamSamples &samples,std::size_t w,std::size_t h,
        const std::optional<fs::path> &local,
        std::span<const panorama::fisheye_cli::RimCell> rim,
        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> subpixel) {
    const auto area=w*h;
    const auto read=[&](const fs::path &path) {
        int width=0,height=0,n=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> data(
            stbi_load(path.string().c_str(),&width,&height,&n,4),stbi_image_free);
        require(data && width==int(w) && height==int(h),"Display transition has an incompatible direction chart");
        return data;
    };
    auto observed=read(verified_base);
    const auto inferred=request.inferred_mask ? read(*request.inferred_mask)
                                              : decltype(observed)(nullptr,stbi_image_free);
    const auto table=panorama::detail::native_fisheye::linear_table();
    std::vector<Color> display(area),initial(area);
    std::vector<std::uint8_t> alpha(area),protect(area),influence(area);
    for (std::size_t p=0;p<area;++p) {
        const auto v=observed.get()+4*p;
        const auto m=inferred ? inferred.get()+4*p : nullptr;
        display[p]=initial[p]={v[0],v[1],v[2]};
        alpha[p]=v[3];
        protect[p]=v[3]!=255 || (m && (m[0] || m[1] || m[2]));
    }
    const auto reserved=colour_locks(w,h,local,rim,subpixel);
    for (const auto &edge:proof.residuals)
        if (edge.subpixel_witness)
            protect[edge.from]=protect[edge.to]=1;

    const auto owner=[&](std::size_t p) {return int(base.sources.pixels[3*p+1])-1;};
    const auto sees=[&](int frame,std::size_t p) {
        return frame>=0 && samples[std::size_t(frame)*area+p].validity==1;
    };
    const auto raw=[&](int frame,std::size_t p) {
        auto value=samples[std::size_t(frame)*area+p].linear;
        for (std::size_t c=0;c<3;++c)
            value[c]*=base.gains[frame].value()[c];
        return value;
    };
    const auto decoded=[&](Color value) {return Vector{table[value[0]],table[value[1]],table[value[2]]};};
    std::vector<double> horizontal(h);
    for (std::size_t row=0;row<h;++row)
        horizontal[row]=std::sin(std::numbers::pi*(row+.5)/h);
    const auto neighbours=[&](std::size_t p, auto visit) {
        const auto row=p/w,x=p%w;
        visit(row*w+(x+w-1)%w,horizontal[row]);
        visit(row*w+(x+1)%w,horizontal[row]);
        if (row)visit(p-w,1.);
        if (row+1<h)visit(p+w,1.);
    };
    const auto blocked=protect;
    for (std::size_t p=0;p<area;++p)
        if (blocked[p])
            neighbours(p,[&](auto q,double){protect[q]=1;});
    auto physical_protection=request.refine_flat_edges ? protect : std::vector<std::uint8_t>{};
    if (request.refine_flat_edges) {
        const auto geometry=colour_locks(w,h,local,rim);
        for (std::size_t p=0;p<area;++p)
            physical_protection[p]|=geometry[p];
    }
    for (std::size_t p=0;p<area;++p)
        protect[p]|=reserved[p];

    struct TrialRegion {int first,second;std::vector<std::size_t> seeds;};
    std::map<std::pair<int,int>,std::vector<std::size_t>> endpoints;
    for (const auto &e:proof.residuals)
        if (!e.subpixel_witness) {
            const auto f=int(std::min(e.first_frame,e.second_frame)),g=int(std::max(e.first_frame,e.second_frame));
            auto &pixels=endpoints[{f,g}];
            pixels.push_back(e.from);
            pixels.push_back(e.to);
        }
    std::vector<TrialRegion> groups;
    for (auto &[pair,list]:endpoints) {
        const auto [f,g]=pair;
        std::set<std::size_t> remaining(list.begin(),list.end());
        while (!remaining.empty()) {
            std::vector<std::size_t> group{*remaining.begin()};
            remaining.erase(group.front());
            for (std::size_t i=0;i<group.size();++i)
                neighbours(group[i],[&](std::size_t q,double) {
                    if (remaining.erase(q)) group.push_back(q);
                });
            groups.push_back({f,g,std::move(group)});
        }
    }
    const auto excess=[&](std::size_t p,std::size_t q,Color rp,Color rq)->std::optional<double> {
        const auto f=owner(p),g=owner(q);
        if (!sees(f,p) || !sees(g,q))return {};
        const bool a=sees(f,q),b=sees(g,p);
        if (!a && !b)return {};
        const auto left=raw(f,p),right=raw(g,q);
        const auto al=a?raw(f,q):Vector{},br=b?raw(g,p):Vector{};
        double error=0.;
        for (std::size_t i=0;i<3;++i) {
            const auto grad=std::max(a ? std::abs(left[i]-al[i]) : 0.,b ? std::abs(right[i]-br[i]) : 0.);
            error=std::max(error,std::abs(table[rp[i]]-table[rq[i]])-grad);
        }
        return error;
    };
    const auto walk=[&](auto check) {
        for (std::size_t p=0;p<area;++p) {
            check(p,p-p%w+(p%w+1)%w);
            if (p+w<area)check(p,p+w);
        }
    };
    const auto count_conflicts=[&](std::span<const Color> rgb) {
        std::size_t count=0;
        walk([&](auto a,auto b) {
            if (owner(a)!=owner(b))
                count+=excess(a,b,rgb[a],rgb[b]).value_or(0.)>.06;
        });
        return count;
    };
    const auto before_conflicts=count_conflicts(initial);

    using Queue=std::priority_queue<std::pair<double,std::size_t>,
        std::vector<std::pair<double,std::size_t>>,std::greater<>>;
    const auto nominal=std::max<std::size_t>(1,w/64);
    std::ofstream report(request.output/"transition-trials.ndjson");
    report<<std::setprecision(17);
    std::size_t accepted=0,accepted_multiband=0;
    const auto fixed_protect=protect;
    constexpr int multiband_phase=3;
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
    constexpr std::array phases{multiband_phase,0,1,2};
#else
    constexpr std::array phases{0,1,2};
#endif
    for (const int phase:phases) {
        const bool project=phase==1 || phase==2;
        if (phase>=2)protect=fixed_protect;
        for (const auto &group:groups) {
            if (phase==multiband_phase && std::ranges::none_of(group.seeds,[&](auto p) {
                bool conflict=false;
                neighbours(p,[&](auto q,double) {
                    if (owner(p)!=owner(q) && std::ranges::find(group.seeds,q)!=group.seeds.end())
                        conflict|=excess(p,q,display[p],display[q]).value_or(0.)>.06;
                });
                return conflict;
            }))
                continue;
            const auto eligible=[&](std::size_t p) {
                const auto frame=owner(p);
                return !protect[p] && (frame==group.first || frame==group.second) && sees(group.first,p) && sees(group.second,p);
            };
            for (const auto radius:{nominal/2,nominal,2*nominal}) {
                if (!radius)continue;
                const double limit=radius;
                const auto far=std::numeric_limits<double>::infinity();
                std::vector<double> distance(area,far);
                std::vector<std::size_t> band;
                Queue open;
                for (const auto p:group.seeds)
                    if (eligible(p)) {distance[p]=0.;open.emplace(0.,p);}
                while (!open.empty()) {
                    const auto [d,p]=open.top();open.pop();
                    if (d!=distance[p])continue;
                    band.push_back(p);
                    neighbours(p,[&](std::size_t q,double step) {
                        if (d+step<limit && d+step<distance[q] && eligible(q)) {
                            distance[q]=d+step;
                            open.emplace(d+step,q);
                        }
                    });
                }

                std::map<std::size_t,Color> proposal;
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
                if (phase==multiband_phase) {
                    if (band.empty())
                        continue;
                    const auto longitude=int(w),anchor=int(group.seeds.front()%w);
                    const auto unwrap=[&](auto p) {
                        return (int(p%w)-anchor+longitude+longitude/2)%longitude-longitude/2;
                    };
                    int left=unwrap(band.front()),right=left,top=int(band.front()/w),bottom=top;
                    for (const auto p:band) {
                        left=std::min(left,unwrap(p));
                        right=std::max(right,unwrap(p));
                        top=std::min(top,int(p/w));
                        bottom=std::max(bottom,int(p/w));
                    }
                    // Keep relative longitudes in one chart. The bounded halo
                    // gives all pyramid levels measured context beyond the band.
                    const auto padding=int(radius);
                    left-=padding;
                    right+=padding;
                    top=std::max(0,top-padding);
                    bottom=std::min(int(h)-1,bottom+padding);
                    const int columns=right-left+1,rows=bottom-top+1;
                    if (columns>longitude/2 || std::size_t(columns)*rows>262144)
                        continue;
                    constexpr double code_scale=4096.;
                    panorama::ported_cv_blend::MultiBandBlender blender(
                        0,int(std::bit_width(radius)-1),CV_32F);
                    blender.prepare(cv::Rect(0,0,columns,rows));
                    for (const auto frame:{group.first,group.second}) {
                        cv::Mat image(rows,columns,CV_16SC3,cv::Scalar::all(0));
                        cv::Mat mask(rows,columns,CV_8UC1,cv::Scalar::all(0));
                        for (int y=0;y<rows;++y)
                            for (int x=0;x<columns;++x) {
                                const auto col=(anchor+left+x+longitude)%longitude;
                                const auto p=std::size_t(y+top)*w+col;
                                if (!sees(frame,p))
                                    continue;
                                const auto owned=owner(p)==frame;
                                const auto sample=owned ? decoded(display[p]) : raw(frame,p);
                                auto &pixel=image.at<cv::Vec3s>(y,x);
                                for (std::size_t c=0;c<3;++c)
                                    pixel[c]=short(std::lround(code_scale*std::clamp(sample[c],0.,1.)));
                                if (owned)
                                    mask.at<std::uint8_t>(y,x)=255;
                            }
                        blender.feed(image,mask,{0,0});
                    }
                    cv::Mat image,valid;
                    blender.blend(image,valid);
                    for (const auto p:band) {
                        const auto x=unwrap(p)-left,y=int(p/w)-top;
                        if (!valid.at<std::uint8_t>(y,x))
                            continue;
                        const auto value=image.at<cv::Vec3s>(y,x);
                        auto mixed=decoded(display[p]);
                        const auto t=1.-distance[p]/limit,weight=t*t*(3.-2.*t);
                        for (std::size_t c=0;c<3;++c)
                            if (display[p][c]>0 && display[p][c]<255)
                                mixed[c]=std::lerp(mixed[c],value[c]/code_scale,weight);
                        const auto rgb=encode(mixed);
                        if (rgb!=display[p])
                            proposal.emplace(p,rgb);
                    }
                } else
#endif
                for (const auto peer:{group.first,group.second}) {
                    std::vector<double> distance_to_peer(area,far);
                    std::vector<std::size_t> donor(area,area);
                    for (const auto p:band)
                        if (owner(p)==peer) {
                            distance_to_peer[p]=0.;
                            donor[p]=p;
                            open.emplace(0.,p);
                        }
                    while (!open.empty()) {
                        const auto [d,p]=open.top();open.pop();
                        if (d!=distance_to_peer[p])continue;
                        neighbours(p,[&](std::size_t q,double step) {
                            if (distance[q]<limit && d+step<limit && d+step<distance_to_peer[q]) {
                                distance_to_peer[q]=d+step;
                                donor[q]=donor[p];
                                open.emplace(d+step,q);
                            }
                        });
                    }
                    const auto smooth=[](double x) {return x*x*(3.-2.*x);};
                    for (const auto p:band) {
                        if (owner(p)==peer || donor[p]==area)continue;
                        const auto q=donor[p];
                        const auto witness=decoded(initial[q]),from=raw(peer,q),to=raw(peer,p);
                        auto rgb=decoded(display[p]);
                        const auto weight=(phase==2 ? 1. : .5)*smooth(1.-distance[p]/limit)*smooth(1.-distance_to_peer[p]/limit);
                        for (std::size_t c=0;c<3;++c)
                            if (display[p][c]>0 && display[p][c]<255)
                                rgb[c]=std::lerp(rgb[c],witness[c]+to[c]-from[c],weight);
                        const auto encoded=encode(rgb);
                        if (encoded!=display[p])
                            proposal.emplace(p,encoded);
                    }
                }
                std::set<std::pair<std::size_t,std::size_t>> touched;
                std::size_t new_clips=0;
                for (const auto &[p,g]:proposal) {
                    neighbours(p,[&](auto q,double){touched.emplace(std::min(p,q),std::max(p,q));});
                    for (std::size_t c=0;c<3;++c)
                        new_clips+=(display[p][c]>0 && g[c]==0) || (display[p][c]<255 && g[c]==255);
                }
                if (project && !proposal.empty()) {
                    struct Domain {Color lo,hi;};
                    struct Edge {std::size_t a,b;Vector allowance;};
                    std::map<std::size_t,std::size_t> slots;
                    std::vector<std::size_t> points;
                    std::vector<Domain> bounds;
                    const auto slot=[&](auto p) {
                        const auto [it,inserted]=slots.emplace(p,points.size());
                        if (inserted) {
                            points.push_back(p);
                            auto lo=display[p],hi=display[p];
                            if (const auto proposed=proposal.find(p);proposed!=proposal.end())
                                for (std::size_t c=0;c<3;++c)
                                    if (lo[c]>0 && lo[c]<255) {
                                        const auto alternative=std::clamp(int(proposed->second[c]),1,254);
                                        lo[c]=std::uint8_t(std::min(int(lo[c]),alternative));
                                        hi[c]=std::uint8_t(std::max(int(hi[c]),alternative));
                                    }
                            bounds.push_back({lo,hi});
                        }
                        return it->second;
                    };
                    const std::set<std::size_t> seed(group.seeds.begin(),group.seeds.end());
                    std::vector<Edge> edges;
                    bool known=true;
                    std::size_t targets=0;
                    for (const auto &[p,q]:touched) {
                        const auto original=excess(p,q,display[p],display[q]);
                        if (!original) {known=false;break;}
                        const auto a=slot(p),b=slot(q);
                        const auto f=owner(p),g=owner(q);
                        const bool target=f!=g && seed.contains(p) && seed.contains(q) && *original>.06;
                        targets+=target;
                        const auto x=raw(f,p),y=raw(g,q);
                        const auto fp=sees(f,q) ? std::optional(raw(f,q)) : std::nullopt;
                        const auto gp=sees(g,p) ? std::optional(raw(g,p)) : std::nullopt;
                        Vector allowance{};
                        for (std::size_t c=0;c<3;++c) {
                            const auto gradient=std::max(fp ? std::abs(x[c]-(*fp)[c]) : 0.,
                                                         gp ? std::abs(y[c]-(*gp)[c]) : 0.);
                            if (f==g && gradient>.06) {
                                bounds[a].lo[c]=bounds[a].hi[c]=display[p][c];
                                bounds[b].lo[c]=bounds[b].hi[c]=display[q][c];
                            }
                            allowance[c]=gradient+(target ? .06 : std::max(.06,*original));
                        }
                        edges.push_back({a,b,allowance});
                    }
                    std::vector<std::vector<std::size_t>> adjacent(points.size());
                    for (std::size_t i=0;i<edges.size();++i) {
                        adjacent[edges[i].a].push_back(i);
                        adjacent[edges[i].b].push_back(i);
                    }
                    const auto tighten=[&](std::vector<Domain> &domains) {
                        std::queue<std::size_t> pending;
                        std::vector<bool> queued(points.size(),true);
                        for (std::size_t p=0;p<points.size();++p)
                            pending.push(p);
                        while (!pending.empty()) {
                            const auto p=pending.front();
                            pending.pop();
                            queued[p]=false;
                            for (const auto i:adjacent[p]) {
                                const auto &edge=edges[i];
                                const auto q=edge.a==p ? edge.b : edge.a;
                                bool updated=false;
                                for (std::size_t c=0;c<3;++c) {
                                    const auto allowed=edge.allowance[c];
                                    const auto low=std::lower_bound(table.begin(),table.end(),table[domains[p].lo[c]]-allowed);
                                    const auto high=std::upper_bound(table.begin(),table.end(),table[domains[p].hi[c]]+allowed);
                                    const auto l=std::max(int(domains[q].lo[c]),int(low-table.begin()));
                                    const auto u=std::min(int(domains[q].hi[c]),int(high-table.begin()-1));
                                    if (l>u)
                                        return false;
                                    updated|=l!=domains[q].lo[c] || u!=domains[q].hi[c];
                                    domains[q].lo[c]=std::uint8_t(l);
                                    domains[q].hi[c]=std::uint8_t(u);
                                }
                                if (updated && !queued[q]) {
                                    pending.push(q);
                                    queued[q]=true;
                                }
                            }
                        }
                        return true;
                    };

                    proposal.clear();
                    if (known && targets && tighten(bounds)) {
                        auto lower=bounds,upper=bounds;
                        for (std::size_t i=0;i<points.size();++i)
                            for (std::size_t c=0;c<3;++c)
                                lower[i].hi[c]=upper[i].lo[c]=
                                    std::clamp(display[points[i]][c],bounds[i].lo[c],bounds[i].hi[c]);
                        const auto run=[&](std::vector<Domain> &d,bool high) {
                            if (!tighten(d))
                                return std::numeric_limits<std::uint64_t>::max();
                            std::uint64_t error=0;
                            for (std::size_t i=0;i<points.size();++i)
                                for (std::size_t c=0;c<3;++c) {
                                    const auto change=int(high ? d[i].hi[c] : d[i].lo[c])-int(display[points[i]][c]);
                                    error+=change*change;
                                }
                            return error;
                        };
                        const auto low_error=run(lower,true),high_error=run(upper,false);
                        if (std::min(low_error,high_error)<std::numeric_limits<std::uint64_t>::max()) {
                            const bool high=low_error<=high_error;
                            for (std::size_t i=0;i<points.size();++i) {
                                const auto p=points[i];
                                const auto rgb=high ? lower[i].hi : upper[i].lo;
                                if (rgb!=display[p])
                                    proposal.emplace(p,rgb);
                            }
                        }
                    }

                    touched.clear();
                    new_clips=0;
                    for (const auto &[p,g]:proposal) {
                        neighbours(p,[&](auto q,double){touched.emplace(std::min(p,q),std::max(p,q));});
                        for (std::size_t c=0;c<3;++c)
                            new_clips+=(display[p][c]>0 && g[c]==0) || (display[p][c]<255 && g[c]==255);
                    }
                }
                const auto chosen=[&](auto p) {return proposal.contains(p) ? proposal.at(p) : display[p];};
                std::size_t bad=0,unknown=0,lost_detail=0,old_failed=0,new_failed=0;
                double energy_gain=0.;
                for (const auto &[p,q]:touched) {
                    const auto a=chosen(p),b=chosen(q);
                    const auto before=excess(p,q,display[p],display[q]),after=excess(p,q,a,b);
                    if (!before || !after) {
                        ++unknown;
                        continue;
                    }
                    bad+=*after>.06 && *after>*before;
                    if (owner(p)==owner(q)) {
                        const auto expected=raw(owner(p),p),next=raw(owner(q),q);
                        for (std::size_t c=0;c<3;++c) {
                            if (std::abs(expected[c]-next[c])>.06)
                                lost_detail+=(int(a[c])-int(b[c]))!=(int(display[p][c])-int(display[q][c]));
                        }
                    } else {
                        old_failed+=*before>.06;
                        new_failed+=*after>.06;
                    }
                    const auto x=resolved_colour_excess(table,display[p],display[q],*before);
                    const auto y=resolved_colour_excess(table,a,b,*after);
                    const auto change=spherical_edge_length(p,q,w,h)*(x*x-y*y);
                    energy_gain+=owner(p)!=owner(q) ? change : std::min(0.,change);
                }
                const bool take=old_failed>new_failed && energy_gain>0. && !bad && !unknown && !new_clips && !lost_detail;
                if (take) {
                    for (const auto &[p,g]:proposal) {
                        display[p]=g;
                        influence[p]=display[p]!=initial[p] ? 255 : 0;
                        if (phase!=2) {
                            protect[p]=1;
                            neighbours(p,[&](auto q,double){protect[q]=1;});
                        }
                    }
                    ++accepted;
                    accepted_multiband+=phase==multiband_phase;
                }
                report<<"{\"first\":"<<group.first<<",\"second\":"<<group.second<<",\"first_pixel\":"<<group.seeds.front()
                      <<",\"radius\":"<<radius<<",\"proposals\":"<<proposal.size()<<",\"checked_edges\":"<<touched.size()
                      <<",\"old_conflicts\":"<<old_failed<<",\"new_conflicts\":"<<new_failed<<",\"worsened\":"<<bad
                      <<",\"unmeasured\":"<<unknown<<",\"new_clips\":"<<new_clips<<",\"lost_detail\":"<<lost_detail
                      <<",\"energy_gain\":"<<energy_gain<<",\"phase\":"<<phase<<",\"projected\":"<<std::boolalpha<<project<<",\"accepted\":"<<take<<"}\n";
                if (take)break;
            }
        }
    }
    std::size_t flat_refined=0;
    std::set<std::pair<std::size_t,std::size_t>> rechecked_witnesses;
    std::vector<std::size_t> rechecked_pixels;
    if (request.refine_flat_edges) {
        const ColourRasterSamples source{base,samples,area};
        const auto flat_window=[&](int frame,std::size_t centre) {
            constexpr int radius=4;
            if (!sees(frame,centre))return false;
            const auto measured=raw(frame,centre);
            const auto x=int(centre%w),y=int(centre/w);
            if (y<radius || y+radius>=int(h))return false;
            for (int row=y-radius;row<=y+radius;++row)
                for (int col=x-radius;col<=x+radius;++col) {
                    const auto p=std::size_t(row)*w+(col+int(w))%int(w);
                    if (!sees(frame,p))return false;
                    const auto here=raw(frame,p);
                    for (std::size_t c=0;c<3;++c)
                        if (std::abs(measured[c]-here[c])>local_rgb_limit)return false;
                }
            return true;
        };
        const auto domain=[](std::uint8_t old,std::uint8_t first,std::uint8_t second) {
            if (old==0 || old==255)return std::pair(int(old),int(old));
            return std::pair(std::max(1,int(std::min({old,first,second}))),
                             std::min(254,int(std::max({old,first,second}))));
        };
        for (const auto &edge:proof.residuals) {
            const auto p=edge.from,q=edge.to;
            const auto f=owner(p),g=owner(q);
            if (edge.subpixel_witness || f==g || physical_protection[p] || physical_protection[q] ||
                excess(p,q,display[p],display[q]).value_or(0.)<=local_rgb_limit ||
                !flat_window(f,p) || !flat_window(f,q) || !flat_window(g,p) || !flat_window(g,q))
                continue;
            if (!std::ranges::any_of(display[p],[](auto c){return c==255;}) &&
                !std::ranges::any_of(display[q],[](auto c){return c==255;}))
                continue;
            const auto left=raw(f,p),other_left=raw(g,p),right=raw(g,q),other_right=raw(f,q);
            const auto pa=encode(left),qa=encode(other_left),pb=encode(right),qb=encode(other_right);
            auto a=display[p],b=display[q];
            bool possible=true;
            for (std::size_t c=0;c<3 && possible;++c) {
                const auto [lx,hx]=domain(a[c],pa[c],qa[c]);
                const auto [ly,hy]=domain(b[c],pb[c],qb[c]);
                const auto goal=std::midpoint(other_right[c]-left[c],right[c]-other_left[c]);
                const auto allowed=[&](std::size_t at,std::size_t skip,int code) {
                    auto value=display[at];
                    value[c]=std::uint8_t(code);
                    bool safe=true;
                    neighbours(at,[&](auto other,double) {
                        if (other==skip)return;
                        const auto before=excess(at,other,display[at],display[other]);
                        const auto after=excess(at,other,value,display[other]);
                        safe&=before && after && *after<=std::max(local_rgb_limit,*before);
                    });
                    return safe;
                };
                std::optional<std::pair<int,int>> best;
                auto priority=std::pair(std::numeric_limits<double>::infinity(),0);
                for (int x=lx;x<=hx;++x) {
                    if (!allowed(p,q,x))continue;
                    for (int y=ly;y<=hy;++y) {
                        const auto cost=std::pair(std::abs(table[y]-table[x]-goal),
                            (x-int(a[c]))*(x-int(a[c]))+(y-int(b[c]))*(y-int(b[c])));
                        if (cost<priority && allowed(q,p,y)) {priority=cost;best=std::pair{x,y};}
                    }
                }
                possible=best.has_value();
                if (best) {a[c]=std::uint8_t(best->first);b[c]=std::uint8_t(best->second);}
            }
            const auto proposed=[&](std::size_t n) {return n==p ? a : n==q ? b : display[n];};
            if (!possible || excess(p,q,a,b).value_or(1.)>local_rgb_limit)continue;
            for (const auto at:{p,q})
                neighbours(at,[&](auto other,double) {
                    const auto before=excess(at,other,display[at],display[other]);
                    const auto after=excess(at,other,proposed(at),proposed(other));
                    possible&=before && after && *after<=std::max(local_rgb_limit,*before);
                    if (const auto detail=factory_detail_gradient(source,at,other)) {
                        const auto old=factory_luminance(decoded(display[other]))-factory_luminance(decoded(display[at]));
                        const auto revised=factory_luminance(decoded(proposed(other)))-factory_luminance(decoded(proposed(at)));
                        possible&=revised>=std::min(old,*detail-local_rgb_limit) &&
                                  revised<=std::max(old,*detail+local_rgb_limit);
                    }
                });
            std::vector<std::pair<std::size_t,std::size_t>> witnesses;
            for (const auto &witness:subpixel) {
                const auto from=witness.edge.from,to=witness.edge.to;
                if (proposed(from)==display[from] && proposed(to)==display[to])continue;
                if (witness.encoded_conflict || !witness.split_samples ||
                    !sees(owner(from),from) || !sees(owner(to),to)) {possible=false;break;}
                const auto &mid=*witness.split_samples;
                possible&=split_seam_excess(decoded(proposed(from)),decoded(proposed(to)),
                       raw(owner(from),from),raw(owner(to),to),mid[0],mid[1])<=local_rgb_limit;
                witnesses.emplace_back(from,to);
            }
            if (!possible)continue;
            for (auto at:{p,q}) {
                const auto value=proposed(at);
                if (value==display[at])continue;
                display[at]=value;
                influence[at]=value==initial[at]?0:255;
                rechecked_pixels.push_back(at);
            }
            ++flat_refined;
            rechecked_witnesses.insert(witnesses.begin(),witnesses.end());
        }
    }
    finish(report);
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)},blend_mask=rgb;
    std::vector<double> coverage(area);
    for (std::size_t p=0;p<area;++p) {
        std::copy(display[p].begin(),display[p].end(),rgb.pixels.begin()+3*p);
        coverage[p]=alpha[p]/255.;
        std::fill_n(blend_mask.pixels.begin()+3*p,3,influence[p]);
    }
    const auto raster=request.output/"transition-raster.png";
    write_fractional_coverage_png(raster,rgb,coverage);
    write_rgb_png(request.output/"transition-mask.png",blend_mask);
    std::ofstream summary(request.output/"transition-summary.json");
    summary<<"{\"groups\":"<<groups.size()<<",\"accepted_groups\":"<<accepted<<",\"before\":"<<before_conflicts
           <<",\"after\":"<<count_conflicts(display)<<",\"actual_blended_pixels\":"
           <<std::ranges::count_if(influence,[](auto x){return x!=0;});
    if (accepted_multiband)
        summary<<",\"accepted_multiband_groups\":"<<accepted_multiband;
    if (request.refine_flat_edges)
        summary<<",\"flat_edges_refined\":"<<flat_refined
               <<",\"flat_witnesses_rechecked\":"<<rechecked_witnesses.size();
    summary<<"}\n";
    finish(summary);
    const SeamProjectionEvidence previous{base.sources,std::move(observed),base.gains};
    if (!rechecked_pixels.empty()) {
        const auto exact=read(raster);
        for (const auto at:rechecked_pixels)
            require(std::equal(display[at].begin(),display[at].end(),exact.get()+4*at),
                    "Encoded flat tone does not match the source-rechecked RGB");
    }
    auto checked=audit_colour_png(diagnostics, raster,previous,samples,w,h,local,rim,subpixel,false,{},rechecked_pixels);
    require(checked.safe,"Independent transition image replay found a colour or coverage regression");
    require(checked.conflicts_before==before_conflicts && checked.conflicts_after==count_conflicts(display),
            "Independent transition image replay disagrees with the measured seam counts");
    std::ofstream remaining(request.output/"transition-residuals.csv");
    remaining<<"from,to,first,second,excess,subpixel_original_witness\n"<<std::setprecision(17);
    for (const auto &edge:checked.residuals)
        remaining<<edge.from<<','<<edge.to<<','<<edge.first_frame<<','<<edge.second_frame<<','<<edge.after<<','
                 <<edge.subpixel_witness<<'\n';
    finish(remaining);
    const auto unresolved=std::ranges::count_if(checked.residuals,[](const auto &edge){return !edge.subpixel_witness;});
    return {checked.conflicts_before,checked.conflicts_after,std::size_t(unresolved),checked.changed_pixels,
            std::move(checked.residuals),flat_refined,rechecked_witnesses.size()};
}
