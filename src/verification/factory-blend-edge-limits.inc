constexpr std::array factory_luminance_weights{.2126,.7152,.0722};

double factory_luminance(const Vector &rgb) {
    return std::inner_product(rgb.begin(),rgb.end(),factory_luminance_weights.begin(),0.);
}

double factory_encoded_luminance(const std::uint8_t *rgb,const std::array<double,256> &linear) {
    return factory_luminance({linear[rgb[0]],linear[rgb[1]],linear[rgb[2]]});
}

std::optional<double> factory_detail_gradient(const ColourRasterSamples &original,std::size_t p,std::size_t q) {
    const auto first=original.owner(p),second=original.owner(q);
    if (!first || !second) return {};
    const auto a=original.measured(first,p),b=original.measured(first,q);
    if (!a || !b) return {};
    const auto difference=factory_luminance(*b)-factory_luminance(*a);
    if (std::abs(difference)<=local_rgb_limit) return {};
    if (first==second) return difference;
    const auto c=original.measured(second,p),d=original.measured(second,q);
    if (!c || !d) return {};
    const auto alternative=factory_luminance(*d)-factory_luminance(*c);
    if (alternative*difference<=0. || std::abs(alternative)<=local_rgb_limit ||
        std::abs(alternative-difference)>local_rgb_limit) return {};
    return std::midpoint(difference,alternative);
}

std::size_t constrain_factory_blend_edges(std::ostream &diagnostics,const fs::path &selected,const SeamProjectionEvidence &base,
        const SeamSamples &samples,std::size_t width,std::size_t height,bool preserve_detail=false) {
    const auto area=width*height;
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
        stbi_load(selected.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(pixels && channels==4 && std::size_t(w)==width && std::size_t(h)==height,
            "Edge projection requires an exact selected RGBA raster");
    const auto before=base.rgba.get();
    auto *candidate=pixels.get();
    const ColourRasterSamples original{base,samples,area};
    const auto &linear=original.linear;
    const auto encoded_luminance=[&](const std::uint8_t *image,std::size_t p) {
        return factory_encoded_luminance(image+4*p,linear);
    };
    std::vector<std::uint8_t> queued(area);
    std::queue<std::size_t> pending;
    const auto enqueue=[&](std::size_t p) {
        if(!queued[p]) {
            queued[p]=1;
            pending.push(p);
        }
    };
    const auto changed=[&](std::size_t p) {
        return !std::equal(before+4*p,before+4*p+3,candidate+4*p);
    };
    const auto preserve_source_gradient=[&](std::size_t p,std::size_t q) {
        const auto difference=factory_detail_gradient(original,p,q);
        if (!difference) return;
        const auto old=encoded_luminance(before,q)-encoded_luminance(before,p);
        double current=encoded_luminance(candidate,q)-encoded_luminance(candidate,p);
        const auto lower=std::min(old,*difference-local_rgb_limit);
        const auto upper=std::max(old,*difference+local_rgb_limit);
        if (current>=lower && current<=upper) return;
        const auto target=std::clamp(current,lower,upper);
        const auto apply=[&](std::size_t at,double sign) {
            for (std::size_t c=0;c<factory_luminance_weights.size();++c) {
                auto &code=candidate[4*at+c];
                const auto recorded=before[4*at+c];
                const auto factor=sign*factory_luminance_weights[c];
                const auto movement=factor*(linear[recorded]-linear[code]);
                const auto needed=target-current;
                if (movement*needed<=0. || std::abs(needed)<1e-14) continue;
                int next=recorded;
                if (std::abs(movement)>=std::abs(needed)) {
                    int low=0,high=std::abs(int(recorded)-int(code));
                    const int direction=recorded>code ? 1 : -1;
                    while (low<high) {
                        const int step=(low+high)/2;
                        const double update=factor*(linear[code+step*direction]-linear[code]);
                        if (std::abs(update)>=std::abs(needed)) high=step;
                        else low=step+1;
                    }
                    next=code+direction*low;
                }
                current+=factor*(linear[next]-linear[code]);
                code=std::uint8_t(next);
                enqueue(at);
                if (current>=lower && current<=upper) return;
            }
        };
        apply(p,-1.);
        if (!(current>=lower && current<=upper)) apply(q,1.);
        const auto verified=encoded_luminance(candidate,q)-encoded_luminance(candidate,p);
        if (verified<lower || verified>upper)
            for (const auto at:{p,q}) {
                std::copy_n(before+4*at,3,candidate+4*at);
                enqueue(at);
            }
    };
    std::size_t changed_initially=0,locked_restorations=0,channel_edits=0;
    for(std::size_t p=0;p<area;++p) {
        require(candidate[4*p+3]==before[4*p+3],"Edge projection may not change alpha");
        if(!changed(p))
            continue;
        ++changed_initially;
        if(!original.owner(p)) {
            std::copy_n(before+4*p,3,candidate+4*p);
            ++locked_restorations;
            continue;
        }
        for(std::size_t c=0;c<3;++c) {
            auto &code=candidate[4*p+c];
            if((code==0 || code==255) && code!=before[4*p+c]) {
                code=before[4*p+c];
                ++channel_edits;
            }
        }
        if(changed(p))
            enqueue(p);
    }
    const auto constrain=[&](std::size_t p,std::size_t q) {
        if(!changed(p) && !changed(q))
            return;
        const auto f=original.owner(p),g=original.owner(q);
        if(!f || !g)
            return;
        const auto raw=original.gradients(p,q,f,g);
        if(!raw) {
            for(const auto k:{p,q}) {
                if(changed(k)) {
                    std::copy_n(before+4*k,3,candidate+4*k);
                    enqueue(k);
                }
            }
            return;
        }
        const auto limit=std::max(local_rgb_limit,original.excess(before,p,q,*raw));
        for(std::size_t c=0;c<3;++c) {
            const auto pcode=candidate[4*p+c],qcode=candidate[4*q+c];
            if(std::abs(linear[pcode]-linear[qcode])-(*raw)[c]<=limit)
                continue;
            const auto hi=pcode>=qcode?p:q,lo=pcode>=qcode?q:p;
            auto &a=candidate[4*hi+c],&b=candidate[4*lo+c];
            const auto original_a=before[4*hi+c],original_b=before[4*lo+c];
            const auto excess=[&](int x,int y) {
                return linear[x]-linear[y]-(*raw)[c];
            };
            const auto reduce_high=[&] {
                if (a<=original_a || excess(a,b)<=limit)
                    return;
                auto lower=int(original_a),upper=int(a);
                while(lower<upper) {
                    const auto mid=(lower+upper+1)/2;
                    if(excess(mid,b)<=limit) lower=mid; else upper=mid-1;
                }
                if(a!=lower) {
                    a=std::uint8_t(lower);
                    ++channel_edits;
                    enqueue(hi);
                }
            };
            const auto raise_low=[&] {
                if (b>=original_b || excess(a,b)<=limit)
                    return;
                auto lower=int(b),upper=int(original_b);
                while(lower<upper) {
                    const auto mid=(lower+upper)/2;
                    if(excess(a,mid)<=limit) upper=mid; else lower=mid+1;
                }
                if(b!=lower) {
                    b=std::uint8_t(lower);
                    ++channel_edits;
                    enqueue(lo);
                }
            };
            reduce_high();
            raise_low();
            require(excess(a,b)<=limit,"A factory blend edge could not return to the measured range");
        }
        if (preserve_detail)
            preserve_source_gradient(p,q);
    };
    // Every successful update moves an 8-bit channel towards its known
    // feasible original. Queue propagation cannot oscillate or create new RGB.
    while(!pending.empty()) {
        const auto p=pending.front(),row=p-p%width,x=p%width;
        pending.pop();
        queued[p]=0;
        constrain(p,row+(x+width-1)%width);
        constrain(p,row+(x+1)%width);
        if(p>=width)
            constrain(p,p-width);
        if(p+width<area)
            constrain(p,p+width);
    }
    RgbImage restored{width,height,std::vector<std::uint8_t>(3*area)};
    std::vector<double> alpha(area);
    std::size_t retained=0;
    for(std::size_t p=0;p<area;++p) {
        std::copy_n(candidate+4*p,3,restored.pixels.data()+3*p);
        alpha[p]=candidate[4*p+3]/255.;
        retained+=changed(p);
    }
    write_fractional_coverage_png(selected,restored,alpha);
    diagnostics<<"{\"edge_projection_initial_centres\":"<<changed_initially
             <<",\"edge_projection_retained_centres\":"<<retained
             <<",\"edge_projection_fixed_restored\":"<<locked_restorations
             <<",\"edge_projection_channel_edits\":"<<channel_edits<<"}\n";
    return changed_initially-retained;
}

struct FactoryLocalToneEvidence {
    std::size_t measured_details = 0;
    std::size_t weakened_details = 0;
    std::size_t unsupported_pixels = 0;
};

FactoryLocalToneEvidence audit_factory_local_tone(const fs::path &selected,const SeamProjectionEvidence &base,
        const SeamSamples &samples,std::size_t width,std::size_t height,const fs::path &mask_path) {
    const auto area=width*height;
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> decoded(
        stbi_load(selected.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(decoded && channels==4 && std::size_t(w)==width && std::size_t(h)==height,
            "Factory detail audit needs the exact encoded RGBA");
    const ColourRasterSamples original{base,samples,area};
    const auto *old=base.rgba.get(),*now=decoded.get();
    FactoryLocalToneEvidence proof;
    RgbImage mask{width,height,std::vector<std::uint8_t>(3*area)};
    for (std::size_t p=0;p<area;++p) {
        if (std::equal(old+4*p,old+4*p+3,now+4*p)) continue;
        std::fill_n(mask.pixels.begin()+3*p,3,255);
        const auto a=original.measured(1,p),b=original.measured(2,p);
        if (!a || !b) {
            ++proof.unsupported_pixels;
            continue;
        }
        const auto lo=encode(*a),hi=encode(*b);
        bool supported=true;
        for (std::size_t c=0;c<lo.size();++c)
            supported &= now[4*p+c]>=std::min({lo[c],hi[c],old[4*p+c]}) &&
                         now[4*p+c]<=std::max({lo[c],hi[c],old[4*p+c]});
        proof.unsupported_pixels+=!supported;
    }
    const auto check=[&](std::size_t p,std::size_t q) {
        if (!mask.pixels[3*p] && !mask.pixels[3*q]) return;
        const auto expected=factory_detail_gradient(original,p,q);
        if (!expected) return;
        const auto previous=factory_encoded_luminance(old+4*q,original.linear)-
                            factory_encoded_luminance(old+4*p,original.linear);
        const auto current=factory_encoded_luminance(now+4*q,original.linear)-
                           factory_encoded_luminance(now+4*p,original.linear);
        ++proof.measured_details;
        proof.weakened_details+=current<std::min(previous,*expected-local_rgb_limit) ||
                                  current>std::max(previous,*expected+local_rgb_limit);
    };
    for (std::size_t p=0;p<area;++p) {
        check(p,p-p%width+(p%width+1)%width);
        if (p+width<area) check(p,p+width);
    }
    write_rgb_png(mask_path,mask);
    return proof;
}
