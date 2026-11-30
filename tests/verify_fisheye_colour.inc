// Included by verify_fisheye_render.cpp after the native RGB and seam helpers.
std::vector<bool> colour_locks(std::size_t width,std::size_t height,const std::optional<fs::path> &local,
                               std::span<const panorama::fisheye_cli::RimCell> rim,
                               std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured={}) {
    const auto area=width*height;
    std::vector<bool> locked(area);
    const auto protect=[&](std::size_t p) {
        require(p<area,"Colour protection escaped the spherical raster");
        const auto x=p%width,row=p-x;
        locked[p]=locked[row+(x+width-1)%width]=locked[row+(x+1)%width]=true;
        if (p>=width)
            locked[p-width]=true;
        if (p+width<area)
            locked[p+width]=true;
    };
    if (local)
        for (const auto &r:csv(*local/"local-panorama-samples.csv",15))
            if (r[14]=="1") {
                const auto x=index(r[0]),y=index(r[1]);
                require(x<width && y<height,"Invalid protected colour coordinate");
                protect(y*width+x);
            }
    for (const auto &cell:rim)
        protect(cell.pixel);
    for (const auto &entry:measured) {
        protect(entry.edge.from);
        protect(entry.edge.to);
    }
    return locked;
}

void verify_colour_rim_protection() {
    constexpr std::size_t w=8,h=4;
    const std::array rim{panorama::fisheye_cli::RimCell{2*w,0,128}};
    const auto locked=colour_locks(w,h,{},rim);
    require(std::ranges::count(locked,true)==5 && locked[w] && locked[2*w] &&
                locked[2*w+1] && locked[3*w-1] && locked[3*w],
            "Colour protection missed an edge incident to an accepted rim cell");
    const std::array observed{panorama::fisheye_cli::SubpixelSeamWitness{
        {w+w-1,w,0,1,.5,.02,.03},{},{},{},{},.01}};
    const auto around_seam=colour_locks(w,h,{},{},observed);
    require(around_seam[w-1] && around_seam[w] && around_seam[w+1] && around_seam[2*w-1] && around_seam[3*w-1],
            "Colour adjustment escaped into a subpixel-verified longitude seam");
}

// Positive jumps below the combined half-code uncertainty of the output
// samples cannot distinguish a seam from normal PNG rounding.
double resolved_colour_excess(const std::array<double,256> &linear,Color a,Color b,double excess) {
    const auto rounding=[&](int code) {
        return .5*std::max(linear[std::min(255,code+1)]-linear[code],
                           linear[code]-linear[std::max(0,code-1)]);
    };
    double uncertainty=0;
    for (std::size_t c=0;c<a.size();++c)
        uncertainty=std::max(uncertainty,rounding(a[c])+rounding(b[c]));
    return std::max(0.,excess-uncertainty);
}

double spherical_edge_length(std::size_t a,std::size_t b,std::size_t width,std::size_t height) {
    return a/width==b/width ? 1. : std::sin(std::numbers::pi*std::max(a/width,b/width)/height);
}

struct ColourRasterSamples {
    const SeamProjectionEvidence &base;
    const SeamSamples &samples;
    std::size_t area;
    std::array<double,256> linear=panorama::detail::native_fisheye::linear_table();

    std::uint8_t owner(std::size_t p) const {
        return base.sources.pixels[3*p+1];
    }

    std::optional<Vector> measured(std::uint8_t frame,std::size_t pixel) const {
        const auto &sample=samples[(frame-1)*area+pixel];
        if (sample.validity!=1)
            return std::nullopt;
        auto rgb=sample.linear;
        for (std::size_t c=0;c<3;++c)
            rgb[c]*=base.gains[frame-1].value()[c];
        return rgb;
    }

    std::optional<Vector> gradients(std::size_t a,std::size_t b,std::uint8_t f,std::uint8_t g) const {
        const auto x=measured(f,a),y=measured(g,b),p=measured(f,b),q=measured(g,a);
        require(x && y,"Output owner has no original sample");
        if (!p && !q)
            return std::nullopt;
        Vector gradient{};
        for (std::size_t c=0;c<3;++c)
            gradient[c]=std::max(p?std::abs((*x)[c]-(*p)[c]):0.,q?std::abs((*y)[c]-(*q)[c]):0.);
        return gradient;
    }

    double excess(const std::uint8_t *rgba,std::size_t a,std::size_t b,const Vector &gradient) const {
        double maximum=0;
        for (std::size_t c=0;c<3;++c)
            maximum=std::max(maximum,std::abs(linear[rgba[4*a+c]]-linear[rgba[4*b+c]])-gradient[c]);
        return maximum;
    }
};

constexpr double local_rgb_limit=NativeBlendConfig{}.maximum_colour_difference;

panorama::fisheye_cli::WideSeamAudit audit_wide_seams(const fs::path &path,
        const SeamProjectionEvidence &base,const SeamSamples &samples,int width,int height) {
    using panorama::fisheye_cli::WideSeamAudit;
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> raster(
        stbi_load(path.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(raster && channels==4 && w==width && h==height,"Wide seam proof requires the exact exported RGBA raster");
    const auto area=std::size_t(w)*h;
    const ColourRasterSamples source{base,samples,area};
    constexpr std::array weights{.2126,.7152,.0722};
    std::array<double,256> low{},high{};
    for (int i=0;i<256;++i) {
        low[i]=srgb_to_linear(std::max(0.,i-.5)/255.);
        high[i]=srgb_to_linear(std::min(255.,i+.5)/255.);
    }
    struct Half {double first=0.,second=0.,lo=0.,hi=0.;std::size_t count=0;};
    WideSeamAudit result;
    constexpr std::array radii_at_2048{8,16};
    for (std::size_t i=0;i<radii_at_2048.size();++i)
        result.scales[i].radius=std::max(1,int(std::size_t(radii_at_2048[i])*w/2048));
    const auto wrap=[&](int x){return (x+w)%w;};
    const auto for_edge=[&](int x,int y,int dx,int dy) {
        if(y+dy>=h)return;
        const auto at=std::size_t(y)*w+x,to=std::size_t(y+dy)*w+wrap(x+dx);
        const auto a=source.owner(at),b=source.owner(to);
        if(!a||!b||a==b)return;
        for(auto &scale:result.scales) {
            const auto radius=scale.radius,tangent=std::max(1,radius/4);
            std::array<Half,2> halves{};
            bool common=true;
            for(int n=1-radius;n<=radius && common;++n)
                for(int t=-tangent;t<=tangent;++t) {
                    const int u=wrap(x+n*dx+t*dy),v=y+n*dy+t*dx;
                    if(v<0 || v>=h) {common=false;break;}
                    const auto pixel=std::size_t(v)*w+u;
                    const auto *rgba=raster.get()+4*pixel;
                    if(rgba[3]!=255 || source.owner(pixel)!=(n>0?b:a)) {common=false;break;}
                    const auto first=source.measured(a,pixel),second=source.measured(b,pixel);
                    if(!first || !second) {common=false;break;}
                    auto &half=halves[n>0];
                    for(std::size_t c=0;c<weights.size();++c) {
                        half.first+=weights[c]*std::clamp((*first)[c],0.,1.);
                        half.second+=weights[c]*std::clamp((*second)[c],0.,1.);
                        half.lo+=weights[c]*low[rgba[c]];
                        half.hi+=weights[c]*high[rgba[c]];
                    }
                    ++half.count;
                }
            if(!common)continue;
            ++scale.measured;
            const auto &[left,right]=halves;
            const auto n=double(left.count);
            const auto ra=(right.first-left.first)/n,rb=(right.second-left.second)/n;
            const auto measured_low=(right.lo-left.hi)/n,measured_high=(right.hi-left.lo)/n;
            // A real transition already seen in either source cannot establish
            // an error. Reject only when the whole encoded interval disagrees.
            const auto excess=std::max({0.,std::min(ra,rb)-measured_high,measured_low-std::max(ra,rb)});
            if(excess>local_rgb_limit) {
                ++scale.conflicts;
                result.conflicts.push_back({at,to,radius,excess});
            }
        }
    };
    for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
        for_edge(x,y,1,0);
        for_edge(x,y,0,1);
    }
    return result;
}

// Read an already projected RGB candidate independently of the colour fit and its ledger.
panorama::fisheye_cli::ColourAudit audit_colour_png(const fs::path &path,const SeamProjectionEvidence &base,
                      const SeamSamples &samples,std::size_t width,std::size_t height,
                      const std::optional<fs::path> &local,
                      std::span<const panorama::fisheye_cli::RimCell> rim={},
                        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured_edges={},bool collect_coverage=false,
                        std::span<const panorama::fisheye_cli::SeamWitness> split_witnesses={},
                        std::span<const std::size_t> rechecked_colour_pixels={}) {
    const auto area=width*height;
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> candidate(
        stbi_load(path.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(candidate && channels==4 && std::size_t(w)==width && std::size_t(h)==height,
            "Corrected colour has different raster dimensions");
    const auto &before=base.rgba;
    const ColourRasterSamples source{base,samples,area};
    auto locked=colour_locks(width,height,local,rim,measured_edges);
    if (!rechecked_colour_pixels.empty()) {
        const auto geometric=colour_locks(width,height,local,rim);
        for (const auto pixel:rechecked_colour_pixels) {
            require(!geometric.at(pixel),"Flat seam tone cannot modify protected geometry");
            locked[pixel]=false;
        }
    }
    std::vector<std::uint8_t> changed(area);
    std::size_t added_white=0,added_black=0,changed_pixels=0,clipped_alpha_changes=0;
    std::size_t holdout_pixels=0,unowned_changes=0;
    for (std::size_t p=0;p<area;++p) {
        clipped_alpha_changes+=before.get()[4*p+3]!=candidate.get()[4*p+3];
        for (std::size_t c=0;c<3;++c) {
            const auto a=before.get()[4*p+c],b=candidate.get()[4*p+c];
            added_white+=a<255 && b==255;
            added_black+=a>0 && b==0;
            changed[p]|=a!=b;
        }
        changed_pixels+=changed[p];
        holdout_pixels+=changed[p] && locked[p];
        unowned_changes+=changed[p] && !source.owner(p);
    }
    std::size_t conflicts_before=0,conflicts_after=0,worse=0,unknown_touched=0,within_frame_failures=0;
    std::size_t edges=0;
    double seam_energy_before=0,seam_energy_after=0,internal_energy_increase=0;
    std::vector<panorama::fisheye_cli::EncodedSeamConflict> residuals;
    std::size_t measured_cross_edges=0;
    std::vector<std::array<std::size_t,2>> unmeasured_cross_edges,worsened_internal_edges;
    const auto clipped=[&](std::size_t frame,std::size_t pixel) {
        const auto codes=encode(samples[frame*area+pixel].linear);
        return std::ranges::any_of(codes,[](auto c){return c==0 || c==255;});
    };
    const auto check = [&](std::size_t a,std::size_t b) {
        const auto f=source.owner(a),g=source.owner(b);
        if (!f||!g || (f==g&&!changed[a]&&!changed[b]))return;
        const auto gradient=source.gradients(a,b,f,g);
        if (!gradient) {
            if (f!=g && std::ranges::binary_search(split_witnesses,std::pair{a,b},{},[](const auto &edge) {
                    return std::pair{edge.from,edge.to};
                })) {
                ++measured_cross_edges;
                return;
            }
            unknown_touched+=changed[a]||changed[b];
            if (collect_coverage && f!=g) unmeasured_cross_edges.push_back({a,b});
            return;
        }
        ++edges;
        measured_cross_edges+=f!=g;
        const auto original=source.excess(before.get(),a,b,*gradient);
        const auto corrected=source.excess(candidate.get(),a,b,*gradient);
        const auto noise_adjusted=[&](const auto *rgba,double value) {
            const auto aa=rgba+4*a,bb=rgba+4*b;
            const auto d=resolved_colour_excess(source.linear,{aa[0],aa[1],aa[2]},{bb[0],bb[1],bb[2]},value);
            return spherical_edge_length(a,b,width,height)*d*d;
        };
        const auto original_energy=noise_adjusted(before.get(),original);
        const auto corrected_energy=noise_adjusted(candidate.get(),corrected);
        if (f!=g) {
            seam_energy_before+=original_energy;
            seam_energy_after+=corrected_energy;
        } else {
            internal_energy_increase+=std::max(0.,corrected_energy-original_energy);
        }
        conflicts_before+=f!=g && original>local_rgb_limit;
        if (f!=g && corrected>local_rgb_limit) {
            ++conflicts_after;
            std::size_t third_views=0;
            for (std::size_t camera=0;camera<base.gains.size();++camera)
                if (camera!=f-1U && camera!=g-1U)
                    third_views+=samples[camera*area+a].validity==1 && samples[camera*area+b].validity==1;
            const auto first=candidate.get()+4*a,second=candidate.get()+4*b;
            const auto witnessed=std::ranges::any_of(measured_edges,[&](const auto &entry) {
                return entry.encoded_conflict && entry.edge.from==a && entry.edge.to==b &&
                       first[3]==255 && second[3]==255 &&
                       std::equal(entry.first_rgb.begin(),entry.first_rgb.end(),first) &&
                       std::equal(entry.second_rgb.begin(),entry.second_rgb.end(),second);
            });
            const auto first_cross=samples[(f-1U)*area+b].validity==1;
            const auto second_cross=samples[(g-1U)*area+a].validity==1;
            residuals.push_back({a,b,f-1U,g-1U,third_views,original,corrected,
                std::uint8_t(first_cross+2*second_cross),std::uint8_t(clipped(f-1U,a)+2*clipped(g-1U,b)),
                std::uint8_t(bool(locked[a])+2*bool(locked[b])),witnessed});
        }
        if (f==g && corrected>local_rgb_limit && corrected>original) {
            ++within_frame_failures;
            if (collect_coverage) worsened_internal_edges.push_back({a,b});
        }
        worse+=corrected>local_rgb_limit && corrected>original;
    };
    for (std::size_t p=0;p<area;++p) {
        check(p,p-p%width+(p%width+1)%width);
        if (p+width<area)check(p,p+width);
    }
    std::cerr<<"{\"raster_before\":"<<conflicts_before<<",\"raster_after\":"<<conflicts_after
             <<",\"raster_edges_checked\":"<<edges<<",\"worsened_edges\":"<<worse
             <<",\"new_internal_edges\":"<<within_frame_failures<<",\"changed_rgb_centres\":"<<changed_pixels
             <<",\"new_white_channels\":"<<added_white<<",\"new_black_channels\":"<<added_black
             <<",\"changed_alpha_centres\":"<<clipped_alpha_changes<<",\"changed_protected_centres\":"<<holdout_pixels
             <<",\"changed_unowned_centres\":"<<unowned_changes
             <<",\"touched_unobserved_edges\":"<<unknown_touched
             <<",\"seam_energy_before\":"<<std::setprecision(17)<<seam_energy_before
             <<",\"seam_energy_after\":"<<seam_energy_after
             <<",\"internal_energy_increase\":"<<internal_energy_increase<<"}\n";
    return {conflicts_before,conflicts_after,changed_pixels,
            !(worse || added_white || added_black || clipped_alpha_changes || holdout_pixels ||
              unowned_changes || unknown_touched),seam_energy_before,seam_energy_after,internal_energy_increase,
            std::move(residuals),measured_cross_edges,std::move(unmeasured_cross_edges),std::move(worsened_internal_edges)};
}

std::size_t restore_selected_details(const fs::path &path,const SeamProjectionEvidence &base,
        const SeamSamples &samples,std::size_t width,std::size_t height,const std::optional<fs::path> &local,
        std::span<const panorama::fisheye_cli::RimCell> rim,
        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured_edges) {
    const auto area=width*height;
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
        stbi_load(path.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(pixels && channels==4 && std::size_t(w)==width && std::size_t(h)==height,
            "Detail restoration requires matching RGBA rasters");
    const auto before=base.rgba.get();
    auto *candidate=pixels.get();
    const auto locked=colour_locks(width,height,local,rim,measured_edges);
    const ColourRasterSamples source{base,samples,area};
    std::vector<bool> changed(area),scheduled(area);
    std::queue<std::size_t> pending;
    const auto enqueue=[&](std::size_t p) {
        if (changed[p] && !scheduled[p]) {
            scheduled[p]=true;
            pending.push(p);
        }
    };
    for (std::size_t p=0;p<area;++p) {
        const auto *a=before+4*p,*b=candidate+4*p;
        if (a[3]!=b[3])
            return 0;
        changed[p]=!std::equal(a,a+3,b);
        bool clipped=false;
        for (std::size_t c=0;c<3;++c)
            clipped|=a[c]!=b[c] && (b[c]==0 || b[c]==255);
        if (locked[p] || !source.owner(p) || clipped)
            enqueue(p);
    }
    const auto check=[&](std::size_t a,std::size_t b) {
        const auto f=source.owner(a),g=source.owner(b);
        if ((!changed[a] && !changed[b]) || !f || !g)
            return;
        const auto gradient=source.gradients(a,b,f,g);
        if (gradient) {
            const auto corrected=source.excess(candidate,a,b,*gradient);
            if (corrected<=local_rgb_limit || corrected<=source.excess(before,a,b,*gradient))
                return;
        }
        enqueue(a);
        enqueue(b);
    };
    for (std::size_t p=0;p<area;++p) {
        check(p,p-p%width+(p%width+1)%width);
        if (p+width<area)
            check(p,p+width);
    }
    // A rollback may expose a new transition at an adjacent pixel. Each
    // changed pixel can return to the reference at most once.
    std::size_t restored=0;
    while (!pending.empty()) {
        const auto p=pending.front(),x=p%width,row=p-x;
        pending.pop();
        std::copy_n(before+4*p,3,candidate+4*p);
        changed[p]=false;
        ++restored;
        check(p,row+(x+width-1)%width);
        check(p,row+(x+1)%width);
        if (p>=width)
            check(p,p-width);
        if (p+width<area)
            check(p,p+width);
    }
    if (restored) {
        RgbImage rgb{width,height,std::vector<std::uint8_t>(3*area)};
        std::vector<double> alpha(area);
        for (std::size_t p=0;p<area;++p) {
            std::copy_n(candidate+4*p,3,rgb.pixels.begin()+3*p);
            alpha[p]=candidate[4*p+3]/255.;
        }
        write_fractional_coverage_png(path,rgb,alpha);
    }
    return restored;
}

enum class LocalColourModel : std::size_t {offset,affine,plane};
constexpr unsigned all_rgb_channels=7;

unsigned measured_rgb_channels(const Vector &rgb) {
    const auto codes=encode(rgb);
    unsigned mask=0;
    for (std::size_t c=0;c<rgb.size();++c)
        if (rgb[c]>0 && rgb[c]<1 && codes[c]>0 && codes[c]<255)
            mask|=1U<<c;
    return mask;
}

struct ColourPatchSample {
    std::size_t pixel;
    double u,v,weight;
};

template<class Visit>
void each_angular_colour_sample(std::size_t w,std::size_t h,std::size_t centre,std::ptrdiff_t radius,Visit visit) {
    const auto angular_step=std::numbers::pi/double(h);
    const auto longitude_step=2*std::numbers::pi/double(w);
    const auto limit=angular_step*radius;
    const auto x0=std::ptrdiff_t(centre%w),y0=std::ptrdiff_t(centre/w);
    const auto centre_colatitude=(y0+.5)*angular_step;
    const auto sin_centre=std::sin(centre_colatitude),cos_centre=std::cos(centre_colatitude);
    const auto cos_limit=std::cos(limit);
    const auto half_width=std::ptrdiff_t(w/2);
    for (auto y=std::max<std::ptrdiff_t>(0,y0-radius);y<=std::min(y0+radius,std::ptrdiff_t(h)-1);++y) {
        const auto colatitude=(y+.5)*angular_step;
        const auto sin_row=std::sin(colatitude),cos_row=std::cos(colatitude);
        const auto longitude_bound=(cos_limit-cos_centre*cos_row)/(sin_centre*sin_row);
        const auto columns=std::min(half_width,std::ptrdiff_t(std::ceil(
            std::acos(std::clamp(longitude_bound,-1.,1.))/longitude_step)));
        // At most one copy of the opposite meridian.
        const auto last=std::min(columns,std::ptrdiff_t((w-1)/2));
        for (auto dx=-columns;dx<=last;++dx) {
            const auto x=std::size_t((x0+dx+std::ptrdiff_t(w))%std::ptrdiff_t(w));
            const auto p=std::size_t(y)*w+x;
            if (p==centre) {
                visit(ColourPatchSample{p,0.,0.,1.});
                continue;
            }
            const auto delta=dx*longitude_step;
            const auto cosine=std::cos(delta);
            const auto east=sin_row*std::sin(delta);
            const auto south=cos_centre*sin_row*cosine-sin_centre*cos_row;
            const auto sine_distance=std::hypot(east,south);
            const auto dot=cos_centre*cos_row+sin_centre*sin_row*cosine;
            const auto distance=std::atan2(sine_distance,dot);
            if (distance>limit || sine_distance==0.)
                continue;
            const auto scale=distance/(sine_distance*limit);
            visit(ColourPatchSample{p,east*scale,south*scale,1-distance/limit});
        }
    }
}

struct LocalColourObservation {
    Vector from,to;
    std::array<std::array<std::pair<std::size_t,std::size_t>,4>,2> taps;
    double weight,u,v;
    unsigned sector;
};

struct LocalColourCorrection {
    Vector gain{1,1,1},offset{},horizontal{},vertical{};
    Vector apply(Vector rgb,double weight,double u,double v) const {
        for (std::size_t c=0;c<rgb.size();++c)
            rgb[c]+=weight*((gain[c]-1)*rgb[c]+offset[c]+horizontal[c]*u+vertical[c]*v);
        return rgb;
    }
    Vector apply_inverse(Vector rgb,double weight,double u,double v) const {
        for (std::size_t c=0;c<rgb.size();++c) {
            const auto bias=offset[c]+horizontal[c]*u+vertical[c]*v;
            rgb[c]+=weight*((rgb[c]-bias)/gain[c]-rgb[c]);
        }
        return rgb;
    }
};

LocalColourCorrection scale_unbalanced_colour(const LocalColourCorrection &model,double strength) {
    auto out=model;
    for (std::size_t c=0;c<out.gain.size();++c) {
        out.gain[c]=std::lerp(1.,out.gain[c],strength);
        out.offset[c]*=strength;
        out.horizontal[c]*=strength;
        out.vertical[c]*=strength;
    }
    return out;
}

template<class Test>
std::optional<double> minimum_colour_strength(Test fixes_seed) {
    if (!fixes_seed(1.))
        return {};
    if (fixes_seed(0.))
        return 0.;
    double rejected=0.,accepted=1.;
    for (int bit=0;bit<std::numeric_limits<double>::digits;++bit) {
        const auto middle=std::midpoint(rejected,accepted);
        if (fixes_seed(middle))
            accepted=middle;
        else
            rejected=middle;
    }
    return accepted;
}

bool colour_training_sector(unsigned sector) {
    return sector==1 || sector==2;
}

std::optional<LocalColourCorrection> fit_local_colour(
        LocalColourModel mode,std::span<const LocalColourObservation> observations,
        std::span<const std::uint8_t> disjoint_validation,unsigned channels=all_rgb_channels) {
    constexpr std::size_t minimum_training=16,minimum_validation=16;
    if (std::size_t(std::ranges::count_if(observations,[](const auto &obs){return colour_training_sector(obs.sector);}))<
        minimum_training)
        return {};
    LocalColourCorrection out;
    for (std::size_t c=0;c<out.offset.size();++c) {
        if (!(channels & (1U<<c)))
            continue;
        if (mode==LocalColourModel::offset) {
            std::vector<double> data;
            for (const auto &obs:observations)
                if (colour_training_sector(obs.sector))
                    data.push_back(obs.to[c]-obs.from[c]);
            const auto at=data.begin()+data.size()/2;
            std::ranges::nth_element(data,at);
            out.offset[c]=*at;
        } else if (mode==LocalColourModel::affine) {
            std::vector<radiometry::Sample> pairs;
            for (std::size_t i=0;i<observations.size();++i)
                if (colour_training_sector(observations[i].sector) || disjoint_validation[i])
                    pairs.push_back({observations[i].from[c],observations[i].to[c],bool(disjoint_validation[i])});
            const auto model=radiometry::fit_relation(pairs,{minimum_training,minimum_validation});
            if (!model.supported)
                return {};
            out.gain[c]=model.gain;
            out.offset[c]=model.bias;
        } else {
            std::vector<double> coefficients(3);
            // Fit a slowly varying additive RGB difference on the seam's
            // local angular grid. Bounded influence of contradictory points
            // uses the same linear-RGB tolerance as the later seam audit.
            for (std::size_t k=0;k<radiometry::FitConfig{}.iterations;++k) {
                std::vector<double> normal(9),linear(3);
                for (const auto &obs:observations) {
                    if (!colour_training_sector(obs.sector))
                        continue;
                    const std::array row{1.,obs.u,obs.v};
                    const auto expected=obs.to[c]-obs.from[c];
                    const auto difference=coefficients[0]+obs.u*coefficients[1]+obs.v*coefficients[2]-expected;
                    const auto weight=local_rgb_limit/std::max(local_rgb_limit,std::abs(difference));
                    for (std::size_t i=0;i<row.size();++i) {
                        linear[i]-=weight*row[i]*expected;
                        for (std::size_t j=0;j<row.size();++j)
                            normal[i*row.size()+j]+=weight*row[i]*row[j];
                    }
                }
                if (!detail::solve_positive_normal(std::move(normal),linear,coefficients))
                    return {};
            }
            out.offset[c]=coefficients[0];
            out.horizontal[c]=coefficients[1];
            out.vertical[c]=coefficients[2];
        }
    }
    return out;
}

void verify_spherical_colour_patch() {
    constexpr std::size_t w=64,h=32;
    constexpr std::ptrdiff_t radius=4;
    const auto limit=radius*std::numbers::pi/h;
    const auto ray=[](std::size_t pixel) {
        return panorama::equirectangular_direction({double(pixel%w),double(pixel/w)},w,h);
    };
    for (const auto row:{std::size_t(1),h/2,h-2}) {
        const auto centre=row*w;
        const auto origin=ray(centre);
        const auto angle=[&](std::size_t p) {
            const auto sample=ray(p);
            const auto dot=origin.x*sample.x+origin.y*sample.y+origin.z*sample.z;
            return std::acos(std::clamp(dot,-1.,1.));
        };
        std::array<bool,w*h> present{};
        each_angular_colour_sample(w,h,centre,radius,[&](const ColourPatchSample &sample) {
            require(sample.pixel<present.size() && !present[sample.pixel],
                    "A spherical colour patch repeated a longitude");
            present[sample.pixel]=true;
            const auto distance=sample.pixel==centre ? 0. : angle(sample.pixel);
            require(std::abs(std::hypot(sample.u,sample.v)-distance/limit)<1e-10 &&
                        std::abs(sample.weight-(1-distance/limit))<1e-10 && sample.weight>=0.,
                    "Spherical colour coordinates do not have the reported angular radius");
        });
        require(present[centre] && present[centre+w-1] && present[centre+1],
                "A spherical colour patch lost its centre or the longitude wrap");
        for (std::size_t p=0;p<present.size();++p) {
            const auto distance=angle(p);
            if (std::abs(distance-limit)>1e-10)
                require(present[p]==(distance<limit),"Spherical colour patch omitted an observable ray");
        }
    }
}

void verify_minimum_colour_correction() {
    constexpr Vector original{.27,0.,1.},peer{.39,0.,1.};
    const auto table=panorama::detail::native_fisheye::linear_table();
    const auto peer_code=encode(peer)[0];
    LocalColourCorrection model;
    model.offset[0]=.14;
    const auto fits=[&](double step) {
        const auto corrected=scale_unbalanced_colour(model,step).apply(original,1.,0.,0.);
        require(corrected[1]==original[1] && corrected[2]==original[2],
                "Scaling one colour channel modified a protected component");
        return std::abs(corrected[0]-peer[0])<=local_rgb_limit &&
               std::abs(table[encode(corrected)[0]]-table[peer_code])<=local_rgb_limit;
    };
    const auto strength=minimum_colour_strength(fits);
    require(strength && *strength>0. && *strength<1. && fits(*strength) && !fits(*strength-1e-8),
            "The minimum preserved both the linear measurement and the final PNG code");
    require(!minimum_colour_strength([](double){return false;}) &&
                minimum_colour_strength([](double){return true;})==0.,
            "A missing or unnecessary colour correction was assigned a strength");
}

void verify_local_colour_models() {
    verify_spherical_colour_patch();
    verify_minimum_colour_correction();
    const auto table=panorama::detail::native_fisheye::linear_table();
    const Color a{100,100,100},b{101,101,101};
    const auto one_code=table[101]-table[100];
    require(resolved_colour_excess(table,a,b,one_code)==0 &&
                resolved_colour_excess(table,a,b,2*one_code)>0,
            "Encoded rounding was mistaken for a resolvable tonal seam");
    std::vector<LocalColourObservation> gain_data,plane_data;
    std::vector<std::uint8_t> validation;
    for (int y=-6;y<=6;++y)
        for (int x=-6;x<=6;++x) {
            const auto u=x/6.,v=y/6.;
            const auto sector=unsigned(x>=0)+2U*unsigned(y>=0);
            const double signal=.33+.15*u+.08*v;
            const Vector rgb{signal,signal,signal};
            const double transformed=.82*signal+.09;
            const double spatial=signal+.066+.026*u-.019*v;
            gain_data.push_back({rgb,{transformed,transformed,transformed},{},1,u,v,sector});
            plane_data.push_back({rgb,{spatial,spatial,spatial},{},1,u,v,sector});
            validation.push_back(!colour_training_sector(sector));
        }
    const auto affine=fit_local_colour(LocalColourModel::affine,gain_data,validation);
    const auto plane=fit_local_colour(LocalColourModel::plane,plane_data,validation);
    require(measured_rgb_channels({0.,.5,.99999})==2U &&
                measured_rgb_channels({.25,.5,.75})==all_rgb_channels,
            "Quantized black and white entered the channel-wise colour fit");
    const auto red_only=fit_local_colour(LocalColourModel::plane,plane_data,validation,1U);
    require(red_only && plane && red_only->offset[0]==plane->offset[0] &&
                red_only->horizontal[0]==plane->horizontal[0] && red_only->vertical[0]==plane->vertical[0],
            "Selecting one channel changed the supported colour relation");
    const Vector clipped{.5,0.,1.};
    const auto corrected=red_only->apply(clipped,1.,.2,-.4);
    require(corrected[0]!=clipped[0] && corrected[1]==clipped[1] && corrected[2]==clipped[2],
            "A channel-wise model changed a clipped channel outside its measured support");
    require(affine && std::abs(affine->gain[0]-.82)<1e-10 && std::abs(affine->offset[0]-.09)<1e-10,
            "Local affine colour did not recover the independent camera response");
    require(plane && std::abs(plane->offset[0]-.066)<1e-10 &&
                std::abs(plane->horizontal[0]-.026)<1e-10 && std::abs(plane->vertical[0]+.019)<1e-10,
            "Local colour slope missed the separately observed colour field");
    require(std::abs(plane->apply({.3,.3,.3},.5,.2,-.4)[0]-(.3+.5*(.066+.026*.2+.019*.4)))<1e-10,
            "The colour field ignored the spatial falloff at the patch boundary");
    const auto left=affine->apply({.3,.3,.3},.5,.2,-.4);
    const auto right=affine->apply_inverse({.336,.336,.336},.5,.2,-.4);
    require(std::abs(left[0]-.318)<1e-10 && std::abs(right[0]-left[0])<1e-10,
            "Balanced colour failed to meet at the midpoint of equivalent original RGB");
    const auto fixed=plane->apply_inverse({.3,.3,.3},0.,.2,-.4);
    require(fixed==Vector{.3,.3,.3},"The inverse colour correction changed the fixed boundary");
}

// Fit on two opposite sectors and test the exact same coefficients on the other two.
panorama::fisheye_cli::ColourAudit render_frozen_colour(const fs::path &destination,const SeamProjectionEvidence &base,
                        const SeamSamples &samples,
                        std::span<const CalibratedRayCamera> cameras,std::span<const Vector> rays,
                        std::size_t w,std::size_t h,const std::optional<fs::path> &local,
                        std::span<const panorama::fisheye_cli::RimCell> rim={},
                        std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured_edges={},
                        bool harmonize=false) {
    require(!fs::exists(destination),"Frozen colour output must be new");
    const auto size=w*h;
    const auto linear=panorama::detail::native_fisheye::linear_table();
    const auto decoded = [&](Color codes)->Vector {
        return {linear[codes[0]],linear[codes[1]],linear[codes[2]]};
    };
    const auto baseline_codes = [&](std::size_t p)->Color {
        const auto *ptr=base.rgba.get()+4*p;
        return {ptr[0],ptr[1],ptr[2]};
    };
    std::vector<Vector> output(size);
    const auto locked=colour_locks(w,h,local,rim,measured_edges);
    std::vector<bool> modified(size);
    std::vector<int> correction_peer(size,-1);
    std::vector<bool> rechecked(size);
    const auto owner = [&](std::size_t p){return int(base.sources.pixels[3*p+1])-1;};
    const auto seen = [&](int f,std::size_t p){return f>=0&&samples[std::size_t(f)*size+p].validity==1;};
    const auto colour = [&](int f,std::size_t p) {
        Vector a=samples[std::size_t(f)*size+p].linear;
        for (std::size_t i=0;i<3;++i)a[i]*=base.gains[f].value()[i];
        return a;
    };
    if (harmonize)
        for (std::size_t p=0;p<size;++p)
            if (owner(p)>=0 && !seen(owner(p),p))
                return {0,0,0,false};
    for (std::size_t p=0;p<size;++p) if (owner(p)>=0)output[p]=colour(owner(p),p);
    const auto around = [&](std::size_t p,auto callback){
        const auto x=p%w,row=p-x;
        callback(row+(x+w-1)%w); callback(row+(x+1)%w);
        if (p>=w)callback(p-w);
        if (p+w<size)callback(p+w);
    };
    const auto channel_excess = [&](auto a,auto b,const auto &get){
        const auto f=owner(a),g=owner(b);
        if (f<0||g<0)return Vector{};
        const auto &x=get(a),&y=get(b);
        const auto u=seen(f,b),v=seen(g,a);
        if (!u&&!v)return Vector{-1.,-1.,-1.};
        Vector jump{};
        for (std::size_t c=0;c<jump.size();++c) {
            const auto left=u?std::abs(colour(f,a)[c]-colour(f,b)[c]):0.;
            const auto right=v?std::abs(colour(g,a)[c]-colour(g,b)[c]):0.;
            jump[c]=std::max(0.,std::abs(x[c]-y[c])-std::max(left,right));
        }
        return jump;
    };
    const auto excess=[&](auto a,auto b,const auto &get) {
        const auto channels=channel_excess(a,b,get);
        return *std::ranges::max_element(channels);
    };
    const auto walk = [&](auto visit){
        for (std::size_t y=0;y<h;++y)for (std::size_t x=0;x<w;++x){
            const auto p=y*w+x;
            visit(p,y*w+(x+1)%w);
            if (y+1<h)visit(p,p+w);
        }
    };
    const auto at = [&](auto p)->const Vector&{return output[p];};
    const auto stored_codes=[&](auto p){return modified[p] ? encode(output[p]) : baseline_codes(p);};
    const auto published_at=[&](auto p){return decoded(stored_codes(p));};
    std::vector<std::array<std::size_t,2>> failures;
    const auto resolved=[&](auto a,auto b) {
        return resolved_colour_excess(linear,stored_codes(a),stored_codes(b),excess(a,b,published_at));
    };
    walk([&](auto a,auto b) {
        if (owner(a)==owner(b))
            return;
        if ((!harmonize && excess(a,b,at)>.06) ||
            (harmonize && resolved(a,b)>0 && !locked[a] && !locked[b]))
            failures.push_back({a,b});
    });
    if (harmonize)
        std::ranges::stable_sort(failures,[&](const auto &a,const auto &b) {
            return resolved(a[0],a[1])>resolved(b[0],b[1]);
        });
    const auto initial_failures=failures.size();
    std::size_t attempts=0,trained=0,validation=0,alternate=0,accepted=0;
    std::size_t independent_folds=0,refused_by_holdout=0,refused_by_coverage=0;
    std::size_t overlap_attempts=0,overlap_accepted=0,unwritable_seeds=0;
    std::size_t channel_attempts=0,channel_accepted=0,angular_attempts=0,angular_accepted=0;
    std::size_t minimum_attempts=0,minimum_accepted=0;
    enum class ColourPass { local, encoded, clipped_channels, angular, angular_recheck, minimum, minimum_recheck };
    constexpr std::array colour_pass_names{"","overlap-","channel-","angular-","angular-rechecked-",
                                          "minimum-angular-","minimum-angular-rechecked-"};
    struct AcceptedColourModel {
        std::size_t from,to;
        int owner,witness;
        LocalColourModel mode;
        bool balanced;
        ColourPass pass;
        std::ptrdiff_t radius;
        LocalColourCorrection correction;
    };
    std::vector<std::array<double,9>> heldout_ledger;
    std::vector<AcceptedColourModel> accepted_models;
    std::array<std::size_t,3> accepted_by_model{},accepted_balanced{};
    constexpr std::array model_names{"offset","affine","plane"};
    const auto nominal_radius = std::max<std::ptrdiff_t>(1,w/64);
    constexpr std::size_t maximum_attempts=4096;
    bool budget_exhausted = false;
    const auto inside=[](const Vector &rgb) {
        return std::ranges::all_of(rgb,[](double v){return v>0 && v<1;});
    };
    bool channel_budget_exhausted=false,angular_budget_exhausted=false,minimum_budget_exhausted=false;
    const auto correct=[&](LocalColourModel mode,bool balanced,std::ptrdiff_t radius,ColourPass pass=ColourPass::local) {
        const bool minimum=pass==ColourPass::minimum || pass==ColourPass::minimum_recheck;
        const bool recheck=pass==ColourPass::angular_recheck || pass==ColourPass::minimum_recheck;
        const bool angular=pass==ColourPass::angular || recheck || minimum;
        const bool channelwise=pass==ColourPass::clipped_channels || angular;
        const bool overlap=pass!=ColourPass::local;
        auto &trial_count=minimum ? minimum_attempts : angular ? angular_attempts : channelwise ? channel_attempts : attempts;
        auto &exhausted=minimum ? minimum_budget_exhausted : angular ? angular_budget_exhausted
                                 : channelwise ? channel_budget_exhausted : budget_exhausted;
        const auto usable=[&](int f,std::size_t p) {
            return measured_rgb_channels(colour(f,p)) & measured_rgb_channels(samples[std::size_t(f)*size+p].linear);
        };
        const auto writable_mask=[&](int f,std::size_t p) {
            return usable(f,p) & measured_rgb_channels(published_at(p));
        };
        const auto changes_witness=[&](std::size_t p,int peer) {
            return modified[p] && correction_peer[p]!=peer;
        };
        const auto eligible=[&](std::size_t p,int peer) {
            return !locked[p] && !rechecked[p] && seen(peer,p) &&
                (!modified[p] || (overlap && correction_peer[p]==peer) ||
                 (recheck && seen(correction_peer[p],p)));
        };
        for (const auto &[a,b]:failures) {
            if (exhausted)break;
            if (harmonize ? resolved(a,b)<=0 : (overlap ? excess(a,b,published_at) : excess(a,b,at))<=.06)continue;
            for (const auto &[from,to]:{std::pair{a,b},std::pair{b,a}}) {
                const auto f=owner(from),g=owner(to);
                if (f<0 || g<0 || !eligible(from,g) || (balanced && !eligible(to,f)))continue;
                if (pass==ColourPass::encoded && !modified[from] && !modified[to] && excess(from,to,at)>.06)continue;
                if (recheck && !changes_witness(from,g) && (!balanced || !changes_witness(to,f)))
                    continue;
                const auto correction_input=[&](int frame,std::size_t pixel) {
                    return overlap ? colour(frame,pixel) : output[pixel];
                };
                // The same input range guards the renderer below. If neither
                // allowed endpoint can move, fitting a model cannot repair this edge.
                unsigned channels=all_rgb_channels;
                if (channelwise) {
                    const auto first=writable_mask(f,from),second=writable_mask(g,to);
                    if (!angular && (first & second)==all_rgb_channels)
                        continue;
                    channels=0;
                    const auto raw=channel_excess(from,to,at),decoded_rgb=channel_excess(from,to,published_at);
                    for (std::size_t c=0;c<raw.size();++c)
                        if (raw[c]>.06 || decoded_rgb[c]>.06)
                            channels|=1U<<c;
                    const auto writable=first | (balanced ? second : 0U);
                    if (!channels || (channels & writable)!=channels)
                        continue;
                } else if (!inside(correction_input(f,from)) && (!balanced || !inside(correction_input(g,to)))) {
                    ++unwritable_seeds;
                    continue;
                }
                if (trial_count==maximum_attempts){exhausted=true;break;}
                ++trial_count;
                overlap_attempts+=pass==ColourPass::encoded;
                const auto gap=[&](const Vector &a,const Vector &b) {
                    double error=0.;
                    for (std::size_t c=0;c<a.size();++c)
                        if (channels & (1U<<c))
                            error=std::max(error,std::abs(a[c]-b[c]));
                    return error;
                };
                const auto has_values=[&](const Vector &rgb) {
                    return channelwise ? (measured_rgb_channels(rgb) & channels)==channels : inside(rgb);
                };
                const auto x = std::ptrdiff_t(from%w),y = std::ptrdiff_t(from/w);
                using Tap = std::pair<std::size_t,std::size_t>;
                const auto each = [&](auto visit) {
                    if (angular) {
                        each_angular_colour_sample(w,h,from,radius,visit);
                        return;
                    }
                    for (auto dy=-radius;dy<=radius;++dy)for (auto dx=-radius;dx<=radius;++dx) {
                        if (y+dy<0 || y+dy>=std::ptrdiff_t(h) || dx*dx+dy*dy>radius*radius)
                            continue;
                        const auto px = std::size_t((x+dx+std::ptrdiff_t(w))%std::ptrdiff_t(w));
                        visit(ColourPatchSample{std::size_t(y+dy)*w+px,double(dx)/radius,double(dy)/radius,
                                                1-std::hypot(double(dx),double(dy))/radius});
                    }
                };
                const auto codes_preserved = [](const Vector &raw,const Vector &candidate) {
                    const auto original = encode(raw),corrected = encode(candidate);
                    for (std::size_t c=0;c<3;++c)
                        if ((original[c]<255 && corrected[c]==255) || (original[c]>0 && corrected[c]==0))return false;
                    return true;
                };
                std::vector<LocalColourObservation> observations;
                each([&](const ColourPatchSample &sample) {
                    const auto [p,u,v,weight]=sample;
                    if (p==from || !seen(f,p) || !seen(g,p))return;
                    const auto first=colour(f,p),second=colour(g,p);
                    if (channelwise ? ((usable(f,p) & usable(g,p) & channels)!=channels) : (!inside(first)||!inside(second)))
                        return;
                    const auto &r=rays[p];
                    const Direction3d direction{r[0],r[1],r[2]};
                    const auto q = std::array{cameras[f].coordinate(direction),cameras[g].coordinate(direction)};
                    if (!q[0]||!q[1])return;
                    LocalColourObservation item{first,second,{},weight,u,v,unsigned(u>=0)+2U*unsigned(v>=0)};
                    for (std::size_t i=0;i<q.size();++i) {
                        std::size_t tap=0;
                        for (double tx:{std::floor(q[i]->x),std::ceil(q[i]->x)})
                            for (double ty:{std::floor(q[i]->y),std::ceil(q[i]->y)})
                                item.taps[i][tap++]={std::size_t(tx),std::size_t(ty)};
                    }
                    observations.push_back(item);
                });
                if (observations.size()<16){++refused_by_coverage;continue;}
                std::array<std::set<Tap>,2> trained_taps;
                for (const auto &obs:observations)
                    if (colour_training_sector(obs.sector))
                        for (std::size_t camera=0;camera<obs.taps.size();++camera)
                            trained_taps[camera].insert(obs.taps[camera].begin(),obs.taps[camera].end());
                std::vector<std::uint8_t> holdout(observations.size());
                for (std::size_t i=0;i<observations.size();++i) {
                    const auto &obs=observations[i];
                    if (colour_training_sector(obs.sector))
                        continue;
                    bool disjoint=true;
                    for (std::size_t camera=0;camera<obs.taps.size() && disjoint;++camera)
                        disjoint=std::ranges::none_of(obs.taps[camera],[&](auto tap){return trained_taps[camera].contains(tap);});
                    holdout[i]=disjoint;
                }
                ++trained;
                const auto correction=fit_local_colour(mode,observations,holdout,channels);
                if (!correction){++refused_by_coverage;continue;}
                const auto render_point=[&](const LocalColourCorrection &fit,const ColourPatchSample &sample)
                    -> std::optional<Vector> {
                    const auto [p,u,v,influence]=sample;
                    const auto camera=owner(p);
                    if ((camera!=f && (!balanced || camera!=g)) || !eligible(p,camera==f ? g:f))
                        return {};
                    // Refit from the measured source. Composing the new model with old RGB
                    // would apply camera compensation twice to the same samples.
                    const auto raw=correction_input(camera,p);
                    if (!channelwise && !inside(raw))
                        return {};
                    auto q=camera==f ? fit.apply(raw,balanced ? .5*influence:influence,u,v)
                                     : fit.apply_inverse(raw,.5*influence,u,v);
                    if (channelwise) {
                        const auto writable=channels & writable_mask(camera,p) & measured_rgb_channels(q);
                        for (std::size_t c=0;c<q.size();++c)
                            if (!(writable & (1U<<c)))
                                q[c]=published_at(p)[c];
                    }
                    const auto acquired=baseline_codes(p),current=stored_codes(p),proposed=encode(q);
                    if (recheck && changes_witness(p,camera==f ? g:f)) {
                        // A new fit must still agree with the previously measured
                        // witness on every channel the new fit may change.
                        const auto witness=colour(correction_peer[p],p);
                        if (gap(decoded(proposed),witness)>std::max(local_rgb_limit,gap(decoded(current),witness)))
                            return {};
                    }
                    const auto keeps_clipping=[&](const Color &previous) {
                        for (std::size_t c=0;c<previous.size();++c)
                            if ((previous[c]<255 && proposed[c]==255) || (previous[c]>0 && proposed[c]==0))
                                return false;
                        return true;
                    };
                    if ((channelwise || inside(q)) && keeps_clipping(acquired) && keeps_clipping(current) &&
                        (!(harmonize || overlap) || proposed!=current))
                        return q;
                    return {};
                };
                auto model=*correction;
                if (minimum) {
                    // Only the first endpoint moves. Each accepted linear component
                    // and its monotone RGB code therefore constrain one strength interval.
                    const auto fit_seed=[&](double strength) {
                        const auto fit=scale_unbalanced_colour(*correction,strength);
                        const auto seed=render_point(fit,{from,0.,0.,1.});
                        if (!seed)
                            return false;
                        const auto proposed=[&](auto p) {return p==from ? *seed : output[p];};
                        const auto encoded=[&](auto p) {return p==from ? decoded(encode(*seed)) : published_at(p);};
                        return excess(from,to,proposed)<=.06 && excess(from,to,encoded)<=.06;
                    };
                    const auto strength=minimum_colour_strength(fit_seed);
                    if (!strength)
                        continue;
                    model=scale_unbalanced_colour(*correction,*strength);
                }
                std::size_t total_gained=0;
                bool all_supported = true,enough = true;
                std::array<std::array<double,9>,4> fold_rows{};
                for (const unsigned sector:{0U,3U}) {
                    std::vector<double> old,newer;
                    std::size_t gained=0,lost=0;
                    double mse_before=0,mse_after=0;
                    for (std::size_t i=0;i<observations.size();++i) {
                        const auto &obs=observations[i];
                        if (obs.sector!=sector || !holdout[i])
                            continue;
                        const auto proposed=model.apply(obs.from,balanced ? .5*obs.weight:obs.weight,obs.u,obs.v);
                        const auto peer=balanced ? model.apply_inverse(obs.to,.5*obs.weight,obs.u,obs.v)
                                                 : obs.to;
                        const auto prior=gap(obs.from,obs.to);
                        const auto result=has_values(proposed) && has_values(peer) && codes_preserved(obs.from,proposed) &&
                                          codes_preserved(obs.to,peer) ? gap(proposed,peer) : prior;
                        mse_before+=prior*prior;
                        mse_after+=result*result;
                        old.push_back(prior);
                        newer.push_back(result);
                        gained+=prior>.06 && result<=.06;
                        lost+=prior<=.06 && result>.06;
                    }
                    if (old.size()<8){enough = false;break;}
                    ++independent_folds;
                    std::ranges::sort(old);
                    std::ranges::sort(newer);
                    const auto rank=95*(old.size()-1)/100;
                    total_gained+=gained;
                    all_supported&=!lost && mse_before>=mse_after && old[rank]>=newer[rank];
                    if (harmonize)
                        all_supported&=mse_before>mse_after;
                    fold_rows[sector]={double(from),double(to),double(sector),double(old.size()),mse_before/old.size(),
                                       mse_after/old.size(),old[rank],newer[rank],double(gained)};
                }
                if (!enough){++refused_by_coverage;continue;}
                if (!all_supported || (!harmonize && !total_gained)){++refused_by_holdout;continue;}
                ++validation;
                std::map<std::size_t,Vector> proposal;
                each([&](const ColourPatchSample &sample){
                    if (const auto colour=render_point(model,sample))
                        proposal.emplace(sample.pixel,*colour);
                });
                const auto tested = [&](auto p)->const Vector&{
                    const auto it=proposal.find(p);
                    return it!=proposal.end()?it->second:output[p];
                };
                const auto candidate_codes = [&](auto p){
                    const auto it=proposal.find(p);
                    return it!=proposal.end() ? encode(it->second) : stored_codes(p);
                };
                const auto candidate_at=[&](auto p){return decoded(candidate_codes(p));};
                if (excess(from,to,tested)>.06)continue;
                if (excess(from,to,candidate_at)>.06)continue;
                ++alternate;
                bool good = true;
                double seam_improvement=0,internal_growth=0;
                for (const auto &[p,v]:proposal)around(p,[&](auto q){
                    const auto prev=excess(p,q,at),next=excess(p,q,tested);
                    good&=next<=.06||next<=prev;
                    const auto stored=excess(p,q,published_at),stored_next=excess(p,q,candidate_at);
                    good&=stored>=0 && (stored_next<=.06||stored_next<=stored);
                    if ((harmonize || overlap) && owner(q)>=0 && (p<q || !proposal.contains(q))) {
                        const auto old=resolved_colour_excess(linear,stored_codes(p),stored_codes(q),stored);
                        const auto newer=resolved_colour_excess(linear,candidate_codes(p),candidate_codes(q),stored_next);
                        const auto difference=spherical_edge_length(p,q,w,h)*(old*old-newer*newer);
                        if (owner(p)!=owner(q))
                            seam_improvement+=difference;
                        else
                            internal_growth+=std::max(0.,-difference);
                    }
                });
                if (!good || ((harmonize || overlap) &&
                    !(seam_improvement>internal_growth && excess(from,to,candidate_at)<excess(from,to,published_at))))
                    continue;
                ++accepted;
                ++(balanced ? accepted_balanced:accepted_by_model)[std::size_t(mode)];
                overlap_accepted+=pass==ColourPass::encoded;
                channel_accepted+=pass==ColourPass::clipped_channels;
                angular_accepted+=angular && !minimum;
                minimum_accepted+=minimum;
                accepted_models.push_back({from,to,f,g,mode,balanced,pass,radius,model});
                heldout_ledger.push_back(fold_rows[0]);
                heldout_ledger.push_back(fold_rows[3]);
                for (const auto &[p,v]:proposal) {
                    output[p]=v;
                    modified[p]=true;
                    const auto witness=owner(p)==f ? g:f;
                    if (recheck && correction_peer[p]>=0 && correction_peer[p]!=witness)
                        rechecked[p]=true;
                    correction_peer[p]=witness;
                }
                break;
            }
        }
    };
    constexpr std::array modes{LocalColourModel::offset,LocalColourModel::affine,LocalColourModel::plane};
    if (harmonize) {
        for (const auto radius:{nominal_radius,2*nominal_radius})
            for (const bool balanced:{true,false})
                correct(LocalColourModel::offset,balanced,radius);
    } else {
        for (const bool balanced:{false,true})
            for (const auto mode:modes)
                correct(mode,balanced,nominal_radius);
        for (const bool balanced:{false,true}) {
            for (const auto mode:modes) {
                if (nominal_radius>1)
                    correct(mode,balanced,nominal_radius/2);
                correct(mode,balanced,2*nominal_radius);
            }
        }
        // Search the exact encoded result. In the refinement pass a conflicting
        // edge may need a different patch or have become visible only after encoding.
        failures.clear();
        walk([&](auto a,auto b) {
            if (owner(a)!=owner(b) && excess(a,b,published_at)>.06)
                failures.push_back({a,b});
        });
        for (const auto radius:{nominal_radius,2*nominal_radius,nominal_radius/2})
            if (radius>0)
                for (const bool balanced:{false,true})
                    for (const auto mode:modes)
                        correct(mode,balanced,radius,ColourPass::encoded);
        for (const auto radius:{nominal_radius,2*nominal_radius,nominal_radius/2})
            if (radius>0)
                for (const bool balanced:{false,true})
                    for (const auto mode:modes)
                        correct(mode,balanced,radius,ColourPass::clipped_channels);
        for (const auto pass:{ColourPass::angular,ColourPass::angular_recheck})
            for (const auto radius:{nominal_radius,2*nominal_radius,nominal_radius/2})
                if (radius>0)
                    for (const bool balanced:{false,true})
                        for (const auto mode:modes)
                            correct(mode,balanced,radius,pass);
        for (const auto pass:{ColourPass::minimum,ColourPass::minimum_recheck})
            for (const auto radius:{nominal_radius,2*nominal_radius,nominal_radius/2})
                if (radius>0)
                    for (const auto mode:modes)
                        correct(mode,false,radius,pass);
    }
    std::size_t remaining=0;
    walk([&](auto a,auto b) {
        if (owner(a)!=owner(b))
            remaining+=harmonize ? resolved(a,b)>0 && !locked[a] && !locked[b] : excess(a,b,at)>.06;
    });
    fs::create_directories(destination);
    std::ofstream ledger(destination/"accepted-holdouts.csv");
    ledger<<std::setprecision(17)<<"from,to,sector,test,mse_before,mse_after,p95_before,p95_after,gained\n";
    for (const auto &row:heldout_ledger) {
        for (std::size_t i=0;i<row.size();++i)ledger<<row[i]<<(i+1==row.size()?'\n':',');
    }
    finish(ledger);
    std::ofstream models(destination/"accepted-models.csv");
    models<<std::setprecision(17)<<"from,to,owner,witness,red_offset,green_offset,blue_offset,model,"
        "red_gain,green_gain,blue_gain,red_horizontal,green_horizontal,blue_horizontal,"
        "red_vertical,green_vertical,blue_vertical,radius_pixels\n";
    for (const auto &row : accepted_models) {
        models<<row.from<<','<<row.to<<','<<row.owner<<','<<row.witness;
        for (const auto c:row.correction.offset)
            models<<','<<c;
        models<<','<<colour_pass_names[std::size_t(row.pass)]
              <<(row.balanced ? "balanced-" : "")<<model_names[std::size_t(row.mode)];
        for (const auto &parameters:{row.correction.gain,row.correction.horizontal,row.correction.vertical})
            for (const auto c:parameters)
                models<<','<<c;
        models<<','<<row.radius<<'\n';
    }
    finish(models);
    std::ofstream m(destination/"colour-experiment.json");
    m<<"{\"measurement\":\""<<(harmonize ? "above_png_rounding" : "above_rgb_tolerance")
     <<"\",\"before\":"<<initial_failures<<",\"after\":"<<remaining<<",\"attempts\":"<<attempts
     <<",\"trained\":"<<trained<<",\"validated\":"<<validation<<",\"could_fix_seed\":"<<alternate
     <<",\"coverage_refusals\":"<<refused_by_coverage<<",\"heldout_refusals\":"<<refused_by_holdout
     <<",\"independent_folds\":"<<independent_folds<<",\"budget_exhausted\":"<<std::boolalpha<<budget_exhausted
     <<",\"accepted\":"<<accepted<<",\"accepted_offset\":"<<accepted_by_model[0]
     <<",\"accepted_affine\":"<<accepted_by_model[1]<<",\"accepted_spatial_plane\":"<<accepted_by_model[2]
     <<",\"accepted_balanced_offset\":"<<accepted_balanced[0]
     <<",\"accepted_balanced_affine\":"<<accepted_balanced[1]
     <<",\"accepted_balanced_spatial_plane\":"<<accepted_balanced[2]
     <<",\"overlap_attempts\":"<<overlap_attempts<<",\"overlap_accepted\":"<<overlap_accepted
     <<",\"unwritable_seeds_skipped\":"<<unwritable_seeds
     <<",\"channel_attempts\":"<<channel_attempts<<",\"channel_accepted\":"<<channel_accepted
     <<",\"channel_budget_exhausted\":"<<channel_budget_exhausted
     <<",\"angular_attempts\":"<<angular_attempts<<",\"angular_accepted\":"<<angular_accepted
     <<",\"angular_budget_exhausted\":"<<angular_budget_exhausted
     <<",\"minimum_attempts\":"<<minimum_attempts<<",\"minimum_accepted\":"<<minimum_accepted
     <<",\"minimum_budget_exhausted\":"<<minimum_budget_exhausted
     <<",\"rechecked_witness_pixels\":"<<std::ranges::count(rechecked,true)
     <<",\"modified_cells\":"<<std::ranges::count(modified,true)<<"}\n";
    finish(m);
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*size)},mask=rgb;
    for (std::size_t p=0;p<size;++p){
        const auto *q=base.rgba.get()+4*p;
        std::fill_n(mask.pixels.begin()+3*p,3,q[3]);
        if (modified[p]){
            const auto c = encode(output[p]);std::copy(c.begin(),c.end(),rgb.pixels.begin()+3*p);
        }else std::copy_n(q,3,rgb.pixels.begin()+3*p);
    }
    const auto path=destination/"spherical-colour-test.png";
    write_coverage_png(path,rgb,mask);
    return audit_colour_png(path,base,samples,w,h,local,rim,measured_edges);
}
