// This probe replays newly acquired fractional area without changing the fixed mosaic.
struct FractionalRimObservation {
    std::uint8_t owner=0;
    std::uint16_t footprint=0;
    double fraction=0,axis=-2;
};
struct OffCentreRimObservation {
    FractionalRimObservation support;
    Vector linear;
};
struct OffCentreRim {
    std::map<std::size_t,OffCentreRimObservation> candidates;
    std::map<std::size_t,std::array<std::uint16_t,maximum_spherical_sources>> footprints;
};

double rim_lane_weight(std::size_t y,unsigned row,std::size_t height) {
    return std::sin((y+(row+.5)/4)*pi/height);
}

// Four longitude strips share each sub-row's exact solid angle.
// The sine-product form keeps the calculation well conditioned at both poles.
double rim_solid_angle_fraction(std::uint16_t mask,std::size_t y,std::size_t height) {
    if (mask==0xffff)
        return 1;
    double weight=0,total=0;
    for (unsigned row=0;row<4;++row) {
        const auto row_weight=rim_lane_weight(y,row,height);
        weight+=row_weight*std::popcount(unsigned(mask>>(4*row))&15U);
        total+=4*row_weight;
    }
    return weight/total;
}

void observe_off_centre_rim(OffCentreRim &out,const RgbImage &image,const SensorAperture &circle,
                            const Axes &pose,Grid grid,const Lens &lens,std::size_t camera,
                            std::size_t pixel,std::size_t width,std::size_t height,double axis,bool propose) {
    OffCentreRimObservation candidate{{std::uint8_t(camera+1),0,0,axis},{}};
    double weight=0;
    for (unsigned y=0;y<4;++y) {
        const auto lane=rim_lane_weight(pixel/width,y,height);
        for (unsigned x=0;x<4;++x) {
            const auto u=double(pixel%width)+(x+.5)/4-.5,v=double(pixel/width)+(y+.5)/4-.5;
            const auto p=project_ray(local(pose,rim_direction(u,v,width,height)),grid,lens);
            if (!p || !witnessed_rim_box(image,circle,*p,0) ||
                !witnessed_rim_subcell(image,circle,pose,grid,lens,u,v,.125,4,width,height))
                continue;
            if (propose) {
                const auto colour=linear_sample(image,p->x,p->y);
                for (std::size_t c=0;c<colour.size();++c)
                    candidate.linear[c]+=lane*colour[c];
                weight+=lane;
            }
            candidate.support.footprint|=std::uint16_t(1U<<(4*y+x));
        }
    }
    const auto mask=candidate.support.footprint;
    if (!mask)
        return;
    out.footprints[pixel][camera]=mask;
    if (!propose || mask==0xffff)
        return;
    for (auto &v:candidate.linear)
        v/=weight;
    candidate.support.fraction=rim_solid_angle_fraction(mask,pixel/width,height);
    const auto previous=out.candidates.find(pixel);
    if (previous==out.candidates.end() ||
        std::pair{candidate.support.fraction,axis}>
            std::pair{previous->second.support.fraction,previous->second.support.axis})
        out.candidates.insert_or_assign(pixel,candidate);
}

void verify_rim_area_weights() {
    constexpr std::size_t height=512;
    for (const auto y : {std::size_t{0},height/2,height-1}) {
        require(rim_solid_angle_fraction(0,y,height)==0 && rim_solid_angle_fraction(0xffff,y,height)==1,
                "Empty or full solid angle did not retain its opacity");
        require(std::abs(rim_solid_angle_fraction(0x3333,y,height)-.5)<1e-12,
                "Two longitude lanes must occupy half the parent area");
        const auto portion=rim_solid_angle_fraction(0x7531,y,height);
        const auto rest=rim_solid_angle_fraction(0x8ace,y,height);
        require(std::abs(portion+rest-1)<1e-12,"Disjoint complementary subcells lost area");
    }
    const auto polar=rim_solid_angle_fraction(0x000f,0,height);
    require(polar<.1 && std::abs(polar-rim_solid_angle_fraction(0xf000,height-1,height))<1e-12,
            "The solid angle at a pole must follow latitude and reflect across the equator");
}

void audit_fractional_rim(const fs::path &out,bool verify,const SeamProjectionEvidence &base,
                         const SeamSamples &conservative,const RimExtensionWitnesses &rim,
                         std::span<const FractionalRimObservation> area_samples,const std::optional<OffCentreRim> &off_centre,
                         std::size_t w,std::size_t h,
                         std::vector<panorama::fisheye_cli::RimCell> *result) {
    const auto count=w*h;
    const auto frame_count=base.gains.size();
    constexpr std::uint8_t none=255;
    const SphericalSourceSampler original=[&](std::size_t f,std::size_t p,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        require(width==w,"Rim area changed the frozen sample dimensions");
        const auto raw=conservative[f*count+p];
        if (raw.validity==1)
            return SphericalSourceSample{raw.linear,0};
        const auto &witnesses=rim.extra[f];
        const auto it=std::ranges::lower_bound(witnesses,p,{},&RimWitness::first);
        if (it==witnesses.end() || it->first!=p)
            return {};
        return SphericalSourceSample{it->second,0};
    };
    SphericalComposition basis;
    basis.rgb.width=w;
    basis.rgb.height=h;
    basis.owner.resize(count,none);
    for (const auto &gain:base.gains)
        basis.applied_gains.push_back(gain.value_or(Vector{1,1,1}));
    std::vector<std::uint8_t> full(count,none),part(count,none),adopted(count);
    for (std::size_t p=0;p<count;++p) {
        const auto owner=base.sources.pixels[3*p+1];
        if (owner)
            basis.owner[p]=owner-1;
        if (const auto camera=rim.candidate[p])
            full[p]=camera-1;
    }
    using Status=SphericalExtensionStatus;
    const auto whole=guard_spherical_coverage_extension(basis,full,original);
    std::size_t full_adopted=0,partial_adopted=0,partial_proposed=0,subcells=0;
    double partial_cell_equivalent=0;
    for (std::size_t p=0;p<count;++p) {
        if (whole.status[p]==Status::adopted) {
            basis.owner[p]=full[p];
            adopted[p]=1;
            ++full_adopted;
        }
        const auto &sample=area_samples[p];
        if (basis.owner[p]==none && sample.owner && sample.footprint!=0xffff) {
            require(sample.owner<=frame_count && sample.footprint!=0,"Invalid fractional rim observation");
            part[p]=sample.owner-1;
            ++partial_proposed;
        }
    }
    const auto partial=guard_spherical_coverage_extension(basis,part,original);
    for (std::size_t p=0;p<count;++p) {
        if (partial.status[p]==Status::adopted) {
            basis.owner[p]=part[p];
            adopted[p]=2;
            ++partial_adopted;
            subcells+=std::popcount(unsigned(area_samples[p].footprint));
            partial_cell_equivalent+=area_samples[p].fraction;
        }
    }

    std::size_t off_candidates=0,off_adopted=0,off_unmeasured=0,off_excess=0,off_clipped=0;
    SphericalCoverageExtension off_guard;
    if (off_centre && !off_centre->candidates.empty()) {
        std::vector<std::uint8_t> proposed(count,none);
        for (const auto &[p,observation]:off_centre->candidates)
            if (basis.owner[p]==none) {
                proposed[p]=observation.support.owner-1;
                ++off_candidates;
            }
        // Do not give an existing observation a different footprint.
        const SphericalSourceSampler alongside=[&](std::size_t f,std::size_t p,std::size_t width)
            ->std::optional<SphericalSourceSample> {
            if (proposed[p]==f)
                return SphericalSourceSample{off_centre->candidates.at(p).linear,0};
            return original(f,p,width);
        };
        const auto shared=[&](std::size_t a,std::size_t b,std::uint8_t f,std::uint8_t g) {
            for (const auto p:{a,b}) {
                const auto found=off_centre->footprints.find(p);
                const auto published=adopted[p]==2 ? area_samples[p].footprint : std::uint16_t{0xffff};
                if (found!=off_centre->footprints.end() && (found->second[f]&found->second[g]&published)!=0)
                    return true;
            }
            return false;
        };
        off_guard=guard_spherical_coverage_extension(basis,proposed,alongside,SphericalExtensionColour::absolute_jump,shared);
        for (const auto &[p,observation]:off_centre->candidates) {
            const auto verdict=off_guard.status[p];
            off_unmeasured+=verdict==Status::unmeasured;
            off_excess+=verdict==Status::excess;
            off_clipped+=verdict==Status::saturated;
            if (verdict==Status::adopted) {
                basis.owner[p]=proposed[p];
                adopted[p]=3;
                ++off_adopted;
                ++partial_adopted;
                subcells+=std::popcount(unsigned(observation.support.footprint));
                partial_cell_equivalent+=observation.support.fraction;
            }
        }
    }
    const auto fractional=[&](std::size_t p)->const FractionalRimObservation & {
        return adopted[p]==3 ? off_centre->candidates.at(p).support : area_samples[p];
    };
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*count)};
    std::vector<double> alpha(count);
    for (std::size_t p=0;p<count;++p) {
        const auto *prior=base.rgba.get()+4*p;
        std::copy_n(prior,3,rgb.pixels.begin()+3*p);
        alpha[p]=prior[3]/255.;
        if (!adopted[p])
            continue;
        const auto f=basis.owner[p];
        auto source=adopted[p]==3 ? off_centre->candidates.at(p).linear : original(f,p,w).value().linear_rgb;
        for (std::size_t c=0;c<3;++c)
            source[c]*=basis.applied_gains[f][c];
        const auto codes=encode(source);
        std::copy(codes.begin(),codes.end(),rgb.pixels.begin()+3*p);
        alpha[p]=adopted[p]==1 ? 1 : std::floor(255*fractional(p).fraction)/255;
    }
    const auto raster=out/"spherical-rim-area.png";
    const auto ledger=out/"rim-area-cells.csv";
    const auto summary=out/"rim-area.json";
    std::ostringstream report;
    report<<std::setprecision(17)<<"{\"legacy_complete_cells\":"<<full_adopted
        <<",\"partial_candidates\":"<<partial_proposed+off_candidates<<",\"partial_adopted\":"<<partial_adopted
        <<",\"proved_subcells\":"<<subcells<<",\"partial_area_in_parent_cells\":"<<partial_cell_equivalent
        <<",\"preserved_rgba_pixels\":"<<count-full_adopted-partial_adopted
        <<",\"new_full_seam_edges\":"<<whole.added_source_edges<<",\"new_partial_seam_edges\":"<<partial.added_source_edges
        <<",\"maximum_partial_seam_excess\":"<<partial.maximum_excess;
    if (off_centre)
        report<<",\"off_centre_candidates\":"<<off_candidates
              <<",\"off_centre_adopted\":"<<off_adopted
              <<",\"off_centre_unmeasured\":"<<off_unmeasured
              <<",\"off_centre_excess\":"<<off_excess
              <<",\"off_centre_clipped\":"<<off_clipped
              <<",\"off_centre_edges\":"<<off_guard.added_source_edges
              <<",\"maximum_off_centre_jump\":"<<off_guard.maximum_excess;
    report<<",\"panorama_permitted\":false}";
    if (!verify) {
        require(!fs::exists(out),"Fractional rim output must be new");
        fs::create_directories(out);
        std::ofstream cells(ledger);
        cells<<std::setprecision(17)<<"x,y,frame,subcell_mask,covered_fraction,alpha\n";
        for (std::size_t p=0;p<count;++p) {
            if (!adopted[p])
                continue;
            cells<<p%w<<','<<p/w<<','<<unsigned(basis.owner[p])<<','
                 <<(adopted[p]==1 ? 65535 : fractional(p).footprint)<<','
                 <<(adopted[p]==1 ? 1 : fractional(p).fraction)<<','<<std::lround(255*alpha[p])<<'\n';
        }
        finish(cells);
        if (full_adopted || partial_adopted)
            write_fractional_coverage_png(raster,rgb,alpha);
        std::ofstream json(summary);
        json<<report.str()<<'\n';
        finish(json);
        return;
    }
    const auto rows=csv(ledger,6,8'000'000);
    require(rows.size()==full_adopted+partial_adopted && metadata(summary)==report.str(),
            "Fractional rim statistics did not replay");
    int width=0,height=0,channels=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> image(nullptr,stbi_image_free);
    if (!rows.empty()) {
        image.reset(stbi_load(raster.string().c_str(),&width,&height,&channels,4));
        require(image && width==int(w) && height==int(h) && channels==4,"Fractional rim raster dimensions changed");
    } else
        require(!fs::exists(raster),"No-op fractional rim wrote a redundant panorama");
    std::size_t line=0;
    for (std::size_t p=0;p<count;++p) {
        const auto mark=std::size_t(std::lround(alpha[p]*255));
        if (adopted[p]) {
            const auto &r=rows.at(line++);
            const auto mask=adopted[p]==1 ? std::uint16_t{0xffff} : fractional(p).footprint;
            const auto fraction=adopted[p]==1 ? 1 : fractional(p).fraction;
            require(index(r[0])==p%w && index(r[1])==p/w && index(r[2])==basis.owner[p] &&
                        index(r[3])==mask && std::abs(number(r[4])-fraction)<1e-13 && index(r[5])==mark,
                    "Fractional rim ledger overstates original support");
            // Independent area integral from row endpoints, including polar rows.
            double area=0;
            for (std::size_t subrow=0;subrow<4;++subrow) {
                const double top=(p/w+subrow*.25)*pi/h;
                const double bottom=(p/w+(subrow+1)*.25)*pi/h;
                const auto lanes=std::popcount(unsigned(mask>>(4*subrow))&15U);
                area+=lanes*(std::cos(top)-std::cos(bottom));
            }
            const double interval=4*(std::cos(double(p/w)*pi/h)-std::cos(double(p/w+1)*pi/h));
            require(std::abs(area/interval-fraction)<1e-9 && mark/255.<=fraction+1e-14,
                    "Fractional rim opacity exceeds the independently measured solid angle");
            if (result)
                result->push_back({p,basis.owner[p],mark});
        }
        if (image)
            require(image.get()[4*p+3]==mark &&
                        std::equal(rgb.pixels.begin()+3*p,rgb.pixels.begin()+3*p+3,image.get()+4*p),
                    "Fractional rim has inconsistent RGB or alpha");
    }
    std::cerr<<report.str()<<'\n';
}

// The three input layers have already been checked against the same JPEGs.
// Keep their exact bytes when both pixels and their incident edges are disjoint.
void merge_verified_rim_area(const fs::path &out,const SeamProjectionEvidence &base,const std::optional<fs::path> &rim,
                             const std::optional<fs::path> &local,const std::optional<fs::path> &colour,
                             std::size_t width,std::size_t height) {
    require(!fs::exists(out),"Merged rim output must be new");
    const auto area=width*height;
    RgbImage result{width,height,std::vector<std::uint8_t>(3*area)};
    std::vector<std::uint8_t> pinned(area),expected_alpha(area);
    for (std::size_t p=0;p<area;++p) {
        const auto *rgba=base.rgba.get()+4*p;
        std::copy_n(rgba,3,result.pixels.begin()+3*p);
        expected_alpha[p]=rgba[3];
    }
    const std::array<std::optional<fs::path>,3> layers{
        rim ? std::optional(*rim/"spherical-rim-area.png") : std::nullopt,
        local ? std::optional(*local/"spherical-local.png") : std::nullopt,
        colour
    };
    std::array<std::size_t,3> changed{};
    for (std::size_t i=0;i<layers.size();++i) {
        if (!layers[i])
            continue;
        int w=0,h=0,c=0;
        const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> image(
            stbi_load(layers[i]->string().c_str(),&w,&h,&c,4),stbi_image_free);
        require(image && w==int(width) && h==int(height) && c==4,"Invalid verified layer for rim merge");
        std::vector<std::uint8_t> moved(area);
        for (std::size_t p=0;p<area;++p)
            moved[p]=!std::equal(base.rgba.get()+4*p,base.rgba.get()+4*p+4,image.get()+4*p);
        changed[i]=std::ranges::count(moved,std::uint8_t{1});
        const auto separated=select_isolated_spherical_patch(width,height,pinned,moved);
        require(std::size_t(std::ranges::count(separated,true))==changed[i],
                "Rim merge layers overlap or touch without a shared proof");
        for (std::size_t p=0;p<area;++p) {
            if (!moved[p])
                continue;
            pinned[p]=1;
            const auto *rgba=image.get()+4*p;
            std::copy_n(rgba,3,result.pixels.begin()+3*p);
            expected_alpha[p]=rgba[3];
        }
    }
    fs::create_directories(out);
    const auto path=out/"spherical-rim-merged.png";
    std::vector<double> alpha(area);
    std::ranges::transform(expected_alpha,alpha.begin(),[](std::uint8_t value) {return value/255.;});
    write_fractional_coverage_png(path,result,alpha);
    int w=0,h=0,c=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> check(
        stbi_load(path.string().c_str(),&w,&h,&c,4),stbi_image_free);
    require(check && w==int(width) && h==int(height) && c==4,"Merged rim encoding changed dimensions");
    for (std::size_t p=0;p<area;++p) {
        require(std::equal(result.pixels.begin()+3*p,result.pixels.begin()+3*p+3,check.get()+4*p) &&
                    expected_alpha[p]==check.get()[4*p+3],
                "Merged rim PNG changed an independently verified RGB or alpha value");
    }
    std::ofstream summary(out/"rim-area-merge.json");
    summary<<"{\"rgba_pixels_checked\":"<<area<<",\"rim_pixels\":"<<changed[0]
           <<",\"geometry_pixels\":"<<changed[1]<<",\"colour_pixels\":"<<changed[2]
           <<",\"preserved_pixels\":"<<area-changed[0]-changed[1]-changed[2]<<",\"panorama_permitted\":false}\n";
    finish(summary);
}
