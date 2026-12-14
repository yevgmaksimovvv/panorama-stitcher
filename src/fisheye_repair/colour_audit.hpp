#pragma once

namespace {
std::pair<std::size_t,std::size_t> compare_encoded_transitions(const fs::path &baseline,const fs::path &candidate,const fs::path &out,
        const SphericalComposition &composition,const SphericalSourceSampler &old_source,
        const SphericalSourceSampler &next_source) {
    const auto width=composition.rgb.width,height=composition.rgb.height,area=width*height;
    const auto decode=[&](const fs::path &path) {
        int w=0,h=0,channels=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> image(
            stbi_load(path.string().c_str(),&w,&h,&channels,4),stbi_image_free);
        if (!image || std::size_t(w)!=width || std::size_t(h)!=height || channels!=4)
            throw std::runtime_error("Need the recorded RGBA exports");
        return image;
    };
    const auto before=decode(baseline),after=decode(candidate);
    const auto lut=detail::native_fisheye::linear_table();
    const auto colour=[&](const SphericalSourceSampler &sampler,std::size_t f,std::size_t p)
        ->std::optional<std::array<double,3>> {
        const auto measurement=sampler(f,p,width);
        if (!measurement) return {};
        auto value=measurement->linear_rgb;
        for (std::size_t c=0;c<3;++c) value[c]*=composition.applied_gains[f][c];
        return value;
    };
    const auto excess=[&](const SphericalSourceSampler &sampler,const stbi_uc *rgba,std::size_t p,
                          std::size_t q,std::size_t a,std::size_t b)->std::optional<double> {
        const auto oa=colour(sampler,a,p),ob=colour(sampler,b,q);
        const auto xa=colour(sampler,a,q),xb=colour(sampler,b,p);
        if (!oa || !ob) throw std::logic_error("Selected native owner lacks a sample");
        if (!xa && !xb) return {};
        double result=0;
        for (std::size_t c=0;c<3;++c) {
            const auto gradient=std::max(xa?std::abs((*xa)[c]-(*oa)[c]):0.,xb?std::abs((*xb)[c]-(*ob)[c]):0.);
            result=std::max(result,std::abs(lut[rgba[4*p+c]]-lut[rgba[4*q+c]])-gradient);
        }
        return result;
    };
    const auto limit=NativeBlendConfig{}.maximum_colour_difference;
    std::size_t old_count=0,new_count=0,additions=0,removed=0,worse=0,coverage_changed=0,support_changed=0;
    std::ofstream rows(out/"transitions.csv"),stats(out/"transitions.json");
    rows<<std::setprecision(17)<<"from,to,first,second,old_excess,new_excess,old_conflict,new_conflict,pixels_changed,old_png_new_geometry,new_png_old_geometry\n";
    const auto examine=[&](std::size_t p,std::size_t q) {
        const auto a=composition.owner[p],b=composition.owner[q];
        if (a==b || a==255 || b==255) return;
        const auto old=excess(old_source,before.get(),p,q,a,b);
        const auto next=excess(next_source,after.get(),p,q,a,b);
        support_changed+=bool(old)!=bool(next);
        if (!old || !next) return;
        const bool was=*old>limit,now=*next>limit;
        old_count+=was;
        new_count+=now;
        additions+=now&&!was;
        removed+=was&&!now;
        worse+=was&&now&&*next>*old;
        if (!was && !now) return;
        const auto changed=[&](std::size_t r) {
            return !std::equal(before.get()+4*r,before.get()+4*r+3,after.get()+4*r);
        };
        const auto old_png_new_native=excess(next_source,before.get(),p,q,a,b);
        const auto new_png_old_native=excess(old_source,after.get(),p,q,a,b);
        rows<<p<<','<<q<<','<<int(a)<<','<<int(b)<<','<<*old<<','<<*next<<','<<was<<','<<now<<','<<(changed(p)||changed(q))
            <<','<<old_png_new_native.value()<<','<<new_png_old_native.value()<<'\n';
    };
    for (std::size_t p=0;p<area;++p) {
        coverage_changed+=before.get()[4*p+3]!=after.get()[4*p+3];
        examine(p,p-p%width+(p%width+1)%width);
        if (p+width<area) examine(p,p+width);
    }
    stats<<"{\"before\":"<<old_count<<",\"after\":"<<new_count<<",\"new_conflicts\":"<<additions
         <<",\"removed_conflicts\":"<<removed<<",\"worsened_existing_conflicts\":"<<worse
         <<",\"native_overlap_changes\":"<<support_changed<<",\"alpha_changed\":"<<coverage_changed<<"}\n";
    return {old_count,new_count};
}
}
