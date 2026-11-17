#include "native_probe_io.hpp"
#include "sha256.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/planar_motion_discovery.hpp"
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace panorama;
using namespace verification::native_io;
using namespace panorama::detail::raster;
namespace {
struct Work { std::size_t source = 0, target = 0; std::vector<PointPair> points; PlanarMotionDiscovery result; };
constexpr std::array<Colour, 7> colours{{{40,230,75},{255,170,20},{55,160,255},{245,50,205},
                                        {20,230,220},{240,240,30},{160,90,250}}};
void pixel(Canvas &c, long long x, long long y, Colour colour) {
    if (x < 0 || y < 0 || x >= static_cast<long long>(c.image.width) || y >= static_cast<long long>(c.image.height)) return;
    for (unsigned k = 0; k < 3; ++k) c.image.pixels[3 * (std::size_t(y) * c.image.width + std::size_t(x)) + k] = colour[k];
}
Point2d screen(const RgbImage &im, Point2d p, std::size_t left, std::size_t top, std::size_t width, std::size_t height) {
    const auto ratio = std::min(double(width) / im.width, double(height) / im.height);
    const auto w = std::max<std::size_t>(1, std::size_t(im.width * ratio));
    const auto h = std::max<std::size_t>(1, std::size_t(im.height * ratio));
    return {left + (width - w) / 2. + (p.x + .5) * w / im.width - .5,
            top + (height - h) / 2. + (p.y + .5) * h / im.height - .5};
}
void line(Canvas &c, Point2d a, Point2d b, Colour colour, bool large) {
    const auto steps = std::max(1LL, std::llround(std::max(std::abs(a.x - b.x), std::abs(a.y - b.y))));
    for (long long i = 0; i <= steps; ++i)
        pixel(c, std::llround(a.x + (b.x - a.x) * i / steps), std::llround(a.y + (b.y - a.y) * i / steps), colour);
    if (large) for (auto p : {a,b}) for (int d = -3; d <= 3; ++d) {
        pixel(c, std::llround(p.x) + d, std::llround(p.y), colour);
        pixel(c, std::llround(p.x), std::llround(p.y) + d, colour);
    }
}
std::vector<std::size_t> ranked(const Work &w) {
    std::vector<std::size_t> order;
    for (std::size_t c = 0; c < w.result.clusters.size(); ++c)
        if (w.result.clusters[c].refit_retains_all_members) order.push_back(c);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return w.result.clusters[a].members.size() > w.result.clusters[b].members.size();
    });
    return order;
}
void draw(Canvas &figure, const Work &w, std::span<const RgbImage> images,
           std::size_t left, std::size_t top, std::size_t width, std::size_t height, bool large) {
    const auto half = (width - 20) / 2;
    const auto &a = images[w.source], &b = images[w.target];
    figure.fit(a, left, top, half, height, true);
    figure.fit(b, left + half + 20, top, half, height, true);
    std::vector<Colour> palette(w.points.size(), Colour{145,155,170});
    const auto order = ranked(w);
    for (std::size_t k = 0; k < order.size(); ++k)
        for (auto i : w.result.clusters[order[k]].members) palette[i] = colours[k % colours.size()];
    // Every raw claim is shown; gray is unassigned/small/unsupported, not erased.
    for (std::size_t i = 0; i < w.points.size(); ++i) {
        const auto p = w.points[i];
        line(figure, screen(a,p.left,left,top,half,height),
              screen(b,p.right,left+half+20,top,half,height),palette[i],large);
    }
}
}
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply saved ordinary RGB series and NEW planar motion discovery output");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Motion discovery output must be new");
        fs::path metadata;
        for (const auto *name : {"scene-geometry/native-audit/sources.csv", "rotation-camera-review/native-audit/sources.csv", "native-global-baseline/sources.csv"})
            if (fs::exists(input / name)) { metadata = input / name; break; }
        require(!metadata.empty(), "Motion discovery has no original-RGB identity metadata");
        const auto source_rows = csv(metadata, 4), edges = csv(input / "edges.csv", 12);
        const auto claims = csv(input / "common-claims.csv", 8);
        const auto input_hash = verification::file_sha256(input / "common-claims.csv");
        require(source_rows.size() >= 2 && source_rows.size() <= 15 && !edges.empty(), "Invalid motion discovery series");
        std::vector<RgbImage> images;
        std::vector<double> lenses(source_rows.size());
        const auto lens_file=input/"scene-geometry/native-audit/source-projective-lenses.csv";
        const bool fitted_lenses=fs::exists(lens_file);
        if (fitted_lenses) {
            const auto rows=csv(lens_file,19);
            require(rows.size()==source_rows.size(),"Motion lens context source count differs");
            for(std::size_t f=0;f<rows.size();++f) {
                require(index(rows[f][0])==f&&rows[f][1]==source_rows[f][3]&&
                    rows[f][2]==source_rows[f][1]&&rows[f][3]==source_rows[f][2],"Motion lens context original RGB differs");
                lenses[f]=number(rows[f][4]);
            }
        }
        for (std::size_t f = 0; f < source_rows.size(); ++f) {
            auto image = read_rgb8(input / ("F" + std::to_string(f) + ".png"));
            require(index(source_rows[f][0]) == f && image.width == index(source_rows[f][1]) &&
                        image.height == index(source_rows[f][2]) && rgb8_fingerprint(image) == std::stoull(source_rows[f][3]),
                    "Motion discovery original image identity differs");
            images.push_back(std::move(image));
        }
        std::vector<Work> work(edges.size());
        for (std::size_t p = 0; p < edges.size(); ++p) {
            require(index(edges[p][0]) == p, "Motion discovery pair order differs");
            work[p].source = index(edges[p][1]); work[p].target = index(edges[p][2]);
            require(work[p].source < work[p].target && work[p].target < images.size(), "Invalid motion discovery source slots");
        }
        for (const auto &r : claims) {
            const auto p = index(r[0]);
            require(p < work.size() && index(r[1]) == work[p].points.size(), "Motion discovery lost a raw claim identity");
            work[p].points.push_back({{number(r[2]),number(r[3])},{number(r[4]),number(r[5])}});
        }
        fs::create_directories(output);
        std::ofstream points(output/"raw-points.csv"), models(output/"hypotheses.csv"),
            clusters(output/"clusters.csv"), merges(output/"merges.csv"), samples(output/"samples.csv"),
            scores(output/"pair-scores.csv"), config(output/"configuration.csv");
        std::ofstream lens_context(output/"source-lenses.csv");
        lens_context<<std::setprecision(17)<<"frame,width,height,beta\n";
        for(std::size_t f=0;f<images.size();++f)lens_context<<f<<','<<images[f].width<<','<<images[f].height<<','<<lenses[f]<<'\n';
        finish(lens_context);
        points<<std::setprecision(17)<<"pair,row,source,target,sx,sy,tx,ty,cluster\n";
        models<<std::setprecision(17)<<"pair,hypothesis,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        clusters<<std::setprecision(17)<<"pair,cluster,members,shared_hypotheses,has_refit,max_error,p95_error,all_members_retained,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        merges<<"pair,step,first,second,intersection,union_size\n";
        samples<<"pair,sample,uniform,row0,row1,row2,row3,hypothesis\n";
        scores<<"pair,source,target,raw_points,samples,uniform_samples,local_samples,valid_hypotheses,clusters,all_member_refits,completed,budget_limited,peak_heap_entries\n";
        PlanarMotionDiscoveryConfig policy;
        config<<std::setprecision(17)<<"hypotheses,maximum_points,maximum_heap_entries,inlier_threshold,sampling_sigma,seed\n"
              <<policy.hypotheses<<','<<policy.maximum_points<<','<<policy.maximum_heap_entries<<','
              <<policy.inlier_threshold<<','<<policy.sampling_sigma<<','<<policy.seed<<'\n';
        std::size_t detail = 0, total_refits = 0, total_points = 0;
        for (std::size_t p = 0; p < work.size(); ++p) {
            auto &w = work[p];
            policy.source_division_coefficient=lenses[w.source];policy.target_division_coefficient=lenses[w.target];
            w.result = discover_planar_motions(w.points,images[w.source].width,images[w.source].height,
                                                images[w.target].width,images[w.target].height,policy);
            require(w.result.completed, "Motion discovery exhausted its fixed work budget");
            const auto &r = w.result;
            std::vector<std::size_t> labels(w.points.size(),w.points.size());
            for (std::size_t c = 0; c < r.clusters.size(); ++c) {
                const auto &cluster = r.clusters[c];
                for (auto i : cluster.members) { require(labels[i]==w.points.size(),"Duplicated motion membership"); labels[i]=c; }
                clusters<<p<<','<<c<<','<<cluster.members.size()<<','<<cluster.shared_hypotheses.size()<<','
                        <<bool(cluster.least_squares_model)<<','<<cluster.maximum_error<<','<<cluster.p95_error<<','<<cluster.refit_retains_all_members;
                for (auto v : cluster.least_squares_model.value_or(Homography{})) clusters<<','<<v;
                clusters<<'\n';
            }
            for (std::size_t i = 0; i < w.points.size(); ++i) {
                require(labels[i]<r.clusters.size(),"Unaccounted raw motion claim"); const auto a=w.points[i];
                points<<p<<','<<i<<','<<w.source<<','<<w.target<<','<<a.left.x<<','<<a.left.y<<','<<a.right.x<<','<<a.right.y<<','<<labels[i]<<'\n';
            }
            for (std::size_t h=0;h<r.hypotheses.size();++h) { models<<p<<','<<h;for(auto v:r.hypotheses[h])models<<','<<v;models<<'\n'; }
            for (std::size_t s=0;s<r.samples.size();++s) { const auto &v=r.samples[s];samples<<p<<','<<s<<','<<v.uniform;for(auto i:v.rows)samples<<','<<i;samples<<',';if(v.hypothesis)samples<<*v.hypothesis;else samples<<-1;samples<<'\n'; }
            for (std::size_t m=0;m<r.clustering.merges.size();++m) { const auto v=r.clustering.merges[m];merges<<p<<','<<m<<','<<v.first<<','<<v.second<<','<<v.intersection<<','<<v.union_size<<'\n'; }
            const auto count=ranked(w).size();total_refits+=count;total_points+=w.points.size();
            scores<<p<<','<<w.source<<','<<w.target<<','<<w.points.size()<<','<<r.samples_drawn<<','<<r.uniform_samples<<','<<r.local_samples<<','<<r.hypotheses.size()<<','<<r.clusters.size()<<','<<count<<','<<r.completed<<','<<r.budget_limited<<','<<r.clustering.peak_heap_entries<<'\n';
            const auto rank = [&](const Work &v) { const auto order=ranked(v);return std::pair{order.size()>1?v.result.clusters[order[1]].members.size():0,v.points.size()}; };
            if (rank(w)>rank(work[detail]))detail=p;
            std::cout<<"Motion pair "<<p<<" / raw "<<w.points.size()<<" / all-member refits "<<count<<std::endl;
        }
        for (auto *stream : {&points,&models,&clusters,&merges,&samples,&scores,&config})finish(*stream);
        fs::copy_file(metadata,output/"sources.csv");
        Canvas overview(1440,120+300*((work.size()+2)/3));
        overview.text(20,18,"J-LINKAGE / ALL RAW IMAGE MATCHES / GEOMETRIC PROPOSALS ONLY",2);
        overview.text(20,58,"COLOURS SEPARATE REFIT CLUSTERS / GRAY UNRESOLVED / NOT OBJECTS OR ACCEPTED PANORAMAS",1);
        for(std::size_t p=0;p<work.size();++p) {
            const auto x=10+480*(p%3),y=100+300*(p/3);const auto &w=work[p];
            overview.text(x,y,"F"+std::to_string(w.source)+" TO F"+std::to_string(w.target)+" / CLAIMS "+std::to_string(w.points.size()),1);
            draw(overview,w,images,x,y+22,460,220,false);
            overview.text(x,y+254,"ALL-MEMBER REFITS "+std::to_string(ranked(w).size()),1);
        }
        overview.save(output/"all-pairs.png");
        Canvas figure(1680,850);const auto &w=work[detail];
        figure.text(20,20,"J-LINKAGE MOTION PROPOSALS / F"+std::to_string(w.source)+" TO F"+std::to_string(w.target),2);
        figure.text(20,65,"EVERY RAW CLAIM IS SHOWN / COLOUR IS CLUSTER ID, NOT MATCH CORRECTNESS",1);
        draw(figure,w,images,20,115,1640,620,true);
        figure.text(20,780,"SHOWN PAIR HAS LARGEST SECOND REFIT CLUSTER / ALL PAIRS REMAIN IN THE OVERVIEW AND CSV",1);
        figure.text(20,815,"NO IMAGE AUDIT QUERIES OR REFERENCE H LOADED / NO DOMAIN MASK OR FINAL MAP ADOPTION",1);
        figure.save(output/"motion-proposals.png");
        require(verification::file_sha256(input/"common-claims.csv")==input_hash,"Raw matching pool changed during motion discovery");
        std::ofstream state(output/"metrics.json");
        state<<std::boolalpha<<"{\"implementation\":\"own C++20 J-linkage\",\"pairs\":"<<work.size()<<",\"all_raw_points_retained\":"<<total_points
             <<",\"all_member_refit_clusters\":"<<total_refits<<",\"detail_pair\":"<<detail<<",\"raw_claims_sha256\":\""<<input_hash
             <<"\",\"reference_geometry_loaded\":false,\"native_audit_queries_loaded\":false,\"pre_ransac_claims_used\":true,"
                "\"fixed_image_fitted_lens_context_loaded\":"<<fitted_lenses<<",\"all_residuals_in_original_sensor_pixels\":true,"
                "\"cluster_count_is_physical_plane_count\":false,\"objects_identified\":false,\"panorama_adopted\":false,\"rgb_thresholds_changed\":false}\n";finish(state);
    } catch(const std::exception &error) { std::cerr<<error.what()<<'\n';return 1; }
}
