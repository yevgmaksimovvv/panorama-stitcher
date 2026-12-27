#include "panorama/scene_geometry_io.hpp"
#include "reference_projective_lens.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
using namespace panorama;
namespace {
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
struct Fixture {
    std::vector<SeriesFrame> frames;
    std::vector<SeriesFitMatch> matches;
};
Fixture fixture(bool lens) {
    Fixture d;
    d.frames.assign(5, {800, 600});
    std::vector<ProjectiveLensSource> truth;
    for (unsigned f = 0; f < 5; ++f) {
        const double t = double(f) - 2;
        truth.emplace_back(d.frames[f],
                           Homography{1 + .02 * t, .015 * t, 40 * t, -.012 * t, 1 - .01 * t, 12 * t,
                                      .0002 * t, -.00015 * t, 1},
                           lens ? -.07 + .04 * f : 0);
    }
    for (unsigned y = 0; y < 9; ++y)
        for (unsigned x = 0; x < 11; ++x) {
            const Point2d world{90. + 60 * x, 80. + 52 * y};
            std::vector<std::optional<Point2d>> observed;
            for (const auto &s : truth) {
                auto p = verification::reference_plane_inverse(s, world);
                if (p && (p->x < 1 || p->y < 1 || p->x > 798 || p->y > 598))
                    p.reset();
                observed.push_back(p);
            }
            for (unsigned f = 0; f < 5; ++f)
                for (unsigned t = f + 1; t < 5; ++t)
                    if (observed[f] && observed[t])
                        d.matches.push_back({f, t, {*observed[f], *observed[t]}, 1});
        }
    return d;
}
void fit(bool lens) {
    const auto d = fixture(lens);
    const auto result = select_scene_geometry(d.frames, d.matches, 2);
    std::cout << result.status << " / "
              << (result.selected ? scene_geometry_family_name(*result.selected) : "none") << '\n';
    for (const auto &s : result.candidates)
        std::cout << scene_geometry_family_name(s.family) << " qualified " << s.qualified << " loss "
                  << s.mean_loss << '\n';
    require(result.selected ==
                (lens ? SceneGeometryFamily::projective_division : SceneGeometryFamily::projective),
            "Known non-rotation plane was forced into the wrong geometry");
    for (unsigned family = 2; family < 4; ++family)
        for (std::size_t fold = 0; fold < 3; ++fold) {
            const auto &f = result.candidates[family].folds[fold];
            const auto &a = result.camera_validation.candidates[0].folds[fold];
            require(f.training + f.validation == d.matches.size() &&
                        f.validation == a.validation_observations,
                    "Scene families used different validation observations");
        }
}
void leakage() {
    auto d = fixture(true);
    const auto before = select_scene_geometry(d.frames, d.matches, 2);
    const auto &base = before.camera_validation;
    std::size_t group = base.tracks.size();
    for (std::size_t g = 0; g < base.tracks.size(); ++g)
        if (base.tracks[g].fold == 0 && base.tracks[g].observations > 3) {
            group = g;
            break;
        }
    require(group < base.tracks.size(), "No validation group for scene leakage test");
    for (std::size_t i = 0; i < d.matches.size(); ++i)
        if (base.observation_tracks[i] == group) {
            auto &m = d.matches[i];
            m.points.left.y += .001 * (m.source + 1);
            m.points.right.y += .001 * (m.target + 1);
        }
    const auto after = select_scene_geometry(d.frames, d.matches, 2);
    require(base.observation_folds == after.camera_validation.observation_folds,
            "Perturbation changed fixed fold roles");
    for (unsigned family = 2; family < 4; ++family) {
        const auto &a = before.candidates[family].folds[0], &b = after.candidates[family].folds[0];
        require(a.training_cost == b.training_cost && a.sources.size() == b.sources.size(),
                "Held-out scene rows changed training cost");
        for (std::size_t f = 0; f < a.sources.size(); ++f)
            require(projective_lens_fingerprint(a.sources[f]) == projective_lens_fingerprint(b.sources[f]),
                    "Held-out rows leaked into the planar fit");
    }
}
void local_mesh_writer() {
    // Two copies of the same texture. Coarse matches are displaced by two
    // pixels, so the review must check a locally corrected mesh.
    constexpr unsigned size = 160;
    RgbImage image{size, size, std::vector<std::uint8_t>(3 * size * size, 128)};
    std::mt19937 rng(42);
    for (unsigned y = 14; y < size - 14; ++y)
        for (unsigned x = 14; x < size - 14; ++x)
            for (unsigned c = 0; c < 3; ++c)
                image.pixels[3 * (size * y + x) + c] = std::uint8_t(rng() % 256);
    std::vector<RgbImage> images{image, image};
    const std::vector<Homography> poses{identity_homography, {1, 0, 2, 0, 1, 0, 0, 0, 1}};
    const std::vector<std::vector<Homography>> seeds{poses};
    const std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    std::vector<SeriesFitMatch> matches;
    constexpr double grid[]{12, 31, 51, 70, 89, 108, 128, 147};
    for (double y : grid)
        for (double x : grid)
            matches.push_back({0, 1, {{x, y}, {x - 2, y}}, 1});
    const auto review = review_scene_geometry(images, seeds, poses, pairs, matches, 0);
    require(review.local_adopted && review.global_native && review.local_guard && review.local_evidence_fingerprint &&
                !review.local_guard->points.empty() && review.local_features && !review.local_features->attempts.empty() &&
                review.supplemental && !review.native.pairs.empty(),
            "Missing selected local mesh or frozen observations");
    const auto path = std::filesystem::temp_directory_path() /
        ("scene-local-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    auto rejects = [&](const SceneGeometryReview &stale) {
        try {
            write_scene_geometry_review(path, images, stale);
        } catch (const std::invalid_argument &) {
            return !std::filesystem::exists(path);
        }
        return false;
    };
    auto stale = review;
    ++stale.native.observations.front().cell;
    require(rejects(stale), "Local export trusted a guard bound to different observation cells");
    stale = review;
    ++stale.local_guard->points.front().observation;
    require(rejects(stale), "Local export accepted a changed frozen point with unchanged summary");
    const auto match = std::ranges::find_if(review.native.observations, &NativeGeometryObservation::match_valid);
    require(match != review.native.observations.end(), "Missing measured local target");
    const auto row = match - review.native.observations.begin();
    stale = review;
    stale.native.observations[row].matched.x += .125;
    require(rejects(stale), "Changed local target reached observation export");
    stale = review;
    stale.native.observations[row].symmetric_drift += 2.5;
    require(rejects(stale), "Changed local drift reached diagnostic preview");
    stale = review;
    stale.native.original_poses.back()[2] += .01;
    require(rejects(stale), "Local pose mismatch left a partial export");
    stale = review;
    ++stale.global_native->observations.front().cell;
    require(rejects(stale), "Changed global observation reached local export");
    stale = review;
    ++stale.native.pairs.front().matched;
    require(rejects(stale), "Changed local pair summary reached export");
    stale = review;
    stale.local_evidence_fingerprint.reset();
    require(rejects(stale), "Accepted local mesh without measurement binding");
    stale = review;
    stale.local_native = review.native;
    require(rejects(stale), "Accepted duplicate local mesh audit");
    stale = review;
    stale.native = *review.global_native;
    stale.global_native.reset();
    stale.local_guard.reset();
    stale.local_features.reset();
    stale.local_refinement.reset();
    stale.local_evidence_fingerprint.reset();
    stale.local_adopted = stale.image_supported = false;
    stale.status = "refused_planar_and_local_native_rgb";
    require(rejects(stale), "Removing all evidence hid an in-budget local review");
    stale = review;
    stale.status = "refused_planar_and_local_native_rgb";
    require(rejects(stale), "Changed local review status reached export");
    stale = review;
    ++stale.local_features->attempts.front().row;
    require(rejects(stale), "Changed local fitting attempt reached export");
    stale = review;
    stale.supplemental->attempts.emplace_back();
    require(rejects(stale), "Added supplemental attempt reached export");
    write_scene_geometry_review(path, images, review);
    require(std::filesystem::exists(path / "local-refinement/decision.json"), "Missing local mesh decision");
    std::filesystem::remove_all(path);

    const std::vector<Homography> aligned_poses(2, identity_homography);
    const std::vector<std::vector<Homography>> aligned_seeds{aligned_poses};
    for (auto &match : matches)
        match.points.right = match.points.left;
    stale = review_scene_geometry(images, aligned_seeds, aligned_poses, pairs, matches, 0);
    require(stale.projective && stale.image_supported && !stale.local_refinement &&
                stale.local_evidence_fingerprint,
            "Expected bound global support without a local attempt");
    write_scene_geometry_review(path, images, stale);
    std::filesystem::remove_all(path);
    auto dropped = stale;
    dropped.native.pairs.front().required = false;
    require(rejects(dropped), "Planar export trusted connectivity after the only required pair was removed");
    dropped = stale;
    dropped.local_evidence_fingerprint.reset();
    require(rejects(dropped), "Global support exported without its measurement binding");
    dropped = stale;
    dropped.native.observations.front().matched.x += .125;
    require(rejects(dropped), "Changed global measurement escaped validation without a local attempt");
    dropped = stale;
    dropped.native.sampling_reference_poses.back()[2] += .01;
    require(rejects(dropped), "Changed global sampling chart escaped validation");
    stale.status = "supported_local_native_landmarks_not_spherical";
    require(rejects(stale), "Unattempted local refinement was reported as selected");

    const std::array<NativeGeometryPair, 1> optional_pair{{{0, 1, false}}};
    const auto isolated = review_scene_geometry(images, aligned_seeds, aligned_poses, optional_pair, matches, 0);
    require(isolated.projective && !isolated.native.required_graph_connected && !isolated.image_supported &&
                isolated.local_refinement && !isolated.local_adopted,
            "An optional pair incorrectly connected the required image graph");
    write_scene_geometry_review(path, images, isolated);
    std::filesystem::remove_all(path);

    for (auto &frame : images)
        std::ranges::fill(frame.pixels, 128);
    stale = review_scene_geometry(images, aligned_seeds, aligned_poses, pairs, matches, 0);
    require(stale.local_refinement && !stale.local_refinement->mesh_proposal_available,
            "Expected a local attempt without a mesh on flat RGB");
    write_scene_geometry_review(path, images, stale);
    std::filesystem::remove_all(path);
    stale.native.source_camera_fingerprints.push_back(1);
    require(rejects(stale), "Orphan camera fingerprint left partial planar evidence");
}
void optional_pair_writer() {
    // Adjacent crops overlap. Their required pairs already connect the graph,
    // but the end frames have no common pixels.
    constexpr unsigned w = 192, h = 144, step = 100, width = w + 2 * step;
    std::mt19937 rng(8032);
    std::vector<std::uint8_t> rgb(3 * h * width);
    for (auto &v : rgb)
        v = std::uint8_t(rng() & 255);
    std::vector<RgbImage> images(3, RgbImage{w, h, std::vector<std::uint8_t>(3 * w * h)});
    std::vector<Homography> poses(3, identity_homography);
    std::vector<SeriesFitMatch> matches;
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned y = 0; y < h; ++y)
            std::copy_n(rgb.begin() + 3 * (y * width + i * step), 3 * w, images[i].pixels.begin() + 3 * y * w);
        poses[i][2] = i * step;
        if (i)
            for (double y = 12; y <= 132; y += 20)
                for (double x = 110; x <= 182; x += 12)
                    matches.push_back({i - 1, i, {{x, y}, {x - step, y}}, 1});
    }
    const std::vector<std::vector<Homography>> seeds{poses};
    const std::vector<NativeGeometryPair> pairs{{0, 1, true}, {1, 2, true}, {0, 2, false}};
    auto review = review_scene_geometry(images, seeds, poses, pairs, matches, 0);
    require(review.projective && !review.local_refinement && review.native.required_graph_connected &&
                review.native.image_alignment_supported && review.native.pairs.size() == 3,
            "Optional non-overlap should allow the supported chain");
    auto &ends = review.native.pairs.back();
    require(!ends.required && !ends.assessable && !ends.supported, "Expected unmeasurable end frames");
    const auto path = std::filesystem::temp_directory_path() /
        ("scene-chain-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_scene_geometry_review(path, images, review);
    std::filesystem::remove_all(path);
    for (unsigned flags = 1; flags < 8; ++flags) {
        ends.required = flags & 4;
        ends.assessable = flags & 2;
        ends.supported = flags & 1;
        bool rejected = false;
        try {
            write_scene_geometry_review(path, images, review);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected && !std::filesystem::exists(path), "Changed end-pair flags reached planar export");
    }
}
void writer() {
    const auto d = fixture(true);
    auto result = select_scene_geometry(d.frames, d.matches, 2);
    const auto path =
        std::filesystem::temp_directory_path() /
        ("scene-cv-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    write_scene_geometry_selection(path, result);
    result.candidates[3].mean_loss += 1;
    bool rejected = false;
    try {
        write_scene_geometry_selection(path / "stale", result);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected && !std::filesystem::exists(path / "stale"), "Stale scene score created evidence");
    std::filesystem::remove_all(path);
}
void motions() {
    RgbImage image{128,96,std::vector<std::uint8_t>(128*96*3)};
    for(std::size_t p=0;p<128*96;++p)for(unsigned c=0;c<3;++c)
        image.pixels[3*p+c]=std::uint8_t(20+(p*37+p/128*11+c*13)%220);
    const std::vector<RgbImage> images{image,image};
    const std::vector<std::vector<Homography>> seeds{{identity_homography,identity_homography}};
    const std::vector<Homography> sampling{identity_homography,identity_homography};
    const std::vector<NativeGeometryPair> pairs{{0,1,true}};
    std::vector<SeriesFitMatch> matches;
    SeriesEdge edge;edge.source=0;edge.target=1;
    for(unsigned y=0;y<6;++y)for(unsigned x=0;x<8;++x){
        const Point2d p{16.+12*x,16.+12*y};
        matches.push_back({0,1,{p,p},1});edge.claims.push_back({{p,p},1});
    }
    const auto review=review_scene_geometry(images,seeds,sampling,pairs,matches,0,{},std::span(&edge,1));
    require(review.completed&&review.projective&&review.motion_proposals.size()==1,
            "Ordinary selected planar review did not run raw motion discovery");
    const auto &motion=review.motion_proposals[0];
    require(motion.raw_matches.size()==48&&motion.discovery.completed&&motion.discovery.clusters.size()==1&&
        motion.discovery.clusters[0].members.size()==48&&motion.discovery.clusters[0].refit_retains_all_members,
        "Planar review discarded raw matches or lost identity motion");
    const auto path=std::filesystem::temp_directory_path()/
        ("scene-motions-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    auto stale=review;stale.motion_proposals[0].discovery.clusters[0].members.pop_back();
    bool rejected=false;
    try{write_scene_geometry_review(path,images,stale);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected&&!std::filesystem::exists(path),"Mutated motion membership created scene evidence");
    write_scene_geometry_review(path,images,review);
    require(std::filesystem::exists(path/"motion-proposals/points.csv")&&
        std::filesystem::exists(path/"motion-proposals/models.csv"),"Scene writer omitted raw motion evidence");
    std::filesystem::remove_all(path);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply scene geometry case");
        const std::string_view mode = argv[1];
        if (mode == "plane")
            fit(false);
        else if (mode == "division")
            fit(true);
        else if (mode == "leakage")
            leakage();
        else if (mode == "writer") {
            writer();
            local_mesh_writer();
            optional_pair_writer();
        } else if (mode == "motions")
            motions();
        else
            throw std::invalid_argument("Unknown scene case");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
