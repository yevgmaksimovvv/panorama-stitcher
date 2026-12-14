#include "../src/fisheye_gap/projection_retry.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool ok,const char* why) {
    if(!ok)throw std::runtime_error(why);
}
}

int main() try {
    using namespace panorama;
    using namespace panorama::fisheye_cli::projection_retry;
    const SeriesFitMatch initial{0,1,{{40,50},{60,80}},1.};
    const SeriesFitMatch shared{1,2,{{61,79},{71,96}},1.};
    const SeriesFitMatch transit{2,3,{{71,97},{12,54}},1.};
    const SeriesFitMatch other{0,3,{{113,124},{52,95}},1.};
    const std::array first{initial,initial,shared};
    const std::array second{initial,transit,shared,other};
    const auto joined=distinct_matches(first,second);
    require(joined.size()==4 && joined[0].source==0 && joined[2].source==2,"Repeated detections got extra votes");
    const auto separate=exclude_reserved(joined,std::array{initial});
    require(separate.size()==1 && separate.front().points.left.x==113,"A holdout leaked through a different camera");
    require(exclude_reserved(joined,{}).size()==4,"Discarded unreserved evidence");
    auto invalid=initial;
    invalid.points.right.x=std::numeric_limits<double>::quiet_NaN();
    require(distinct_matches(first,std::array{invalid}).empty(),"Non-finite endpoint");
    const Raster baseline{2,350,2,113,3,.6,true},better{4,400,0,124,3,.8,true};
    require(!rejection(baseline,better,4,0,0),"Rejected a complete non-regressing proposal");
    require(rejection(baseline,better,4,1,0),"Lost a previously observed sensor point");
    require(rejection(baseline,better,4,0,1),"Lost a verified seam");
    require(rejection(baseline,better,5,0,0),"Unregistered camera accepted");
    auto r=better;r.solid_angle=.59;
    require(rejection(baseline,r,4,0,0),"Polar rows substituted for spherical coverage");
    r=better;r.colour++;
    require(rejection(baseline,r,4,0,0),"More colour conflicts");
    r=better;r.displaced=3;
    require(rejection(baseline,r,4,0,0),"A displaced transition was hidden");
    r=better;r.verified_up=false;
    require(rejection(baseline,r,4,0,0),"A verified orientation was discarded");
    r=better;r.aligned=0;
    require(rejection(baseline,r,4,0,0),"No measured transition");
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
