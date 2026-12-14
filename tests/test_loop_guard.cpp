#include "../src/fisheye_gap/loop_guard.hpp"

#include <stdexcept>
#include <string_view>

int main() {
    using namespace panorama::fisheye_cli::loop_guard;
    const Observations before{500,4,0,9,.9,true}, better{510,3,0,8,.91,true};
    if (rejection(before,better,0,0)) throw std::runtime_error("Improvement refused");
    const auto rejects=[&](Observations x,std::string_view why,std::size_t missing=0,std::size_t unknown=0) {
        const auto* reason=rejection(before,x,missing,unknown);
        if (!reason || why!=reason) throw std::runtime_error("Missing or incorrect loop safeguard");
    };
    rejects(before,"no_export_gain");
    rejects(better,"observations_lost",1);
    rejects(better,"sensor_transfer_unconfirmed",0,1);
    auto proposal=better;
    proposal.displaced++;
    rejects(proposal,"increased_displacement");
    proposal=better;
    proposal.horizon=false;
    rejects(proposal,"orientation_lost");
    proposal=better;
    proposal.solid_angle=.89;
    rejects(proposal,"observations_lost");
    proposal=better;
    proposal.unmeasured=10;
    rejects(proposal,"additional_unmeasured_seams");
    proposal=better;
    proposal.conflicts=5;
    rejects(proposal,"increased_colour_conflicts");
}
