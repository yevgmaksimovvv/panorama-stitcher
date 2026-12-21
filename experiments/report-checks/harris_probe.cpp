#include "panorama/harris.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
using namespace panorama;
using Clock = std::chrono::steady_clock;
int main() {
    std::cout << "scene,width,height,run,points,correct_unique,mean_error_px,elapsed_ms\n";
    for (int w: {256,512,1024}) for (int kind: {0,1,2}) {
        const int h=w/2, pitch=w/16;
        FloatImage f(w,h);
        for(int y=0;y<h;++y) for(int x=0;x<w;++x)
            f.at(x,y)=kind==0 ? .5f : kind==1 ? (x>=w/2 ? .9f:.1f) :
                        ((x/pitch+y/pitch)%2 ? .9f:.1f);
        const char* scene=kind==0?"flat":kind==1?"step":"grid";
        for(int run=0;run<=11;++run) {
            const auto t0=Clock::now();
            const auto maps=harris_response(f);
            const auto nms=suppress_nonmaxima(maps.response);
            const auto t1=Clock::now();
            double elapsed=std::chrono::duration<double,std::milli>(t1-t0).count();
            if(run==0) continue;
            int hits=0;
            double sum=0;
            if(kind==2) for(int i=1;i<16;++i) for(int j=1;j<8;++j) {
                double d=1e6;
                for(auto& q:nms.points)
                    d=std::min(d,std::hypot(q.x-(i*pitch-0.5), q.y-(j*pitch-0.5)));
                if(d<=3) {++hits;sum+=d;}
            }
            std::cout<<scene<<','<<w<<','<<h<<','<<run<<','<<nms.points.size()<<','<<hits<<',';
            if(hits)std::cout<<std::setprecision(7)<<sum/hits;
            std::cout<<','<<std::setprecision(7)<<elapsed<<'\n';
        }
    }
}
