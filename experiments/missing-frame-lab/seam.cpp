// Colour-only seam feather for the gallery. Never resample a measured pixel,
// and don't use a generated point as a colour reference on a captured surface.
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <vector>
#include <stdexcept>
using namespace cv;
using namespace std;
constexpr int W=4096,H=W/2, R=12, Limit=10;
static Point wrap(int x,int y){
    if(y<0||y>=H){x+=W/2;y=y<0?-1-y:2*H-y-1;}
    return {(x+W)%W,y};
}
void check(bool ok){if(!ok)throw runtime_error("invalid seam input or mask");}
struct Stats {
    double sum=0; int count=0;
    void add(double d){sum+=d;count++;}
    double mean() const{return count?sum/count:0;}
};
double diff(Vec3f v){return (abs(v[0])+abs(v[1])+abs(v[2]))/3.;}
Mat1b labels(const Mat3b &map, int argc, char **argv){
    Mat1b out(H,W);
    Mat3b low;
    vector<Vec3d> axes;
    int fallback=0;
    if(argc==6){
        low=imread(argv[4]);check(low.cols==1024&&low.rows==512);
        ifstream f(argv[5]);Vec3d v;
        while(f>>v[0]>>v[1]>>v[2])axes.push_back(v);
        check(!axes.empty());
    }
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        Vec3b q=map(y,x);unsigned seen=q[2]+256u*q[1];int o=q[0];
        if(!low.empty()){
            o=low(y/4,x/4)[1];
            if(!o || !(seen & (1u<<(o-1)))){
                ++fallback;
                double t=((y+.5)/H-.5)*numbers::pi,l=((x+.5)/W-.5)*2*numbers::pi;
                Vec3d v{sin(l)*cos(t),sin(t),cos(l)*cos(t)};
                float best=-10;o=0;
                for(size_t j=0;j<axes.size();j++)if(seen & (1u<<j)){
                    double z=v.dot(axes[j]);if(z>best){best=float(z);o=int(j)+1;}
                }
            }
        }
        check(o!=0?(o<=16 && (seen&(1u<<(o-1)))):(!seen && low.empty()));
        out(y,x)=uchar(o);
    }
    if(!low.empty())cerr<<"Reassigned labels: "<<fallback<<'\n';
    return out;
}
int main(int argc,char **argv){
    check(argc==4||argc==6);
    Mat3b im=imread(argv[1]),m=imread(argv[2]);
    check(im.size()==Size(W,H)&&im.size()==m.size());
    Mat1b owner=labels(m,argc,argv);m.release();
    struct Sample {Point a,b;};
    vector<Sample> edges;
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        for(auto d:{Point{1,0},Point{0,1}}){
            if(y+d.y>=H)continue;
            auto p=wrap(x+d.x,y+d.y);
            if(owner(y,x)!=owner(p))edges.push_back({{x,y},p});
        }
    }
    Mat_<Vec4f> flow(H,W,Vec4f{});
    Mat1b distance2(H,W,uchar(255));
    struct Offset{int dx,dy,d;float w;};
    vector<Offset> taps;
    for(int y=-R;y<=R;y++)for(int x=-R;x<=R;x++){
        int d=x*x+y*y;
        if(d<=R*R)taps.push_back({x,y,d,expf(-d/25.f)});
    }
    auto put=[&](Point p,Vec3f delta,float weight){
        Vec4f push{delta[0]*weight,delta[1]*weight,delta[2]*weight,weight};
        int id=owner(p);
        for(auto t:taps){
            Point q=wrap(p.x+t.dx,p.y+t.dy);
            if(owner(q)!=id)continue;
            flow(q)+=push*t.w;
            distance2(q)=min(distance2(q),uchar(t.d));
        }
    };
    for(auto [a,b]:edges){
        // Estimate the step after accounting for the slope on both sides.
        Point d{int(a.x!=b.x),int(a.y!=b.y)};
        Point prev=wrap(a.x-d.x,a.y-d.y),next=wrap(b.x+d.x,b.y+d.y);
        Vec3f left=im(a),right=im(b),step=right-left;
        const float strength=norm(step,NORM_INF);
        if(strength>62)continue;
        Vec3f dl{},dr{};
        if(owner(prev)==owner(a))dl=left-Vec3f(im(prev));
        if(owner(next)==owner(b))dr=Vec3f(im(next))-right;
        for(int i=0;i<3;i++)step[i]-=clamp(.5f*(dl[i]+dr[i]),-5.f,5.f);
        const float weight=1.f/(1.f+powf(strength/34,4)+powf((diff(dl)+diff(dr))/23,2));
        if(!owner(a))put(a,step*.63f,weight);
        else if(!owner(b))put(b,step*(-.63f),weight);
        else {put(a,step*.315f,weight);put(b,step*(-.315f),weight);}
    }
    Mat3b out=im.clone(),res(H,W,Vec3b::all(128));
    Stats nearby[2],jump[2][2],strong[2];int modified=0,maxDelta=0,synthetic=0,eligible=0;
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        if(distance2(y,x)==255)continue;
        ++eligible;
        Vec4f q=flow(y,x);
        const float alpha=expf(-float(distance2(y,x))/54.f)/max(.75f,q[3]);
        for(int c=0;c<3;c++){
            int old=im(y,x)[c],d=clamp(cvRound(alpha*q[c]),-Limit,Limit);
            out(y,x)[c]=saturate_cast<uchar>(old+d);
            d=int(out(y,x)[c])-old;
            res(y,x)[c]=uchar(128+d);maxDelta=max(maxDelta,abs(d));
        }
        if(out(y,x)!=im(y,x)){modified++;synthetic+=int(!owner(y,x));}
    }
    string base=argv[3];
    vector<int> params{IMWRITE_PNG_COMPRESSION,5};
    check(imwrite(base+"-smooth.png",out,params)&&imwrite(base+"-delta.png",res,params));
    Mat3b disk=imread(base+"-smooth.png"),delta=imread(base+"-delta.png");
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        auto a=Point{x,y};
        check(disk(a)==im(a)||distance2(a)<=R*R);
        for(int c=0;c<3;c++)check(int(disk(a)[c])-im(a)[c]==int(delta(a)[c])-128);
        for(Point d:{Point{1,0},Point{0,1}}){
            if(y+d.y>=H)continue;
            Point b=wrap(x+d.x,y+d.y);
            if(distance2(a)==255 && distance2(b)==255 && owner(a)==owner(b))continue;
            double v=diff(Vec3f(im(a))-Vec3f(im(b))),q=diff(Vec3f(disk(a))-Vec3f(disk(b)));
            if(owner(a)!=owner(b)){
                int i=!owner(a)||!owner(b);
                jump[i][0].add(v);jump[i][1].add(q);
            }else{
                nearby[0].add(v);nearby[1].add(q);
                if(v>=32){strong[0].add(v);strong[1].add(q);}
            }
        }
    }
    cout<<"{\"seam_pairs\":"<<edges.size()<<",\"zone\":"<<eligible<<",\"changed\":"<<modified
        <<",\"synthetic_changed\":"<<synthetic<<",\"outside\":0,\"max_change\":"<<maxDelta;
    for(int i=0;i<2;i++)cout<<",\""<<(i?"fill":"camera")<<"\":["<<jump[i][0].mean()<<","<<jump[i][1].mean()<<"]";
    cout<<",\"nearby\":["<<nearby[0].mean()<<","<<nearby[1].mean()<<"],\"strong\":["<<strong[0].mean()<<","<<strong[1].mean()<<"]}\n";
}
