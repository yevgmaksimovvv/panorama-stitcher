#include "panorama/detail/optimal_point_correction.hpp"
#include <iostream>
#include <vector>

namespace {
using namespace panorama;
void require(bool value,const char *message){if(!value)throw std::runtime_error(message);}
bool close(double a,long double b,double tolerance=1e-9){return std::abs(a-b)<=tolerance*(1+std::abs(b));}
void affine() {
    for(unsigned k=0;k<180;++k) {
        const long double a=.2L+(k%17)/3.L,b=(int(k%11)-5)/7.L,c=(int(k%13)-6)/9.L,
            d=.3L+(k%19)/5.L,tx=3,ty=-7,px=40+k/3.L,py=20+k/7.L,
            qx=a*px+b*py+tx+(int(k%7)-3)/3.L,qy=c*px+d*py+ty+(int(k%9)-4)/4.L;
        // Independent closed-form minimum of a positive quadratic in long double.
        const auto xx=1+a*a+c*c,xy=a*b+c*d,yy=1+b*b+d*d,det=xx*yy-xy*xy,
            rx=px+a*(qx-tx)+c*(qy-ty),ry=py+b*(qx-tx)+d*(qy-ty),
            x=(yy*rx-xy*ry)/det,y=(xx*ry-xy*rx)/det;
        const auto map=[&](Point2d p)->std::optional<detail::PointCorrectionMap>{return detail::PointCorrectionMap{
            {double(a*p.x+b*p.y+tx),double(c*p.x+d*p.y+ty)},{double(a),double(b),double(c),double(d)}};};
        const auto out=detail::optimal_point_correction({double(px),double(py)},{double(qx),double(qy)},map);
        require(out&&close(out->source.x,x)&&close(out->source.y,y),"Affine correction differs from independent optimum");
        const auto true_cost=(x-px)*(x-px)+(y-py)*(y-py)+std::pow(a*x+b*y+tx-qx,2)+std::pow(c*x+d*y+ty-qy,2);
        require(close(out->squared_error,true_cost),"Both original-image errors were not retained");
        const auto determinant=a*d-b*c;
        if(std::abs(determinant)>.1) {
            const auto reverse=detail::optimal_point_correction({double(qx),double(qy)},{double(px),double(py)},
                [&](Point2d p)->std::optional<detail::PointCorrectionMap>{return detail::PointCorrectionMap{
                    {double((d*(p.x-tx)-b*(p.y-ty))/determinant),double((-c*(p.x-tx)+a*(p.y-ty))/determinant)},
                    {double(d/determinant),double(-b/determinant),double(-c/determinant),double(a/determinant)}};});
            require(reverse&&close(reverse->squared_error,out->squared_error)&&
                close(reverse->target.x,out->source.x)&&close(reverse->target.y,out->source.y),
                "Geometric correction changed when the two original images were swapped");
        }
    }
    const auto out=detail::optimal_point_correction(Point2d{3,4},Point2d{5,8},
        [](Point2d p)->std::optional<detail::PointCorrectionMap>{return detail::PointCorrectionMap{p,{1,0,0,1}};});
    require(out&&close(out->source.x,4)&&close(out->source.y,6)&&close(out->squared_error,10),"Identity correction did not split error equally");
}
void nonlinear() {
    const Point2d p{40,30},q{48,35};
    const auto map=[](Point2d a)->std::optional<detail::PointCorrectionMap>{return detail::PointCorrectionMap{
        {a.x+.004*a.x*a.x,a.y*1.3},{1+.008*a.x,0,0,1.3}};};
    const auto out=detail::optimal_point_correction(p,q,map);require(out.has_value(),"Nonlinear correction failed");
    // Independent 1-D golden-section minimization, no production Jacobian/solver.
    const auto cost=[](long double x){return (x-40)*(x-40)+std::pow(x+.004L*x*x-48,2);};
    long double left=30,right=50;constexpr long double ratio=.618033988749894848204586834365638L;
    for(unsigned k=0;k<140;++k){const auto a=right-ratio*(right-left),b=left+ratio*(right-left);
        if(cost(a)<cost(b))right=b;else left=a;}
    const auto x=(left+right)/2,y=(30.L+1.3L*35)/(1+1.3L*1.3L);
    require(close(out->source.x,x,1e-8)&&close(out->source.y,y),"Nonlinear correction differs from independent minimizer");
    require(close(out->squared_error,cost(x)+std::pow(y-30,2)+std::pow(1.3L*y-35,2)),"Nonlinear objective differs");
}
void elimination() {
    const std::array<double,4> j{3,.4,-.3,.2};
    const std::array<std::array<long double,2>,4> b{{{1,0},{0,1},{3,.4L},{-.3L,.2L}}};
    std::array<std::vector<double>,4> rows{{{.1,.7,-.2},{.5,-.3,.1},{-.4,.3,.8},{.7,.5,-.1}}};
    const auto original=rows;std::array<double,4> rhs{.2,-.7,.4,.6};const auto old_rhs=rhs;
    detail::eliminate_point_correction(j,{rows[0],rows[1],rows[2],rows[3]},rhs);
    long double xx=0,xy=0,yy=0;
    for(auto r:b){xx+=r[0]*r[0];xy+=r[0]*r[1];yy+=r[1]*r[1];}
    const auto determinant=xx*yy-xy*xy;
    // Independently form P=I-B(B^T B)^-1 B^T and all products of [A rhs].
    const auto value=[&](unsigned r,unsigned c)->long double{return c<3?original[r][c]:old_rhs[r];};
    for(unsigned u=0;u<4;++u)for(unsigned v=0;v<4;++v) {
        long double expected=0;
        for(unsigned r=0;r<4;++r)for(unsigned s=0;s<4;++s) {
            const auto dot=(b[r][0]*(yy*b[s][0]-xy*b[s][1])+b[r][1]*(xx*b[s][1]-xy*b[s][0]))/determinant;
            expected+=value(r,u)*((r==s?1.L:0.L)-dot)*value(s,v);
        }
        double actual=0;
        for(unsigned r=2;r<4;++r)actual+=(u<3?rows[r][u]:rhs[r])*(v<3?rows[r][v]:rhs[r]);
        require(close(actual,expected,1e-12),"Reduced QR objective differs from independent orthogonal projector");
    }
}
void failures() {
    const auto unavailable=detail::optimal_point_correction(Point2d{1,2},Point2d{3,4},
        [](Point2d)->std::optional<detail::PointCorrectionMap>{return {};});
    require(!unavailable,"Missing complete coordinate map accepted");
    const auto impossible=detail::optimal_point_correction(Point2d{0,0},Point2d{-2,0},
        [](Point2d p)->std::optional<detail::PointCorrectionMap>{if(p.x<0)return {};return detail::PointCorrectionMap{p,{1,0,0,1}};});
    require(!impossible,"Nonstationary constrained correction was silently called optimal");
}
}
int main(int argc,char **argv)try{
    require(argc==2,"Expected test case");const std::string mode=argv[1];
    if(mode=="affine")affine();else if(mode=="nonlinear")nonlinear();else if(mode=="elimination")elimination();
    else if(mode=="failures")failures();else throw std::invalid_argument("Unknown test case");
    std::cout<<mode<<" passed\n";
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
