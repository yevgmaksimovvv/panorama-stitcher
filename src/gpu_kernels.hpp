#pragma once
namespace panorama {
inline constexpr const char *own_training_kernels=R"METAL(
#include <metal_stdlib>
using namespace metal;
struct MatrixShape {uint m,n,k,ta,tb;float scale;};
kernel void matrix_multiply(device const float *a [[buffer(0)]],device const float *b [[buffer(1)]],device float *c [[buffer(2)]],constant MatrixShape &p [[buffer(3)]],uint2 tid [[thread_position_in_threadgroup]],uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float aa[16][16],bb[16][16];
    uint row=group.y*16+tid.y,col=group.x*16+tid.x;float sum=0;
    for(uint base=0;base<p.k;base+=16){uint ak=base+tid.x,bk=base+tid.y;
        aa[tid.y][tid.x]=row<p.m&&ak<p.k?a[p.ta?ak*p.m+row:row*p.k+ak]:0;
        bb[tid.y][tid.x]=bk<p.k&&col<p.n?b[p.tb?col*p.k+bk:bk*p.n+col]:0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<16;++j)sum+=aa[tid.y][j]*bb[j][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(row<p.m&&col<p.n)c[row*p.n+col]=sum*p.scale;
}
struct ConvShape {uint batch,ih,iw,ic,oc,k,stride,pad,oh,ow;};
kernel void image_to_columns(device const float *x [[buffer(0)]],device float *columns [[buffer(1)]],constant ConvShape &p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint kdim=p.k*p.k*p.ic,total=p.batch*p.oh*p.ow*kdim;if(i>=total)return;
    uint element=i%kdim,position=i/kdim,channel=element%p.ic,kx=(element/p.ic)%p.k,ky=element/(p.ic*p.k);
    uint ox=position%p.ow,oy=(position/p.ow)%p.oh,n=position/(p.ow*p.oh);
    int ix=int(ox*p.stride+kx)-int(p.pad),iy=int(oy*p.stride+ky)-int(p.pad);
    columns[i]=ix>=0&&iy>=0&&ix<int(p.iw)&&iy<int(p.ih)?x[((n*p.ih+uint(iy))*p.iw+uint(ix))*p.ic+channel]:0;
}
kernel void columns_to_image(device const float *columns [[buffer(0)]],device float *dx [[buffer(1)]],constant ConvShape &p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint total=p.batch*p.ih*p.iw*p.ic;if(i>=total)return;
    uint channel=i%p.ic,ix=(i/p.ic)%p.iw,iy=(i/(p.ic*p.iw))%p.ih,n=i/(p.ic*p.iw*p.ih);float sum=0;
    for(uint ky=0;ky<p.k;++ky)for(uint kx=0;kx<p.k;++kx){int yy=int(iy+p.pad)-int(ky),xx=int(ix+p.pad)-int(kx);
        if(xx<0||yy<0||xx%int(p.stride)||yy%int(p.stride))continue;
        uint ox=uint(xx)/p.stride,oy=uint(yy)/p.stride;if(ox<p.ow&&oy<p.oh)sum+=columns[((n*p.oh+oy)*p.ow+ox)*(p.k*p.k*p.ic)+(ky*p.k+kx)*p.ic+channel];
    }dx[i]=sum;
}
struct PointShape {uint count,channels;float slope;};
kernel void bias_activate(device const float *x [[buffer(0)]],device const float *bias [[buffer(1)]],device float *y [[buffer(2)]],constant PointShape &p [[buffer(3)]],uint i [[thread_position_in_grid]]) {if(i<p.count){float v=x[i]+bias[i%p.channels];y[i]=v>=0?v:v*p.slope;}}
kernel void activate(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],constant PointShape &p [[buffer(2)]],uint i [[thread_position_in_grid]]) {if(i<p.count){float v=x[i];y[i]=v>=0?v:v*p.slope;}}
kernel void activate_backward(device const float *y [[buffer(0)]],device const float *dy [[buffer(1)]],device float *dx [[buffer(2)]],constant PointShape &p [[buffer(3)]],uint i [[thread_position_in_grid]]) {if(i<p.count)dx[i]=dy[i]*(y[i]>=0?1:p.slope);}
struct NormShape {uint batch,spatial,channels,groups;};
kernel void bias_gradient(device const float *dy [[buffer(0)]],device float *db [[buffer(1)]],constant PointShape &p [[buffer(2)]],uint t [[thread_index_in_threadgroup]],uint channel [[threadgroup_position_in_grid]]) {threadgroup float sums[256];float sum=0;for(uint j=t;j<p.count/p.channels;j+=256)sum+=dy[j*p.channels+channel];sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);for(uint step=128;step;step/=2){if(t<step)sums[t]+=sums[t+step];threadgroup_barrier(mem_flags::mem_threadgroup);}if(!t)db[channel]=sums[0];}
kernel void group_statistics(device const float *x [[buffer(0)]],device float *stats [[buffer(1)]],constant NormShape &p [[buffer(2)]],uint t [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    threadgroup float sums[256],squares[256];uint n=group/p.groups,g=group%p.groups,cpg=p.channels/p.groups,length=p.spatial*cpg;float sum=0,square=0;
    for(uint i=t;i<length;i+=256){uint spatial=i/cpg,c=i%cpg;float value=x[(n*p.spatial+spatial)*p.channels+g*cpg+c];sum+=value;square+=value*value;}
    sums[t]=sum;squares[t]=square;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=128;step;step/=2){if(t<step){sums[t]+=sums[t+step];squares[t]+=squares[t+step];}threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!t){float mean=sums[0]/length;stats[2*group]=mean;stats[2*group+1]=rsqrt(max(0.0f,squares[0]/length-mean*mean)+1e-5f);}
}
kernel void group_normalize(device const float *x [[buffer(0)]],device const float *stats [[buffer(1)]],device const float *gamma [[buffer(2)]],device const float *beta [[buffer(3)]],device float *y [[buffer(4)]],constant NormShape &p [[buffer(5)]],uint i [[thread_position_in_grid]]) {if(i>=p.batch*p.spatial*p.channels)return;uint c=i%p.channels,n=i/(p.spatial*p.channels),g=n*p.groups+c/(p.channels/p.groups);y[i]=(x[i]-stats[2*g])*stats[2*g+1]*gamma[c]+beta[c];}
kernel void group_gradient_statistics(device const float *x [[buffer(0)]],device const float *stats [[buffer(1)]],device const float *gamma [[buffer(2)]],device const float *dy [[buffer(3)]],device float *gradient_stats [[buffer(4)]],constant NormShape &p [[buffer(5)]],uint t [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    threadgroup float sums[256],products[256];uint n=group/p.groups,g=group%p.groups,cpg=p.channels/p.groups,length=p.spatial*cpg;float sum=0,product=0;
    for(uint j=t;j<length;j+=256){uint spatial=j/cpg,c=g*cpg+j%cpg,i=(n*p.spatial+spatial)*p.channels+c;float d=dy[i]*gamma[c],normalized=(x[i]-stats[2*group])*stats[2*group+1];sum+=d;product+=d*normalized;}
    sums[t]=sum;products[t]=product;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=128;step;step/=2){if(t<step){sums[t]+=sums[t+step];products[t]+=products[t+step];}threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!t){gradient_stats[2*group]=sums[0];gradient_stats[2*group+1]=products[0];}
}
kernel void group_backward(device const float *x [[buffer(0)]],device const float *stats [[buffer(1)]],device const float *gamma [[buffer(2)]],device const float *dy [[buffer(3)]],device const float *gradient_stats [[buffer(4)]],device float *dx [[buffer(5)]],constant NormShape &p [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.batch*p.spatial*p.channels)return;uint c=i%p.channels,n=i/(p.spatial*p.channels),g=n*p.groups+c/(p.channels/p.groups);float length=p.spatial*(p.channels/p.groups),normalized=(x[i]-stats[2*g])*stats[2*g+1];dx[i]=stats[2*g+1]*(dy[i]*gamma[c]-(gradient_stats[2*g]+normalized*gradient_stats[2*g+1])/length);
}
kernel void group_affine_gradient(device const float *x [[buffer(0)]],device const float *stats [[buffer(1)]],device const float *dy [[buffer(2)]],device float *dgamma [[buffer(3)]],device float *dbeta [[buffer(4)]],constant NormShape &p [[buffer(5)]],uint t [[thread_index_in_threadgroup]],uint channel [[threadgroup_position_in_grid]]) {
    threadgroup float ds[256],bs[256];float d=0,b=0;for(uint j=t;j<p.batch*p.spatial;j+=256){uint i=j*p.channels+channel,g=(j/p.spatial)*p.groups+channel/(p.channels/p.groups);d+=dy[i]*(x[i]-stats[2*g])*stats[2*g+1];b+=dy[i];}ds[t]=d;bs[t]=b;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=128;step;step/=2){if(t<step){ds[t]+=ds[t+step];bs[t]+=bs[t+step];}threadgroup_barrier(mem_flags::mem_threadgroup);}if(!t){dgamma[channel]=ds[0];dbeta[channel]=bs[0];}
}
struct UpdateShape {uint count;float rate,momentum,decay,gradient_scale;};
kernel void momentum_update(device float *w [[buffer(0)]],device const float *gradient [[buffer(1)]],device float *velocity [[buffer(2)]],constant UpdateShape &p [[buffer(3)]],uint i [[thread_position_in_grid]]){if(i<p.count){float g=clamp(gradient[i]*p.gradient_scale,-10.0f,10.0f)+p.decay*w[i];float v=p.momentum*velocity[i]+g;velocity[i]=v;w[i]-=p.rate*v;}}
)METAL";
}
