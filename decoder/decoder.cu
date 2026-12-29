// One-token BF16 decoder specialized for each GQA geometry.
#include <cuda_bf16.h>
using B = __nv_bfloat16;
#if defined(MISTRAL)
constexpr int D=5120,H=128,N=32,K=8,F=32768,V=131072;
constexpr float EPS=1e-5f, THETA=100000000.f;
constexpr int QK=0;
#elif defined(QWEN)
constexpr int D=1024,H=128,N=16,K=8,F=3072,V=151936;
constexpr float EPS=1e-6f, THETA=1000000.f;
constexpr int QK=2*H;
#else
constexpr int D=576,H=64,N=9,K=3,F=1536,V=49152;
constexpr float EPS=1e-5f, THETA=100000.f;
constexpr int QK=0;
#endif
#ifdef MISTRAL
constexpr int M=4096;
#else
constexpr int M=512;
#endif
constexpr int Q=N*H, KV=K*H;
struct Layer {
    B input[D], qkv[Q+2*KV][D];
#ifdef QWEN
    B qnorm[H], knorm[H];
#endif
    B out[D][Q], post[D], gateup[2*F][D], down[D][F];
};
static_assert(sizeof(Layer)==2*(D+(Q+2*KV)*D+QK+D*Q+D+3*D*F));
struct Cache { B key[M][KV], val[M][KV]; };
struct State {
    B x[D];
    int token, pos;
    B norm[D], qkv[Q+2*KV], attended[Q], gateup[2*F], mid[F], logits[V];
    Cache cache[30];
};
static_assert(sizeof(State)<=2*1024*1024+30*M*KV*4);
__device__ float sum(float x){
    for(int d=16;d;d>>=1) x+=__shfl_down_sync(0xffffffff,x,d);
    return __shfl_sync(0xffffffff,x,0);
}
__device__ float rms(B* a,int n){
    float v=0;
    for(int i=threadIdx.x%32;i<n;i+=32){float f=float(a[i]);v+=f*f;}
    return rsqrtf(sum(v)/n+EPS);
}
__device__ void mv(B* dst,B* w,B* x,int width,bool residual=false){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32;
    float acc=0;
    auto p=(const __nv_bfloat162*)(w+row*width);
    auto a=(const __nv_bfloat162*)x;
    for(int i=lane;i<width/2;i+=32){
        float2 t=__bfloat1622float2(p[i]), u=__bfloat1622float2(a[i]);
        acc=fmaf(t.x,u.x,acc);acc=fmaf(t.y,u.y,acc);
    }
    float z=sum(acc);
    if(lane==0)dst[row]=residual?B(float(dst[row])+float(B(z))):B(z);
}
#define OP(name) extern "C" __global__ void name(State* s,Layer* w,int layer)
OP(embed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<D)s->x[i]=((B*)w)[s->token*D+i];
}
OP(normalize){
    B* scale=layer==0?w->input:(layer==1?w->post:(B*)w);
    float f=rms(s->x,D);
    for(int i=threadIdx.x;i<D;i+=blockDim.x)
        s->norm[i]=B(float(B(float(s->x[i])*f))*float(scale[i]));
}
OP(project){mv(s->qkv,&w->qkv[0][0],s->norm,D);}
OP(rotate){
    int head=blockIdx.x, p=s->pos;
    B* vec=s->qkv+head*H;
    bool key=head>=N;
    B* dest=key ? s->cache[layer].key[p]+(head-N)*H : vec;
#ifdef QWEN
    float f=rms(vec,H);
    B* scale=key?w->knorm:w->qnorm;
    // All warps must finish reading the input before either half rotates in place.
    __syncthreads();
#endif
    for(int i=threadIdx.x;i<H/2;i+=blockDim.x){
        int j=i+H/2;
        float a=float(vec[i]),b=float(vec[j]);
#ifdef QWEN
        a=float(B(float(B(a*f))*float(scale[i])));
        b=float(B(float(B(b*f))*float(scale[j])));
#endif
        float angle=p*powf(THETA,-2.f*i/H);
        float c=float(B(cosf(angle))),t=float(B(sinf(angle)));
        dest[i]=B(float(B(a*c))-float(B(b*t)));
        dest[j]=B(float(B(b*c))+float(B(a*t)));
        if(key){
            int off=(head-N)*H;
            s->cache[layer].val[p][off+i]=s->qkv[Q+KV+off+i];
            s->cache[layer].val[p][off+j]=s->qkv[Q+KV+off+j];
        }
    }
}
OP(attention){
    __shared__ float score[M], partial[8];
    int h=blockIdx.x, tid=threadIdx.x,lane=tid%32,warp=tid/32;
    int off=(h/(N/K))*H,n=s->pos+1;
    auto &c=s->cache[layer];
    for(int r=warp;r<n;r+=8){
        float dot=0;
        for(int i=lane;i<H;i+=32)dot+=float(s->qkv[h*H+i])*float(c.key[r][off+i]);
        float z=sum(dot)*rsqrtf(float(H));
        if(lane==0)score[r]=float(B(z));
    }
    __syncthreads();
    float high=-INFINITY;
    for(int r=tid;r<n;r+=256)high=fmaxf(high,score[r]);
    for(int d=16;d;d>>=1)high=fmaxf(high,__shfl_down_sync(0xffffffff,high,d));
    if(lane==0)partial[warp]=high;
    __syncthreads();
    high=partial[0];
    for(int i=1;i<8;i++)high=fmaxf(high,partial[i]);
    __syncthreads();
    float z=0;
    for(int r=tid;r<n;r+=256){score[r]=expf(score[r]-high);z+=score[r];}
    z=sum(z);
    if(lane==0)partial[warp]=z;
    __syncthreads();
    z=0;
    for(int i=0;i<8;i++)z+=partial[i];
    if(tid<H){
        float a=0;
        for(int r=0;r<n;r++)a+=float(B(score[r]/z))*float(c.val[r][off+tid]);
        s->attended[h*H+tid]=B(a);
    }
}
OP(output_proj){mv(s->x,&w->out[0][0],s->attended,Q,true);}
OP(gate){mv(s->gateup,&w->gateup[0][0],s->norm,D);}
OP(silu){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<F){float x=float(s->gateup[i]);s->mid[i]=B(float(B(x/(1.f+expf(-x))))*float(s->gateup[i+F]));}
}
OP(down){mv(s->x,&w->down[0][0],s->mid,F,true);}
OP(head){mv(s->logits,(B*)w+D,s->norm,D);}
OP(pick){
    __shared__ int best[256];
    int i=threadIdx.x,k=i;
    for(int j=i+256;j<V;j+=256)if(float(s->logits[j])>float(s->logits[k]))k=j;
    best[i]=k;__syncthreads();
    for(int d=128;d;d>>=1){
        if(i<d){
            int a=best[i],b=best[i+d];float av=float(s->logits[a]),bv=float(s->logits[b]);
            if(bv>av||(bv==av&&b<a))best[i]=b;
        }
        __syncthreads();
    }
    if(i==0)s->token=best[0];
}
