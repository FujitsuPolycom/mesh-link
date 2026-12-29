// Diagnostic SM120 execution of the checkpoint's selected NVFP4 experts.
// One warp per output row. Inputs are quantized only where the checkpoint
// specifies NVFP4 input scales, never at the inter-host boundary.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
using B=__nv_bfloat16;
__device__ __forceinline__ float fp4(int x){
    int i=x&7;
    float v=i<=4?i*0.5f:(i==5?3.f:(i==6?4.f:6.f));
    return (x&8)?-v:v;
}
__device__ __forceinline__ float round4(float x){
    float a=fabsf(x);
    int i=(a>0.25f)+(a>=0.75f)+(a>1.25f)+(a>=1.75f)+(a>2.5f)+(a>=3.5f)+(a>5.f);
    return copysignf(fp4(i),x);
}
extern "C" __global__ void quant(const B* x,const long long* idx,const float* scale,
                               float* out,int cols,int shared){
    int route=blockIdx.y, group=blockIdx.x*blockDim.x/16+threadIdx.x/16;
    int lane=threadIdx.x%16;
    int off=group*16+lane;
    float value=float(x[(shared?route/8:route)*cols+off]);
    float maximum=fabsf(value);
    for(int mask=8;mask;mask>>=1)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,mask));
    float inv=1.f/scale[idx[route]];
    float local=float(__nv_fp8_e4m3(fminf(448.f,float(double(maximum)*double(inv)/6.0))));
    float reciprocal=local>0?1.f/(local/inv):0.f;
    out[route*cols+off]=round4(value*reciprocal)*local;
}
extern "C" __global__ void project(const float* x,const long long* idx,const unsigned char* packed,
                       const __nv_fp8_e4m3* blocks,const float* scale2,const float* in_scale,
                       float* y,int rows,int cols){
    int r=blockIdx.y, expert=int(idx[r]), lane=threadIdx.x&31;
    int row=blockIdx.x*8+threadIdx.x/32;
    int start=(expert*rows+row)*cols;
    float total=0;
    for(int j=lane*2;j<cols;j+=64){
        int c=packed[(start+j)/2];
        float s=float(blocks[(start+j)/16]);
        total=fmaf(x[r*cols+j],fp4(c)*s,total);
        total=fmaf(x[r*cols+j+1],fp4(c>>4)*s,total);
    }
    for(int step=16;step;step>>=1)total+=__shfl_down_sync(0xffffffff,total,step);
    if(lane==0)y[r*rows+row]=total*(scale2[expert]/(1.f/in_scale[expert]));
}
extern "C" __global__ void collect(const float* down,const long long* idx,const B* probability,B* output){
    int t=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    float acc=0;
    // Accumulate in canonical expert-ID order, rounding each addition to BF16.
    int prev=-1;
    for(int n=0;n<8;n++){
        int best=256, pos=0;
        for(int k=0;k<8;k++){
            int x=int(idx[t*8+k]);
            if(x>prev&&x<best){best=x;pos=k;}
        }
        prev=best;
        float w=float(probability[t*8+pos]);
        acc=float(B(acc+float(B(float(B(down[(t*8+pos)*2048+j]))*w))));
    }
    output[t*2048+j]=B(acc);
}
