// Read-only proxy for a cold packed NVFP4 vocabulary projection. No model execution.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#define CUDA(x) do {cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 1;}}while(0)

__global__ void init(uint32_t* p, int words) {
    for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x; i<words; i+=gridDim.x*blockDim.x){
        unsigned x=i+1;
        x=(x^(x>>16))*0x7feb352du;
        x=(x^(x>>15))*0x846ca68bu;
        p[i]=x^(x>>16);
    }
}
__global__ void sweep(const uint4* __restrict__ p, uint4* __restrict__ out, int count) {
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 acc={};
    for(unsigned j=t;j<count;j+=gridDim.x*blockDim.x){
        uint4 v=p[j];
        acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w;
    }
    out[t]=acc;
}
int main(){
    constexpr size_t elements=248320ull*2048;
    constexpr size_t bytes=elements/2+elements/16;
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop,0));
    size_t free=0,total=0;
    CUDA(cudaMemGetInfo(&free,&total));
    if(free<bytes+(384ull<<20))return 2;
    int blocks=prop.multiProcessorCount*12;
    uint4 *p,*out;
    CUDA(cudaMalloc(&p,bytes));
    CUDA(cudaMalloc(&out,blocks*256*sizeof(uint4)));
    init<<<blocks,256>>>((uint32_t*)p,bytes/4);
    cudaEvent_t a,b;
    CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
    for(int i=0;i<400;++i)sweep<<<blocks,256>>>(p,out,bytes/sizeof(uint4));
    CUDA(cudaDeviceSynchronize());
    printf("{\"gpu\":\"%s\",\"bytes\":%zu,\"memory_bus_bits\":%d,\"l2_bytes\":%d,\"times_us\":[",prop.name,bytes,prop.memoryBusWidth,prop.l2CacheSize);
    for(int rep=0;rep<15;rep++){
        CUDA(cudaEventRecord(a));
        for(int i=0;i<40;++i)sweep<<<blocks,256>>>(p,out,bytes/sizeof(uint4));
        CUDA(cudaEventRecord(b));CUDA(cudaEventSynchronize(b));
        float ms; CUDA(cudaEventElapsedTime(&ms,a,b));
        printf("%s%.4f",rep?",":"",ms*1000/40);
    }
    uint4 got{};
    CUDA(cudaMemcpy(&got,out,sizeof(got),cudaMemcpyDeviceToHost));
    uint32_t check=0;
    for(unsigned i=0;i<bytes/4;i+=blocks*256*4){
        unsigned x=i+1;
        x=(x^(x>>16))*0x7feb352du;
        x=(x^(x>>15))*0x846ca68bu;
        check+=x^(x>>16);
    }
    if(got.x!=check)return 3;
    printf("],\"check\":true}\n");
    CUDA(cudaFree(p));CUDA(cudaFree(out));CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));
}
