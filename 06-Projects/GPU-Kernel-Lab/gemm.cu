#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); return 1; } } while (0)

constexpr int T = 16;
__global__ void gemm(const float* a,const float* b,float* c,int m,int k,int n) {
    __shared__ float left[T][T], right[T][T];
    int x=threadIdx.x, y=threadIdx.y;
    int r=blockIdx.y*T+y, col=blockIdx.x*T+x;
    float sum=0;
    for(int start=0; start<k; start+=T) {
        left[y][x]=(r<m && start+x<k) ? a[r*k+start+x] : 0;
        right[y][x]=(start+y<k && col<n) ? b[(start+y)*n+col] : 0;
        __syncthreads();
        for(int t=0;t<T;++t) sum+=left[y][t]*right[t][x];
        __syncthreads();
    }
    if(r<m && col<n) c[r*n+col]=sum;
}

__global__ void naive(const float* a,const float* b,float* c,int m,int k,int n) {
    int row=blockIdx.y*T+threadIdx.y, col=blockIdx.x*T+threadIdx.x;
    if(row>=m || col>=n) return;
    float sum=0;
    for(int t=0;t<k;++t) sum+=a[row*k+t]*b[t*n+col];
    c[row*n+col]=sum;
}

int main() {
    constexpr int m=67,k=35,n=53;
    std::vector<float> a(m*k),b(k*n),c(m*n);
    for(int i=0;i<m*k;++i) a[i]=(i%11-5)*0.125f;
    for(int i=0;i<k*n;++i) b[i]=(i%7-3)*0.25f;
    float *da,*db,*dc;
    CHECK(cudaMalloc(&da,a.size()*sizeof(float)));
    CHECK(cudaMalloc(&db,b.size()*sizeof(float)));
    CHECK(cudaMalloc(&dc,c.size()*sizeof(float)));
    CHECK(cudaMemcpy(da,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));
    dim3 grid((n+T-1)/T,(m+T-1)/T), block(T,T);
    for(int variant=0;variant<2;++variant) {
        if(variant==0) naive<<<grid,block>>>(da,db,dc,m,k,n);
        else gemm<<<grid,block>>>(da,db,dc,m,k,n);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        cudaEvent_t start,end;
        CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&end));
        CHECK(cudaEventRecord(start));
        for(int i=0;i<100;++i) {
            if(variant==0) naive<<<grid,block>>>(da,db,dc,m,k,n);
            else gemm<<<grid,block>>>(da,db,dc,m,k,n);
        }
        CHECK(cudaGetLastError()); CHECK(cudaEventRecord(end)); CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,start,end));
        CHECK(cudaMemcpy(c.data(),dc,c.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(int r=0;r<m;++r) for(int j=0;j<n;++j) {
            float expected=0;
            for(int t=0;t<k;++t) expected+=a[r*k+t]*b[t*n+j];
            if(!(std::abs(expected-c[r*n+j])<=1e-5f)) return 2;
        }
        std::printf("%s FP32 67x35x53, 1 warmup, 100 launches, mean %.6f ms\n",variant==0?"naive":"tiled",ms/100);
        CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(end));
    }
    CHECK(cudaFree(da)); CHECK(cudaFree(db)); CHECK(cudaFree(dc));
}
