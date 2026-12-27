// daemon/ops/var.cu — Part II: Monte Carlo VaR with the pricing on the card, so only the answer comes back.
// A linear book over k factors: X = m + L Z, P&L = w'X per draw, then the VaR paper's quantiles.
//
//   var.mc m C w n seed [Z]     m the factor means (k), C their covariance (k x k), w the book's exposures (k),
//                               n draws; Z, if given, the k x n normals to use (q's own, for the exact test)
//                               -> VaR 99%, ES 97.5%, mean P&L       (.var.var, .var.es and avg, as var.q has them)
// Every step q does is done here too: the Cholesky factor (cuSOLVER), the normals (cuRAND Philox),
// the k x n moves X (cuBLAS dgemm, kept whole, as a non-linear book would need them), the P&L (dgemv), the sort.
// Under prec 32 every step runs in floats (spotrf, sgemm, sgemv); only the sums are kept in doubles. Lab F1.
#include "../cudad.h"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>

namespace {
__global__ void lower_only(double* L, int k) {           // row-major view: zero what potrf left above the diagonal
  int i = blockIdx.x, j = threadIdx.x + blockIdx.y * blockDim.x;
  if (i < k && j < k && j > i) L[(size_t)i * k + j] = 0;
}
__global__ void add_mean(double* X, const double* m, long long k, long long n) {
  long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (q >= k * n) return;
  X[q] += m[q / n];
}
__global__ void add_mean_f(float* X, const double* m, long long k, long long n) {
  long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (q >= k * n) return;
  X[q] += (float)m[q / n];
}
__global__ void lower_only_f(float* L, int k) {
  int i = blockIdx.x, j = threadIdx.x + blockIdx.y * blockDim.x;
  if (i < k && j < k && j > i) L[(size_t)i * k + j] = 0;
}
__global__ void d2f(const double* a, float* b, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = (float)a[i];
}
long long tail(double a, long long n) { return (long long)ceil(-1e-9 + n * (1 - a)); }   // .var.m
}  // namespace

void var_mc(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 5 || in.size() == 6, "var.mc takes m;C;w;n;seed[;Z]");
  const Arg &M = in[0], &C = in[1], &W = in[2];
  need(M.t == T_F && M.rank == 1 && W.t == T_F && W.rank == 1, "var.mc: m and w are float vectors");
  long long k = (long long)M.count();
  need(k >= 1 && k <= 4096 && (long long)W.count() == k, "var.mc: m and w need the same length, at most 4096");
  need(C.t == T_F && (long long)C.count() == k * k, "var.mc: C must be k x k floats");
  need(in[3].rank == 0 && in[4].rank == 0, "var.mc: n and seed are atoms");
  long long n = in[3].v.j, seed = in[4].v.j;
  need(n >= 100 && k * n <= 1500000000LL, "var.mc: n >= 100 and k*n at most 1.5e9");
  if (in.size() == 6) need(in[5].t == T_F && (long long)in[5].count() == k * n, "var.mc: Z must hold k*n floats");

  if (cx.prec == 32) {                                     // stage two: the same steps in floats (Lab F1)
    float *L, *Z = nullptr, *X, *p, *w; int *info; size_t kk = (size_t)k * k, kn = (size_t)k * n;
    CK(cudaMalloc(&L, kk * 4)); CK(cudaMalloc(&X, kn * 4)); CK(cudaMalloc(&p, (size_t)n * 4)); CK(cudaMalloc(&w, (size_t)k * 4)); CK(cudaMalloc(&info, 4));
    d2f<<<(unsigned)((kk + 255) / 256), 256, 0, cx.stream>>>(C.F(), L, kk);
    d2f<<<(unsigned)((k + 255) / 256), 256, 0, cx.stream>>>(W.F(), w, (size_t)k);
    int lw; CS(cusolverDnSpotrf_bufferSize(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, L, (int)k, &lw));
    float* wk; CK(cudaMalloc(&wk, (size_t)lw * 4));
    CS(cusolverDnSpotrf(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, L, (int)k, wk, lw, info));
    int hinfo; CK(cudaMemcpyAsync(&hinfo, info, 4, cudaMemcpyDeviceToHost, cx.stream)); CK(cudaStreamSynchronize(cx.stream));
    cudaFree(wk); cudaFree(info);
    if (hinfo != 0) { cudaFree(L); cudaFree(X); cudaFree(p); cudaFree(w); throw OpError("var.mc: C is not positive definite in floats"); }
    lower_only_f<<<dim3((unsigned)k, (unsigned)((k + 255) / 256)), 256, 0, cx.stream>>>(L, (int)k);
    CK(cudaMalloc(&Z, (kn + 1) * 4));
    if (in.size() == 6) d2f<<<(unsigned)((kn + 255) / 256), 256, 0, cx.stream>>>(in[5].F(), Z, kn);
    else { CR(curandSetPseudoRandomGeneratorSeed(cx.rng, (unsigned long long)seed));
           CR(curandSetGeneratorOffset(cx.rng, 0)); CR(curandGenerateNormal(cx.rng, Z, kn + (kn & 1), 0.0f, 1.0f)); }
    const float one = 1, zero = 0;
    CB(cublasSgemm(cx.blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)n, (int)k, (int)k, &one, Z, (int)n, L, (int)k, &zero, X, (int)n));
    add_mean_f<<<(unsigned)((kn + 255) / 256), 256, 0, cx.stream>>>(X, M.F(), k, n);
    CB(cublasSgemv(cx.blas, CUBLAS_OP_N, (int)n, (int)k, &one, X, (int)n, w, 1, &zero, p, 1));
    thrust::device_ptr<float> d(p);
    double s = thrust::reduce(thrust::cuda::par.on(cx.stream), d, d + n, 0.0);       // sums kept in doubles
    thrust::sort(thrust::cuda::par.on(cx.stream), d, d + n);
    long long m99 = tail(.99, n), m975 = tail(.975, n);
    double es = thrust::reduce(thrust::cuda::par.on(cx.stream), d, d + m975, 0.0); float v99;
    CK(cudaMemcpyAsync(&v99, p + (m99 - 1), 4, cudaMemcpyDeviceToHost, cx.stream)); CK(cudaStreamSynchronize(cx.stream));
    cudaFree(Z); cudaFree(L); cudaFree(X); cudaFree(p); cudaFree(w);
    double r[3] = { -(double)v99, -es / m975, s / n };
    Res q; q.t = T_F; q.rank = 1; q.r = 3; q.host.resize(24); memcpy(q.host.data(), r, 24); out.push_back(std::move(q));
    return;
  }
  double *L, *Z = nullptr, *X, *p; int *info; size_t kk = (size_t)k * k, kn = (size_t)k * n;
  CK(cudaMalloc(&L, kk * 8)); CK(cudaMalloc(&X, kn * 8)); CK(cudaMalloc(&p, (size_t)n * 8)); CK(cudaMalloc(&info, 4));
  CK(cudaMemcpyAsync(L, C.dev, kk * 8, cudaMemcpyDeviceToDevice, cx.stream));
  // potrf on the column-major view with UPPER: A = U'U; U column-major is L row-major, as .var.chol gives it
  int lw; CS(cusolverDnDpotrf_bufferSize(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, L, (int)k, &lw));
  double* wk; CK(cudaMalloc(&wk, (size_t)lw * 8));
  CS(cusolverDnDpotrf(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, L, (int)k, wk, lw, info));
  int hinfo; CK(cudaMemcpyAsync(&hinfo, info, 4, cudaMemcpyDeviceToHost, cx.stream)); CK(cudaStreamSynchronize(cx.stream));
  cudaFree(wk); cudaFree(info);
  if (hinfo != 0) { cudaFree(L); cudaFree(X); cudaFree(p); throw OpError("var.mc: C is not positive definite"); }
  lower_only<<<dim3((unsigned)k, (unsigned)((k + 255) / 256)), 256, 0, cx.stream>>>(L, (int)k);
  if (in.size() == 6) Z = in[5].F();
  else { CK(cudaMalloc(&Z, (kn + 1) * 8)); CR(curandSetPseudoRandomGeneratorSeed(cx.rng, (unsigned long long)seed));
         CR(curandSetGeneratorOffset(cx.rng, 0)); CR(curandGenerateNormalDouble(cx.rng, Z, kn + (kn & 1), 0.0, 1.0)); }
  // X = L Z, row-major k x k times k x n: column-major X' = Z' L'
  const double one = 1, zero = 0;
  CB(cublasDgemm(cx.blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)n, (int)k, (int)k, &one, Z, (int)n, L, (int)k, &zero, X, (int)n));
  add_mean<<<(unsigned)((kn + 255) / 256), 256, 0, cx.stream>>>(X, M.F(), k, n);
  // P&L: p_j = sum_i w_i X_ij; X row-major k x n is column-major n x k
  CB(cublasDgemv(cx.blas, CUBLAS_OP_N, (int)n, (int)k, &one, X, (int)n, W.F(), 1, &zero, p, 1));
  thrust::device_ptr<double> d(p);
  double s = thrust::reduce(thrust::cuda::par.on(cx.stream), d, d + n, 0.0);
  thrust::sort(thrust::cuda::par.on(cx.stream), d, d + n);
  long long m99 = tail(.99, n), m975 = tail(.975, n);
  double v99, es = thrust::reduce(thrust::cuda::par.on(cx.stream), d, d + m975, 0.0);
  CK(cudaMemcpyAsync(&v99, p + (m99 - 1), 8, cudaMemcpyDeviceToHost, cx.stream)); CK(cudaStreamSynchronize(cx.stream));
  if (in.size() == 5) cudaFree(Z);
  cudaFree(L); cudaFree(X); cudaFree(p);
  double r[3] = { -v99, -es / m975, s / n };
  Res q; q.t = T_F; q.rank = 1; q.r = 3; q.host.resize(24); memcpy(q.host.data(), r, 24); out.push_back(std::move(q));
}
