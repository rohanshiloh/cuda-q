// daemon/ops/path.cu — Part IV: a million lives of a strategy's daily returns, one thread a life.
// Each life is measured as path.q's .path.lives does:
//   md  maximum drawdown       max 1 - W % maxs 1|W,          W the running wealth, prds 1+x
//   du  longest time under water, in days, below a previous high (the starting 1 counts as a high)
//   sh  annualised Sharpe      sqrt[252] * avg x % sdev x    (sample standard deviation)
//   fw  final wealth           prd 1+x
//
//   path.lives x ix L               x the returns (or a handle); ix the lives' indices, R lists of L, flat
//                                   -> md du sh fw, one of each per life: Lab P1, exact against q
//   path.lives x seed R L b [kind]  the indices drawn on the card; nothing but x goes up. kind, as path.q has them:
//                                   0 stationary (Politis–Romano, mean block b; the default), 1 IID (Efron),
//                                   2 moving blocks (Kunsch, fixed b, no wrap), 3 circular blocks (fixed b, wrapping)
//                                   -> for each of md du sh fw: mean, 5%, 50%, 95% (16 numbers): Lab P2
// Under prec 32 the lives are walked in floats (Lab F1); the summaries are still taken in doubles.
#include "../cudad.h"
#include <curand_kernel.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>

namespace {
// T is the working precision: double (the reference, checked against q) or float (stage two, see prec in core.cu)
template <typename T> struct Life { T W = 1, hi = 1, md = 0, mean = 0, m2 = 0; long long last = -1, du = 0, n = 0; };
// one life: walk its returns in order, keep wealth, its high, the deepest fall, the longest spell under
template <typename T> __device__ inline void step(Life<T>& a, T r, long long d) {
  a.W *= T(1) + r;
  if (a.W >= a.hi) { a.hi = a.W; a.last = d; }                  // at a high: q's ?[W<maxs 1|W;-1;i]
  else { T f = T(1) - a.W / a.hi; if (f > a.md) a.md = f; }
  long long u = d - a.last; if (u > a.du) a.du = u;
  a.n++; T dl = r - a.mean; a.mean += dl / T(a.n); a.m2 += dl * (r - a.mean);   // Welford, for sdev
}
template <typename T> __device__ inline void finish(const Life<T>& a, double* out, size_t R, size_t k) {
  T sd = sqrt(a.m2 / T(a.n - 1));
  out[k] = a.md; out[R + k] = (double)a.du; out[2 * R + k] = sqrt(T(252)) * a.mean / sd; out[3 * R + k] = a.W;
}

template <typename T> __global__ void lives_ix(const double* x, const int* ix, long long R, long long L, double* out) {
  long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (k >= R) return;
  Life<T> a; const int* p = ix + k * L;
  for (long long d = 0; d < L; d++) step(a, (T)x[p[d]], d);
  finish(a, out, (size_t)R, (size_t)k);
}

// a uniform in (0, 1], in the working precision
template <typename T> __device__ inline T unif(curandStatePhilox4_32_10_t* r);
template <> __device__ inline double unif<double>(curandStatePhilox4_32_10_t* r) { return curand_uniform_double(r); }
template <> __device__ inline float unif<float>(curandStatePhilox4_32_10_t* r) { return curand_uniform(r); }
// a uniform day in [0, m): the uniform is in (0, 1], so the top end folds back
template <typename T> __device__ inline long long day(curandStatePhilox4_32_10_t* r, long long m) { return (long long)(unif<T>(r) * T(m)) % m; }
// xs: the returns, already in the working precision
template <typename T> __global__ void lives_bs(const T* x, long long n, unsigned long long seed, long long R, long long L, double b, int kind, double* out) {
  long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (k >= R) return;
  curandStatePhilox4_32_10_t r; curand_init(seed, (unsigned long long)k, 0, &r);
  Life<T> a; T pj = T(1.0 / b); long long B = (long long)b, j = 0;
  for (long long d = 0; d < L; d++) {
    switch (kind) {
      case 0: j = (d == 0 || unif<T>(&r) < pj) ? day<T>(&r, n) : (j + 1) % n; break;           // .path.sb: new block w.p. 1/b
      case 1: j = day<T>(&r, n); break;                                                        // .path.iid: any day
      case 2: j = (d % B == 0) ? day<T>(&r, n - B + 1) : j + 1; break;                         // .path.mbb: blocks of b inside the history
      default: j = (d % B == 0) ? day<T>(&r, n) : (j + 1) % n; break;                          // .path.cbb: blocks of b, wrapping
    }
    step(a, x[j], d);
  }
  finish(a, out, (size_t)R, (size_t)k);
}
__global__ void to_float(const double* a, float* b, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = (float)a[i];
}
}  // namespace

void path_lives(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 3 || in.size() == 5 || in.size() == 6, "path.lives takes x;ix;L or x;seed;R;L;b[;kind]");
  const Arg& X = in[0]; need(X.t == T_F && X.rank == 1 && X.count() > 1, "path.lives: x must be a float vector or its handle");
  long long n = (long long)X.count();
  if (in.size() == 3) {
    need(in[1].t == T_I && in[2].rank == 0, "path.lives: ix ints, L a long");
    long long L = in[2].v.j, m = (long long)in[1].count(); need(L > 1 && m % L == 0, "path.lives: count ix is not a multiple of L");
    long long R = m / L;
    std::vector<int> h(m); CK(cudaMemcpy(h.data(), in[1].dev, m * 4, cudaMemcpyDeviceToHost));
    for (int v : h) need(v >= 0 && v < n, "path.lives: an index is out of range");
    double* d; CK(cudaMalloc(&d, (size_t)4 * R * 8));
    if (cx.prec == 32) lives_ix<float><<<(unsigned)((R + 255) / 256), 256, 0, cx.stream>>>(X.F(), (const int*)in[1].dev, R, L, d);
    else lives_ix<double><<<(unsigned)((R + 255) / 256), 256, 0, cx.stream>>>(X.F(), (const int*)in[1].dev, R, L, d);
    CK(cudaGetLastError());
    for (int j = 0; j < 4; j++) out.push_back(res_dev(T_F, 1, (uint32_t)R, 0, d + (size_t)j * R, cx.stream));
    cudaFree(d); return;
  }
  for (int i = 1; i < 5; i++) need(in[i].rank == 0, "path.lives: seed, R, L, b are atoms");
  long long seed = in[1].v.j, R = in[2].v.j, L = in[3].v.j;
  double b = (in[4].t == -T_F || in[4].t == T_F) ? in[4].v.f : (double)in[4].v.j;
  int kind = in.size() == 6 ? (int)in[5].v.j : 0;
  need(in.size() == 5 || (in[5].rank == 0 && kind >= 0 && kind <= 3), "path.lives: kind is 0 sb, 1 iid, 2 mbb, 3 cbb");
  need(R > 0 && R <= 100000000 && L > 1 && b >= 1, "path.lives: 0 < R <= 1e8, L > 1, b >= 1");
  need(kind < 2 || (b == floor(b) && b <= n), "path.lives: block bootstraps need a whole b, at most count x");
  double* d; CK(cudaMalloc(&d, (size_t)4 * R * 8));
  if (cx.prec == 32) {
    float* xf; CK(cudaMalloc(&xf, (size_t)n * 4));
    to_float<<<(unsigned)((n + 255) / 256), 256, 0, cx.stream>>>(X.F(), xf, (size_t)n);
    lives_bs<float><<<(unsigned)((R + 255) / 256), 256, 0, cx.stream>>>(xf, n, (unsigned long long)seed, R, L, b, kind, d);
    CK(cudaStreamSynchronize(cx.stream)); cudaFree(xf);
  } else lives_bs<double><<<(unsigned)((R + 255) / 256), 256, 0, cx.stream>>>(X.F(), n, (unsigned long long)seed, R, L, b, kind, d);
  CK(cudaGetLastError());
  // summarise on the card: sort each measure, read the mean and three quantiles (nearest rank, as .path.pct)
  std::vector<double> s(16);
  for (int j = 0; j < 4; j++) {
    thrust::device_ptr<double> p(d + (size_t)j * R);
    thrust::sort(thrust::cuda::par.on(cx.stream), p, p + R);
    double sum = thrust::reduce(thrust::cuda::par.on(cx.stream), p, p + R, 0.0);
    double q[3]; double a[3] = { 0.05, 0.5, 0.95 };
    for (int k = 0; k < 3; k++) { long long ix = (long long)floor(1e-9 + a[k] * (R - 1));
      CK(cudaMemcpyAsync(&q[k], d + (size_t)j * R + ix, 8, cudaMemcpyDeviceToHost, cx.stream)); }
    CK(cudaStreamSynchronize(cx.stream));
    s[4 * j] = sum / R; s[4 * j + 1] = q[0]; s[4 * j + 2] = q[1]; s[4 * j + 3] = q[2];
  }
  cudaFree(d);
  for (int j = 0; j < 4; j++) {
    Res r; r.t = T_F; r.rank = 1; r.r = 4; r.host.resize(32); memcpy(r.host.data(), &s[4 * j], 32); out.push_back(std::move(r));
  }
}
