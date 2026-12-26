// daemon/ops/smc.cu — Part I: a particle filter for every symbol, resident on the card.
// The model is Chapter Six's basic stochastic volatility, .svb:
//   h_t = mu + phi (h_{t-1} - mu) + sig eta_t        y_t = exp(h_t/2) eps_t
// One tick follows .pf.step exactly: resample by the previous weights (systematic, q's binr),
// propagate, weigh. With k > 0, the resampled particles first take k random-walk Metropolis–Hastings
// steps targeting p(x_{t-1} | x_{t-2}, y_{t-1}): resample-move.
//
//   smc.init S N seed          S slots of N particles (N <= 1024, one thread a particle)
//   smc.par  mu phi sig tau k  the model, and the move's step and count
//   smc.tick ix y [Z U]        one observation for each slot in ix; Z (count ix × N) and U (count ix)
//                              replace Philox with q's own draws, for Lab A1 (moves are then off)
//                              -> vol ess acc ll dll, one of each per slot
//   smc.cloud s                -> X W of slot s, for checks and checkpoints
#include "../cudad.h"
#include <curand_kernel.h>

namespace {
struct Par { double mu = -1, phi = 0.97, sig = 0.15, tau = 0.3; int k = 0; };
struct Smc {
  int S = 0, N = 0; unsigned long long seed = 0; Par p;
  double *X = nullptr, *XM = nullptr, *W = nullptr, *LL = nullptr, *YP = nullptr; unsigned long long* T = nullptr;
  void release() { cudaFree(X); cudaFree(XM); cudaFree(W); cudaFree(LL); cudaFree(YP); cudaFree(T);
    X = XM = W = LL = YP = nullptr; T = nullptr; S = N = 0; }
} G;

__device__ double lw(double y, double x) { return -0.5 * (x + y * y * exp(-x)); }

// target of the move on x_{t-1}: observation y_{t-1} times the transition from the parent x_{t-2}
// (or the stationary distribution, when x_{t-1} was the first state)
__device__ double lpi(const Par& p, double y, double x, double xm, bool first) {
  double e = first ? (x - p.mu) * sqrt(1 - p.phi * p.phi) / p.sig : (x - p.mu - p.phi * (xm - p.mu)) / p.sig;
  return lw(y, x) - 0.5 * e * e;
}

__global__ void tick(Par p, int N, const int* ix, const double* y, const double* Zq, const double* Uq,
                     double* X, double* XM, double* W, double* LL, double* YP, unsigned long long* T,
                     double* out, int nb, unsigned long long seed) {
  extern __shared__ double sh[];
  double *xs = sh, *ms = sh + N, *cs = sh + 2 * N;
  __shared__ double u0, red[4];
  __shared__ int accs;
  int b = blockIdx.x, i = threadIdx.x, s = ix[b];
  size_t o = (size_t)s * N + i;
  unsigned long long t = T[s];
  bool q = Zq != nullptr;                               // q's draws, or Philox
  curandStatePhilox4_32_10_t r;
  if (!q) curand_init(seed, (unsigned long long)s * N + i, t * (2ull + 2ull * p.k), &r);
  double z = q ? Zq[(size_t)b * N + i] : curand_normal_double(&r);
  double x, xm = 0; int acc = 0;
  if (i == 0) accs = 0;

  if (t == 0) {
    x = p.mu + z * p.sig / sqrt(1 - p.phi * p.phi);   // .svb.init
  } else {
    // resample by the previous weights: q's syst, c binr (last c)*(u+til n)%n, c the running sum
    xs[i] = X[o]; ms[i] = XM[o]; cs[i] = W[o];
    __syncthreads();
    if (i == 0) { for (int j = 1; j < N; j++) cs[j] += cs[j - 1];   // sequential, as q's sums
                  u0 = q ? Uq[b] : curand_uniform_double(&r); }
    __syncthreads();
    double tgt = cs[N - 1] * (u0 + i) / N; int lo = 0, hi = N - 1;
    while (lo < hi) { int md = (lo + hi) >> 1; if (cs[md] < tgt) lo = md + 1; else hi = md; }   // first c >= tgt
    double xa = xs[lo], ma = ms[lo];
    __syncthreads();                                     // xs, ms and cs are reused below
    // resample-move: k MH steps on x_{t-1}, given its parent and y_{t-1}
    if (!q && p.k > 0) {
      bool first = t == 1; double lp = lpi(p, YP[s], xa, ma, first);
      for (int j = 0; j < p.k; j++) {
        double x1 = xa + p.tau * curand_normal_double(&r), l1 = lpi(p, YP[s], x1, ma, first);
        if (log(curand_uniform_double(&r)) < l1 - lp) { xa = x1; lp = l1; acc++; }
      }
    }
    xm = xa;
    x = p.mu + p.phi * (xa - p.mu) + p.sig * z;       // .svb.prop
  }
  // weigh, stably: l - max l, as .pf.step
  double l = lw(y[b], x);
  xs[i] = l; __syncthreads();
  if (i == 0) { double m = xs[0]; for (int j = 1; j < N; j++) m = fmax(m, xs[j]); red[0] = m; }
  __syncthreads();
  double w = exp(l - red[0]);
  cs[i] = w; ms[i] = w * exp(0.5 * x); if (acc) atomicAdd(&accs, acc);
  __syncthreads();
  if (i == 0) {                                          // sequential sums, as q's sum
    double sw = 0, sw2 = 0, sv = 0; for (int j = 0; j < N; j++) { sw += cs[j]; sw2 += cs[j] * cs[j]; sv += ms[j]; }
    double dll = red[0] + log(sw / N);
    LL[s] = (t == 0 ? 0.0 : LL[s]) + dll; YP[s] = y[b]; T[s] = t + 1;
    out[0 * nb + b] = sv / sw;                           // posterior mean of exp(h/2), the volatility
    out[1 * nb + b] = sw * sw / sw2;                     // effective number of particles
    out[2 * nb + b] = (t > 0 && p.k > 0 && !q) ? (double)accs / ((double)N * p.k) : 0.0;
    out[3 * nb + b] = LL[s];                             // log p(y_1..t), running
    out[4 * nb + b] = dll;                               // log p(y_t | y_1..t-1)
  }
  X[o] = x; XM[o] = xm; W[o] = w;
}
}  // namespace

void smc_init(Ctx&, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 3 && in[0].rank == 0 && in[1].rank == 0 && in[2].rank == 0, "smc.init takes S;N;seed");
  long long S = in[0].v.j, N = in[1].v.j;
  need(S > 0 && S <= 100000 && N >= 2 && N <= 1024, "smc.init: 0 < S <= 100000, 2 <= N <= 1024");
  G.release(); G.S = (int)S; G.N = (int)N; G.seed = (unsigned long long)in[2].v.j;
  size_t n = (size_t)S * N * 8;
  CK(cudaMalloc(&G.X, n)); CK(cudaMalloc(&G.XM, n)); CK(cudaMalloc(&G.W, n));
  CK(cudaMalloc(&G.LL, S * 8)); CK(cudaMalloc(&G.YP, S * 8)); CK(cudaMalloc(&G.T, S * 8));
  CK(cudaMemset(G.T, 0, S * 8)); CK(cudaMemset(G.LL, 0, S * 8));
  out.push_back(res_atom_j(S * N));
}

void smc_par(Ctx&, std::vector<Arg>& in, std::vector<Res>&) {
  need(in.size() == 1 && in[0].t == T_F && in[0].rank == 1 && in[0].r == 5, "smc.par takes mu phi sig tau k");
  double h[5]; CK(cudaMemcpy(h, in[0].dev, 40, cudaMemcpyDeviceToHost));
  need(h[2] > 0 && fabs(h[1]) < 1 && h[3] > 0 && h[4] >= 0 && h[4] <= 100, "smc.par: sig > 0, |phi| < 1, tau > 0, 0 <= k <= 100");
  G.p.mu = h[0]; G.p.phi = h[1]; G.p.sig = h[2]; G.p.tau = h[3]; G.p.k = (int)h[4];
}

void smc_tick(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(G.N, "smc.tick: call smc.init first");
  need((in.size() == 2 || in.size() == 4) && in[0].t == T_I && in[1].t == T_F, "smc.tick takes ix (ints);y [;Z;U]");
  int nb = (int)in[0].count(); need(nb > 0 && in[1].count() == (size_t)nb, "smc.tick: ix and y differ in length");
  std::vector<int> hix(nb); CK(cudaMemcpy(hix.data(), in[0].dev, nb * 4, cudaMemcpyDeviceToHost));
  std::vector<char> seen(G.S, 0);
  for (int v : hix) { need(v >= 0 && v < G.S, "smc.tick: slot out of range"); need(!seen[v], "smc.tick: a slot twice in one round"); seen[v] = 1; }
  const double *Z = nullptr, *U = nullptr;
  if (in.size() == 4) {
    need(in[2].t == T_F && in[2].count() == (size_t)nb * G.N && in[3].t == T_F && in[3].count() == (size_t)nb,
         "smc.tick: Z must be count ix × N floats, U count ix floats");
    Z = in[2].F(); U = in[3].F(); }
  double* d; CK(cudaMalloc(&d, (size_t)5 * nb * 8));
  tick<<<nb, G.N, 3 * G.N * sizeof(double), cx.stream>>>(G.p, G.N, (const int*)in[0].dev, in[1].F(), Z, U,
                                                         G.X, G.XM, G.W, G.LL, G.YP, G.T, d, nb, G.seed);
  CK(cudaGetLastError());
  for (int j = 0; j < 5; j++) out.push_back(res_dev(T_F, 1, (uint32_t)nb, 0, d + (size_t)j * nb, cx.stream));
  cudaFree(d);
}

void smc_cloud(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(G.N, "smc.cloud: call smc.init first");
  need(in.size() == 1 && in[0].rank == 0, "smc.cloud takes a slot");
  long long s = in[0].v.j; need(s >= 0 && s < G.S, "smc.cloud: slot out of range");
  out.push_back(res_dev(T_F, 1, (uint32_t)G.N, 0, G.X + (size_t)s * G.N, cx.stream));
  out.push_back(res_dev(T_F, 1, (uint32_t)G.N, 0, G.W + (size_t)s * G.N, cx.stream));
}
