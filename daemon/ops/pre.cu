// daemon/ops/pre.cu — Part V: pre-trade cost forecasts. Millions of simulated executions of one parent order,
// each algo's schedule run along every path, the implementation shortfall of each, and its distribution back.
// The market is the one exec-tca-stack's feed simulates (Anatomy of a Fill): a mid that walks with the
// day's U-shaped activity, an informed drift that decays, a tape volume per tick, and the trader's own
// impact, which moves the price at once and fades by a fixed share every tick. pre.q is the same model in q.
//
//   pre.cost P C K N seed [Z1 Z2 U0]
//     P   S0 vol hs impK decay alphaDecay alpha x0 dayTicks v0 sv lot           12 floats
//     C   three floats a configuration: kind (0 TWAP, 1 VWAP, 2 POV, 3 Almgren–Chriss), Q shares, a
//         (POV's rate, or Almgren–Chriss's kappa; ignored by TWAP and VWAP)
//     K   ticks in the horizon        N   paths        Z1 Z2 (K x N each), U0 (N): q's draws, for the exact test
//   -> mean, sd, 5%, 50% and 95% of the shortfall in bps, one of each per configuration
// All configurations see the same paths (common random numbers), so their differences are not noise.
#include "../cudad.h"
#include <curand_kernel.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>

namespace {
struct PP { double S0, vol, hs, ik, dec, ad, alpha, x0, dayT, v0, sv, lot; };
struct Cfg { int kind; double Q, a; };
constexpr int CMAX = 256;
__constant__ PP Pc;
__constant__ Cfg Cc[CMAX];

struct Sq { double mu; __host__ __device__ double operator()(double x) const { return (x - mu) * (x - mu); } };
__device__ inline double sh(double x) { return .5 * (exp(x) - exp(-x)); }

__global__ void paths(int nc, int K, long long N, unsigned long long seed, const double* U, const double* SG,
                      const double* CU, const double* Z1, const double* Z2, const double* U0, double* out) {
  long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (p >= N) return;
  const double h = .5 * Pc.sv * Pc.sv, cuK = CU[K - 1];
  for (int c = 0; c < nc; c++) {
    const Cfg g = Cc[c];
    curandStatePhilox4_32_10_t r; if (!Z1) curand_init(seed, (unsigned long long)p, 0, &r);   // the same paths for every c
    double u0 = Z1 ? U0[p] : curand_uniform_double(&r);
    double m = Pc.S0, imp = 0, a = Pc.alpha * (2 * u0), done = 0, paid = 0;
    double sK = g.kind == 3 ? sh(g.a * K) : 1;
    for (int k = 0; k < K; k++) {
      double z1, z2;
      if (Z1) { z1 = Z1[(size_t)k * N + p]; z2 = Z2[(size_t)k * N + p]; }
      else { double2 z = curand_normal2_double(&r); z1 = z.x; z2 = z.y; }
      a = Pc.ad * a;                                                  // the signal decays
      double rev = imp * (Pc.dec - 1); imp = imp + rev;               // impact fades
      m = m * (1 + ((SG[k] * z1) + ((1e-6 * a) + 1e-4 * rev)));       // the mid moves: noise, drift, fading
      double V = (Pc.v0 * U[k]) * exp((Pc.sv * z2) - h);              // the tape this tick
      double q;
      switch (g.kind) {                                               // the child this tick
        case 0: q = (g.Q * ((1 + k) / (double)K)) - done; break;     // TWAP: on the clock
        case 1: q = (g.Q * (CU[k] / cuK)) - done; break;             // VWAP: on the expected volume
        case 2: q = g.a * V; break;                                   // POV: a share of the tape
        default: q = g.Q * ((sh(g.a * (K - k)) - sh(g.a * (K - k - 1))) / sK); break;   // Almgren–Chriss
      }
      q = fmax(0.0, fmin(q, g.Q - done));
      if (k == K - 1) q = g.Q - done;                                 // whatever is left crosses at the end
      paid = paid + q * (m + Pc.hs); done = done + q;                 // take the far touch
      double di = (Pc.ik * (q / Pc.lot)) / U[k];                      // and move the price, in bps
      m = m * (1 + 1e-4 * di); imp = imp + di;
    }
    out[(size_t)c * N + p] = 1e4 * (((paid / g.Q) - Pc.S0) / Pc.S0);
  }
}
}  // namespace

void pre_cost(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 5 || in.size() == 8, "pre.cost takes P;C;K;N;seed[;Z1;Z2;U0]");
  need(in[0].t == T_F && in[0].count() == 12, "pre.cost: P is 12 floats");
  need(in[1].t == T_F && in[1].count() % 3 == 0 && in[1].count() >= 3 && in[1].count() <= 3 * CMAX, "pre.cost: C is three floats a configuration, at most 256");
  for (int i = 2; i < 5; i++) need(in[i].rank == 0, "pre.cost: K, N and seed are atoms");
  long long K = in[2].v.j, N = in[3].v.j, seed = in[4].v.j; int nc = (int)(in[1].count() / 3);
  need(K >= 2 && K <= 100000 && N >= 20 && N <= 10000000 && (long long)nc * N <= 400000000LL, "pre.cost: 2 <= K <= 1e5, 20 <= N, configs x N at most 4e8");
  if (in.size() == 8) need(in[5].t == T_F && in[6].t == T_F && in[7].t == T_F && (long long)in[5].count() == K * N &&
                           (long long)in[6].count() == K * N && (long long)in[7].count() == N, "pre.cost: Z1, Z2 are K x N floats, U0 N");
  PP pp; CK(cudaMemcpy(&pp, in[0].dev, sizeof pp, cudaMemcpyDeviceToHost));
  need(pp.S0 > 0 && pp.lot > 0 && pp.dayT > 0 && pp.v0 > 0, "pre.cost: S0, lot, dayTicks and v0 must be positive");
  std::vector<double> hc(3 * nc); CK(cudaMemcpy(hc.data(), in[1].dev, hc.size() * 8, cudaMemcpyDeviceToHost));
  std::vector<Cfg> cf(nc);
  for (int c = 0; c < nc; c++) { cf[c] = { (int)hc[3 * c], hc[3 * c + 1], hc[3 * c + 2] };
    need(cf[c].kind >= 0 && cf[c].kind <= 3 && cf[c].Q > 0, "pre.cost: a configuration has a bad kind or size");
    need(cf[c].kind < 2 || cf[c].a > 0, "pre.cost: POV and Almgren–Chriss need a > 0"); }
  // the activity curve, its per-tick volatility and running volume, as pre.q computes them
  std::vector<double> U(K), SG(K), CU(K);
  for (long long k = 0; k < K; k++) { double x = pp.x0 + (double)k / pp.dayT, d = -1.0 + 2 * x;
    U[k] = .55 + 1.65 * (d * d); SG[k] = pp.vol * sqrt(U[k] / 3); CU[k] = (k ? CU[k - 1] : 0) + U[k]; }
  double *dU, *dSG, *dCU, *dO;
  CK(cudaMalloc(&dU, K * 8)); CK(cudaMalloc(&dSG, K * 8)); CK(cudaMalloc(&dCU, K * 8)); CK(cudaMalloc(&dO, (size_t)nc * N * 8));
  CK(cudaMemcpyAsync(dU, U.data(), K * 8, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyAsync(dSG, SG.data(), K * 8, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyAsync(dCU, CU.data(), K * 8, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(Pc, &pp, sizeof pp, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(Cc, cf.data(), sizeof(Cfg) * nc, 0, cudaMemcpyHostToDevice, cx.stream));
  bool z = in.size() == 8;
  paths<<<(unsigned)((N + 127) / 128), 128, 0, cx.stream>>>(nc, (int)K, N, (unsigned long long)seed, dU, dSG, dCU,
      z ? in[5].F() : nullptr, z ? in[6].F() : nullptr, z ? in[7].F() : nullptr, dO);
  CK(cudaGetLastError());
  std::vector<double> mean(nc), sd(nc), q05(nc), q50(nc), q95(nc);
  auto pol = thrust::cuda::par.on(cx.stream);
  auto rk = [&](double a) { return (long long)floor(1e-9 + a * (N - 1)); };   // nearest rank from below, as .path.pct
  for (int c = 0; c < nc; c++) {
    thrust::device_ptr<double> d(dO + (size_t)c * N);
    double s = thrust::reduce(pol, d, d + N, 0.0), mu = s / N;
    double ss = thrust::transform_reduce(pol, d, d + N, Sq{ mu }, 0.0, thrust::plus<double>());
    thrust::sort(pol, d, d + N);
    double v[3]; long long ix[3] = { rk(.05), rk(.5), rk(.95) };
    for (int j = 0; j < 3; j++) CK(cudaMemcpyAsync(&v[j], dO + (size_t)c * N + ix[j], 8, cudaMemcpyDeviceToHost, cx.stream));
    CK(cudaStreamSynchronize(cx.stream));
    mean[c] = mu; sd[c] = sqrt(ss / (N - 1)); q05[c] = v[0]; q50[c] = v[1]; q95[c] = v[2];
  }
  cudaFree(dU); cudaFree(dSG); cudaFree(dCU); cudaFree(dO);
  for (auto* v : { &mean, &sd, &q05, &q50, &q95 }) {
    Res r; r.t = T_F; r.rank = 1; r.r = (uint32_t)nc; r.host.resize(nc * 8); memcpy(r.host.data(), v->data(), nc * 8); out.push_back(std::move(r));
  }
}
