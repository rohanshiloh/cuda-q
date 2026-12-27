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
// Under prec 32 each path is walked in floats (Lab F1); the shortfall, its sort and its moments are taken in doubles.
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
template <typename T> __device__ inline T sh(T x) { return T(.5) * (exp(x) - exp(-x)); }
template <typename T> struct Rng;
template <> struct Rng<double> {
  __device__ static double u(curandStatePhilox4_32_10_t* r) { return curand_uniform_double(r); }
  __device__ static void n2(curandStatePhilox4_32_10_t* r, double& a, double& b) { double2 z = curand_normal2_double(r); a = z.x; b = z.y; } };
template <> struct Rng<float> {
  __device__ static float u(curandStatePhilox4_32_10_t* r) { return curand_uniform(r); }
  __device__ static void n2(curandStatePhilox4_32_10_t* r, float& a, float& b) { float2 z = curand_normal2(r); a = z.x; b = z.y; } };

// T: double, the reference, or float under prec 32 (Lab F1). Literals are written T(...) so nothing is promoted to double.
template <typename T>
__global__ void paths(int nc, int K, long long N, unsigned long long seed, const T* U, const T* SG,
                      const T* CU, const double* Z1, const double* Z2, const double* U0, double* out) {
  long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (p >= N) return;
  const T sv = T(Pc.sv), h = T(.5) * sv * sv, cuK = CU[K - 1], S0 = T(Pc.S0), hs = T(Pc.hs), ad = T(Pc.ad), dec = T(Pc.dec);
  const T v0 = T(Pc.v0), ik = T(Pc.ik), lot = T(Pc.lot);
  for (int c = 0; c < nc; c++) {
    const Cfg g = Cc[c]; const T Q = T(g.Q), ga = T(g.a);
    curandStatePhilox4_32_10_t r; if (!Z1) curand_init(seed, (unsigned long long)p, 0, &r);   // the same paths for every c
    T u0 = Z1 ? T(U0[p]) : Rng<T>::u(&r);
    // In doubles the mid m and the cash paid are tracked as pre.q does. In floats that loses the answer: the
    // shortfall is a few basis points of a price near S0, and paid / Q - S0 subtracts two numbers that agree in
    // their first five digits (Lab F1 found a bias of 0.07 bps). So in floats the mid is kept as dm = m / S0 - 1
    // and the cost as the sum of q (dm + hs / S0): the same algebra, with the large part taken out first.
    const bool rel = sizeof(T) == 4; const T hr = hs / S0;
    T m = S0, dm = 0, imp = 0, a = T(Pc.alpha) * (T(2) * u0), done = 0, paid = 0;
    T sK = g.kind == 3 ? sh(ga * T(K)) : T(1);
    for (int k = 0; k < K; k++) {
      T z1, z2, Uk = U[k];
      if (Z1) { z1 = T(Z1[(size_t)k * N + p]); z2 = T(Z2[(size_t)k * N + p]); }
      else Rng<T>::n2(&r, z1, z2);
      a = ad * a;                                                     // the signal decays
      T rev = imp * (dec - T(1)); imp = imp + rev;                    // impact fades
      T r1 = (SG[k] * z1) + ((T(1e-6) * a) + T(1e-4) * rev);       // the mid moves: noise, drift, fading
      if (rel) dm = dm + r1 + dm * r1; else m = m * (T(1) + r1);
      T V = (v0 * Uk) * exp((sv * z2) - h);                           // the tape this tick
      T q;
      switch (g.kind) {                                               // the child this tick
        case 0: q = (Q * (T(1 + k) / T(K))) - done; break;           // TWAP: on the clock
        case 1: q = (Q * (CU[k] / cuK)) - done; break;            // VWAP: on the expected volume
        case 2: q = ga * V; break;                                    // POV: a share of the tape
        default: q = Q * ((sh(ga * T(K - k)) - sh(ga * T(K - k - 1))) / sK); break;   // Almgren–Chriss
      }
      q = fmax(T(0), fmin(q, Q - done));
      if (k == K - 1) q = Q - done;                                   // whatever is left crosses at the end
      if (rel) paid = paid + q * (dm + hr); else paid = paid + q * (m + hs);   // take the far touch
      done = done + q;
      T di = (ik * (q / lot)) / Uk;                                   // and move the price, in bps
      T r2 = T(1e-4) * di;
      if (rel) dm = dm + r2 + dm * r2; else m = m * (T(1) + r2);
      imp = imp + di;
    }
    out[(size_t)c * N + p] = rel ? 1e4 * (double)(paid / Q) : 1e4 * (((double)(paid / Q) - Pc.S0) / Pc.S0);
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
  const double *Z1 = z ? in[5].F() : nullptr, *Z2 = z ? in[6].F() : nullptr, *U0 = z ? in[7].F() : nullptr;
  float* fb = nullptr;
  if (cx.prec == 32) {                             // the curve, its volatility and running volume, in floats
    std::vector<float> f(3 * K); for (long long k = 0; k < K; k++) { f[k] = (float)U[k]; f[K + k] = (float)SG[k]; f[2 * K + k] = (float)CU[k]; }
    CK(cudaMalloc(&fb, f.size() * 4)); CK(cudaMemcpy(fb, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    paths<float><<<(unsigned)((N + 127) / 128), 128, 0, cx.stream>>>(nc, (int)K, N, (unsigned long long)seed, fb, fb + K, fb + 2 * K, Z1, Z2, U0, dO);
  } else paths<double><<<(unsigned)((N + 127) / 128), 128, 0, cx.stream>>>(nc, (int)K, N, (unsigned long long)seed, dU, dSG, dCU, Z1, Z2, U0, dO);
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
  cudaFree(dU); cudaFree(dSG); cudaFree(dCU); cudaFree(dO); if (fb) cudaFree(fb);
  for (auto* v : { &mean, &sd, &q05, &q50, &q95 }) {
    Res r; r.t = T_F; r.rank = 1; r.r = (uint32_t)nc; r.host.resize(nc * 8); memcpy(r.host.data(), v->data(), nc * 8); out.push_back(std::move(r));
  }
}
