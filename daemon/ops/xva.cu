// daemon/ops/xva.cu — Part III: exposure profiles for a million Hull–White paths, one thread a path.
// The same model as xva.q: x and its integral I simulated exactly and jointly (.xva.step), EURUSD lognormal with
// correlation RHO to the rate's shock, bonds by Brigo–Mercurio (.xva.Gc), swaps and FX forwards revalued as
// .xva.swv and .xva.fxv do, netted per set, collateral called at t - MPoR (.xva.expo). Nothing goes through the tape:
// the card makes the profiles, and .xva.cvap, .xva.dvap and .xva.fvap price them in q unchanged.
//
//   xva.prof par U JG JL TR CSA N seed [Z]
//     par  A SIG SIGS RHO S0 RF TAU ZT(4) ZR(4)          15 floats
//     U    the simulation dates (.xva.U)                 JG  where each grid date sits in U, ints, K of them
//     JL   where each lagged date sits in U, one row of K ints per margin period in .xva.DAYS, flat
//     TR   six floats a trade: typ (0 swap, 1 FX forward) side notional strike maturity set
//     CSA  three floats a netting set: margin-period row in JL (-1 none) threshold MTA
//     Z    if given, the 3 x M x N normals in .xva.sim's layout (q's own, for the exact test); else Philox
//   -> EE PFE ENE EEs ENEs, each sets x K, set-major: .xva.prof's first five, per netting set
#include "../cudad.h"
#include <curand_kernel.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/inner_product.h>

namespace {
constexpr int MMAX = 160, TMAX = 64, SMAX = 16;
struct Par { double A, SIG, SIGS, RHO, S0, RF, TAU, ZT[4], ZR[4]; };
struct Trade { int typ, ns; double side, nt, k, T; };
struct Csa { int row; double H, M; };
__constant__ Par P;
__constant__ Trade TRD[TMAX];
__constant__ Csa CS_[SMAX];

// ln P0(t): linear zero rates on the four pillars, flat beyond (.xva.wz, .xva.lp)
__device__ double lnP0(double t) {
  double tt = fmax(P.ZT[0], fmin(P.ZT[3], t)); int j = 0;
  for (int i = 0; i < 4; i++) if (P.ZT[i] <= tt) j = i;     // q's bin
  j = j < 2 ? j : 2;
  double f = (tt - P.ZT[j]) / (P.ZT[j + 1] - P.ZT[j]), w[4] = { 0, 0, 0, 0 }; w[j] = 1 - f; w[j + 1] = f;
  double s = 0; for (int i = 0; i < 4; i++) s += (-t * w[i]) * P.ZR[i];
  return s;
}
__device__ double Bf(double t, double T) { return (1 - exp(-(P.A * (T - t)))) / P.A; }
__device__ double Vf(double t, double T) {
  double a = P.A, d = T - t;
  return ((P.SIG * P.SIG) / (a * a)) * (((d + 2 * (exp(-(a * d)) / a)) - exp(-2 * (a * d)) / (2 * a)) - 1.5 / a);
}
__device__ double VIf(double t) {
  double a = P.A, e = exp(-(a * t));
  return ((P.SIG * P.SIG) / (a * a)) * ((t - 2 * ((1 - e) / a)) + (1 - e * e) / (2 * a));
}
// P(u,T) = P0(T)/P0(u) * Gc, on a path whose factor is x at u
__device__ double Gc(double u, double x, double T) { return exp(.5 * ((Vf(u, T) - Vf(0, T)) + Vf(0, u)) - Bf(u, T) * x); }

// one trade at simulation date u, cash flows after t (.xva.val); returns false once it has matured
__device__ bool val(const Trade& tr, double u, double x, double fxf, double t, double& v) {
  double T = tr.T; if (T <= t + 1e-9) return false;
  double lu = lnP0(u), sn = tr.side * tr.nt;
  if (tr.typ == 1) {                                           // .xva.fxv
    double a = exp(lnP0(T) - lu), s = (P.S0 * exp(-lu)) * exp(-(P.RF * T));
    v = ((s * fxf) - (a * tr.k) * Gc(u, x, T)) * sn; return true;
  }
  long long n = llrint(T / P.TAU); double fx = 0, last = P.TAU * (double)n;   // .xva.swv
  for (long long i = 1; i <= n; i++) {
    double Ti = P.TAU * (double)i; if (!(Ti > t + 1e-9)) continue;
    double wc = tr.k * P.TAU + (Ti == last ? 1.0 : 0.0);
    fx += (exp(lnP0(Ti) - lu) * wc) * Gc(u, x, Ti);
  }
  double fl = exp(lnP0(t) - lu) * Gc(u, x, t);
  v = (fl - fx) * sn; return true;
}
__device__ double nsv(int ns, int ntr, double u, double x, double fxf, double t) {
  double s = 0, v; bool any = false;
  for (int i = 0; i < ntr; i++) if (TRD[i].ns == ns && val(TRD[i], u, x, fxf, t, v)) { s = any ? s + v : v; any = true; }
  return s;
}

__global__ void paths(const double* U, int M, const int* JG, const int* JL, int K, int ntr, int nns,
                      long long N, unsigned long long seed, const double* Z,
                      double* E, double* Wn, double* D) {
  long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (p >= N) return;
  double X[MMAX], FX[MMAX], DI[MMAX];
  curandStatePhilox4_32_10_t r; if (!Z) curand_init(seed, (unsigned long long)p, 0, &r);
  const double a = P.A, s2 = P.SIG * P.SIG, rr = sqrt(1 - P.RHO * P.RHO);
  double x = 0, I = 0, W = 0, s3 = 0;
  for (int j = 0; j < M; j++) {                                  // .xva.step, scanned
    double z0, z1, z2;
    if (Z) { size_t MN = (size_t)M * N; z0 = Z[(size_t)j * N + p]; z1 = Z[MN + (size_t)j * N + p]; z2 = Z[2 * MN + (size_t)j * N + p]; }
    else { double2 g = curand_normal2_double(&r); z0 = g.x; z1 = g.y; z2 = curand_normal_double(&r); }
    double u = U[j], d = u - s3, e = exp(-(a * d)), b = (1 - e) / a;
    double v1 = s2 * ((1 - e * e) / (2 * a)), v2 = (s2 / (a * a)) * ((d - 2 * b) + (1 - e * e) / (2 * a));
    double c = s2 * (((1 - e) * (1 - e)) / (2 * a * a));
    double e1 = sqrt(v1) * z0, e2 = ((c / sqrt(v1)) * z0) + sqrt(v2 - c * (c / v1)) * z1;
    double x1 = (x * e) + e1, I1 = I + ((x * b) + e2), W1 = W + sqrt(d) * ((P.RHO * z0) + rr * z2);
    x = x1; I = I1; W = W1; s3 = u;
    double vi = VIf(u);
    X[j] = x; DI[j] = exp(-(I + .5 * vi));
    FX[j] = exp(I + ((.5 * vi) + ((P.SIGS * W) - .5 * (P.SIGS * (P.SIGS * u)))));
  }
  for (int k = 0; k < K; k++) {                                  // .xva.expo and .xva.disc, every set, every date
    double t = P.TAU * (double)(1 + k); int jg = JG[k];
    D[(size_t)k * N + p] = exp(lnP0(t)) * DI[jg];
    for (int ns = 0; ns < nns; ns++) {
      double v = nsv(ns, ntr, U[jg], X[jg], FX[jg], t), w = v;
      if (CS_[ns].row >= 0) {
        int jl = JL[CS_[ns].row * K + k];
        double vl = nsv(ns, ntr, U[jl], X[jl], FX[jl], t), hm = CS_[ns].H + CS_[ns].M;
        double rc = fmax(0.0, vl - hm), col = rc - fmax(0.0, -vl - hm);
        w = v - col;
      }
      size_t q = ((size_t)ns * K + k) * N + p;
      E[q] = fmax(0.0, w); Wn[q] = fmin(0.0, w);
    }
  }
}
}  // namespace

void xva_prof(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 8 || in.size() == 9, "xva.prof takes par;U;JG;JL;TR;CSA;N;seed[;Z]");
  need(in[0].t == T_F && in[0].count() == 15, "xva.prof: par is 15 floats");
  need(in[1].t == T_F && in[1].rank == 1, "xva.prof: U is a float vector");
  need(in[2].t == T_I && in[3].t == T_I, "xva.prof: JG and JL are ints");
  need(in[4].t == T_F && in[4].count() % 6 == 0 && in[5].t == T_F && in[5].count() % 3 == 0, "xva.prof: TR six floats a trade, CSA three a set");
  need(in[6].rank == 0 && in[7].rank == 0, "xva.prof: N and seed are atoms");
  int M = (int)in[1].count(), K = (int)in[2].count(), ntr = (int)(in[4].count() / 6), nns = (int)(in[5].count() / 3);
  long long N = in[6].v.j, seed = in[7].v.j;
  need(M <= MMAX && ntr >= 1 && ntr <= TMAX && nns >= 1 && nns <= SMAX && K >= 1, "xva.prof: at most 160 dates, 64 trades, 16 sets");
  need(N >= 40 && N <= 4000000 && in[3].count() % K == 0, "xva.prof: 40 <= N <= 4e6; JL rows of K");
  int nrow = (int)(in[3].count() / K);
  if (in.size() == 9) need(in[8].t == T_F && (long long)in[8].count() == 3LL * M * N, "xva.prof: Z must hold 3*M*N floats");

  double hp[15], htr[6 * TMAX], hcs[3 * SMAX]; std::vector<int> hjg(K), hjl(in[3].count());
  CK(cudaMemcpy(hp, in[0].dev, 15 * 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(htr, in[4].dev, (size_t)ntr * 48, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hcs, in[5].dev, (size_t)nns * 24, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hjg.data(), in[2].dev, (size_t)K * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hjl.data(), in[3].dev, hjl.size() * 4, cudaMemcpyDeviceToHost));
  for (int v : hjg) need(v >= 0 && v < M, "xva.prof: JG out of range");
  for (int v : hjl) need(v >= 0 && v < M, "xva.prof: JL out of range");
  Par par; memcpy(&par, hp, sizeof par);
  need(par.A > 0 && par.SIG > 0 && fabs(par.RHO) < 1 && par.TAU > 0, "xva.prof: A > 0, SIG > 0, |RHO| < 1, TAU > 0");
  Trade tr[TMAX]; Csa cs[SMAX];
  for (int i = 0; i < ntr; i++) { double* q = htr + 6 * i;
    tr[i] = { (int)q[0], (int)q[5], q[1], q[2], q[3], q[4] };
    need((tr[i].typ == 0 || tr[i].typ == 1) && tr[i].ns >= 0 && tr[i].ns < nns && tr[i].T > 0, "xva.prof: a trade has a bad type, set or maturity"); }
  for (int i = 0; i < nns; i++) { double* q = hcs + 3 * i;
    cs[i] = { (int)q[0], q[1], q[2] }; need(cs[i].row >= -1 && cs[i].row < nrow, "xva.prof: a CSA's margin-period row is out of range"); }
  CK(cudaMemcpyToSymbolAsync(P, &par, sizeof par, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(TRD, tr, sizeof(Trade) * ntr, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(CS_, cs, sizeof(Csa) * nns, 0, cudaMemcpyHostToDevice, cx.stream));

  size_t SK = (size_t)nns * K; double *E, *Wn, *D;
  CK(cudaMalloc(&E, SK * N * 8)); CK(cudaMalloc(&Wn, SK * N * 8)); CK(cudaMalloc(&D, (size_t)K * N * 8));
  paths<<<(unsigned)((N + 127) / 128), 128, 0, cx.stream>>>(in[1].F(), M, (const int*)in[2].dev, (const int*)in[3].dev, K, ntr, nns,
      N, (unsigned long long)seed, in.size() == 9 ? in[8].F() : nullptr, E, Wn, D);
  CK(cudaGetLastError());
  std::vector<double> ee(SK), pfe(SK), ene(SK), ees(SK), enes(SK);
  long long m = (long long)ceil(-1e-9 + N * .975) - 1;          // asc[E] -1+.var.m[.025;N]
  auto pol = thrust::cuda::par.on(cx.stream);
  for (int ns = 0; ns < nns; ns++) for (int k = 0; k < K; k++) {
    size_t q = (size_t)ns * K + k;
    thrust::device_ptr<double> e(E + q * N), w(Wn + q * N), d(D + (size_t)k * N);
    ee[q] = thrust::reduce(pol, e, e + N, 0.0) / N;
    ene[q] = thrust::reduce(pol, w, w + N, 0.0) / N;
    ees[q] = thrust::inner_product(pol, d, d + N, e, 0.0) / N;
    enes[q] = thrust::inner_product(pol, d, d + N, w, 0.0) / N;
    thrust::sort(pol, e, e + N);
    CK(cudaMemcpyAsync(&pfe[q], E + q * N + m, 8, cudaMemcpyDeviceToHost, cx.stream));
  }
  CK(cudaStreamSynchronize(cx.stream));
  cudaFree(E); cudaFree(Wn); cudaFree(D);
  for (auto* v : { &ee, &pfe, &ene, &ees, &enes }) {
    Res r; r.t = T_F; r.rank = 1; r.r = (uint32_t)SK; r.host.resize(SK * 8); memcpy(r.host.data(), v->data(), SK * 8); out.push_back(std::move(r));
  }
}
