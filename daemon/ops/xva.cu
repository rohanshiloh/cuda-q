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
// Under prec 32 the paths and revaluations run in floats (Lab F1); the averages and PFE sort stay in doubles.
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
// the constants each precision reads: a double set and a float set, filled together, so a float kernel never converts
template <typename T> struct ParT { T A, SIG, SIGS, RHO, S0, RF, TAU, ZT[4], ZR[4]; };
template <typename T> struct TradeT { int typ, ns; long long n; T side, nt, k, T_; };
template <typename T> struct CsaT { int row; T H, M; };
__constant__ ParT<double> Pd;   __constant__ ParT<float> Pf;
__constant__ TradeT<double> TRDd[TMAX]; __constant__ TradeT<float> TRDf[TMAX];
__constant__ CsaT<double> CSd[SMAX];    __constant__ CsaT<float> CSf[SMAX];
template <typename T> __device__ inline const ParT<T>& PP();
template <> __device__ inline const ParT<double>& PP<double>() { return Pd; }
template <> __device__ inline const ParT<float>& PP<float>() { return Pf; }
template <typename T> __device__ inline const TradeT<T>* TR();
template <> __device__ inline const TradeT<double>* TR<double>() { return TRDd; }
template <> __device__ inline const TradeT<float>* TR<float>() { return TRDf; }
template <typename T> __device__ inline const CsaT<T>* CSA();
template <> __device__ inline const CsaT<double>* CSA<double>() { return CSd; }
template <> __device__ inline const CsaT<float>* CSA<float>() { return CSf; }

// Every device function takes T, the working precision: double, the reference, or float under prec 32 (Lab F1).
// Literals are written T(...) so that nothing is promoted back to double by accident.
// ln P0(t): linear zero rates on the four pillars, flat beyond (.xva.wz, .xva.lp)
template <typename T> __device__ T lnP0(T t) {
  T z0 = T(PP<T>().ZT[0]), z3 = T(PP<T>().ZT[3]);
  T tt = fmax(z0, fmin(z3, t)); int j = 0;
  for (int i = 0; i < 4; i++) if (T(PP<T>().ZT[i]) <= tt) j = i;  // q's bin
  j = j < 2 ? j : 2;
  T f = (tt - T(PP<T>().ZT[j])) / (T(PP<T>().ZT[j + 1]) - T(PP<T>().ZT[j])), w[4] = { T(0), T(0), T(0), T(0) }; w[j] = T(1) - f; w[j + 1] = f;
  T s = 0; for (int i = 0; i < 4; i++) s += (-t * w[i]) * T(PP<T>().ZR[i]);
  return s;
}
template <typename T> __device__ T Bf(T t, T U) { T a = T(PP<T>().A); return (T(1) - exp(-(a * (U - t)))) / a; }
template <typename T> __device__ T Vf(T t, T U) {
  T a = T(PP<T>().A), sg = T(PP<T>().SIG), d = U - t;
  return ((sg * sg) / (a * a)) * (((d + T(2) * (exp(-(a * d)) / a)) - exp(-T(2) * (a * d)) / (T(2) * a)) - T(1.5) / a);
}
template <typename T> __device__ T VIf(T t) {
  T a = T(PP<T>().A), sg = T(PP<T>().SIG), e = exp(-(a * t));
  return ((sg * sg) / (a * a)) * ((t - T(2) * ((T(1) - e) / a)) + (T(1) - e * e) / (T(2) * a));
}
// P(u,T) = P0(T)/P0(u) * Gc, on a path whose factor is x at u
template <typename T> __device__ T Gc(T u, T x, T U) { return exp(T(.5) * ((Vf(u, U) - Vf(T(0), U)) + Vf(T(0), u)) - Bf(u, U) * x); }

// one trade at simulation date u, cash flows after t (.xva.val); returns false once it has matured
template <typename T> __device__ bool val(const TradeT<T>& tr, T u, T x, T fxf, T t, T& v) {
  T U = tr.T_; if (U <= t + T(1e-9)) return false;
  T lu = lnP0(u), sn = T(tr.side) * T(tr.nt), tau = T(PP<T>().TAU);
  if (tr.typ == 1) {                                           // .xva.fxv
    T a = exp(lnP0(U) - lu), s = (T(PP<T>().S0) * exp(-lu)) * exp(-(T(PP<T>().RF) * U));
    v = ((s * fxf) - (a * T(tr.k)) * Gc(u, x, U)) * sn; return true;
  }
  long long n = tr.n; T fx = 0, last = tau * T(n);   // .xva.swv
  for (long long i = 1; i <= n; i++) {
    T Ti = tau * T(i); if (!(Ti > t + T(1e-9))) continue;
    T wc = T(tr.k) * tau + (Ti == last ? T(1) : T(0));
    fx += (exp(lnP0(Ti) - lu) * wc) * Gc(u, x, Ti);
  }
  T fl = exp(lnP0(t) - lu) * Gc(u, x, t);
  v = (fl - fx) * sn; return true;
}
template <typename T> __device__ T nsv(int ns, int ntr, T u, T x, T fxf, T t) {
  T s = 0, v; bool any = false;
  for (int i = 0; i < ntr; i++) if (TR<T>()[i].ns == ns && val(TR<T>()[i], u, x, fxf, t, v)) { s = any ? s + v : v; any = true; }
  return s;
}

// The variance of the integral I given the factor x over a step of length d: v2 - c^2/v1.
// In doubles this is computed as written, exactly as .xva.step does, so Lab X1 matches q to twelve digits.
// In floats the subtraction cancels: v2 and c^2/v1 agree in their first five or six digits for a monthly step,
// the difference is rounding noise, and it can come out negative, so sqrt returns NaN and every exposure is lost
// (Lab F1 found this). The same quantity has a closed form without the subtraction: with y = a d,
//   v2 - c^2/v1 = SIG^2 / a^3 * (y - 2 tanh(y/2)),
// and for small y its series y^3/12 - y^5/120 + 17 y^7/20160 - 31 y^9/362880 has no cancellation at all.
template <typename T> __device__ inline T cvar(T v1, T v2, T c, T a, T d) {
  if (sizeof(T) == 8) return v2 - c * (c / v1);
  T y = a * d, s2 = T(PP<T>().SIG) * T(PP<T>().SIG), g;
  if (y < T(.5)) { T y2 = y * y; g = y * y2 * (T(1) / T(12) - y2 * (T(1) / T(120) - y2 * (T(17) / T(20160) - y2 * T(31) / T(362880)))); }
  else g = y - T(2) * tanh(y / T(2));
  return s2 / (a * a * a) * g;
}

template <typename T> struct Nrm;
template <> struct Nrm<double> { __device__ static void three(curandStatePhilox4_32_10_t* r, double& a, double& b, double& c) {
  double2 g = curand_normal2_double(r); a = g.x; b = g.y; c = curand_normal_double(r); } };
template <> struct Nrm<float> { __device__ static void three(curandStatePhilox4_32_10_t* r, float& a, float& b, float& c) {
  float2 g = curand_normal2(r); a = g.x; b = g.y; c = curand_normal(r); } };

template <typename T>
__global__ void paths(const T* Ud, int M, const int* JG, const int* JL, int K, int ntr, int nns,
                      long long N, unsigned long long seed, const double* Z,
                      double* E, double* Wn, double* D) {
  long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (p >= N) return;
  T X[MMAX], FX[MMAX], DI[MMAX];
  curandStatePhilox4_32_10_t r; if (!Z) curand_init(seed, (unsigned long long)p, 0, &r);
  const T a = T(PP<T>().A), s2 = T(PP<T>().SIG) * T(PP<T>().SIG), rho = T(PP<T>().RHO), rr = sqrt(T(1) - rho * rho), ss = T(PP<T>().SIGS);
  T x = 0, I = 0, W = 0, s3 = 0;
  for (int j = 0; j < M; j++) {                                  // .xva.step, scanned
    T z0, z1, z2;
    if (Z) { size_t MN = (size_t)M * N; z0 = T(Z[(size_t)j * N + p]); z1 = T(Z[MN + (size_t)j * N + p]); z2 = T(Z[2 * MN + (size_t)j * N + p]); }
    else Nrm<T>::three(&r, z0, z1, z2);
    T u = T(Ud[j]), d = u - s3, e = exp(-(a * d)), b = (T(1) - e) / a;
    T v1 = s2 * ((T(1) - e * e) / (T(2) * a)), v2 = (s2 / (a * a)) * ((d - T(2) * b) + (T(1) - e * e) / (T(2) * a));
    T c = s2 * (((T(1) - e) * (T(1) - e)) / (T(2) * a * a));
    T e1 = sqrt(v1) * z0, e2 = ((c / sqrt(v1)) * z0) + sqrt(cvar<T>(v1, v2, c, a, d)) * z1;
    T x1 = (x * e) + e1, I1 = I + ((x * b) + e2), W1 = W + sqrt(d) * ((rho * z0) + rr * z2);
    x = x1; I = I1; W = W1; s3 = u;
    T vi = VIf(u);
    X[j] = x; DI[j] = exp(-(I + T(.5) * vi));
    FX[j] = exp(I + ((T(.5) * vi) + ((ss * W) - T(.5) * (ss * (ss * u)))));
  }
  for (int k = 0; k < K; k++) {                                  // .xva.expo and .xva.disc, every set, every date
    T t = T(PP<T>().TAU) * T(1 + k); int jg = JG[k]; T ug = T(Ud[jg]);
    D[(size_t)k * N + p] = exp(lnP0(t)) * DI[jg];
    for (int ns = 0; ns < nns; ns++) {
      T v = nsv(ns, ntr, ug, X[jg], FX[jg], t), w = v;
      if (CSA<T>()[ns].row >= 0) {
        int jl = JL[CSA<T>()[ns].row * K + k];
        T vl = nsv(ns, ntr, T(Ud[jl]), X[jl], FX[jl], t), hm = T(CSA<T>()[ns].H) + T(CSA<T>()[ns].M);
        T rc = fmax(T(0), vl - hm), col = rc - fmax(T(0), -vl - hm);
        w = v - col;
      }
      size_t q = ((size_t)ns * K + k) * N + p;
      E[q] = fmax(T(0), w); Wn[q] = fmin(T(0), w);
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
  TradeT<double> tr[TMAX]; TradeT<float> trf[TMAX]; CsaT<double> cs[SMAX]; CsaT<float> csf[SMAX];
  for (int i = 0; i < ntr; i++) { double* q = htr + 6 * i;
    tr[i] = { (int)q[0], (int)q[5], (long long)llrint(q[4] / par.TAU), q[1], q[2], q[3], q[4] };
    trf[i] = { tr[i].typ, tr[i].ns, tr[i].n, (float)q[1], (float)q[2], (float)q[3], (float)q[4] };
    need((tr[i].typ == 0 || tr[i].typ == 1) && tr[i].ns >= 0 && tr[i].ns < nns && tr[i].T_ > 0, "xva.prof: a trade has a bad type, set or maturity"); }
  for (int i = 0; i < nns; i++) { double* q = hcs + 3 * i;
    cs[i] = { (int)q[0], q[1], q[2] }; csf[i] = { cs[i].row, (float)q[1], (float)q[2] };
    need(cs[i].row >= -1 && cs[i].row < nrow, "xva.prof: a CSA's margin-period row is out of range"); }
  ParT<double> pd; memcpy(&pd, &par, sizeof pd); ParT<float> pf;
  { const double* a = (const double*)&pd; float* b = (float*)&pf; for (size_t i = 0; i < sizeof pd / 8; i++) b[i] = (float)a[i]; }
  CK(cudaMemcpyToSymbolAsync(Pd, &pd, sizeof pd, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(Pf, &pf, sizeof pf, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(TRDd, tr, sizeof(TradeT<double>) * ntr, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(TRDf, trf, sizeof(TradeT<float>) * ntr, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(CSd, cs, sizeof(CsaT<double>) * nns, 0, cudaMemcpyHostToDevice, cx.stream));
  CK(cudaMemcpyToSymbolAsync(CSf, csf, sizeof(CsaT<float>) * nns, 0, cudaMemcpyHostToDevice, cx.stream));

  size_t SK = (size_t)nns * K; double *E, *Wn, *D;
  CK(cudaMalloc(&E, SK * N * 8)); CK(cudaMalloc(&Wn, SK * N * 8)); CK(cudaMalloc(&D, (size_t)K * N * 8));
  const double* Zp = in.size() == 9 ? in[8].F() : nullptr;
  float* Uf = nullptr;
  if (cx.prec == 32) {
    std::vector<double> hu(M); std::vector<float> fu(M);
    CK(cudaMemcpy(hu.data(), in[1].dev, (size_t)M * 8, cudaMemcpyDeviceToHost)); for (int j = 0; j < M; j++) fu[j] = (float)hu[j];
    CK(cudaMalloc(&Uf, (size_t)M * 4)); CK(cudaMemcpy(Uf, fu.data(), (size_t)M * 4, cudaMemcpyHostToDevice));
    paths<float><<<(unsigned)((N + 127) / 128), 128, 0, cx.stream>>>(Uf, M, (const int*)in[2].dev, (const int*)in[3].dev, K, ntr, nns,
      N, (unsigned long long)seed, Zp, E, Wn, D);
  } else paths<double><<<(unsigned)((N + 127) / 128), 128, 0, cx.stream>>>(in[1].F(), M, (const int*)in[2].dev, (const int*)in[3].dev, K, ntr, nns,
      N, (unsigned long long)seed, Zp, E, Wn, D);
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
  cudaFree(E); cudaFree(Wn); cudaFree(D); if (Uf) cudaFree(Uf);
  for (auto* v : { &ee, &pfe, &ene, &ees, &enes }) {
    Res r; r.t = T_F; r.rank = 1; r.r = (uint32_t)SK; r.host.resize(SK * 8); memcpy(r.host.data(), v->data(), SK * 8); out.push_back(std::move(r));
  }
}
