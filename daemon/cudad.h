// daemon/cudad.h — what every op sees: arguments on the card, results on their way back, the context.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <curand.h>

enum : int8_t { T_I = 6, T_J = 7, T_E = 8, T_F = 9, T_S = 11 };   // q's type codes
inline size_t tsize(int t) { t = t < 0 ? -t : t; return t == T_F || t == T_J ? 8 : t == T_I || t == T_E ? 4 : 0; }

#pragma pack(push, 1)
struct Desc { int8_t t, handle, rank, pad; uint32_t r, c; };
#pragma pack(pop)

// an argument: an atom (value on the host) or an array (bytes on the card)
struct Arg {
  int8_t t = 0, rank = 0; uint32_t r = 0, c = 0;
  void* dev = nullptr; bool owned = false; bool handle = false; uint32_t id = 0;
  union { double f; long long j; } v{};
  size_t count() const { return rank == 0 ? 1 : rank == 1 ? r : (size_t)r * c; }
  size_t bytes() const { return count() * tsize(t); }
  double* F() const { return (double*)dev; }
};

// a result: bytes for the host, or a handle to bytes that stay on the card
struct Res {
  int8_t t = 0, rank = 0; uint32_t r = 0, c = 0;
  bool handle = false; uint32_t id = 0; size_t count = 0;
  std::vector<char> host;
};

struct Ctx {
  cudaStream_t stream{}; cublasHandle_t blas{}; cusolverDnHandle_t solver{}; curandGenerator_t rng{};
  std::unordered_map<uint32_t, Arg> handles; uint32_t next = 1;
  int prec = 64;                     // working precision of path.lives, var.mc, xva.prof, pre.cost: 64 or 32 (Lab F1)
};

struct OpError : std::runtime_error { using std::runtime_error::runtime_error; };
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw OpError(std::string(#x ": ") + cudaGetErrorString(e_)); } while (0)
#define CB(x) do { if ((x) != CUBLAS_STATUS_SUCCESS) throw OpError(#x " failed"); } while (0)
#define CS(x) do { if ((x) != CUSOLVER_STATUS_SUCCESS) throw OpError(#x " failed"); } while (0)
#define CR(x) do { if ((x) != CURAND_STATUS_SUCCESS) throw OpError(#x " failed"); } while (0)

// helpers the ops share
Res res_dev(int8_t t, int8_t rank, uint32_t r, uint32_t c, const void* dev, cudaStream_t s);   // copy back
Res res_atom_j(long long j);
inline void need(bool ok, const char* m) { if (!ok) throw OpError(m); }

typedef void (*op_fn)(Ctx&, std::vector<Arg>& in, std::vector<Res>& out);
struct Op { const char* name; op_fn f; };

// core ops, daemon/ops/core.cu
void op_put(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void op_get(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void op_free(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void op_normals(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void op_mmu(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void op_chol(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void op_prec(Ctx&, std::vector<Arg>&, std::vector<Res>&);   // set the working precision, 64 or 32; returns the old one

// Part I, daemon/ops/smc.cu
void smc_init(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void smc_par(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void smc_tick(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void smc_cloud(Ctx&, std::vector<Arg>&, std::vector<Res>&);

// Part IV, daemon/ops/path.cu
void path_lives(Ctx&, std::vector<Arg>&, std::vector<Res>&);
// Part II, daemon/ops/var.cu; Part III, daemon/ops/xva.cu
void var_mc(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void xva_prof(Ctx&, std::vector<Arg>&, std::vector<Res>&);
// Part V, daemon/ops/pre.cu
void pre_cost(Ctx&, std::vector<Arg>&, std::vector<Res>&);
void smc_batch(Ctx&, std::vector<Arg>&, std::vector<Res>&);   // I, live
