// daemon/ops/core.cu — the connector's own ops and the building blocks.
//   put x          -> handle     a copy of x on the card, alive until freed
//   get h          -> x          the handle's bytes, back
//   free h         -> ()
//   normals seed n -> n floats   Philox4x32-10 standard normals, one stream per seed
//   mmu A B        -> A·B        cuBLAS dgemm on row-major q matrices; A or B may be handles
//   chol S k       -> L          a stack of k×k SPD matrices, flattened; their lower Cholesky factors, flattened
#include "../cudad.h"

void op_put(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 1 && in[0].rank > 0 && !in[0].handle, "put takes one vector or matrix");
  Arg a = in[0]; a.owned = false; a.handle = true; a.id = cx.next++;
  in[0].owned = false;                                   // the daemon must not free it after the call
  cx.handles[a.id] = a;
  Res r; r.handle = true; r.id = a.id; r.t = a.t; r.rank = a.rank; r.count = a.count(); out.push_back(r);
}

void op_get(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 1 && in[0].handle, "get takes a handle");
  const Arg& a = in[0]; out.push_back(res_dev(a.t, a.rank, a.r, a.c, a.dev, cx.stream));
}

void op_free(Ctx& cx, std::vector<Arg>& in, std::vector<Res>&) {
  need(in.size() == 1 && in[0].handle, "free takes a handle");
  auto it = cx.handles.find(in[0].id); need(it != cx.handles.end(), "no such handle");
  CK(cudaFree(it->second.dev)); cx.handles.erase(it);
}

void op_normals(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 2 && in[0].rank == 0 && in[1].rank == 0 && in[0].t == -T_J && in[1].t == -T_J, "normals takes seed;n as longs");
  long long seed = in[0].v.j, n = in[1].v.j; need(n > 0 && n < (1ll << 32), "normals: n out of range");
  size_t m = (size_t)n + (n & 1);                        // cuRAND wants an even count for normals
  double* d; CK(cudaMalloc(&d, m * 8));
  CR(curandSetPseudoRandomGeneratorSeed(cx.rng, (unsigned long long)seed));
  CR(curandSetGeneratorOffset(cx.rng, 0));
  CR(curandGenerateNormalDouble(cx.rng, d, m, 0.0, 1.0));
  out.push_back(res_dev(T_F, 1, (uint32_t)n, 0, d, cx.stream)); cudaFree(d);
}

void op_mmu(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 2, "mmu takes A;B");
  const Arg &A = in[0], &B = in[1];
  need(A.t == T_F && B.t == T_F && A.rank == 2 && B.rank == 2, "mmu: A and B must be float matrices");
  need(A.c == B.r, "mmu: length");
  int r = (int)A.r, k = (int)A.c, c = (int)B.c;
  double* C; CK(cudaMalloc(&C, (size_t)r * c * 8));
  const double one = 1.0, zero = 0.0;
  // q's rows are cuBLAS's columns: row-major C = A·B is column-major Cᵀ = Bᵀ·Aᵀ, the same bytes
  CB(cublasDgemm(cx.blas, CUBLAS_OP_N, CUBLAS_OP_N, c, r, k, &one, B.F(), c, A.F(), k, &zero, C, c));
  out.push_back(res_dev(T_F, 2, (uint32_t)r, (uint32_t)c, C, cx.stream)); cudaFree(C);
}

// zero row-major entries above the diagonal: column-major below it, which potrf left as the input
__global__ static void zero_upper(double* S, int k, int nb) {
  int b = blockIdx.x, i = threadIdx.y, j = threadIdx.x;
  if (b < nb && i < k && j < k && j > i) S[(size_t)b * k * k + (size_t)i * k + j] = 0.0;
}

__global__ static void zero_upper_big(double* L, int k) {   // row i, columns from blockIdx.y
  int i = blockIdx.x, j = threadIdx.x + blockIdx.y * blockDim.x;
  if (i < k && j < k && j > i) L[(size_t)i * k + j] = 0.0;
}

void op_chol(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 2 && in[1].rank == 0 && in[1].t == -T_J, "chol takes S;k");
  const Arg& S = in[0]; long long k = in[1].v.j;
  need(S.t == T_F && S.rank >= 1 && k > 0 && k <= 16384, "chol: S float, 0 < k <= 16384");
  size_t n = S.count(); need(n % (size_t)(k * k) == 0, "chol: length is not a multiple of k*k");
  int nb = (int)(n / (size_t)(k * k));
  need(nb == 1 || k <= 32, "chol: a stack of matrices needs k <= 32; one matrix may be up to 16384");
  if (nb == 1 && k > 32) {                         // one big matrix: cuSOLVER's blocked potrf, not the batched kernel
    double* L; int* info; CK(cudaMalloc(&L, n * 8)); CK(cudaMalloc(&info, 4));
    CK(cudaMemcpyAsync(L, S.dev, n * 8, cudaMemcpyDeviceToDevice, cx.stream));
    int lw; CS(cusolverDnDpotrf_bufferSize(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, L, (int)k, &lw));
    double* wk; CK(cudaMalloc(&wk, (size_t)lw * 8));
    CS(cusolverDnDpotrf(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, L, (int)k, wk, lw, info));
    zero_upper_big<<<dim3((unsigned)k, (unsigned)((k + 255) / 256)), 256, 0, cx.stream>>>(L, (int)k);
    CK(cudaGetLastError());
    int h; CK(cudaMemcpyAsync(&h, info, 4, cudaMemcpyDeviceToHost, cx.stream)); CK(cudaStreamSynchronize(cx.stream));
    cudaFree(wk); cudaFree(info);
    if (h) { cudaFree(L); throw OpError("the matrix is not positive definite"); }
    out.push_back(res_dev(T_F, 1, (uint32_t)n, 0, L, cx.stream)); cudaFree(L); return;
  }
  double* L; CK(cudaMalloc(&L, n * 8));
  CK(cudaMemcpyAsync(L, S.dev, n * 8, cudaMemcpyDeviceToDevice, cx.stream));
  std::vector<double*> ptrs(nb); for (int b = 0; b < nb; b++) ptrs[b] = L + (size_t)b * k * k;
  double** dp; int* info; CK(cudaMalloc(&dp, nb * sizeof(double*))); CK(cudaMalloc(&info, nb * sizeof(int)));
  CK(cudaMemcpyAsync(dp, ptrs.data(), nb * sizeof(double*), cudaMemcpyHostToDevice, cx.stream));
  // symmetric, so row-major is column-major; UPPER in column-major is row-major lower: A = Uᵀ U = L Lᵀ
  CS(cusolverDnDpotrfBatched(cx.solver, CUBLAS_FILL_MODE_UPPER, (int)k, dp, (int)k, info, nb));
  zero_upper<<<nb, dim3((unsigned)k, (unsigned)k), 0, cx.stream>>>(L, (int)k, nb);
  CK(cudaGetLastError());
  std::vector<int> hinfo(nb);
  CK(cudaMemcpyAsync(hinfo.data(), info, nb * sizeof(int), cudaMemcpyDeviceToHost, cx.stream));
  CK(cudaStreamSynchronize(cx.stream));
  cudaFree(dp); cudaFree(info);
  for (int b = 0; b < nb; b++) if (hinfo[b]) { cudaFree(L); throw OpError("matrix " + std::to_string(b) + " is not positive definite"); }
  out.push_back(res_dev(T_F, 1, (uint32_t)n, 0, L, cx.stream)); cudaFree(L);
}

// prec 32 | 64: the working precision of path.lives, var.mc, xva.prof and pre.cost from now on. The answer is the old one.
// 64 is the reference, checked against q to twelve digits; 32 is stage two of Lab F1, the same kernels in floats.
void op_prec(Ctx& cx, std::vector<Arg>& in, std::vector<Res>& out) {
  need(in.size() == 1 && in[0].rank == 0, "prec takes one atom, 32 or 64");
  long long p = in[0].t == -T_F ? (long long)in[0].v.f : in[0].v.j;
  need(p == 32 || p == 64, "prec: 32 or 64");
  out.push_back(res_atom_j(cx.prec)); cx.prec = (int)p;
}
