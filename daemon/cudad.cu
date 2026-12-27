// daemon/cudad.cu — the server: an op table and a handle table, and nothing about markets.
// usage: cudad [host] [port]       defaults 127.0.0.1 7070; one connection at a time, in order.
#include "cudad.h"
#include <arpa/inet.h>
#include <cstdio>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>

static void op_ops(Ctx&, std::vector<Arg>&, std::vector<Res>&);
static void op_time(Ctx&, std::vector<Arg>&, std::vector<Res>&);
// Lab D1: the previous request's time inside cudad, in ms: reading its arguments (the upload, and H->D),
// running the op (the kernel, and D->H for results), writing the reply. time itself does not overwrite it.
static double LAST[3] = { 0, 0, 0 };

static Op OPS[] = {
  {"ops", op_ops}, {"put", op_put}, {"get", op_get}, {"free", op_free},        // the connector
  {"normals", op_normals}, {"mmu", op_mmu}, {"chol", op_chol},                 // the building blocks
  {"smc.init", smc_init}, {"smc.par", smc_par}, {"smc.tick", smc_tick}, {"smc.cloud", smc_cloud},   // I
  {"smc.batch", smc_batch},                                                   // I, live
  {"path.lives", path_lives},                                                 // IV
  {"var.mc", var_mc},                                                         // II
  {"xva.prof", xva_prof},                                                     // III
  {"pre.cost", pre_cost},                                                     // V
  {"time", op_time},                                                          // D1
  {"prec", op_prec},                                                          // F1
};
static const size_t NOPS = sizeof OPS / sizeof OPS[0];

static int wr(int f, const void* b, size_t n) { const char* p = (const char*)b;
  while (n) { ssize_t k = write(f, p, n); if (k <= 0) return -1; p += k; n -= (size_t)k; } return 0; }
static int rd(int f, void* b, size_t n) { char* p = (char*)b;
  while (n) { ssize_t k = read(f, p, n); if (k <= 0) return -1; p += k; n -= (size_t)k; } return 0; }

static void op_ops(Ctx&, std::vector<Arg>&, std::vector<Res>& out) {
  Res r; r.t = T_S; r.rank = 1; r.r = (uint32_t)NOPS;
  for (size_t i = 0; i < NOPS; i++) { const char* n = OPS[i].name; r.host.insert(r.host.end(), n, n + strlen(n) + 1); }
  r.c = (uint32_t)r.host.size(); out.push_back(std::move(r));
}

Res res_dev(int8_t t, int8_t rank, uint32_t r, uint32_t c, const void* dev, cudaStream_t s) {
  Res x; x.t = t; x.rank = rank; x.r = r; x.c = c;
  size_t n = (rank == 1 ? r : (size_t)r * c) * tsize(t); x.host.resize(n);
  if (n) { CK(cudaMemcpyAsync(x.host.data(), dev, n, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); }
  return x;
}
Res res_atom_j(long long j) { Res x; x.t = -T_J; x.rank = 0; x.host.resize(8); memcpy(x.host.data(), &j, 8); return x; }

// one argument in: atoms stay on the host, arrays go to the card, handles are looked up
static void read_arg(Ctx& cx, int fd, std::vector<Arg>& in) {
  Desc d; if (rd(fd, &d, sizeof d)) throw std::runtime_error("eof");
  Arg a; a.t = d.t; a.rank = d.rank; a.r = d.r; a.c = d.c;
  if (d.handle) {
    auto it = cx.handles.find(d.r); if (it == cx.handles.end()) { in.push_back(a); throw OpError("no such handle"); }
    a = it->second; a.owned = false; a.handle = true; in.push_back(a); return; }
  if (d.rank == 0) { if (rd(fd, &a.v, 8)) throw std::runtime_error("eof"); in.push_back(a); return; }
  size_t n = a.bytes(); std::vector<char> buf(n);
  if (n && rd(fd, buf.data(), n)) throw std::runtime_error("eof");
  if (n) { CK(cudaMalloc(&a.dev, n)); a.owned = true;
    CK(cudaMemcpyAsync(a.dev, buf.data(), n, cudaMemcpyHostToDevice, cx.stream)); CK(cudaStreamSynchronize(cx.stream)); }
  in.push_back(a);
}

// a reply is built in one buffer and sent with one write: one packet back, not one per field
static void put(std::vector<char>& b, const void* x, size_t n) { const char* p = (const char*)x; b.insert(b.end(), p, p + n); }
static void write_results(int fd, std::vector<Res>& out) {
  std::vector<char> b; int32_t st = 0; uint32_t n = (uint32_t)out.size(); put(b, &st, 4); put(b, &n, 4);
  for (auto& r : out) {
    Desc d{}; d.t = r.t; d.rank = r.rank;
    if (r.handle) { d.handle = 1; d.r = r.id; d.c = (uint32_t)r.count; put(b, &d, sizeof d); continue; }
    d.r = r.r; d.c = r.c; put(b, &d, sizeof d);
    if (!r.host.empty()) put(b, r.host.data(), r.host.size());
  }
  wr(fd, b.data(), b.size());
}
static void write_err(int fd, const std::string& m) {
  std::vector<char> b; int32_t st = 1; uint32_t n = (uint32_t)m.size(); put(b, &st, 4); put(b, &n, 4); put(b, m.data(), m.size());
  wr(fd, b.data(), b.size());
}

static void op_time(Ctx&, std::vector<Arg>&, std::vector<Res>& out) {
  Res r; r.t = T_F; r.rank = 1; r.r = 3; r.host.resize(24); memcpy(r.host.data(), LAST, 24); out.push_back(std::move(r));
}
static double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count(); }

static void serve(Ctx& cx, int fd) {
  uint32_t h[2];
  while (rd(fd, h, 8) == 0) {
    auto t0 = std::chrono::steady_clock::now(), t1 = t0, t2 = t0;
    std::vector<Arg> in; std::vector<Res> out; std::string err;
    try {
      for (uint32_t i = 0; i < h[1]; i++) {
        try { read_arg(cx, fd, in); }
        catch (OpError& e) { if (err.empty()) err = e.what(); }     // keep reading: the request must be drained
      }
      t1 = std::chrono::steady_clock::now();
      if (err.empty()) {
        if (h[0] >= NOPS) err = "no such op";
        else { try { OPS[h[0]].f(cx, in, out); } catch (OpError& e) { err = std::string(OPS[h[0]].name) + ": " + e.what(); } }
      }
    } catch (std::runtime_error&) { for (auto& a : in) if (a.owned) cudaFree(a.dev); return; }   // the client went away
    CK(cudaStreamSynchronize(cx.stream)); t2 = std::chrono::steady_clock::now();
    for (auto& a : in) if (a.owned) cudaFree(a.dev);                // handles stay
    if (err.empty()) write_results(fd, out); else write_err(fd, err);
    if (h[0] < NOPS && OPS[h[0]].f != op_time) { LAST[0] = ms(t0, t1); LAST[1] = ms(t1, t2); LAST[2] = ms(t2, std::chrono::steady_clock::now()); }
  }
}

int main(int argc, char** argv) {
  const char* host = argc > 1 ? argv[1] : "127.0.0.1"; int port = argc > 2 ? atoi(argv[2]) : 7070;
  Ctx cx;
  CK(cudaStreamCreate(&cx.stream));
  CB(cublasCreate(&cx.blas)); CB(cublasSetStream(cx.blas, cx.stream));
  CS(cusolverDnCreate(&cx.solver)); CS(cusolverDnSetStream(cx.solver, cx.stream));
  CR(curandCreateGenerator(&cx.rng, CURAND_RNG_PSEUDO_PHILOX4_32_10)); CR(curandSetStream(cx.rng, cx.stream));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); inet_pton(AF_INET, host, &a.sin_addr);
  if (bind(s, (sockaddr*)&a, sizeof a) || listen(s, 4)) { perror("cudad: bind"); return 1; }
  fprintf(stderr, "cudad: %s, %zu ops, listening on %s:%d\n", p.name, NOPS, host, port);
  for (;;) {
    int fd = accept(s, nullptr, nullptr); if (fd < 0) continue;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    fprintf(stderr, "cudad: client connected\n");
    serve(cx, fd); close(fd);
    fprintf(stderr, "cudad: client gone, %zu handles alive\n", cx.handles.size());
  }
}
