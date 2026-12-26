/* test/wire.c — the building-block labs K1–K4 without q: a C client that speaks cu.c's wire to cudad
   and checks every answer against a plain CPU computation. Runs on the pod beside the daemon, or anywhere
   the tunnel reaches.   cc -O2 -o test/wire test/wire.c -lm && ./test/wire 127.0.0.1 7070 */
#include <math.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#pragma pack(push, 1)
typedef struct { int8_t t, handle, rank, pad; uint32_t r, c; } desc_t;
#pragma pack(pop)
static int F;
static void die(const char *m) { fprintf(stderr, "wire: %s\n", m); exit(1); }
static void wr(const void *b, size_t n) { const char *p = b; while (n) { ssize_t k = write(F, p, n); if (k <= 0) die("send"); p += k; n -= k; } }
static void rd(void *b, size_t n) { char *p = b; while (n) { ssize_t k = read(F, p, n); if (k <= 0) die("recv"); p += k; n -= k; } }
static double now(void) { struct timeval t; gettimeofday(&t, 0); return t.tv_sec + t.tv_usec * 1e-6; }

/* request builders */
static void req(uint32_t op, uint32_t n) { uint32_t h[2] = { op, n }; wr(h, 8); }
static void arg_vec(int8_t t, const void *p, uint32_t n, size_t sz) { desc_t d = { t, 0, 1, 0, n, 0 }; wr(&d, sizeof d); wr(p, n * sz); }
static void arg_mat(const double *p, uint32_t r, uint32_t c) { desc_t d = { 9, 0, 2, 0, r, c }; wr(&d, sizeof d); wr(p, (size_t)r * c * 8); }
static void arg_j(long long j) { desc_t d = { -7, 0, 0, 0, 0, 0 }; wr(&d, sizeof d); wr(&j, 8); }
static void arg_h(uint32_t id, uint32_t n, int8_t t) { desc_t d = { t, 1, 0, 0, id, n }; wr(&d, sizeof d); }

/* reply: returns number of results; fills the first result's descriptor and bytes (caller frees) */
static uint32_t reply(desc_t *d0, void **b0) {
  int32_t st; uint32_t n; rd(&st, 4); rd(&n, 4);
  if (st) { char m[512]; uint32_t k = n < 511 ? n : 511; rd(m, k); m[k] = 0; fprintf(stderr, "  daemon error: %s\n", m); return 0xffffffff; }
  for (uint32_t i = 0; i < n; i++) {
    desc_t d; rd(&d, sizeof d); size_t bytes = 0;
    if (!d.handle) bytes = d.t == 11 ? d.c : d.rank == 0 ? 8 : (size_t)(d.rank == 1 ? d.r : (size_t)d.r * d.c) * ((d.t == 9 || d.t == 7) ? 8 : 4);
    void *b = bytes ? malloc(bytes) : 0; if (bytes) rd(b, bytes);
    if (i == 0) { *d0 = d; *b0 = b; } else free(b);
  }
  return n;
}

static double urand(void) { return (rand() + 0.5) / ((double)RAND_MAX + 1); }
static int fails = 0;
static void check(const char *what, int ok) { printf("  %-58s %s\n", what, ok ? "ok" : "FAIL"); if (!ok) fails++; }

int main(int argc, char **argv) {
  const char *host = argc > 1 ? argv[1] : "127.0.0.1", *port = argc > 2 ? argv[2] : "7070";
  struct addrinfo h = {0}, *a; h.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host, port, &h, &a)) die("resolve");
  F = socket(a->ai_family, a->ai_socktype, a->ai_protocol); if (connect(F, a->ai_addr, a->ai_addrlen)) die("connect");
  int one = 1; setsockopt(F, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  desc_t d; void *b; srand(42);

  /* op indices from op 0, by name */
  req(0, 0); reply(&d, &b); char *names = b; int ix[16]; const char *want[] = { "ops", "put", "get", "free", "normals", "mmu", "chol" };
  printf("ops:"); { char *p = names; for (uint32_t i = 0; i < d.r; i++) { printf(" %s", p);
      for (int w = 0; w < 7; w++) if (!strcmp(p, want[w])) ix[w] = i; p += strlen(p) + 1; } } printf("\n"); free(b);
  enum { OPS, PUT, GET, FREE, NORM, MMU, CHOL };

  printf("K1  put, get, nothing\n");
  { uint32_t n = 1000000; double *x = malloc(n * 8); for (uint32_t i = 0; i < n; i++) x[i] = urand();
    req(ix[PUT], 1); arg_vec(9, x, n, 8); reply(&d, &b); uint32_t id = d.r; check("put 1e6 floats returns a handle", d.handle && d.c == n);
    req(ix[GET], 1); arg_h(id, n, 9); reply(&d, &b); check("get returns the same bytes", d.r == n && !memcmp(b, x, n * 8)); free(b);
    req(ix[FREE], 1); arg_h(id, n, 9); check("free", reply(&d, &b) == 0);
    req(ix[GET], 1); arg_h(id, n, 9); check("get after free is an error", reply(&d, &b) == 0xffffffff);
    long long *j = malloc(1000 * 8); int *ii = malloc(1000 * 4); for (int k = 0; k < 1000; k++) { j[k] = k * 7 - 3; ii[k] = -k; }
    req(ix[PUT], 1); arg_vec(7, j, 1000, 8); reply(&d, &b); id = d.r; req(ix[GET], 1); arg_h(id, 1000, 7); reply(&d, &b);
    check("long vector round trip", !memcmp(b, j, 8000)); free(b); req(ix[FREE], 1); arg_h(id, 1000, 7); reply(&d, &b);
    req(ix[PUT], 1); arg_vec(6, ii, 1000, 4); reply(&d, &b); id = d.r; req(ix[GET], 1); arg_h(id, 1000, 6); reply(&d, &b);
    check("int vector round trip", !memcmp(b, ii, 4000)); free(b); req(ix[FREE], 1); arg_h(id, 1000, 6); reply(&d, &b);
    req(ix[PUT], 1); arg_mat(x, 300, 500); reply(&d, &b); id = d.r; req(ix[GET], 1); arg_h(id, 150000, 9); reply(&d, &b);
    check("300 x 500 matrix round trip, shape kept", d.rank == 2 && d.r == 300 && d.c == 500 && !memcmp(b, x, 150000 * 8)); free(b);
    req(ix[FREE], 1); arg_h(id, 150000, 9); reply(&d, &b);
    double t0 = now(); for (int k = 0; k < 2000; k++) { req(ix[OPS], 0); reply(&d, &b); free(b); }
    printf("  empty call (ops), mean of 2,000 on loopback: %.1f us\n", (now() - t0) / 2000 * 1e6);
    t0 = now(); req(ix[PUT], 1); arg_vec(9, x, n, 8); reply(&d, &b); id = d.r; double tp = now() - t0;
    t0 = now(); req(ix[GET], 1); arg_h(id, n, 9); reply(&d, &b); free(b); double tg = now() - t0; req(ix[FREE], 1); arg_h(id, n, 9); reply(&d, &b);
    printf("  put / get of 8 MB on loopback: %.2f / %.2f ms\n", tp * 1e3, tg * 1e3);
    free(x); free(j); free(ii); }

  printf("K2  Philox normals\n");
  { long long n = 10000000; req(ix[NORM], 2); arg_j(42); arg_j(n); double t0 = now(); reply(&d, &b); double t = now() - t0;
    double *z = b, m = 0, v = 0, s3 = 0, s4 = 0, c1 = 0;
    for (long long i = 0; i < n; i++) m += z[i]; m /= n;
    for (long long i = 0; i < n; i++) { double e = z[i] - m, e2 = e * e; v += e2; s3 += e2 * e; s4 += e2 * e2; } v /= n; s3 /= n; s4 /= n;
    for (long long i = 0; i + 1 < n; i++) c1 += (z[i] - m) * (z[i + 1] - m); c1 /= (n - 1) * v;
    double sk = s3 / pow(v, 1.5), ku = s4 / (v * v) - 3;
    printf("  1e7 draws in %.0f ms: mean %.5f var %.5f skew %.5f exkurt %.5f lag1 %.5f\n", t * 1e3, m, v, sk, ku, c1);
    double se = 1 / sqrt((double)n);
    check("mean, var, skew, exkurt, lag-1 within 3 standard errors",
      fabs(m) < 3 * se && fabs(v - 1) < 3 * sqrt(2.0) * se && fabs(sk) < 3 * sqrt(6.0) * se && fabs(ku) < 3 * sqrt(24.0) * se && fabs(c1) < 3 * se);
    req(ix[NORM], 2); arg_j(42); arg_j(1000); void *b2; desc_t d2; reply(&d2, &b2);
    check("same seed, same first 1,000 draws", !memcmp(b2, z, 8000)); free(b2);
    req(ix[NORM], 2); arg_j(43); arg_j(1000); reply(&d2, &b2); check("another seed, other draws", memcmp(b2, z, 8000)); free(b2);
    free(z); }

  printf("K3  mmu\n");
  { int sizes[] = { 8, 500, 1000 };
    for (int s = 0; s < 3; s++) { int N = sizes[s]; double *A = malloc((size_t)N * N * 8), *B = malloc((size_t)N * N * 8), *C = calloc((size_t)N * N, 8);
      for (long i = 0; i < (long)N * N; i++) { A[i] = urand(); B[i] = urand(); }
      for (int i = 0; i < N; i++) for (int k = 0; k < N; k++) { double aik = A[(long)i * N + k]; for (int j = 0; j < N; j++) C[(long)i * N + j] += aik * B[(long)k * N + j]; }
      double t0 = now(); req(ix[MMU], 2); arg_mat(A, N, N); arg_mat(B, N, N); reply(&d, &b); double t = now() - t0;
      double *G = b, mr = 0; for (long i = 0; i < (long)N * N; i++) { double r = fabs(G[i] - C[i]) / fabs(C[i]); if (r > mr) mr = r; }
      char w[80]; snprintf(w, 80, "%d x %d: largest relative difference %.1e (call %.1f ms)", N, N, mr, t * 1e3); check(w, d.r == (uint32_t)N && mr < 1e-12);
      if (N == 500) { req(ix[PUT], 1); arg_mat(A, N, N); desc_t dh; void *bh; reply(&dh, &bh); uint32_t id = dh.r;
        req(ix[MMU], 2); arg_h(id, N * N, 9); arg_mat(B, N, N); void *b3; desc_t d3; reply(&d3, &b3);
        check("500 x 500 with A as a handle: the same bytes", !memcmp(b3, G, (size_t)N * N * 8)); free(b3); req(ix[FREE], 1); arg_h(id, N * N, 9); reply(&dh, &bh); }
      { double R[6] = { 1, 2, 3, 4, 5, 6 }, S[6] = { 7, 8, 9, 10, 11, 12 }; if (N == 8) { req(ix[MMU], 2); arg_mat(R, 2, 3); arg_mat(S, 3, 2); void *b4; desc_t d4; reply(&d4, &b4);
          double *g = b4; check("2x3 . 3x2 = (58 64;139 154): rows, not columns", d4.r == 2 && d4.c == 2 && g[0] == 58 && g[1] == 64 && g[2] == 139 && g[3] == 154); free(b4); } }
      free(A); free(B); free(C); free(G); } }

  printf("K4  batched Cholesky\n");
  { int K = 8, NB = 751; double *S = malloc((size_t)NB * K * K * 8), *L = calloc((size_t)NB * K * K, 8);
    for (int b0 = 0; b0 < NB; b0++) { double M[64]; for (int i = 0; i < 64; i++) M[i] = urand();
      double *s = S + (size_t)b0 * 64; for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) { double acc = i == j; for (int k = 0; k < K; k++) acc += M[i * K + k] * M[j * K + k]; s[i * K + j] = acc; } }
    for (int b0 = 0; b0 < NB; b0++) { double *A = S + (size_t)b0 * 64, *l = L + (size_t)b0 * 64;   /* .var.chol, in C: peel row by row */
      for (int i = 0; i < K; i++) for (int j = 0; j <= i; j++) { double s = A[i * K + j]; for (int k = 0; k < j; k++) s -= l[i * K + k] * l[j * K + k]; l[i * K + j] = i == j ? sqrt(s) : s / l[j * K + j]; } }
    double t0 = now(); req(ix[CHOL], 2); arg_vec(9, S, NB * K * K, 8); arg_j(K); reply(&d, &b); double t = now() - t0;
    double *G = b, mx = 0; for (long i = 0; i < (long)NB * K * K; i++) { double e = fabs(G[i] - L[i]); if (e > mx) mx = e; }
    char w[90]; snprintf(w, 90, "751 factors of 8 x 8: largest difference %.1e (call %.1f ms)", mx, t * 1e3); check(w, mx < 1e-12); free(G);
    S[5 * 64] = -1; req(ix[CHOL], 2); arg_vec(9, S, NB * K * K, 8); arg_j(K); check("a matrix that is not positive definite is named", reply(&d, &b) == 0xffffffff);
    free(S); free(L); }

  printf("%s\n", fails ? "SOME CHECKS FAILED" : "all checks passed");
  return fails != 0;
}
