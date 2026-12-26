/* c/cu.c — the client q loads with 2:. K objects in and out of a socket; no CUDA here, so it
   builds on a Mac (Apple clang) or Linux (gcc) against KX's k.h, and loads in KDB-X or peachq.

   Wire, both directions, little-endian:
     request  u32 op, u32 nargs, then nargs × (desc, bytes)
     reply    i32 status, u32 n; status 0: n × (desc, bytes); status ≠ 0: n bytes of message
     desc     i8 t (q type), i8 handle, i8 rank (0 atom, 1 vector, 2 matrix), i8 pad, u32 r, u32 c
              handle: r = id, c = element count, no bytes follow
              rank 0: 8 bytes · rank 1: r × size(t) · rank 2: r × c × size(t), rows in order
              t = 11 (symbols, replies only): c bytes of NUL-terminated names
   A handle in q is the general list (`cuh;id;count;type). */
#include "k.h"
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

typedef struct { int8_t t, handle, rank, pad; uint32_t r, c; } desc_t;

static int wr(int f, const void *b, size_t n) { const char *p = b;
  while (n) { ssize_t k = write(f, p, n); if (k <= 0) return -1; p += k; n -= (size_t)k; } return 0; }
static int rd(int f, void *b, size_t n) { char *p = b;
  while (n) { ssize_t k = read(f, p, n); if (k <= 0) return -1; p += k; n -= (size_t)k; } return 0; }
/* a request is built here and sent with one write: one packet out, not one per field */
typedef struct { char *p; size_t n, cap; } buf_t;
static int bw(buf_t *b, const void *x, size_t n) {
  if (b->n + n > b->cap) { size_t c = b->cap ? b->cap : 4096; while (c < b->n + n) c *= 2;
    char *q = realloc(b->p, c); if (!q) return -1; b->p = q; b->cap = c; }
  memcpy(b->p + b->n, x, n); b->n += n; return 0;
}
static size_t sz(int t) { switch (t) { case KF: case KJ: return 8; case KI: case KE: return 4; default: return 0; } }

static int ishandle(K x) {
  return x->t == 0 && x->n == 4 && kK(x)[0]->t == -KS && !strcmp(kK(x)[0]->s, "cuh");
}

/* one argument out: 0 ok, -1 socket error, -2 type the wire does not carry */
static int put1(buf_t *f, K x) {
  desc_t d; memset(&d, 0, sizeof d);
  if (ishandle(x)) { d.handle = 1; d.t = (int8_t)kK(x)[3]->h; d.r = (uint32_t)kK(x)[1]->j; d.c = (uint32_t)kK(x)[2]->j;
    return bw(f, &d, sizeof d); }
  if (x->t == -KJ || x->t == -KF) { d.t = x->t; d.rank = 0;
    return (bw(f, &d, sizeof d) || bw(f, x->t == -KJ ? (void *)&x->j : (void *)&x->f, 8)) ? -1 : 0; }
  if (x->t == -KI) { J j = x->i; d.t = -KJ; return (bw(f, &d, sizeof d) || bw(f, &j, 8)) ? -1 : 0; }
  if (sz(x->t)) { d.t = x->t; d.rank = 1; d.r = (uint32_t)x->n;
    return (bw(f, &d, sizeof d) || bw(f, kG(x), (size_t)x->n * sz(x->t))) ? -1 : 0; }
  if (x->t == 0 && x->n && sz(kK(x)[0]->t)) {                 /* a matrix: rows of one type, equal length */
    int t = kK(x)[0]->t; J c = kK(x)[0]->n;
    for (J i = 0; i < x->n; i++) if (kK(x)[i]->t != t || kK(x)[i]->n != c) return -2;
    d.t = (int8_t)t; d.rank = 2; d.r = (uint32_t)x->n; d.c = (uint32_t)c;
    if (bw(f, &d, sizeof d)) return -1;
    for (J i = 0; i < x->n; i++) if (bw(f, kG(kK(x)[i]), (size_t)c * sz(t))) return -1;
    return 0; }
  return -2;
}

/* one result in, or 0 on a socket error */
static K get1(int f) {
  desc_t d; if (rd(f, &d, sizeof d)) return 0;
  if (d.handle) {
    K h = ktn(0, 4); kK(h)[0] = ks("cuh"); kK(h)[1] = kj(d.r); kK(h)[2] = kj(d.c); kK(h)[3] = kh(d.t);
    return h; }
  if (d.t == KS) {                                            /* names, NUL-terminated, c bytes in all */
    char buf[65536]; if (d.c > sizeof buf || rd(f, buf, d.c)) return 0;
    K s = ktn(KS, d.r); char *p = buf;
    for (uint32_t i = 0; i < d.r; i++) { kS(s)[i] = ss(p); p += strlen(p) + 1; }
    return s; }
  if (d.rank == 0) { J v; if (rd(f, &v, 8)) return 0;
    if (d.t == -KF) { F g; memcpy(&g, &v, 8); return kf(g); } return kj(v); }
  if (d.rank == 1) { K x = ktn(d.t, d.r); if (d.r && rd(f, kG(x), (size_t)d.r * sz(d.t))) { r0(x); return 0; } return x; }
  K m = ktn(0, d.r);
  for (uint32_t i = 0; i < d.r; i++) kK(m)[i] = ktn(d.t, d.c);
  for (uint32_t i = 0; i < d.r; i++) if (d.c && rd(f, kG(kK(m)[i]), (size_t)d.c * sz(d.t))) { r0(m); return 0; }
  return m;
}

/* can put1 send it? checked for every argument before the first byte goes, so a bad type never leaves
   the socket half-way through a request */
static int ok1(K x) {
  if (ishandle(x) || x->t == -KJ || x->t == -KF || x->t == -KI || sz(x->t)) return 1;
  if (x->t == 0 && x->n && sz(kK(x)[0]->t)) { int t = kK(x)[0]->t; J c = kK(x)[0]->n;
    for (J i = 0; i < x->n; i++) if (kK(x)[i]->t != t || kK(x)[i]->n != c) return 0;
    return 1; }
  return 0;
}

K cu_open(K host, K port) {
  if (host->t != -KS || (port->t != -KJ && port->t != -KI)) return krr("type");
  char ps[24]; snprintf(ps, sizeof ps, "%lld", port->t == -KJ ? (long long)port->j : (long long)port->i);
  struct addrinfo h, *a; memset(&h, 0, sizeof h); h.ai_family = AF_UNSPEC; h.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host->s, ps, &h, &a)) return krr("cu: resolve");
  int f = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
  if (f < 0 || connect(f, a->ai_addr, a->ai_addrlen)) { freeaddrinfo(a); if (f >= 0) close(f); return krr("cu: connect"); }
  freeaddrinfo(a);
  int one = 1; setsockopt(f, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);   /* small writes, no waiting */
  return ki(f);
}

K cu_close(K c) { if (c->t != -KI) return krr("type"); close(c->i); return (K)0; }

K cu_call(K c, K op, K args) {
  if (c->t != -KI || (op->t != -KJ && op->t != -KI)) return krr("type");
  int f = c->i;
  uint32_t nargs = args->t == 0 ? (uint32_t)args->n : args->t > 0 ? (uint32_t)args->n : 1;
  if (args->t == 0) for (uint32_t i = 0; i < nargs; i++) if (!ok1(kK(args)[i])) return krr("cu: arg type");
  if (args->t > 0 && args->t != KJ && args->t != KF && args->t != KI) return krr("cu: arg type");
  if (args->t < 0 && !ok1(args)) return krr("cu: arg type");
  uint32_t h[2] = { (uint32_t)(op->t == -KJ ? op->j : op->i), nargs };
  buf_t B = { 0, 0, 0 };
  if (bw(&B, h, sizeof h)) return krr("cu: memory");
  for (uint32_t i = 0; i < nargs; i++) {
    K x; int own = 0;
    if (args->t == 0) x = kK(args)[i];
    else if (args->t == KJ) { x = kj(kJ(args)[i]); own = 1; }        /* a simple list: each item an atom */
    else if (args->t == KF) { x = kf(kF(args)[i]); own = 1; }
    else if (args->t == KI) { x = kj(kI(args)[i]); own = 1; }
    else x = args;
    int e = put1(&B, x); if (own) r0(x);
    if (e) { free(B.p); return krr("cu: memory"); }
  }
  int e = wr(f, B.p, B.n); free(B.p);
  if (e) return orr("cu: send");
  int32_t st; uint32_t n;
  if (rd(f, &st, 4) || rd(f, &n, 4)) return orr("cu: recv");
  if (st) { static char m[512]; uint32_t k = n < 511 ? n : 511; if (rd(f, m, k)) return orr("cu: recv");
    for (uint32_t j = k; j < n; j++) { char z; if (rd(f, &z, 1)) break; }
    m[k] = 0; return krr(m); }
  K r = ktn(0, 0);
  for (uint32_t i = 0; i < n; i++) { K x = get1(f); if (!x) { r0(r); return orr("cu: recv"); } jk(&r, x); }
  return r;
}
