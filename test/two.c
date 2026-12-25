/* test/two.c — the smallest 2: library: does peachq load a k.h shared object? */
#include "k.h"
K add1(K x) { if (x->t != -KJ) return krr("type"); return kj(x->j + 1); }
K sumf(K x) { if (x->t != KF) return krr("type"); double s = 0; for (J i = 0; i < x->n; i++) s += kF(x)[i]; return kf(s); }
