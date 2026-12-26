/ test/k5.q — Lab K5: Cholesky and mmu at a desk's sizes, q against the card. Tunnel up:  q test/k5.q -s 4
system"cd ../cholesky"; system"l ch.q"; system"cd ../cuda-q";
\l cu.q
\l gv.q
\P 0
c:.cu.open[`127.0.0.1;7070]
srv:{[c] first .cu.call[c;`time;()]}                                  / the last request inside cudad: read, op, write, ms
spd:{[n] X:(n;n+16)#(n*n+16)?1f; (X mmu flip X)+n*.ch.eye n}          / a positive definite n x n
row:{[c;f;q;n;A;args] a:.gv.ms[q;enlist A];                          / q's time and answer
  u:.gv.ms[{[c;x] .cu.put[c;x]};(c;A)]; h:u 1;                        / the matrix goes up once, as a handle
  g:.gv.ms[f;(c;h),args]; s:srv c; .cu.free[c;h];                     / the call on the handle, and inside cudad
  `n`q_ms`up_ms`gpu_ms`kernel_ms`maxdiff!(n;a 0;u 0;g 0;s 1;max abs raze[a 1]-raze g 1)}
-1 "K5 Cholesky: the paper's .ch.chol against cuSOLVER's potrf, one matrix";
cg:{[c;h;n] n cut first .cu.call[c;`chol;(h;"j"$n)]}
show {[c;n] row[c;cg;.ch.chol;n;spd n;enlist n]}[c] each 64 256 1024 2048
-1 "K5 Cholesky, batched: 20,000 matrices of 8 x 8";
S:{spd 8} each til 20000
a:.gv.ms[{.ch.chol each x};enlist S]
u:.gv.ms[{[c;x] .cu.put[c;x]};(c;raze raze S)]; h:u 1
g:.gv.ms[{[c;h] 8 cut/: 64 cut first .cu.call[c;`chol;(h;8)]};(c;h)]; s:srv c; .cu.free[c;h];
show `q_ms`up_ms`gpu_ms`kernel_ms`maxdiff!(a 0;u 0;g 0;s 1;max abs (raze raze a 1)-raze raze g 1)
-1 "K5 mmu: q's mmu against cuBLAS dgemm, A and B up once as handles, C back";
mg:{[c;hA;hB] first .cu.call[c;`mmu;(hA;hB)]}
mm:{[c;n] A:(n;n)#(n*n)?1f; B:(n;n)#(n*n)?1f; a:.gv.ms[mmu;(A;B)];
  u:.gv.ms[{[c;A;B] (.cu.put[c;A];.cu.put[c;B])};(c;A;B)]; h:u 1;
  g:.gv.ms[mg;(c;h 0;h 1)]; s:srv c; .cu.free[c] each h;
  `n`q_ms`up_ms`gpu_ms`kernel_ms`relDiff!(n;a 0;u 0;g 0;s 1;(max abs raze[a 1]-raze g 1)%max abs raze a 1)}
show mm[c] each 256 512 1024
-1 "kernel_ms is the op inside cudad, its copy back to the host included; gpu_ms adds the trip home";
