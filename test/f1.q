/ test/f1.q — Lab F1: the same four kernels in floats. Run from ~/Code/cuda-q, tunnel up:  q test/f1.q -s 4
/ Stage one was the double labs (P1, V2, X1, T1): the card agreed with q to about twelve digits, which checks the code.
/ Stage two, here. Each op is switched to floats with .cu.prec and compared with its own double run two ways:
/   F1a  q's draws both ways, so rounding is the only difference: the largest gap, relative to the largest value
/   F1b  the card's own draws at full size: the float answer must lie within the Monte Carlo error, which the
/        spread of 8 double runs (seeds 100..107) measures; z is the gap over that error, |z| < 3 passes
/ and each op is timed in doubles and in floats (best of 3).
system"cd ../path-sequence-risk"; system"l path.q"; system"cd ../xva-ccr"; system"l xva.q"; system"cd ../var-agg"; system"l var.q"; system"cd ../cuda-q";
\l cu.q
\l gp.q
\l gv.q
\l gx.q
\l pre.q
\P 0
c:.cu.open[`127.0.0.1;7070]
.cu.prec[c;64];
rel:{[a;b] (max abs a-b)%max abs a}                            / largest gap, relative to the largest value
best:{[f;x] min {[f;x;i] first .gv.ms[f;x]}[f;x] each til 3}  / best of three, ms
at:{[c;p;f;x] .cu.prec[c;p]; r:f . x; .cu.prec[c;64]; r}       / f . x at precision p, back to 64 after
tm:{[c;p;f;x] .cu.prec[c;p]; r:best[f;x]; .cu.prec[c;64]; r}
zmax:{[D;F] s:dev each flip D; z:(F-first D)%s*sqrt 2; max abs z where s>0}   / D: 8 double runs (rows), F: the float run on the first seed;
                                                                / answers that never vary (whole days) are left out
seeds:100+til 8

-1 "F1a: q's draws both ways, double against float";
hx:.cu.put[c;.path.s]; ix:.path.sb[7;.path.n;.path.n;200;20]                    / 200 lives: 6 MB of indices up; 2,000 was 60 MB, too big for one send from macOS
a:at[c;64;.gp.lives;(c;hx;ix)]; b:at[c;32;.gp.lives;(c;hx;ix)]
-1 "  path.lives, 200 lives: relative gap md sh fw ",(" " sv string rel'[a`md`sh`fw;b`md`sh`fw]),"; days under water differing: ",string sum 0<>a[`du]-b`du;
mk:.gv.mkt 64; Z:.var.z[17;64*100000]
a:at[c;64;.gv.linz;(c;mk`m;mk`C;mk`w;Z)]; b:at[c;32;.gv.linz;(c;mk`m;mk`C;mk`w;Z)]
-1 "  var.mc, 64 factors, 100,000 draws: relative gap VaR ES mean ",(" " sv string rel'[value a;value b]);
M:count .xva.U; Z:.var.z[17;3*M*.xva.N]
a:at[c;64;.gx.profz;(c;Z)]; b:at[c;32;.gx.profz;(c;Z)]
-1 "  xva.prof, 2,000 paths: relative gap in EE by set ",(" " sv string {[a;b;ns] rel[raze a[ns;`EE];raze b[ns;`EE]]}[a;b] each .xva.NS),"; CVA ",(" " sv string rel'[.gx.cva a;.gx.cva b]);
P:.pre.P; K:300; f:.02 .05 .1 .2 .4; C:.pre.grid[P;K;f]; D:.pre.draw[K;10000]
a:at[c;64;.pre.gpuz;(c;P;C;D)]; b:at[c;32;.pre.gpuz;(c;P;C;D)]
-1 "  pre.cost, 25 configurations, 10,000 paths: largest gap in bps, mean ",string[max abs a[`mean]-b`mean],", 95% ",string max abs a[`q95]-b`q95;

-1 "F1b: the card's own draws, full size; ms in doubles and floats, and z for each answer";
r:();
/ path.lives: a million lives, the 16 summary numbers
f1:{[c;hx;s] raze value flip delete stat from .gp.sb[c;hx;s;1000000;.path.n;20]};
D:{[c;hx;s] at[c;64;f1;(c;hx;s)]}[c;hx] each seeds; F:at[c;32;f1;(c;hx;100)]
r,:enlist `op`size`ms64`ms32`maxz!(`path.lives;1000000;tm[c;64;f1;(c;hx;100)];tm[c;32;f1;(c;hx;100)];zmax[D;F])
/ var.mc: 64 factors and 512, a million draws
f2:{[c;mk;s] value .gv.lin[c;mk`m;mk`C;mk`w;1000000;s]};
D:{[c;mk;s] at[c;64;f2;(c;mk;s)]}[c;mk] each seeds; F:at[c;32;f2;(c;mk;100)]
r,:enlist `op`size`ms64`ms32`maxz!(`var.mc.k64;1000000;tm[c;64;f2;(c;mk;100)];tm[c;32;f2;(c;mk;100)];zmax[D;F])
mk5:.gv.mkt 512
r,:enlist `op`size`ms64`ms32`maxz!(`var.mc.k512;1000000;tm[c;64;f2;(c;mk5;100)];tm[c;32;f2;(c;mk5;100)];0n)
/ xva.prof: a million paths, CVA of each set and its peak PFE
f3:{[c;s] P:.gx.prof[c;1000000;s]; (.gx.cva P),max each P[.xva.NS;`PFE]};
D:{[c;s] at[c;64;f3;(c;s)]}[c] each seeds; F:at[c;32;f3;(c;100)]
r,:enlist `op`size`ms64`ms32`maxz!(`xva.prof;1000000;tm[c;64;f3;(c;100)];tm[c;32;f3;(c;100)];zmax[D;F])
/ pre.cost: 25 configurations, a million paths; mean and 95% of each
f4:{[c;P;C;K;s] G:.pre.gpu[c;P;C;K;1000000;s]; G[`mean],G`q95};
D:{[c;P;C;K;s] at[c;64;f4;(c;P;C;K;s)]}[c;P;C;K] each seeds; F:at[c;32;f4;(c;P;C;K;100)]
r,:enlist `op`size`ms64`ms32`maxz!(`pre.cost;1000000;tm[c;64;f4;(c;P;C;K;100)];tm[c;32;f4;(c;P;C;K;100)];zmax[D;F])
update speedup:ms64%ms32 from `r;
show r
-1 "var.mc at 512 factors has no z: 8 double runs of 4 GB each were not worth the minutes. Its VaR, double then float:";
show (at[c;64;.gv.lin;(c;mk5`m;mk5`C;mk5`w;1000000;100)]),'at[c;32;.gv.lin;(c;mk5`m;mk5`C;mk5`w;1000000;100)]
