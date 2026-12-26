/ test/a2.q — Labs A2, A3 and A4: the filter's resampling, its move, and warm MH against resample-move.
/ Run from ~/Code/cuda-q with the tunnel up:   q test/a2.q -s 4
system"cd ../mcmc-particle"; system"l pf.q"; system"l models.q"; system"cd ../cuda-q";
\l cu.q
\l gs.q
\P 0
c:.cu.open[`127.0.0.1;7070]
N:1024; p:-1 .97 .15
-1 "A2: twenty ticks with q's draws; each tick's ancestors against .pf.syst on the previous weights";
T:20; y:.sim.sv[T;-1f;.97;.15]`y; Z:(T;N)#.mc.nrm T*N; U:T?1f
.gs.init[c;1;N;0]; .gs.par[c;p,0.3 0]
.gs.stepz[c;enlist 0;enlist y 0;enlist Z 0;enlist U 0];
r:{[c;y;Z;U;t] w:(.gs.cloud[c;0])`W; x:(.gs.cloud[c;0])`X;
  .gs.stepz[c;enlist 0;enlist y t;enlist Z t;enlist U t]; g:.gs.cloud[c;0]; a:.pf.syst[w;U t];
  n:count each group a; e:N*w%sum w; k:key n;
  `same`counts`moved!(all a=g`A;all (n>=floor e k)&n<=ceiling e k;max abs (g`X)-p[0]+(p[1]*x[a]-p 0)+p[2]*Z t)}[c;y;Z;U] each 1+til T-1
show `ticks`ancestorsSame`countsFloorCeil`maxMoveError!(count r;all r`same;all r`counts;max r`moved)
-1 "A3: 64 replicate filters on one 250-tick path, k = 0 against k = 5, tau = 0.3";
T:250; y:.sim.sv[T;-1f;.97;.15]`y; S:64
run:{[c;S;y;k;tau] .gs.init[c;S;N;7]; .gs.par[c;p,tau,k]; {[c;S;y] .gs.step[c;til S;S#y]}[c;S] each y}
r0:run[c;S;y;0;.3]; r5:run[c;S;y;5;.3]
v0:r0[;`vol]; v5:r5[;`vol]
gap:abs[(avg each v5)-avg each v0]%sqrt ((var each v0)+var each v5)%S
-1 "largest gap in the filtered volatility, in standard errors over 250 ticks: ",string max gap;
-1 "ticks beyond 3 standard errors (expect about 0.7 of 250 by chance): ",string sum gap>3;
dp:{[c;S;y;k] .gs.init[c;1;N;7]; .gs.par[c;p,.3,k];
  {[c;y;d;t] .gs.step[c;enlist 0;enlist y t]; $[0=t mod 25;d,count distinct (.gs.cloud[c;0])`XM;d]}[c;y]/[();til count y]}
show `tick`k0`k5!(25*til 10;dp[c;1;y;0];dp[c;1;y;5])
-1 "acceptance at k = 1 for each tau (aim for about 0.44):";
show ([] tau:.05 .1 .2 .3 .5 1f; acc:{[c;S;y;tau] avg raze 1_(run[c;S;100#y;1;tau])[;`acc]}[c;S;y] each .05 .1 .2 .3 .5 1f)
-1 "A4: a jump of 2 in log-variance at tick 500; warm MH (N chains, k steps) against resample-move (N particles, k moves)";
T:650; e:.mc.nrm T; h:{[p;a;e] p[0]+(p[1]*a-p 0)+p[2]*e}[p]\[-1f;e]; h[500+til 150]+:2*.97 xexp til 150; y:exp[.5*h]*.mc.nrm T
a4:{[c;y;h;mode;k] .gs.init[c;1;N;11]; .gs.par[c;p,.3,k,mode,1]; r:raze {[c;y] .gs.step[c;enlist 0;enlist y]}[c] each y;
  sd:((r`q95)-r`q05)%3.29; j:500+til 100; ok:abs[(r`q50)-h]<sd;
  `ticks`cover!(first where ok j;avg (h j) within' flip (r[`q05] j;r[`q95] j))}[c;y;h]
w:a4[1] each 1 2 5 10; m:a4[0] each 1 2 5 10
show ([] k:1 2 5 10; warmTicks:w`ticks; rmTicks:m`ticks; warmCover:w`cover; rmCover:m`cover)
