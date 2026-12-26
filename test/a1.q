/ test/a1.q — Lab A1: the GPU filter against Chapter Six's .pf.runz on identical randomness.
/ Run from ~/Code/cuda-q with the tunnel up:   q test/a1.q
system"cd ../mcmc-particle"; system"l pf.q"; system"l models.q"; system"cd ../cuda-q";
\l cu.q
\l gs.q
\P 0
T:250; N:1024; p:-1 .97 .15
y:.sim.sv[T;-1f;.97;.15]`y
Z:(T;N)#.mc.nrm T*N; U:T?1f
cpu:.pf.runz[.svb.m;p;y;Z;U]                              / T states (x;w;ll)
c:.cu.open[`127.0.0.1;7070]
.gs.init[c;1;N;0]; .gs.par[c;p,0.3 0]
g:raze {[c;y;z;u] .gs.stepz[c;enlist 0;enlist y;enlist z;enlist u]}[c]'[y;Z;U]
-1 "log-likelihood after ",string[T]," ticks, q:   ",string last cpu[;2];
-1 "log-likelihood after ",string[T]," ticks, GPU: ",string last g`ll;
-1 "largest difference in the running log-likelihood: ",string max abs cpu[;2]-g`ll;
cl:.gs.cloud[c;0]
-1 "largest difference in the final particles:        ",string max abs (last cpu)[0]-cl`X;
-1 "particles that differ by more than 1e-9:           ",string sum 1e-9<abs (last cpu)[0]-cl`X;
