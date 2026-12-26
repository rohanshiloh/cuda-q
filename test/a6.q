/ test/a6.q — Lab A6: the live filter under load. Many symbols, several prints each a batch, q against the GPU.
/ On the Mac (KDB-X, the GPU over the tunnel), with Chapter Six loaded so q is timed too:
/   cd ~/Code/mcmc-particle && q pf.q -s 4      then  \l models.q   \cd ../cuda-q   \l test/a6.q
/ On the pod (peachq beside the GPU), the GPU alone:   cd /workspace/cuda-q && /workspace/peachq/q test/a6.q
\l cu.q
\l gs.q
c:.cu.open[`127.0.0.1;7070]
N:1024; S:10 100 1000 4000; R:1 4                              / symbols a batch, prints a symbol a batch
ms:{[f;x] t:.z.p; f . x; 1e-6*`long$.z.p-t}
/ the GPU: one smc.batch a tickerplant batch, best of five after a warm one
gpu:{[c;s;r;k] .gs.init[c;s;N;7]; .gs.par[c;-1 .97 .15 .3,k]; ix:raze r#enlist til s;
  .gs.batch[c;ix;count[ix]#.1]; min {[c;ix;i] ms[.gs.batch;(c;ix;.1*count[ix]?1f)]}[c;ix] each til 5}
g:S cross R; k0:{[c;x] gpu[c;x 0;x 1;0]}[c] each g; k5:{[c;x] gpu[c;x 0;x 1;5]}[c] each g
G:([] S:g[;0]; r:g[;1]; prints:prd each g; gpu_k0:k0; gpu_k5:k5)
/ q: one .pf.step at N particles, on one thread and spread over peach, measured once and multiplied out
if[`pf in key `;
  st:.pf.start[.svb.m;-1 .97 .15;.1;.mc.nrm N];
  q1:ms[{[st;n] do[n;.pf.step[.svb.m;-1 .97 .15;st;.1;.1;.mc.nrm N;.5]]};(st;400)]%400;
  qp:ms[{[st;n] {[st;i] .pf.step[.svb.m;-1 .97 .15;st;.1;.1;.mc.nrm N;.5]}[st] peach til n};(st;4000)]%4000;
  G:update q_ms:prints*q1, peach_ms:prints*qp from G;
  -1 "q: one print ",string[q1]," ms on one thread, ",string[qp]," ms each under peach"];
show G
/ projection: each column a + b·prints, fitted by least squares; where the GPU line crosses q's, and what 100 ms holds
fit:{[x;y] b:(sum (x-avg x)*y-avg y)%sum (x-avg x)*x-avg x; (avg[y]-b*avg x;b)}
fk0:fit[`float$G`prints;G`gpu_k0]; fk5:fit[`float$G`prints;G`gpu_k5]
-1 "GPU k=0: ",string[fk0 0]," ms a call + ",string[1e3*fk0 1]," ms a thousand prints";
-1 "GPU k=5: ",string[fk5 0]," ms a call + ",string[1e3*fk5 1]," ms a thousand prints";
-1 "prints a 100 ms tick can hold, GPU k=0: ",string floor (100-fk0 0)%fk0 1;
if[`pf in key `;
  -1 "prints a 100 ms tick can hold, q one thread: ",string[floor 100%q1],", peach: ",string floor 100%qp;
  -1 "GPU k=0 beats one thread from ",string[ceiling (fk0 0)%q1-fk0 1]," prints a batch, peach from ",string ceiling (fk0 0)%qp-fk0 1];
