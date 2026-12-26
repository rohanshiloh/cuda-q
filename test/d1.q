/ test/d1.q — Lab D1: where a call's time goes, and where the GPU starts to beat q. Tunnel up:  q test/d1.q -s 4
system"cd ../mcmc-particle"; system"l pf.q"; system"l models.q"; system"cd ../cuda-q";
\l cu.q
\l gs.q
\l gv.q
\P 0
c:.cu.open[`127.0.0.1;7070]
p:-1 .97 .15
srv:{[c] first .cu.call[c;`time;()]}                         / the last request inside cudad: read, op, write, ms
-1 "D1: one filter round at S = 500, N = 1,024, twenty times";
.gs.init[c;500;1024;7]; .gs.par[c;p,.3 0]; .gs.step[c;til 500;500#.1];
R:{[c;i] a:.gv.ms[.gs.step;(c;til 500;.1*500?1f)]; (`float$a 0),srv c}[c] each til 20
e:(`float$first .gv.ms[{[c;n] do[n;.cu.call[c;`ops;()]]};(c;100)])%100
b:avg R
show `roundTrip`emptyRequest`readArgs`op`writeReply`clientAndTunnel!b[0],e,b[1 2 3],b[0]-e+sum b 1 2 3
-1 "D1 sweep: ms a round on the GPU, and q's one-thread and peach time for the same S symbols";
qstep:{[N] z:N?1f; s:.pf.start[.svb.m;p;.1;.mc.nrm N]; (first .gv.ms[{[s;N;n] do[n;.pf.step[.svb.m;p;s;.1;.1;.mc.nrm N;.5]]};(s;N;200)])%200}
qpe:{[N] s:.pf.start[.svb.m;p;.1;.mc.nrm N]; first .gv.ms[{[s;N;S] {[s;N;i] .pf.step[.svb.m;p;s;.1;.1;.mc.nrm N;.5]} [s;N] peach til S};(s;N;2000)]}
gpu:{[c;S;N] .gs.init[c;S;N;7]; .gs.par[c;p,.3 0]; .gs.step[c;til S;S#.1];
  (`float$first .gv.ms[{[c;S;n] do[n;.gs.step[c;til S;.1*S?1f]]};(c;S;10)])%10}
sw:raze {[c;N] q1:qstep N; qp:qpe N; {[c;N;q1;qp;S] `N`S`gpu_ms`q_ms`peach_ms!(N;S;gpu[c;S;N];q1*S;qp*S%2000)}[c;N;q1;qp] each 1 10 100 500 2000}[c] each 128 256 512 1024
show sw
-1 "crossover: the smallest S where the GPU round beats q";
show select firstVsOne:first S where gpu_ms<q_ms, firstVsPeach:first S where gpu_ms<peach_ms by N from sw
