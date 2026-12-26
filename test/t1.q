/ test/t1.q — Labs T1 and T2: pre-trade cost forecasts on the GPU. Tunnel up:  q test/t1.q -s 4
\l cu.q
\l pre.q
\l gv.q
\P 0
c:.cu.open[`127.0.0.1;7070]
P:.pre.P; K:300; f:.02 .05 .1 .2 .4; C:.pre.grid[P;K;f]; L:.pre.label f
-1 "T1: 25 configurations, 500 paths of 300 ticks, q's draws both ways";
D:.pre.draw[K;500]
q:.pre.q1[P;C;D]; g:.pre.gpuz[c;P;C;D]
show max each abs (flip q)-flip g
-1 "T2: q on 10,000 paths, one thread and peach; the GPU on 10,000, 100,000 and 1,000,000 (ms)";
D:.pre.draw[K;10000]
a:.gv.ms[.pre.q1;(P;C;D)]; b:.gv.ms[.pre.qp;(P;C;D)]
-1 "q one thread: ",string[a 0],"   peach: ",string b 0;
{[c;P;C;K;N] -1 "GPU, ",string[N]," paths: ",string first .gv.ms[.pre.gpu;(c;P;C;K;N;42)]}[c;P;C;K] each 10000 100000 1000000;
G:.pre.gpu[c;P;C;K;1000000;42]
show L,'G
-1 "the paper's square-root law fitted to the simulated VWAP costs:";
v:select from (L,'G) where algo=`VWAP; Q:f*sum P[`v0]*.pre.u[P;K]; s:.pre.sqrtfit[P;Q;v`mean]
show `C`fit!(s`C;([] pctTape:v`pctTape; simulated:v`mean; sqrtLaw:s`pred))
-1 "q's 10,000-path means against the GPU's million (bps), the Monte Carlo check:";
show ([] algo:L`algo; pctTape:L`pctTape; q:(a 1)`mean; gpu:G`mean; se:(a 1)[`sd]%100)
