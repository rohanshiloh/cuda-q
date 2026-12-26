/ pre.q — Part V in q: pre-trade cost forecasts for one parent order, on exec-tca-stack's own simulated market.
/ The model is the feed's (Anatomy of a Fill, feed.q): the mid walks with the day's U-shaped activity, an informed
/ drift decays by 1% a tick, the tape prints a random volume each tick, and every child moves the price by
/ impK bps a lot, scaled by activity, which then fades by 15% a tick. A buy takes the far touch, one cent away.
/ Each schedule is run along the same paths; the shortfall in bps against the arrival mid is the cost.
/ The GPU op pre.cost runs the same arithmetic in the same order; .pre.gpu calls it.

/ the market, from feed.q: NVDA's anchor price and per-tick volatility, a cent's half-spread, the impact
/ constants, the signal, the session point the order starts at, a 36,000-tick day, a tick's expected tape
.pre.P:`S0`vol`hs`ik`dec`ad`alpha`x0`dayT`v0`sv`lot!(121.7;1.8e-5;.01;.02;.85;.99;1.5;.3;36000f;19.5*100*5.5%8;.5;100f)
.pre.u:{[P;K] d:-1f+2*P[`x0]+(til K)%P`dayT; .55+1.65*d*d}            / feed.q's uShape, tick by tick
.pre.sh:{.5*(exp x)-exp neg x}                                           / sinh: q has none
/ one configuration on N paths. cf: kind (0 TWAP, 1 VWAP, 2 POV, 3 Almgren-Chriss), Q shares, a (rate or kappa)
/ Z1, Z2: K x N normals for the mid and the tape; U0: N uniforms for the signal's strength
.pre.run:{[P;cf;Z1;Z2;U0] K:count Z1; N:count U0; u:.pre.u[P;K]; kd:`long$cf 0;
  E:`Q`a`kd`sK`h`K`u`sg`cu!(cf 1;cf 2;kd;$[kd=3;.pre.sh cf[2]*K;1f];.5*P[`sv]*P`sv;K;u;P[`vol]*sqrt u%3;sums u);
  s:{[P;E;Z1;Z2;s;k] m:s 0; imp:s 1; al:s 2; done:s 3; paid:s 4; Q:E`Q; a:E`a; K:E`K; u:E`u;
    al:P[`ad]*al; rev:imp*P[`dec]-1; imp:imp+rev;
    m:m*1+((E[`sg] k)*Z1 k)+(1e-6*al)+1e-4*rev;
    V:(P[`v0]*u k)*exp (P[`sv]*Z2 k)-E`h;
    q:$[0=E`kd;(Q*(1+k)%K)-done; 1=E`kd;(Q*(E[`cu] k)%last E`cu)-done; 2=E`kd;a*V; Q*((.pre.sh a*K-k)-.pre.sh a*K-k+1)%E`sK];
    q:0f|q&Q-done; if[k=K-1; q:Q-done];
    paid:paid+q*m+P`hs; done:done+q;
    di:(P[`ik]*q%P`lot)%u k; m:m*1+1e-4*di; imp:imp+di;
    (m;imp;al;done;paid)}[P;E;Z1;Z2]/[(N#P`S0;N#0f;P[`alpha]*2*U0;N#0f;N#0f);til K];
  1e4*((s[4]%E`Q)-P`S0)%P`S0}
/ the five numbers the GPU returns for each configuration
.pre.pct:{[a;x] asc[x] floor 1e-9+a*-1+count x}
.pre.sum:{[c] `mean`sd`q05`q50`q95!(avg c;sdev c;.pre.pct[.05;c];.pre.pct[.5;c];.pre.pct[.95;c])}
/ all configurations in q, on q's draws (or fresh ones): one thread with each, or across threads with peach
.pre.draw:{[K;N] ((K;N)#.pre.nrm K*N;(K;N)#.pre.nrm K*N;N?1f)}          / (Z1;Z2;U0)
.pre.nrm:{[n] u:(2*n)?1f; sqrt[-2*log 1-n#u]*cos 2*acos[-1]*n _ u}
.pre.q1:{[P;C;D] .pre.sum each {[P;D;cf] .pre.run[P;cf;D 0;D 1;D 2]}[P;D] each C}
.pre.qp:{[P;C;D] .pre.sum each {[P;D;cf] .pre.run[P;cf;D 0;D 1;D 2]}[P;D] peach C}
/ on the card: N paths drawn there, or q's own draws D for the exact test
.pre.gpu:{[c;P;C;K;N;seed] flip `mean`sd`q05`q50`q95!.cu.call[c;`pre.cost;("f"$value P;"f"$raze C;"j"$K;"j"$N;"j"$seed)]}
.pre.gpuz:{[c;P;C;D] K:count D 0; N:count first D 0;
  flip `mean`sd`q05`q50`q95!.cu.call[c;`pre.cost;("f"$value P;"f"$raze C;"j"$K;"j"$N;0;"f"$raze D 0;"f"$raze D 1;"f"$D 2)]}
/ the configurations: five algos at five sizes, each a share of the horizon's expected tape
.pre.algos:([] algo:`TWAP`VWAP`POV10`AC_slow`AC_fast; kind:0 1 2 3 3f; a:0 0 .1 .002 .01)
.pre.grid:{[P;K;f] ev:sum P[`v0]*.pre.u[P;K];
  raze {[ev;f;r] {[ev;r;g] (r`kind;g*ev;r`a)}[ev;r] each f}[ev;f] each .pre.algos}
.pre.label:{[f] raze {[f;r] ([] algo:count[f]#r`algo; pctTape:100*f)}[f] each .pre.algos}
/ the paper's square-root law (bench.q .b.pretrade: 1e4 C sigma sqrt(Q/ADV)), fitted to simulated costs as the paper fits it
.pre.sig:{[P] P[`vol]*sqrt P[`dayT]*1.1%3}                                / a day's volatility: the mean activity is 1.1
.pre.adv:{[P] P[`dayT]*P[`v0]*1.1}                                         / and a day's volume
.pre.sqrtfit:{[P;Q;cost] pred:1e4*.pre.sig[P]*sqrt Q%.pre.adv P; C:(sum pred*cost)%sum pred*pred; `C`pred!(C;C*pred)}
