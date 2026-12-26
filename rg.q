/ rg.q — Part I live: a particle filter for every symbol a tickerplant prints, the particles on the GPU.
/ A5, on the Mac:   q rg.q :5013 -p 5014            the tunnel up, 127.0.0.1:7070 → cudad on the pod
/ Q2, on the pod:   peachq rg.q :5013 -p 5014       the reverse tunnel up; cudad on the same machine
/ Subscribes to exec-tca-stack's trades on the chained tickerplant. Each print's return since its symbol's last,
/ in bps, is one observation. A batch goes to the card in one call (smc.batch): the pod splits it into rounds.
\l cu.q
\l gs.q
.rg.N:1024; .rg.cap:64                                         / particles a symbol; symbol slots
if[`c in key `.rg; @[.cu.close;.rg.c;::]]                      / a reload: cudad serves one connection at a time
.rg.c:.cu.open[`127.0.0.1;7070]
.gs.init[.rg.c;.rg.cap;.rg.N;42]; .gs.par[.rg.c;-1 .97 .15 .3 0];
.rg.S:`symbol$(); .rg.lp:(`symbol$())!`float$()                / slot i is .rg.S i; each symbol's last price
latent:([] time:`timespan$(); sym:`symbol$(); px:`float$(); y:`float$(); vol:`float$(); ess:`float$(); qvol:`float$(); lag:`timespan$())
.rg.B:([] at:`timespan$(); n:`long$(); rounds:`long$(); ms:`float$())   / one row a batch
.rg.off:0D                                                     / the tickerplant's clock minus ours
.rg.ix:{[s] .rg.S,:distinct s except .rg.S; if[.rg.cap<count .rg.S; '"rg: more symbols than slots"]; .rg.S?s}

/ the same filter in q, Chapter Six's .pf, one state a symbol, when pf.q and models.q are loaded (A5's check)
.rg.ref:`pf in key `; .rg.qs:(`symbol$())!(); .rg.p:-1 .97 .15
.rg.q1:{[sy;y] s:$[sy in key .rg.qs; .pf.step[.svb.m;.rg.p;.rg.qs sy;y;0f;.mc.nrm .rg.N;first 1?1f]; .pf.start[.svb.m;.rg.p;y;.mc.nrm .rg.N]];
  .rg.qs[sy]:s; (s[1] wsum exp .5*s 0)%sum s 1}

upd:{[t;x] if[not t=`trade; :()];
  if[not 98h=type x; x:flip (`time`sym`venue`px`size`cond`tid)!x];
  t0:.z.N; x:select time,sym,px from x;
  x:update pp:(.rg.lp sym)^prev px by sym from x;              / the price before each print, in or before this batch
  .rg.lp,:exec last px by sym from x;
  x:select from x where not null pp;
  if[0=count x; :()];
  y:1e4*log x[`px]%x`pp;                                       / bps since the symbol's last print
  r:.gs.batch[.rg.c;.rg.ix x`sym;y];
  qv:$[.rg.ref; .rg.q1'[x`sym;y]; count[x]#0n];
  if[0=count latent; d:.z.N-first x`time; if[1800000000000<abs d; .rg.off::neg 0D01*`long$d%0D01]];   / another time zone: whole hours
  `latent insert (x`time;x`sym;x`px;y;r`vol;r`ess;qv;(.z.N+.rg.off)-x`time);
  `.rg.B insert (t0;count x;max exec count i by sym from x;1e-6*`long$.z.N-t0);}

/ the tickerplant stamps time on its own clock; on the Mac that is ours, on the pod both clocks are NTP's (a few ms)

/ what A5 and Q2 record
.rg.pct:{[a;x] asc[x] floor 1e-9+a*-1+count x}
.rg.report:{[] L:1e-6*`long$latent`lag; b:.rg.B;
  -1 "batches ",string[count b],", prints ",string[count latent],", rounds a batch ",string[avg b`rounds],", symbols ",string count .rg.S;
  -1 "call ms, median and 99%: ",string[.rg.pct[.5;b`ms]]," ",string .rg.pct[.99;b`ms];
  -1 "publish to estimate, ms, median and 99%: ",string[.rg.pct[.5;L]]," ",string .rg.pct[.99;L];
  if[.rg.ref; show select n:count i, gpuVol:avg vol, qVol:avg qvol, ratio:avg[vol]%avg qvol by sym from latent];}

if[count .z.x; if[`h in key `.rg; @[hclose;.rg.h;::]]; .rg.h:hopen `$":",$[":"=first a:.z.x 0;"localhost",a;a]; .rg.h ".u.sub[`trade;`]"];      / as exec-tca-stack's tca.q subscribes
