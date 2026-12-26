/ test/v1.q — Labs V1 and V2: Monte Carlo VaR. Run from ~/Code/cuda-q, tunnel up:  q test/v1.q -s 4
system"cd ../var-agg"; system"l var.q"; system"cd ../cuda-q";
\l cu.q
\l gv.q
\P 0
c:.cu.open[`127.0.0.1;7070]
-1 "V1: the paper's 10,000 draws, q's normals, Cholesky and L Z on the card";
H:.var.hist 501; I:.var.isp H; n:10000; Hw:.var.win[H;1]; Iw:.var.win[I;1]; k:count (Hw .st.F),value Iw _`ax
a:.var.mc[Hw;Iw;n]; b:.gv.mc[c;Hw;Iw;n;.var.z[17;n*k]]
-1 "largest strip difference: ",string max abs raze (a`strip)-b`strip;
-1 "firm 99% VaR, fr models, q:   ",string .var.firm[.99;.var.pick[a;.var.target]];
-1 "firm 99% VaR, fr models, GPU: ",string .var.firm[.99;.var.pick[b;.var.target]];
-1 "V2 exact: a 64-factor linear book, 10,000 draws, q's normals both ways";
mk:.gv.mkt 64; Z:.var.z[17;64*10000]
show (.gv.linq[mk`m;mk`C;mk`w;Z]),'.gv.linz[c;mk`m;mk`C;mk`w;Z]
-1 "V2 crossover: ms in q (normals drawn beforehand, not timed) and on the card (normals drawn there, timed)";
r:();
{[c;k;n] mk:.gv.mkt k; Z:.var.z[17;k*n];
  a:.gv.ms[.gv.linq;(mk`m;mk`C;mk`w;Z)]; b:.gv.ms[.gv.lin;(c;mk`m;mk`C;mk`w;n;17)]; tq:a 0; q:a 1; tg:b 0; g:b 1;
  `r set r,enlist `k`n`q_ms`gpu_ms`q_VaR`gpu_VaR!(k;n;tq;tg;q`VaR;g`VaR)}[c] ./: (8 10000;8 100000;8 1000000;64 10000;64 100000;64 1000000;512 10000;512 100000);
show r
