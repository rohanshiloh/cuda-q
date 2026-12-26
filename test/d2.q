/ test/d2.q — Lab D2: kernel time for each part on this pod's card. Run once per pod, tunnel up:  q test/d2.q -s 4
system"cd ../xva-ccr"; system"l xva.q"; system"cd ../path-sequence-risk"; system"l path.q"; system"cd ../var-agg"; system"l var.q"; system"cd ../cuda-q";
\l cu.q
\l gs.q
\l gv.q
\l gx.q
\l gp.q
\P 0
c:.cu.open[`127.0.0.1;7070]
srv:{[c] first .cu.call[c;`time;()]}
best:{[c;f;n] min {[c;f;i] f[]; (srv c) 1}[c;f] each til n}   / the op's time inside cudad, best of n
-1 "D2: kernel plus copy-back time inside cudad, ms, best of three";
.gs.init[c;2000;1024;7]; .gs.par[c;-1 .97 .15 .3 0]; .gs.step[c;til 2000;2000#.1];
t1:best[c;{.gs.step[c;til 2000;.1*2000?1f]};5]
hx:.cu.put[c;.path.s]
t2:best[c;{.gp.sb[c;hx;42;1000000;.path.n;20]};3]
t3:best[c;{.gx.prof[c;1000000;17]};3]
mk:.gv.mkt 64
t4:best[c;{.gv.lin[c;mk`m;mk`C;mk`w;1000000;17]};3]
show ([] op:`smc.tick`path.lives`xva.prof`var.mc; size:("2,000 x 1,024";"10^6 lives";"10^6 paths";"64 x 10^6 draws"); ms:(t1;t2;t3;t4))
