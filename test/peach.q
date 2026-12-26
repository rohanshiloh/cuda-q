/ test/peach.q — the peach baselines for Parts II and III, on the Mac alone. No pod needed:  q test/peach.q -s 4
system"cd ../xva-ccr"; system"l xva.q"; system"cd ../var-agg"; system"l var.q"; system"cd ../cuda-q";
\l cu.q
\l gv.q
\l gx.q
\l xq.q
\P 0
-1 "II: the 64-factor linear book, 10^6 draws: one thread, then peach across 4 slices (normals drawn first, not timed)";
mk:.gv.mkt 64; Z:.var.z[17;64*1000000]
a:.gv.ms[.gv.linq;(mk`m;mk`C;mk`w;Z)]; b:.gv.ms[.gv.linp;(mk`m;mk`C;mk`w;Z;4)]
-1 "one thread ms: ",string[a 0],"   peach ms: ",string b 0;
show (a 1),'b 1
-1 "III exact: plain q against xva.q's tape, the paper's 2,000 paths, seed 17";
th:.xva.theta[.xva.ZR;.xva.S0;.xva.CDS]; M:count .xva.U; Zx:.var.z[17;3*M*.xva.N]
Q:.xva.NS!{[th;ns] .xva.prof[th;ns;.xva.CSA ns]}[th] each .xva.NS; X:.xq.profz Zx
f:`EE`PFE`ENE`EEs`ENEs; show .xva.NS!{[Q;X;f;ns] max each abs (f#Q ns)-f#X ns}[Q;X;f] each .xva.NS
show flip `tape`plain!(.gx.cva Q;.gx.cva X)
-1 "III timing: plain q on 2,000 paths, then 100,000 one thread and peach, in blocks of 6,250";
-1 "2,000 paths, one block, ms: ",string first .gv.ms[.xq.prof1;(2000;2000)];
t1:.gv.ms[.xq.prof1;(100000;6250)]; tp:.gv.ms[.xq.profp;(100000;6250)]
-1 "100,000 paths, one thread ms: ",string[t1 0],"   peach ms: ",string tp 0;
show flip `one`peach!(.gx.cva t1 1;.gx.cva tp 1)
-1 "1,000,000 paths under peach (about ten times the line above; skip with ctrl-c if it is long):";
tm:.gv.ms[.xq.profp;(1000000;6250)]
-1 "1,000,000 paths, peach ms: ",string tm 0;
show flip `cva`peakPFE!(.gx.cva tm 1;max each (tm 1)[.xva.NS;`PFE])
