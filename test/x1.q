/ test/x1.q — Labs X1 and X2: exposure profiles on the card. Run from ~/Code/cuda-q, tunnel up:  q test/x1.q -s 4
system"cd ../xva-ccr"; system"l xva.q"; system"cd ../cuda-q";
\l cu.q
\l gx.q
\l gv.q
\P 0
c:.cu.open[`127.0.0.1;7070]
th:.xva.theta[.xva.ZR;.xva.S0;.xva.CDS]
-1 "X1: the paper's 2,000 paths (seed 17), q's normals sent up, profiles both ways";
M:count .xva.U; Z:.var.z[17;3*M*.xva.N]
-1 "q, ms: ",string tq:system"t Q:.xva.NS!{[th;ns] .xva.prof[th;ns;.xva.CSA ns]}[th] each .xva.NS";
-1 "GPU, ms (4.8 MB of normals up): ",string system"t G:.gx.profz[c;Z]";
f:`EE`PFE`ENE`EEs`ENEs;
show .xva.NS!{[Q;G;f;ns] max each abs (f#Q ns)-f#G ns}[Q;G;f] each .xva.NS
-1 "CVA, q then GPU:"; show flip `q`gpu!(.gx.cva Q;.gx.cva G)
-1 "X2: Philox paths on the card; CVA and peak PFE per netting set, ms";
x2:{[c;N] a:.gv.ms[.gx.prof;(c;N;17)]; t:a 0; P:a 1;
  `N`ms`cvaACME`cvaBOREAL`cvaCORVO`pfeACME`pfeBOREAL`pfeCORVO!(N;t),(value .gx.cva P),max each P[.xva.NS;`PFE]}[c] each 2000 20000 200000 1000000;
show x2
-1 "standard error of one run's CVA: its spread over 20 seeds, at 20,000 and 1,000,000 paths:";
se:{[c;N] C:{[c;N;s] value .gx.cva .gx.prof[c;N;s]}[c;N] each 100+til 20; `N`ACME`BOREAL`CORVO!N,dev each flip C}[c] each 20000 1000000;
show se
-1 "q's 2,000 paths, ms, for the timing row: ",string tq;
