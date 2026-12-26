/ test/p1.q — Labs P1 and P2: Path's lives on the GPU. Run from ~/Code/cuda-q, tunnel up:  q test/p1.q -s 4
system"cd ../path-sequence-risk"; system"l path.q"; system"cd ../cuda-q";
\l cu.q
\l gp.q
\l gv.q
\P 0
c:.cu.open[`127.0.0.1;7070]
hx:.cu.put[c;.path.s]                                       / 7,560 returns, up once
-1 "P1: 50 stationary-bootstrap lives from q's own indices, measured both ways";
ix:.path.sb[7;.path.n;.path.n;50;20]
a:.path.lives[.path.s;ix]; b:.gp.lives[c;hx;ix]
show max each abs a-b
-1 "P2: q on 2,000 lives, one thread and peach; the GPU on 2,000, 100,000 and 1,000,000";
ix:.path.sb[7;.path.n;.path.n;2000;20]
-1 "q, one thread, ms: ",string t1:system"t .path.lives[.path.s;ix]";
-1 "q, peach, ms:      ",string t4:system"t raze each flip .path.lives[.path.s] peach 500 cut ix";
-1 "q, the same summary from its own 2,000 lives:"; show ([] stat:`mean`q05`q50`q95),'flip {(avg x),.path.pct[.05 .5 .95;x]} each .path.lives[.path.s;ix]
{[c;hx;R] -1 "GPU, ",string[R]," lives, ms: ",string system"t .gp.sb[c;hx;42;",string[R],";.path.n;20]"}[c;hx] each 2000 100000 1000000;
show .gp.sb[c;hx;42;1000000;.path.n;20]
-1 "P3: the four bootstraps, 2,000 lives in q and a million on the card (iid ignores b; blocks of 21, as the paper uses)";
qb:{[k] ix:$[k=`iid;.path.iid[201;.path.n;.path.n;2000];k=`mbb;.path.mbb[203;.path.n;.path.n;2000;21];k=`cbb;.path.cbb[205;.path.n;.path.n;2000;21];.path.sb[207;.path.n;.path.n;2000;21]];
  V:.path.lives[.path.s;ix]; `md50`md95`du50`sh05`sh95!(.path.pct[.5;V`md];.path.pct[.95;V`md];.path.pct[.5;V`du];.path.pct[.05;V`sh];.path.pct[.95;V`sh])}
gb:{[c;hx;k] a:.gv.ms[.gp.bs;(c;hx;k;42;1000000;.path.n;21)]; t:a 0; P:a 1;
  `ms`md50`md95`du50`sh05`sh95!(t;P[`md]2;P[`md]3;P[`du]2;P[`sh]1;P[`sh]3)}[c;hx]
show ([] kind:`iid`mbb`cbb`sb),'(qb each `iid`mbb`cbb`sb)
show ([] kind:`iid`mbb`cbb`sb),'(gb each `iid`mbb`cbb`sb)
