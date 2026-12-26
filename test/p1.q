/ test/p1.q — Labs P1 and P2: Path's lives on the GPU. Run from ~/Code/cuda-q, tunnel up:  q test/p1.q -s 4
system"cd ../path-sequence-risk"; system"l path.q"; system"cd ../cuda-q";
\l cu.q
\l gp.q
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
