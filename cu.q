/ cu.q — q's side of the connector. Loads c/cu.so, a network client; never CUDA.
/ Works in KDB-X and in peachq. A handle is the list (`cuh;id;count;type): a buffer on the card.
.cu.lib:`:c/cu
.cu.open0:.cu.lib 2:(`cu_open;2)                    / host;port -> socket
.cu.close:.cu.lib 2:(`cu_close;1)
.cu.call0:.cu.lib 2:(`cu_call;3)                    / c;op index;args -> list of results

/ connect, then learn the daemon's ops by name: op 0 lists them
.cu.open:{[h;p] c:.cu.open0[h;p]; .cu.op:{x!til count x} first .cu.call0[c;0;()]; c}
.cu.call:{[c;op;a] if[not op in key .cu.op; '"cu: no op ",string op]; .cu.call0[c;.cu.op op;a]}

.cu.put :{[c;x] first .cu.call[c;`put;enlist x]}
.cu.get :{[c;h] first .cu.call[c;`get;enlist h]}
.cu.free:{[c;h] .cu.call[c;`free;enlist h];}

/ the working precision of path.lives, var.mc, xva.prof and pre.cost: 64 (the reference) or 32 (Lab F1); returns the old one
.cu.prec:{[c;b] first .cu.call[c;`prec;enlist "j"$b]}

/ the building blocks
.cu.normals:{[c;seed;n] first .cu.call[c;`normals;"j"$(seed;n)]}
.cu.mmu    :{[c;A;B] first .cu.call[c;`mmu;(A;B)]}                       / A or B may be handles
/ S: a list of k×k matrices (or a flat handle and k); returns the lower factors, same shape
.cu.chol   :{[c;S] k:count first S; L:first .cu.call[c;`chol;(raze raze S;"j"$k)]; k cut/: (k*k) cut L}
