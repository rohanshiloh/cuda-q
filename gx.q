/ gx.q — Part III as q sees it: exposure profiles from the card, priced by xva.q's own functions. Needs cu.q and xva.q.
/ the book, the CSAs and the grid, as the op wants them
.gx.args:{[] par:"f"$(.xva.A;.xva.SIG;.xva.SIGS;.xva.RHO;.xva.S0;.xva.RF;.xva.TAU),.xva.ZT,.xva.ZR;
  tr:raze {"f"$(`fxf=x`typ;x`side;x`nt;x`k;x`T;.xva.NS?x`ns)} each .xva.TR;
  if[not all .xva.TR[`ns] in .xva.NS; '"gx: a trade's netting set is not in .xva.NS"];
  cs:raze {$[count c:.xva.CSA x;[if[not c[`D] in .xva.DAYS; '"gx: MPoR not simulated"]; if[any `HC`IMV in key c; '"gx: HC and IMV stay in q"];
    "f"$(.xva.DAYS?c`D;c`H;c`M)];-1 0 0f]} each .xva.NS;
  (par;"f"$.xva.U;"i"$.xva.JG;"i"$raze .xva.JL .xva.DAYS;tr;cs)}
/ the five profiles per netting set, finished as .xva.prof finishes them
.gx.dict:{[r] K:.xva.K; .xva.NS!{[r;K;i] p:`EE`PFE`ENE`EEs`ENEs!r[;(i*K)+til K]; ee:p`EE;
  p,`EPE`EEPE`EAD!(avg 4#ee;avg 4#maxs ee;1.4*avg 4#maxs ee)}[r;K] each til count .xva.NS}
.gx.prof:{[c;N;seed] .gx.dict .cu.call[c;`xva.prof;.gx.args[],("j"$N;"j"$seed)]}
.gx.profz:{[c;Z] .gx.dict .cu.call[c;`xva.prof;.gx.args[],("j"$.xva.N;"j"$0;"f"$Z)]}   / q's normals, q's N
/ CVA per netting set from a set of profiles, at today's hazards
.gx.cva:{[P] th:.xva.theta[.xva.ZR;.xva.S0;.xva.CDS]; {[P;th;ns] .xva.cvap[P ns;th .xva.HIX ns]}[P;th] each .xva.NS}
