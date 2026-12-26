/ xq.q — Part III in plain q: the GPU kernel's arithmetic, vectorised over a block of paths, with no tape.
/ Every function is pure: paths and normals come in as arguments, xva.q's globals are only read, so blocks can run under peach.
/ Needs xva.q, and gx.q for .gx.dict.
.xq.lp:{[t] .xva.lnP0[.xva.ZR;t]}                                                  / ln P0(t)
.xq.gc:{[u;x;T] exp (.5*(.xva.V[u;T]-.xva.V[0f;T])+.xva.V[0f;u])-.xva.B[u;T]*x}    / .xva.Gc, for a vector of factors x
.xq.fxv:{[tr;u;x;fxf] T:tr`T; l:.xq.lp u,T; a:exp l[1]-l 0; s:(.xva.S0*exp neg l 0)*exp neg .xva.RF*T;
  ((s*fxf)-(a*tr`k)*.xq.gc[u;x;T])*tr[`side]*tr`nt}
.xq.swv:{[tr;t;u;x] T:tr`T; Ti:.xva.TAU*1+til `long$T%.xva.TAU; Tk:Ti where Ti>t+1e-9; n:count Tk;
  l:.xq.lp u,t,Tk; r:exp (1_l)-l 0; wc:(tr[`k]*.xva.TAU)+Tk=last Tk;
  fl:r[0]*.xq.gc[u;x;t]; fx:sum (r[1+til n]*wc)*.xq.gc[u;x] each Tk; (fl-fx)*tr[`side]*tr`nt}
.xq.val:{[tr;t;u;x;fxf] $[tr[`T]<=t+1e-9;::;`fxf=tr`typ;.xq.fxv[tr;u;x;fxf];.xq.swv[tr;t;u;x]]}
.xq.nsv:{[ns;t;u;x;fxf] v:.xq.val[;t;u;x;fxf] each .xva.TR where .xva.TR[`ns]=ns; v:v where not (::)~/:v;
  $[count v;sum v;count[x]#0f]}
/ one block: Z is 3 x M x b normals in .xva.sim's layout. For each date and set: (E; sum ENE; sum D*E; sum D*ENE)
.xq.block:{[Z] b:count Z[0;0]; S:.xva.step[Z]\[(b#0f;b#0f;b#0f;0f);til count .xva.U];
  X:S[;0]; I:S[;1]; W:S[;2]; vi:.xva.VI .xva.U; DI:exp neg I+.5*vi;
  FX:exp I+(.5*vi)+(.xva.SIGS*W)-.5*.xva.SIGS*.xva.SIGS*.xva.U;
  {[X;DI;FX;k] t:.xva.GRID k; jg:.xva.JG k; d:exp[first .xq.lp t]*DI jg;
    {[X;FX;t;jg;d;k;ns] v:.xq.nsv[ns;t;.xva.U jg;X jg;FX jg]; csa:.xva.CSA ns;
      w:$[count csa;[jl:.xva.JL[csa`D] k; vl:.xq.nsv[ns;t;.xva.U jl;X jl;FX jl]; hm:csa[`H]+csa`M;
        v-(0f|vl-hm)-0f|neg[vl]-hm];v];
      e:0f|w; n:0f&w; (e;sum n;sum d*e;sum d*n)}[X;FX;t;jg;d;k] each .xva.NS}[X;DI;FX] each til .xva.K}
/ b paths of normals for one block, drawn in the thread that uses them: Box-Muller on q's own uniforms
.xq.zb:{[b] M:count .xva.U; m:3*M*b; u:(2*m)?1f; z:sqrt[-2*log 1-m#u]*cos 2*acos[-1]*m _ u; b cut/: (M*b) cut z}
/ blocks to the five profiles, set-major as the GPU returns them, then .gx.dict finishes them
.xq.fin:{[R;N] K:.xva.K; s:count .xva.NS; m:-1+.var.m[.025;N];
  q:{[R;N;m;i;k] e:raze R[;k;i;0]; (sum[e]%N;asc[e] m;sum[R[;k;i;1]]%N;sum[R[;k;i;2]]%N;sum[R[;k;i;3]]%N)}[R;N;m]./:(til s) cross til K;
  .gx.dict flip q}
/ N paths in blocks of b: on one thread (each) or across the secondary threads (peach)
.xq.prof1:{[N;b] .xq.fin[{[b;i] .xq.block .xq.zb b}[b] each til N div b;N]}
.xq.profp:{[N;b] .xq.fin[{[b;i] .xq.block .xq.zb b}[b] peach til N div b;N]}
/ the exact test: q's own normals for seed 17, one block of .xva.N paths
.xq.profz:{[Z] .xq.fin[enlist .xq.block .xva.N cut/: (count[.xva.U]*.xva.N) cut Z;.xva.N]}
