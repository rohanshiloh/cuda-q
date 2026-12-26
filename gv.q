/ gv.q — Part II as q sees it. Needs cu.q, and var.q (from var-agg) for the q side of the tests.
/ V1: the paper's .var.mc with the Cholesky factor and the product L Z done on the card; the pricing stays in q
.gv.mc:{[c;H;I;n;Z] I:I _`ax; F:(H .st.F),value I; C:F scov/:\:F;
  L:first .cu.chol[c;enlist C];                                     / a stack of one
  X:(avg each F)+.cu.mmu[c;L;n cut Z];
  .var.buildP[.var.P;(.st.F!5#X),enlist[`ax]!enlist`$"mc.1d.n",string n;key[I]!5_X]}
/ V2: a linear book over k factors, priced on the card; VaR 99%, ES 97.5% and the mean P&L come back
.gv.lin:{[c;m;C;w;n;seed] `VaR`ES`mean!first .cu.call[c;`var.mc;("f"$m;"f"$C;"f"$w;"j"$n;"j"$seed)]}
.gv.linz:{[c;m;C;w;Z] `VaR`ES`mean!first .cu.call[c;`var.mc;("f"$m;"f"$C;"f"$w;"j"$count[Z] div count m;"j"$0;"f"$Z)]}
/ the same book in q: every step var.q's own
.gv.linq:{[m;C;w;Z] L:.var.chol C; X:m+L mmu (count[Z] div count m) cut Z; p:w mmu X; `VaR`ES`mean!(.var.var[.99;p];.var.es[.975;p];avg p)}
/ a k-factor market: a covariance from 1,000 days of k correlated series, means near zero, exposures of a million each
.gv.mkt:{[k] f:(k;1000)#.var.z[5;k*1000]; g:1000#.var.z[6;1000]; f:(.3*f)+\:g;   / one common factor, k own ones
  `m`C`w!(1e-4*avg each f;.0001*f scov/:\:f;k#1e6)}
/ wall time of f . x in ms, and its result: system"t" cannot see a lambda's locals
.gv.ms:{[f;x] t:.z.p; r:f . x; (`long$(.z.p-t)%1e6;r)}
/ the same book in q under peach: the draws cut into t slices, each slice priced on its own thread, the P&L joined for the quantile
.gv.linp:{[m;C;w;Z;t] L:.var.chol C; Zm:(count[Z] div count m) cut Z; R:(t;0N)#til count first Zm;
  p:raze {[m;L;w;Zm;r] w mmu m+L mmu Zm[;r]}[m;L;w;Zm] peach R;
  `VaR`ES`mean!(.var.var[.99;p];.var.es[.975;p];avg p)}
