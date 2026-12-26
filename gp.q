/ gp.q — Part IV as q sees it: bootstrap lives of a strategy's returns, measured on the GPU. Needs cu.q.
/ x may be the returns or a handle to them (.cu.put once, then reuse).
/ lives from q's own index lists: exactly what .path.lives measures (Lab P1)
.gp.lives:{[c;x;ix] `md`du`sh`fw!.cu.call[c;`path.lives;(x;"i"$raze ix;"j"$count first ix)]}
/ R lives of L days drawn on the card (stationary bootstrap, mean block b): a summary table back (Lab P2)
.gp.sb:{[c;x;seed;R;L;b] ([] stat:`mean`q05`q50`q95),'flip `md`du`sh`fw!.cu.call[c;`path.lives;(x;"j"$seed;"j"$R;"j"$L;"f"$b)]}
/ the same with any of the paper's four bootstraps: `sb`iid`mbb`cbb (iid ignores b)
.gp.bs:{[c;x;kind;seed;R;L;b] ([] stat:`mean`q05`q50`q95),'flip `md`du`sh`fw!.cu.call[c;`path.lives;(x;"j"$seed;"j"$R;"j"$L;"f"$b;"j"$`sb`iid`mbb`cbb?kind)]}
