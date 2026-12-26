/ gs.q — Part I as q sees it: a particle filter for every symbol, resident on the GPU. Needs cu.q.
/ The model is Chapter Six's .svb; a tick follows .pf.step: resample, (move,) propagate, weigh.
.gs.init :{[c;S;N;seed] first .cu.call[c;`smc.init;"j"$(S;N;seed)]}       / S slots of N particles
.gs.par  :{[c;p] .cu.call[c;`smc.par;enlist "f"$p];}                       / mu phi sig tau k [mode [qs]]
.gs.cols :`vol`ess`acc`ll`dll`q05`q50`q95                                / quantiles of h: NaN unless qs
.gs.step :{[c;ix;y] flip .gs.cols!.cu.call[c;`smc.tick;("i"$ix;"f"$y)]}    / one observation a slot, Philox draws
.gs.stepz:{[c;ix;y;Z;U] flip .gs.cols!.cu.call[c;`smc.tick;("i"$ix;"f"$y;"f"$raze Z;"f"$U)]}   / q's draws: Lab A1
.gs.cloud:{[c;s] `X`W`A`XM!.cu.call[c;`smc.cloud;enlist "j"$s]}            / particles, weights, last ancestors, moved parents
.gs.batch:{[c;ix;y] flip .gs.cols!.cu.call[c;`smc.batch;("i"$ix;"f"$y)]}   / a batch, repeats allowed: one round trip
