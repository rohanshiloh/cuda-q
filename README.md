# cuda-q

**General-Purpose GPU Compute from q/KDB+** — Monte Carlo, linear algebra and particle filters on a GPU.
A companion to the MCMC, Weights and Risk papers.


**Read the document: [rohanshiloh.github.io/cuda-q](https://rohanshiloh.github.io/cuda-q/)** (built from this repo's `index.html`).

q stays on the Mac, where its licence lives. It loads `c/cu.so` with `2:`: a socket client with no CUDA in it.
The client sends typed vectors down an SSH tunnel to `cudad`, a daemon on a rented GPU pod with a table of ops
(each a kernel with a name) and a table of handles (buffers that stay in GPU memory between calls). A new task is a
new kernel and one line of q.

| Part | Task | Checked against | GPU vs `peach` ×4 |
|---|---|---|---|
| — | building blocks: put/get/free, Philox normals, mmu, batched Cholesky | q's `mmu`, `.var.chol` | — |
| I | Particles in Flight: a particle filter for every symbol, resample-move | `mcmc-particle`'s `.pf.step` | 1.6× |
| II | Monte Carlo VaR, the book priced on the card | `var-agg`'s `.var.mc` | 3.2× |
| III | xVA exposure profiles, a million Hull–White paths | `xva-ccr`'s `.xva.prof` | 7.5× |
| IV | a million bootstrap lives, four bootstraps | `path-sequence-risk`'s `.path.lives` | 74× |
| V | pre-trade cost forecasts on the market of *Anatomy of a Fill* | `pre.q`, and `exec-tca-stack`'s square-root law | 14× |

## Status

Parts I–IV are built and measured on RTX 4090 and A100 pods (26 December 2026): every GPU result matches its q
original to rounding, and every timing is against q on one thread and under `peach`. Labs K1–K5, A1–A4, V1–V2,
A5, X1–X2, P1–P3, D1–D3, Q1 and Q2 have their numbers in `index.html`. Part V (`pre.cost`) passed T1–T3.
A5 and Q2 ran live behind the Mac's tickerplant: KDB-X on the Mac with the GPU over the internet (38 ms a batch), and peachq on the pod beside the GPU (1.4 ms).

## Files

| File | What it is |
|---|---|
| `index.html` | The document: design, models, source, labs and their measured results |
| `cu.q` | `.cu`: open, call, put, get, free, normals, mmu, chol |
| `c/cu.c` | the client `cu.so` that q loads with `2:`: K objects in and out of a socket; KDB-X or peachq |
| `daemon/cudad.cu`, `daemon/cudad.h` | the server: op table, handle table, one stream, a timing op; built on the pod |
| `daemon/ops/core.cu` | put, get, free, normals (cuRAND Philox), mmu (cuBLAS), chol (cuSOLVER batched) |
| `daemon/ops/smc.cu` | Part I: the particle filter, resample-move and warm MH, ancestors and quantiles |
| `daemon/ops/var.cu` | Part II: `var.mc`, a k-factor book priced on the card |
| `daemon/ops/xva.cu` | Part III: `xva.prof`, exposure profiles one thread a path |
| `daemon/ops/path.cu` | Part IV: `path.lives`, four bootstraps one thread a life |
| `daemon/ops/pre.cu` | Part V: `pre.cost`, pre-trade cost distributions for TWAP, VWAP, POV and Almgren–Chriss |
| `gs.q` `gv.q` `gx.q` `gp.q` | each part's q wrappers |
| `xq.q` | Part III in plain q without the tape, by blocks under `peach`: the fair baseline |
| `pre.q` | Part V's model in q, and the square-root fit |
| `test/*.q` | the labs: `a1` `a2` (I), `v1` (II), `x1` (III), `p1` (IV), `t1` (V), `d1` `d2` `peach` (timing) |
| `test/wire.c` | labs K1–K4 without q: a C client checked against CPU results |
| `test/two.c` | the smallest `2:` library, for checking a q (KDB-X or peachq) loads k.h libraries |
| `Makefile` | `make mac`, `make linux`, `make pod ARCH=sm_89` (sm_80 for an A100), `make wire` |

## Run it

On the Mac, copy the source to a pod and build it there:

    cd ~/Code/cuda-q && scp -P <ssh-port> -r Makefile daemon root@<pod-ip>:/workspace/cuda-q/

On the pod:

    cd /workspace/cuda-q && make pod ARCH=sm_89 && ./daemon/cudad 127.0.0.1 7070 &

Back on the Mac, open the tunnel, build the client and run a lab:

    cd ~/Code/cuda-q && ssh -N -f -L 7070:127.0.0.1:7070 root@<pod-ip> -p <ssh-port>
    cd ~/Code/cuda-q && make mac
    cd ~/Code/cuda-q && q test/p1.q -s 4

The labs load the papers they check against from the sibling folders (`../mcmc-particle`, `../var-agg`,
`../xva-ccr`, `../path-sequence-risk`). Delete the pod at the end of every session.
