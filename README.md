# cuda-q

**General-Purpose GPU Compute from q/KDB+** — one wire, many kernels: a CUDA connector on a GPU you rent by the hour.
A companion to the MCMC, Weights and Risk papers.

rohanshiloh@outlook.com

**Read the document: [rohanshiloh.github.io/cuda-q](https://rohanshiloh.github.io/cuda-q/)** (built from this repo's `index.html`).

q stays on the Mac, where its licence lives. It loads `c/cu.so` with `2:`: a socket client with no CUDA in it.
The client sends typed vectors down an SSH tunnel to `cudad`, a daemon on a Runpod GPU pod with a table of ops
(each a kernel with a name) and a table of handles (buffers that stay in GPU memory between calls). A new task is a
new kernel and one line of q.

| Part | Task | Checked against |
|---|---|---|
| — | building blocks: put/get/free, Philox normals, mmu, batched Cholesky | q's `mmu`, `.var.chol` |
| I | Particles in Flight: the particle filter, live, resample-move for every symbol | `mcmc-particle`'s `.pf.step`, `rt.q` |
| II | Monte Carlo VaR | `var-agg`'s `.var.mc` |
| III | xVA exposure paths | `xva-ccr`'s `.xva.sim`, `.xva.expo` |
| IV | a million bootstrap lives | `path-sequence-risk`'s `.path.lives` |

## Status

Design. The document and the code sketches in it are written; nothing has been compiled or measured yet.
Every timing table in `index.html` is marked — until the labs run on the pod.

## Files

| File | What it is |
|---|---|
| `index.html` | The document: the design, the model, the source sketches, Run It, the labs, choosing the silicon, what else runs on the pod |
| `cu.q` | `.cu`: open, call, put, get, free, and the building blocks (to come) |
| `c/cu.c` | the client `cu.so`: K objects in and out of a socket (to come) |
| `daemon/cudad.cu` | the server: op table, handle table, pinned buffers (to come) |
| `daemon/ops/*.cu` | one file per task: `core`, `smc`, `xva`, `path` (to come) |
| `gs.q`, `rg.q` | Part I in q: the filter's wrappers and the subscriber (to come) |

## Run it

See *Run It* in the document. In short: create a pod, build `cudad` on it, open the tunnel, build `cu.so` on the Mac, load `cu.q`, run the K labs.

    cd ~/Code/cuda-q && ssh -N -L 7070:127.0.0.1:7070 root@<pod-ip> -p <ssh-port> -i ~/.ssh/id_ed25519
    cd ~/Code/cuda-q && make mac
    cd ~/Code/cuda-q && q cu.q

Stop the pod at the end of every session.
