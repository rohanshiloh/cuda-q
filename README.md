# cuda-q

**General-Purpose GPU Compute from q/KDB+** — Monte Carlo, linear algebra and particle filters on a GPU.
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

The connector is built: `cu.q`, `c/cu.c`, the daemon `cudad` with its op and handle tables, and the building
blocks (put/get/free, Philox normals, mmu, batched Cholesky). Labs K1–K4 passed on an RTX 4090 pod with
`test/wire`, a C client that checks every answer against a plain CPU computation. The four tasks (Parts I–IV)
are still sketches in `index.html`. peachq's first checks (Q1) passed on the Mac.

## Files

| File | What it is |
|---|---|
| `index.html` | The document: the design, the model, the source sketches, Run It, the labs, choosing the silicon, what else runs on the pod |
| `cu.q` | `.cu`: open, call, put, get, free, normals, mmu, chol |
| `c/cu.c` | the client `cu.so` that q loads with `2:`: K objects in and out of a socket; KDB-X or peachq |
| `daemon/cudad.cu`, `daemon/cudad.h` | the server: op table, handle table, one stream; built on the pod |
| `daemon/ops/core.cu` | put, get, free, normals (cuRAND Philox), mmu (cuBLAS), chol (cuSOLVER batched) |
| `test/wire.c` | labs K1–K4 without q: a C client checked against CPU results |
| `test/two.c` | the smallest `2:` library, for checking a q (KDB-X or peachq) loads k.h libraries |
| `Makefile` | `make mac`, `make linux`, `make pod ARCH=sm_89`, `make wire` |

## Run it

See *Run It* in the document. In short: create a pod, build `cudad` on it, open the tunnel, build `cu.so` on the Mac, load `cu.q`, run the K labs.

    cd ~/Code/cuda-q && ssh -N -L 7070:127.0.0.1:7070 root@<pod-ip> -p <ssh-port> -i ~/.ssh/id_ed25519
    cd ~/Code/cuda-q && make mac
    cd ~/Code/cuda-q && q cu.q
    q)c:.cu.open[`127.0.0.1;7070]
    q)key .cu.op

On the pod:

    cd /root/cuda-q && make pod ARCH=sm_89 && make wire
    cd /root/cuda-q && ./daemon/cudad 127.0.0.1 7070 &
    cd /root/cuda-q && ./test/wire 127.0.0.1 7070

Stop the pod at the end of every session.
