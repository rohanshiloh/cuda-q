# cuda-q

**Particles on Rented Silicon** — a CUDA connector for q/kdb+, and resample-move on a GPU you rent by the hour.
A companion to [MCMC Chapter Six: Latent States, Online](https://rohanshiloh.github.io/mcmc-particle/).

rohanshiloh@outlook.com

**Read the document: [rohanshiloh.github.io/cuda-q](https://rohanshiloh.github.io/cuda-q/)** (built from this repo's `index.html`).

q stays on the Mac, where its licence lives. It loads `c/cu.so` with `2:`: a socket client with no CUDA in it.
That client streams each round of returns down an SSH tunnel to `cudad`, a daemon on a Runpod GPU pod, which keeps
every symbol's particle cloud resident in GPU memory and runs one tick of resample-move for all of them in one kernel
launch. Six numbers per symbol come back into a `latent` table.

## Status

Design. The document and the code sketches in it are written; nothing has been compiled or measured yet.
Every timing table in `index.html` is marked — until the labs run on the pod.

## Files

| File | What it is |
|---|---|
| `index.html` | The document: the design, the model, the source sketches, Run It, the labs, choosing the silicon, what else runs on the pod |
| `cu.q` | `.cu`: the q binding, one `2:` import per call (to come) |
| `c/cu.c` | the client `cu.so`: k.h in, a socket out (to come) |
| `rg.q` | the subscriber: Chapter Six's `rt.q` with the particles on the GPU (to come) |
| `daemon/cudad.cu`, `daemon/smc.cu` | the server and the kernel, built on the pod (to come) |

## Run it

See *Run It* in the document. In short: create a pod, build `cudad` on it, open the tunnel, build `cu.so` on the Mac, load `cu.q`.

    cd ~/Code/cuda-q && ssh -N -L 7070:127.0.0.1:7070 root@<pod-ip> -p <ssh-port> -i ~/.ssh/id_ed25519
    cd ~/Code/cuda-q && make mac
    cd ~/Code/cuda-q && q cu.q

Stop the pod at the end of every session.
