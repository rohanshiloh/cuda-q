#!/usr/bin/env bash
# pod.sh — every command run on the GPU pod, in one place, so the labs can be run by hand.
# Run on the pod from /workspace/cuda-q. The source gets there by git clone or by scp from the Mac:
#   cd ~/Code/cuda-q && scp -P <ssh-port> -r Makefile daemon c cu.q gs.q rg.q test pod.sh root@<pod-ip>:/workspace/cuda-q/
#
#   ./pod.sh build [sm_89]     build daemon/cudad (sm_89 a 4090 or L4, sm_80 an A100, sm_90 an H100)
#   ./pod.sh start [7070]      start cudad on 127.0.0.1:<port>; the Mac reaches it with ssh -L
#   ./pod.sh restart           kill every cudad and start one on 7070: after an interrupted client (A5)
#   ./pod.sh status            the card, the daemons, the last lines of their logs
#   ./pod.sh peachq            build peachq from source and the Linux cu.so it loads (Q1, Q2, A6)
#   ./pod.sh a6                Lab A6 on the pod: the filter under load, peachq beside the card
#   ./pod.sh q2                Lab Q2: a second cudad on 7071 and rg.q under peachq, subscribed through ssh -R 5013;
#                              prints a report every 15 s to /tmp/q2.log
set -euo pipefail
cd "$(dirname "$0")"
PQ=/workspace/peachq/q

case "${1:-}" in
  build)
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    nvcc --version | tail -1
    make pod ARCH="${2:-sm_89}" ;;
  start)
    p="${2:-7070}"
    nohup ./daemon/cudad 127.0.0.1 "$p" > "/tmp/cudad$p.log" 2>&1 &
    sleep 1; cat "/tmp/cudad$p.log" ;;
  restart)
    pkill -x cudad || true; sleep 1
    "$0" start 7070 ;;
  status)
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
    pgrep -af daemon/cudad || echo "no cudad running"
    tail -n 3 /tmp/cudad*.log 2>/dev/null || true ;;
  peachq)
    [ -x "$PQ" ] || { cd /workspace && git clone --depth 1 https://github.com/peachq-org/peachq.git && cd peachq && make -j"$(nproc)"; cd /workspace/cuda-q; }
    [ -f c/k.h ] || { echo "c/k.h is missing: scp it from the Mac (KX's k.h is not in this repo)"; exit 1; }
    rm -f c/cu.so && make linux && ls -l "$PQ" c/cu.so ;;
  a6)
    printf 'exit 0\n' | "$PQ" test/a6.q ;;
  q2)
    "$0" start 7071
    sed 's/7070/7071/' rg.q > rgp.q
    printf '%s\n' '\l rgp.q' '.z.ts:{-1 string .z.p; .rg.report[]}' '\t 15000' > q2.q
    nohup "$PQ" q2.q :5013 -p 5014 > /tmp/q2.log 2>&1 &
    echo "rg.q under peachq: tail -f /tmp/q2.log" ;;
  *)
    sed -n '2,15p' "$0"; exit 1 ;;
esac
