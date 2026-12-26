# make mac            c/cu.so on macOS (Apple clang)        make linux   c/cu.so on Linux
# make pod ARCH=sm_89 daemon/cudad on the pod (sm_80 A100)   make wire    test/wire, the K labs without q
ARCH ?= sm_89
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH)

mac: c/k.h
	cc -O2 -Wall -shared -undefined dynamic_lookup -o c/cu.so c/cu.c
linux: c/k.h
	cc -O2 -Wall -fPIC -shared -o c/cu.so c/cu.c
c/k.h:
	cp ../port-opt-stack/c/k.h c/k.h
pod: daemon/cudad
daemon/cudad: daemon/cudad.cu daemon/cudad.h daemon/ops/core.cu daemon/ops/smc.cu daemon/ops/path.cu daemon/ops/var.cu daemon/ops/xva.cu daemon/ops/pre.cu
	nvcc $(NVFLAGS) -o $@ daemon/cudad.cu daemon/ops/core.cu daemon/ops/smc.cu daemon/ops/path.cu daemon/ops/var.cu daemon/ops/xva.cu daemon/ops/pre.cu -lcublas -lcusolver -lcurand
wire: test/wire.c
	cc -O2 -o test/wire test/wire.c -lm
clean:
	rm -f c/cu.so daemon/cudad test/wire
.PHONY: mac linux pod wire clean
