# MoRayTracer: plain Makefile. Needs a C++ compiler and pthreads; Embree 4 and OIDN 2 are optional.
#   make            optimised build -> ./mray   (-O3 -march=native -flto: tuned to THIS cpu;
#                   for a portable binary:  make CXXFLAGS="-O2" LDFLAGS="")
#   make EMBREE=0   build without Embree even if it is installed (OIDN=0: same for Open Image Denoise)
#   make debug      -O0 -g build    -> ./mray
#   make clean
#   make GPU=1 OPTIX_DIR=DIR [CUDA_DIR=DIR]   also build mray --gpu (NVIDIA OptiX path tracing;
#                   src/gpu/README.md). Needs the CUDA toolkit and the OptiX SDK headers
#   make fetch-models     re-download the scans in models/ and convert them to OBJ (models/README.md)
#   make fetch-hdri       download the two CC0 HDR environment maps into models/hdri/ (models/README.md)
#   make fetch-textures   download the CC0 brick and bark texture sets into models/textures/ (models/README.md)
#   make gallery-render   render the scenes in gallery-scenes.txt -> renders/<date>/ + index.html
#   make movie [MOVIE=scenes/x.ray]   render an animated scene -> renders/movies/x.mp4 (see movie.py)
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -flto
LDFLAGS  ?= -O3 -march=native -flto
override CXXFLAGS += -std=gnu++17 -Wall -Wextra -Wno-unused-parameter -MMD -MP -Isrc/libgm -Isrc -Ithird_party/stb
LDLIBS   := -lm -pthread
.DEFAULT_GOAL := mray

# Embree 4 (Fedora: embree-devel). Found -> `--accel embree` is the default;
# not found -> built without it and the default is our own `--accel bvh`.
EMBREE ?= $(shell printf '\043include <embree4/rtcore.h>\n' | $(CXX) -x c++ -E - >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(EMBREE),1)
  override CXXFLAGS += -DMRAY_HAVE_EMBREE
  LDLIBS   += -lembree4
  $(info mray: Embree 4 found: building with --accel embree (default), bvh and brute)
else
  $(info mray: Embree 4 not found (or EMBREE=0): building WITHOUT Embree; default --accel bvh. Install embree-devel for Embree.)
endif

# Open Image Denoise 2 (Fedora: oidn-devel), for --denoise. Found -> built in;
# not found -> --denoise is an error, and a scene's `denoise on` a warning (written as rendered).
OIDN ?= $(shell printf '\043include <OpenImageDenoise/oidn.hpp>\n' | $(CXX) -x c++ -E - >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(OIDN),1)
  override CXXFLAGS += -DMRAY_HAVE_OIDN
  LDLIBS   += -lOpenImageDenoise
  $(info mray: Open Image Denoise found: --denoise available)
else
  $(info mray: Open Image Denoise not found (or OIDN=0): --denoise unavailable. Install oidn-devel for it.)
endif

# NVIDIA GPU (mray --gpu; src/gpu/README.md). Off by default: the CPU build needs no CUDA.
#   CUDA_DIR   the CUDA toolkit (nvcc, include/, lib64/ or lib/)
#   OPTIX_DIR  the OptiX SDK (only its include/ is used; OptiX itself ships in the driver)
GPU ?= 0
SRCS := $(wildcard src/*.cc) $(wildcard src/libgm/*.cc)
ifeq ($(GPU),1)
  CUDA_DIR  ?= /usr/local/cuda
  OPTIX_DIR ?= /usr/local/optix
  NVCC      ?= $(CUDA_DIR)/bin/nvcc
  # device code only (OptiX-IR), so the host compiler is just the preprocessor here:
  #  -allow-unsupported-compiler lets a newer g++ than nvcc lists do that.
  #  -rdc=true (as the OptiX SDK builds) keeps extern "C" callables that nothing references
  #  (__continuation_callable__mnee) in the IR; without it nvcc drops them and
  #  optixProgramGroupCreate cannot find them.
  # mrt-116: no -lineinfo by default: it stores the build path in the IR, and OptiX's disk cache
  #  is keyed on the IR's bytes, so every checkout paid a cold JIT (~14 min). GPU_LINEINFO=1 puts
  #  it back (for Nsight; such a build hits the cache only from the same directory).
  NVCCFLAGS ?= -optix-ir -rdc=true -arch=compute_75 -m64 --std=c++17 -use_fast_math -allow-unsupported-compiler
  ifeq ($(GPU_LINEINFO),1)
    override NVCCFLAGS += -lineinfo
  endif
  # mrt-116: nvcc names every internal symbol after a hash of the source's ABSOLUTE path
  #  (_INTERNAL_<hash>_..., cicc --orig_src_path_name), so the same programs.cu built in two
  #  checkouts gives two IRs and two cache misses. It compiles a one-line file at a fixed path
  #  instead, which includes src/gpu/programs.cu (found by -Isrc/gpu): the same IR from any
  #  checkout. Rewritten on each build (WSL empties /tmp when the distro stops).
  NVCC_FIXED_DIR ?= /tmp/verdigray-nvcc-$(shell id -u)
  override CXXFLAGS += -DMRAY_HAVE_GPU -I$(OPTIX_DIR)/include -I$(CUDA_DIR)/include
  LDLIBS   += -L$(CUDA_DIR)/lib64 -L$(CUDA_DIR)/lib -lcudart_static -ldl -lrt
  SRCS     += src/gpu/gpu_host.cc
  $(info mray: GPU=1: building mray --gpu (CUDA $(CUDA_DIR), OptiX $(OPTIX_DIR)))
endif
OBJS := $(SRCS:%.cc=build/%.o)
ifeq ($(GPU),1)
  OBJS += build/gpu/programs_ir.o build/gpu/programs_motion_ir.o build/gpu/programs_split_ir.o build/gpu/programs_motion_split_ir.o
endif

# switching EMBREE on/off rebuilds everything; switching OIDN, just denoise.o
EMBREE_STAMP := build/embree.$(EMBREE)
$(OBJS): $(EMBREE_STAMP)
$(EMBREE_STAMP):
	@mkdir -p build && rm -f build/embree.* && touch $@
# switching GPU on/off: just mray.o (the only file that asks MRAY_HAVE_GPU)
GPU_STAMP := build/gpu.$(GPU)
build/src/mray.o: $(GPU_STAMP)
$(GPU_STAMP):
	@mkdir -p build && rm -f build/gpu.* && touch $@
OIDN_STAMP := build/oidn.$(OIDN)
build/src/denoise.o: $(OIDN_STAMP)
$(OIDN_STAMP):
	@mkdir -p build && rm -f build/oidn.* && touch $@

mray: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# GPU=1: programs.cu -> OptiX-IR -> a C array linked into mray (no file to ship beside it)
build/gpu/programs.optixir: src/gpu/programs.cu $(wildcard src/gpu/*.cuh) $(wildcard src/gpu/shared/*.h) src/camera_optics.h
	@mkdir -p $(dir $@)
	@mkdir -p $(NVCC_FIXED_DIR) && printf '#include "programs.cu"\n' > $(NVCC_FIXED_DIR)/.w$$$$ \
		&& mv -f $(NVCC_FIXED_DIR)/.w$$$$ $(NVCC_FIXED_DIR)/verdigray_programs.cu
	$(NVCC) $(NVCCFLAGS) -I$(OPTIX_DIR)/include -I$(CUDA_DIR)/include -Isrc/gpu -o $@ $(NVCC_FIXED_DIR)/verdigray_programs.cu
build/gpu/programs_ir.c: build/gpu/programs.optixir
	cd build/gpu && xxd -i -n mrt_programs_ir programs.optixir > programs_ir.c
build/gpu/programs_ir.o: build/gpu/programs_ir.c
	$(CC) -c -o $@ $<
# mrt-135: the motion pipeline's IR, programs.cu with MRT_MESH_KEYS (meshes with vertex keys);
#  the static pipeline keeps the IR above, without that code (gpu_host.cc makePipeline)
build/gpu/programs_motion.optixir: build/gpu/programs.optixir
	@mkdir -p $(NVCC_FIXED_DIR) && printf '#define MRT_MESH_KEYS 1\n#include "programs.cu"\n' > $(NVCC_FIXED_DIR)/.w$$$$ \
		&& mv -f $(NVCC_FIXED_DIR)/.w$$$$ $(NVCC_FIXED_DIR)/verdigray_programs_motion.cu
	$(NVCC) $(NVCCFLAGS) -I$(OPTIX_DIR)/include -I$(CUDA_DIR)/include -Isrc/gpu -o $@ $(NVCC_FIXED_DIR)/verdigray_programs_motion.cu
build/gpu/programs_motion_ir.c: build/gpu/programs_motion.optixir
	cd build/gpu && xxd -i -n mrt_programs_motion_ir programs_motion.optixir > programs_motion_ir.c
build/gpu/programs_motion_ir.o: build/gpu/programs_motion_ir.c
	$(CC) -c -o $@ $<
# mrt-168: both ways at glass (glass_split.h), programs.cu with MRT_GLASS_SPLIT, alone and with
#  MRT_MESH_KEYS; gpu_host.cc loads them only for a scene with glass and `glass_split on`, so any
#  other scene runs the IR above, main's code (topics/gpu-byte-identity-merged-branch-codegen)
build/gpu/programs_split.optixir: build/gpu/programs.optixir
	@mkdir -p $(NVCC_FIXED_DIR) && printf '#define MRT_GLASS_SPLIT 1\n#include "programs.cu"\n' > $(NVCC_FIXED_DIR)/.w$$$$ \
		&& mv -f $(NVCC_FIXED_DIR)/.w$$$$ $(NVCC_FIXED_DIR)/verdigray_programs_split.cu
	$(NVCC) $(NVCCFLAGS) -I$(OPTIX_DIR)/include -I$(CUDA_DIR)/include -Isrc/gpu -o $@ $(NVCC_FIXED_DIR)/verdigray_programs_split.cu
build/gpu/programs_split_ir.c: build/gpu/programs_split.optixir
	cd build/gpu && xxd -i -n mrt_programs_split_ir programs_split.optixir > programs_split_ir.c
build/gpu/programs_split_ir.o: build/gpu/programs_split_ir.c
	$(CC) -c -o $@ $<
build/gpu/programs_motion_split.optixir: build/gpu/programs.optixir
	@mkdir -p $(NVCC_FIXED_DIR) && printf '#define MRT_MESH_KEYS 1\n#define MRT_GLASS_SPLIT 1\n#include "programs.cu"\n' > $(NVCC_FIXED_DIR)/.w$$$$ \
		&& mv -f $(NVCC_FIXED_DIR)/.w$$$$ $(NVCC_FIXED_DIR)/verdigray_programs_motion_split.cu
	$(NVCC) $(NVCCFLAGS) -I$(OPTIX_DIR)/include -I$(CUDA_DIR)/include -Isrc/gpu -o $@ $(NVCC_FIXED_DIR)/verdigray_programs_motion_split.cu
build/gpu/programs_motion_split_ir.c: build/gpu/programs_motion_split.optixir
	cd build/gpu && xxd -i -n mrt_programs_motion_split_ir programs_motion_split.optixir > programs_motion_split_ir.c
build/gpu/programs_motion_split_ir.o: build/gpu/programs_motion_split_ir.c
	$(CC) -c -o $@ $<

build/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

debug: CXXFLAGS := -O0 -g
debug: clean mray

clean:
	rm -rf build mray

gallery-render: mray
	./gallery-render.sh

MOVIE ?= scenes/movie_copper_orbit.ray
movie: mray
	./movie.py $(MOVIE)

fetch-models:
	./models/fetch-models.sh

fetch-hdri:
	./models/fetch-hdri.sh

fetch-textures:
	./models/fetch-textures.sh

-include $(OBJS:.o=.d)
.PHONY: debug clean gallery-render movie fetch-models fetch-hdri fetch-textures
