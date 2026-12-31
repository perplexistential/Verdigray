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
  # STEP_CLOCK=1 (mrt-223, to measure only): the card's programs time each step (gpu/programs.cu stepTook)
  ifeq ($(STEP_CLOCK),1)
    override CXXFLAGS += -DMRT_STEP_CLOCK
    override NVCCFLAGS += -DMRT_STEP_CLOCK
  endif
  LDLIBS   += -L$(CUDA_DIR)/lib64 -L$(CUDA_DIR)/lib -lcudart_static -ldl -lrt
  SRCS     += src/gpu/gpu_host.cc
  $(info mray: GPU=1: building mray --gpu (CUDA $(CUDA_DIR), OptiX $(OPTIX_DIR)))
endif
SWITCH_IR := programs_split programs_motion_split \
	programs_split_wax_gloss_join_all programs_motion_split_wax_gloss_join_all \
	programs_split_wax_gloss_join_all_lens programs_motion_split_wax_gloss_join_all_lens \
	programs_split_wax_gloss_join_all_spec programs_motion_split_wax_gloss_join_all_spec \
	programs_split_wax_gloss_join_all_lens_spec programs_motion_split_wax_gloss_join_all_lens_spec \
	programs_split_rough programs_motion_split_rough \
	programs_split_aim programs_motion_split_aim programs_split_rough_aim programs_motion_split_rough_aim \
	programs_split_wax_gloss_eye programs_motion_split_wax_gloss_eye programs_split_wax_gloss_eye_lens programs_motion_split_wax_gloss_eye_lens
OBJS := $(SRCS:%.cc=build/%.o)
ifeq ($(GPU),1)
  OBJS += build/gpu/programs_ir.o build/gpu/programs_motion_ir.o $(SWITCH_IR:%=build/gpu/%_ir.o)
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
build/gpu/programs.optixir: src/gpu/programs.cu $(wildcard src/gpu/*.cuh) $(wildcard src/gpu/shared/*.h) src/camera_optics.h src/glare_aim.h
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
# programs.cu with a switch's code, for the pictures that use it; all others keep the IRs above,
#  without that code (gpu_host.cc makePipeline; topics/gpu-byte-identity-merged-branch-codegen).
#  _split: both ways at glass (MRT_GLASS_SPLIT, mrt-168). _rough: light samples for rough mirrors
#  (MRT_GLOSS_LIGHTS, mrt-184; only with _split). _aim: glare_aimed, and with diffraction the wavelengths shared over the pixel (MRT_CAMERA_AIM,
#  mrt-186; only with _split). _split_wax_gloss_join_all: every picture with lamp paths (MRT_LAMP_ALL, mrt-180,
#  with the lamp paths' wax, glossy surfaces, lamp images, lens and rough mirrors: MRT_LAMP_WAX, MRT_LAMP_GLOSS,
#  MRT_MESH_JOIN, MRT_LAMP_LENS, MRT_GLOSS_LIGHTS; LaunchParams says which are on); _lens: the same for
#  cameras with stars, glare or diffraction (MRT_CAMERA_LENS, mrt-179, with _aim's); _spec: the same in a spectral scene (MRT_LAMP_SPECTRAL, mrt-201). _split_wax_gloss_eye: the lamps seen
#  through a lens joined to it (MRT_LAMP_LENS, mrt-181's lens_lamps) in a picture without lamp paths, and a traced lens's
#  colours each in the pixel they land in (mrt-202); _lens likewise.
#  The words of a name are its defines. (mrt-193: lamp paths always go everywhere; the programs with some of
#  their code alone, _wax, _gloss and _join without _all, are gone)
$(SWITCH_IR:%=build/gpu/%.optixir): build/gpu/%.optixir: build/gpu/programs.optixir
	@mkdir -p $(NVCC_FIXED_DIR) && printf '$(if $(findstring _motion,$*),#define MRT_MESH_KEYS 1\n)$(if $(findstring _split,$*),#define MRT_GLASS_SPLIT 1\n)$(if $(findstring _wax,$*),#define MRT_LAMP_WAX 1\n)$(if $(findstring _gloss,$*),#define MRT_LAMP_GLOSS 1\n)$(if $(findstring _join,$*),#define MRT_MESH_JOIN 1\n)$(if $(findstring _all,$*),#define MRT_LAMP_ALL 1\n)$(if $(findstring _spec,$*),#define MRT_LAMP_SPECTRAL 1\n)$(if $(findstring _lens,$*),#define MRT_CAMERA_LENS 1\n)$(if $(findstring _eye,$*)$(findstring _all,$*),#define MRT_LAMP_LENS 1\n)$(if $(findstring _rough,$*)$(findstring _eye,$*)$(findstring _all,$*),#define MRT_GLOSS_LIGHTS 1\n)$(if $(findstring _aim,$*)$(findstring _lens,$*),#define MRT_CAMERA_AIM 1\n)#include "programs.cu"\n' \
		> $(NVCC_FIXED_DIR)/.w$$$$ && mv -f $(NVCC_FIXED_DIR)/.w$$$$ $(NVCC_FIXED_DIR)/verdigray_$*.cu
	$(NVCC) $(NVCCFLAGS) -I$(OPTIX_DIR)/include -I$(CUDA_DIR)/include -Isrc/gpu -o $@ $(NVCC_FIXED_DIR)/verdigray_$*.cu
$(SWITCH_IR:%=build/gpu/%_ir.c): build/gpu/%_ir.c: build/gpu/%.optixir
	cd build/gpu && xxd -i -n mrt_$*_ir $*.optixir > $*_ir.c
$(SWITCH_IR:%=build/gpu/%_ir.o): build/gpu/%_ir.o: build/gpu/%_ir.c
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

# compares the meshes of two scenes bit for bit, no picture (mrt-195: a mesh as text and as raw files)
tools/mesh_same: tools/mesh_same.cc $(filter-out build/src/mray.o,$(OBJS))
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)
