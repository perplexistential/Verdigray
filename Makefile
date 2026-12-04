# MoRayTracer: plain Makefile. Needs a C++ compiler and pthreads; Embree 4 and OIDN 2 are optional.
#   make            optimised build -> ./mray   (-O3 -march=native -flto: tuned to THIS cpu;
#                   for a portable binary:  make CXXFLAGS="-O2" LDFLAGS="")
#   make EMBREE=0   build without Embree even if it is installed (OIDN=0: same for Open Image Denoise)
#   make debug      -O0 -g build    -> ./mray
#   make clean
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
# not found -> --denoise says so and writes the image as rendered.
OIDN ?= $(shell printf '\043include <OpenImageDenoise/oidn.hpp>\n' | $(CXX) -x c++ -E - >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(OIDN),1)
  override CXXFLAGS += -DMRAY_HAVE_OIDN
  LDLIBS   += -lOpenImageDenoise
  $(info mray: Open Image Denoise found: --denoise available)
else
  $(info mray: Open Image Denoise not found (or OIDN=0): --denoise unavailable. Install oidn-devel for it.)
endif

SRCS := $(wildcard src/*.cc) $(wildcard src/libgm/*.cc)
OBJS := $(SRCS:%.cc=build/%.o)

# switching EMBREE on/off rebuilds everything; switching OIDN, just denoise.o
EMBREE_STAMP := build/embree.$(EMBREE)
$(OBJS): $(EMBREE_STAMP)
$(EMBREE_STAMP):
	@mkdir -p build && rm -f build/embree.* && touch $@
OIDN_STAMP := build/oidn.$(OIDN)
build/src/denoise.o: $(OIDN_STAMP)
$(OIDN_STAMP):
	@mkdir -p build && rm -f build/oidn.* && touch $@

mray: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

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
