# MoRayTracer: plain Makefile, no dependencies beyond a C++ compiler and pthreads.
#   make            optimised build -> ./mray   (-O3 -march=native -flto: tuned to THIS cpu;
#                   for a portable binary:  make CXXFLAGS="-O2" LDFLAGS="")
#   make debug      -O0 -g build    -> ./mray
#   make clean
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -flto
LDFLAGS  ?= -O3 -march=native -flto
override CXXFLAGS += -std=gnu++17 -Wall -Wextra -Wno-unused-parameter -MMD -MP -Isrc/libgm -Isrc
LDLIBS   := -lm -pthread

SRCS := $(wildcard src/*.cc) $(wildcard src/libgm/*.cc)
OBJS := $(SRCS:%.cc=build/%.o)

mray: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

build/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

debug: CXXFLAGS := -O0 -g
debug: clean mray

clean:
	rm -rf build mray

-include $(OBJS:.o=.d)
.PHONY: debug clean
