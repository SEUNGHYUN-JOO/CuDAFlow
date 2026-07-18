NVCC     ?= nvcc
ARCH     ?= sm_86
NVFLAGS  := -O3 -std=c++17 -arch=$(ARCH) --use_fast_math -lineinfo
SRC_CU   := src/geom.cu src/flux.cu src/bc.cu src/implicit.cu src/assembly.cu src/amr.cu src/stats.cu src/adjoint.cu src/design.cu src/particles.cu src/mg.cu src/dadi.cu src/cuad_sa.cu src/cuad_jac.cu src/main.cu
SRC_CPP  := src/io.cpp src/overset.cpp
OBJ      := $(SRC_CU:.cu=.o) $(SRC_CPP:.cpp=.o) src/adjoint_petsc.o

# PETSc (double) for the adjoint linear solve; cudaflow flow stays FP32.
PETSC_DIR  ?= /opt/petsc
PETSC_ARCH ?= arch-linux-opt
MPI_INC    ?= /usr/lib/x86_64-linux-gnu/openmpi/include
MPI_LIB    ?= /usr/lib/x86_64-linux-gnu/openmpi/lib
PETSC_INC  := -I$(PETSC_DIR)/include -I$(PETSC_DIR)/$(PETSC_ARCH)/include -I$(MPI_INC)
PETSC_LIB  := -L$(PETSC_DIR)/$(PETSC_ARCH)/lib -Xlinker -rpath=$(PETSC_DIR)/$(PETSC_ARCH)/lib -lpetsc \
              -L$(MPI_LIB) -Xlinker -rpath=$(MPI_LIB) -lmpi

cudaflow: $(OBJ)
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcublas $(PETSC_LIB)

src/adjoint_petsc.o: src/adjoint_petsc.cpp src/common.h
	g++ -O3 -std=c++17 $(PETSC_INC) -c $< -o $@

%.o: %.cu src/common.h src/metrics.cuh
	$(NVCC) $(NVFLAGS) -c $< -o $@

%.o: %.cpp src/common.h src/metrics.cuh
	$(NVCC) $(NVFLAGS) -c $< -o $@

# cuad-generated SA-source adjoint: regenerate from the primal with the cuad tool
CUAD := cuad/cuad
$(CUAD):
	cd cuad && ./build.sh
cuad-gen: $(CUAD)
	$(CUAD)    src/cuad_sa_src.cu > src/cuad_sa_d.cuh
	$(CUAD) -r src/cuad_sa_src.cu > src/cuad_sa_b.cuh
	@echo "regenerated src/cuad_sa_{d,b}.cuh from src/cuad_sa_src.cu"

src/cuad_sa.o: src/cuad_sa_src.cu src/cuad_sa_d.cuh src/cuad_sa_b.cuh src/cuad_rt.h

clean:
	rm -f cudaflow src/*.o

.PHONY: clean cuad-gen
