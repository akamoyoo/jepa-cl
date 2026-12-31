set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mj=$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("mujoco").submodule_search_locations)))')
g++ -O3 -std=c++17 -fopenmp -shared -fPIC native.cpp -I"$mj/include" "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o native.so
