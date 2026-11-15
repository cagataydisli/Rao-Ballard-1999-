"""Re-implementation of Rao & Ballard (1999) hierarchical predictive coding."""
import os

# The network uses small matrices (<= 256 x 224); multithreaded BLAS is ~25x slower here
# and oversubscribes the CPU when sweeps run in parallel. Must be set before numpy loads.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
