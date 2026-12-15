"""KAREN v0.3.0: speech emotion recognition (DSP, classical models, CNN)."""

from karen.audio import resources

resources.apply_env_limits()  # at most 2 BLAS/OpenMP/numba threads (override with KAREN_AUDIO_THREADS)
