from dataclasses import dataclass
from typing import Callable, List

import gpflow.kernels
import numpy as np


@dataclass(frozen=True)
class RunConfig:
    obj_fun: Callable
    input_dim: int
    fun_dim: int
    kernel: gpflow.kernels.Kernel
    epsilon_vect: np.ndarray
    noise_var: float
    use_sparse: bool
    N: int
    rho: float
    v1: float
    v2: float
    delta: float
    C_k: float
    num_inducing: int = None
    debugging_mode: bool = False
    scale_vh: bool = False
    h_max_limit: int = None


@dataclass(frozen=True)
class EpalConfig:
    input_dim: int
    fun_dim: int
    kernel: gpflow.kernels.Kernel
    epsilon_vect: np.ndarray
    noise_var: float
    use_sparse: bool
    N: int
    rho: float
    v1: float
    v2: float
    delta: float
    C_k: float
    num_inducing: int = None
    debugging_mode: bool = False
    scale_vh: bool = False
    h_max_limit: int = None
