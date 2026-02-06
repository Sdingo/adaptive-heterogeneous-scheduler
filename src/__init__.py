"""
Adaptive Heterogeneous Scheduler

A machine learning-based system for runtime workload scheduling
on heterogeneous CPU-GPU computing systems.

Based on research in heterogeneous computing and adaptive scheduling.
"""

__version__ = "1.0.0"
__author__ = "Phiwokuhle Kunene"
__email__ = "sdingokunene@gmail.com"

from .scheduler import AdaptiveScheduler
from .profiler import HeterogeneousProfiler
from .operations import CPUOperations, GPUOperations

__all__ = [
    'AdaptiveScheduler',
    'HeterogeneousProfiler',
    'CPUOperations',
    'GPUOperations',
]