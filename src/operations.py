"""
CPU and GPU operation implementations for benchmarking.

This module provides implementations of common scientific computing
operations on both CPU (NumPy) and GPU (PyTorch) for performance
comparison and profiling.

Based on standard benchmarking practices from heterogeneous computing literature.
"""

import numpy as np
import time
import psutil
import os
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class CPUOperations:
    """
    Matrix and tensor operations using NumPy (CPU).
    
    All operations return (execution_time_seconds, memory_used_mb).
    """
    
    @staticmethod
    def matrix_multiply(size: int, dtype: str = 'float32') -> Tuple[float, float]:
        """
        Perform matrix multiplication: C = A @ B
        
        Args:
            size: Matrix dimension (size x size)
            dtype: Data type ('float32', 'float16', 'int32')
            
        Returns:
            (execution_time, memory_used_mb)
        """
        np_dtype = getattr(np, dtype)
        A = np.random.rand(size, size).astype(np_dtype)
        B = np.random.rand(size, size).astype(np_dtype)
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 ** 2)
        
        start_time = time.perf_counter()
        C = np.matmul(A, B)
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 ** 2)
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    @staticmethod
    def matrix_add(size: int, dtype: str = 'float32') -> Tuple[float, float]:
        """Matrix addition: C = A + B"""
        np_dtype = getattr(np, dtype)
        A = np.random.rand(size, size).astype(np_dtype)
        B = np.random.rand(size, size).astype(np_dtype)
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 ** 2)
        
        start_time = time.perf_counter()
        C = A + B
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 ** 2)
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    @staticmethod
    def matrix_transpose(size: int, dtype: str = 'float32') -> Tuple[float, float]:
        """Matrix transpose: B = A^T"""
        np_dtype = getattr(np, dtype)
        A = np.random.rand(size, size).astype(np_dtype)
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 ** 2)
        
        start_time = time.perf_counter()
        B = A.T.copy()  # Copy forces actual memory reallocation
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 ** 2)
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    @staticmethod
    def element_wise_ops(size: int, dtype: str = 'float32') -> Tuple[float, float]:
        """Element-wise math: sin(A) + cos(A) + sqrt(A)"""
        np_dtype = getattr(np, dtype)
        A = np.random.rand(size, size).astype(np_dtype) + 0.1  # Avoid sqrt(0)
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 ** 2)
        
        start_time = time.perf_counter()
        B = np.sin(A) + np.cos(A) + np.sqrt(A)
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 ** 2)
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    @staticmethod
    def reduction_ops(size: int, dtype: str = 'float32') -> Tuple[float, float]:
        """Reduction operations: sum, mean, max"""
        np_dtype = getattr(np, dtype)
        A = np.random.rand(size, size).astype(np_dtype)
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 ** 2)
        
        start_time = time.perf_counter()
        s = np.sum(A)
        m = np.mean(A)
        mx = np.max(A)
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 ** 2)
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    @staticmethod
    def conv2d(size: int, dtype: str = 'float32') -> Tuple[float, float]:
        """2D convolution using scipy"""
        from scipy import signal
        
        np_dtype = getattr(np, dtype)
        image = np.random.rand(size, size).astype(np_dtype)
        kernel = np.random.rand(3, 3).astype(np_dtype)
        
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024 ** 2)
        
        start_time = time.perf_counter()
        result = signal.convolve2d(image, kernel, mode='same')
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 ** 2)
        
        return end_time - start_time, max(0, mem_after - mem_before)


class GPUOperations:
    """
    Matrix and tensor operations using PyTorch (GPU).
    
    Falls back to CPU if GPU unavailable.
    All operations return (execution_time_seconds, memory_used_mb) or None if GPU unavailable.
    """
    
    def __init__(self):
        """Initialize GPU operations handler"""
        self.gpu_available = False
        self.torch = None
        self.device = None
        self.gpu_name = None
        self.gpu_memory_gb = 0
        
        try:
            import torch
            self.torch = torch
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.gpu_available = torch.cuda.is_available()
            
            if self.gpu_available:
                self.gpu_name = torch.cuda.get_device_name(0)
                self.gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"✓ GPU detected: {self.gpu_name} ({self.gpu_memory_gb:.2f} GB)")
            else:
                print("⚠ No GPU detected. Running in CPU-only mode.")
                
        except (ImportError, OSError, RuntimeError) as e:
            print(f"⚠ PyTorch initialization failed: {type(e).__name__}")
            print("⚠ Running in CPU-only mode. GPU operations will be skipped.")
            self.gpu_available = False
            self.torch = None
        
    def _warmup(self):
        """Warmup GPU to avoid cold-start overhead"""
        if self.gpu_available:
            # Small operation to initialize CUDA context
            x = self.torch.rand(100, 100, device=self.device)
            y = self.torch.matmul(x, x)
            self.torch.cuda.synchronize()
            del x, y
    
    def matrix_multiply(self, size: int, dtype: str = 'float32') -> Optional[Tuple[float, float]]:
        """Matrix multiplication on GPU"""
        if not self.gpu_available:
            return None
        
        torch_dtype = getattr(self.torch, dtype)
        
        # Create tensors on GPU
        A = self.torch.rand(size, size, device=self.device, dtype=torch_dtype)
        B = self.torch.rand(size, size, device=self.device, dtype=torch_dtype)
        
        mem_before = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        # Warmup to avoid initialization overhead
        _ = self.torch.matmul(A, B)
        self.torch.cuda.synchronize()
        
        # Actual measurement
        start_time = time.perf_counter()
        C = self.torch.matmul(A, B)
        self.torch.cuda.synchronize()  # Critical for accurate timing
        end_time = time.perf_counter()
        
        mem_after = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        # Cleanup
        del A, B, C
        self.torch.cuda.empty_cache()
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    def matrix_add(self, size: int, dtype: str = 'float32') -> Optional[Tuple[float, float]]:
        """Matrix addition on GPU"""
        if not self.gpu_available:
            return None
        
        torch_dtype = getattr(self.torch, dtype)
        A = self.torch.rand(size, size, device=self.device, dtype=torch_dtype)
        B = self.torch.rand(size, size, device=self.device, dtype=torch_dtype)
        
        mem_before = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        start_time = time.perf_counter()
        C = A + B
        self.torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        mem_after = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        del A, B, C
        self.torch.cuda.empty_cache()
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    def matrix_transpose(self, size: int, dtype: str = 'float32') -> Optional[Tuple[float, float]]:
        """Matrix transpose on GPU"""
        if not self.gpu_available:
            return None
        
        torch_dtype = getattr(self.torch, dtype)
        A = self.torch.rand(size, size, device=self.device, dtype=torch_dtype)
        
        mem_before = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        start_time = time.perf_counter()
        B = A.T.contiguous()  # Contiguous forces memory reallocation
        self.torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        mem_after = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        del A, B
        self.torch.cuda.empty_cache()
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    def element_wise_ops(self, size: int, dtype: str = 'float32') -> Optional[Tuple[float, float]]:
        """Element-wise operations on GPU"""
        if not self.gpu_available:
            return None
        
        torch_dtype = getattr(self.torch, dtype)
        A = self.torch.rand(size, size, device=self.device, dtype=torch_dtype) + 0.1
        
        mem_before = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        start_time = time.perf_counter()
        B = self.torch.sin(A) + self.torch.cos(A) + self.torch.sqrt(A)
        self.torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        mem_after = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        del A, B
        self.torch.cuda.empty_cache()
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    def reduction_ops(self, size: int, dtype: str = 'float32') -> Optional[Tuple[float, float]]:
        """Reduction operations on GPU"""
        if not self.gpu_available:
            return None
        
        torch_dtype = getattr(self.torch, dtype)
        A = self.torch.rand(size, size, device=self.device, dtype=torch_dtype)
        
        mem_before = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        start_time = time.perf_counter()
        s = self.torch.sum(A)
        m = self.torch.mean(A)
        mx = self.torch.max(A)
        self.torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        mem_after = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        del A, s, m, mx
        self.torch.cuda.empty_cache()
        
        return end_time - start_time, max(0, mem_after - mem_before)
    
    def conv2d(self, size: int, dtype: str = 'float32') -> Optional[Tuple[float, float]]:
        """2D convolution on GPU using PyTorch"""
        if not self.gpu_available:
            return None
        
        torch_dtype = getattr(self.torch, dtype)
        
        # Input: batch_size=1, channels=1, height=size, width=size
        image = self.torch.rand(1, 1, size, size, device=self.device, dtype=torch_dtype)
        
        # Conv layer: 1 input channel, 16 output channels, 3x3 kernel
        conv = self.torch.nn.Conv2d(1, 16, kernel_size=3, padding=1).to(self.device)
        
        mem_before = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        # Warmup
        _ = conv(image)
        self.torch.cuda.synchronize()
        
        # Measure
        start_time = time.perf_counter()
        result = conv(image)
        self.torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        mem_after = self.torch.cuda.memory_allocated() / (1024 ** 2)
        
        del image, conv, result
        self.torch.cuda.empty_cache()
        
        return end_time - start_time, max(0, mem_after - mem_before)


# List of all available operations
AVAILABLE_OPERATIONS = [
    'matrix_multiply',
    'matrix_add',
    'matrix_transpose',
    'element_wise_ops',
    'reduction_ops',
    'conv2d'
]