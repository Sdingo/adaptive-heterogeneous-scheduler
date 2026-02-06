"""
Heterogeneous System Profiler

Systematically profiles CPU and GPU performance across various operations,
sizes, data types, and sparsity levels to generate training data for ML models.

Based on benchmarking methodology from heterogeneous computing literature.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import time
import warnings

from .operations import CPUOperations, GPUOperations, AVAILABLE_OPERATIONS

warnings.filterwarnings('ignore')


class HeterogeneousProfiler:
    """
    Profiles CPU and GPU performance for various operations.
    
    Generates comprehensive dataset for ML model training.
    """
    
    def __init__(
        self,
        operations: Optional[List[str]] = None,
        sizes: Optional[List[int]] = None,
        dtypes: Optional[List[str]] = None,
        sparsity_levels: Optional[List[float]] = None,
        iterations: int = 5
    ):
        """
        Initialize profiler with configuration.
        
        Args:
            operations: List of operation names to profile (default: all)
            sizes: Matrix sizes to test (default: [100, 200, 500, 1000, 2000, 3000, 5000])
            dtypes: Data types to test (default: ['float32'])
            sparsity_levels: Sparsity levels for sparse matrices (default: [0.0])
            iterations: Number of iterations per test for averaging (default: 5)
        """
        self.operations = operations or AVAILABLE_OPERATIONS
        self.sizes = sizes or [100, 200, 500, 1000, 2000, 3000, 5000]
        self.dtypes = dtypes or ['float32']
        self.sparsity_levels = sparsity_levels or [0.0]
        self.iterations = iterations
        
        # Initialize operation handlers
        self.cpu_ops = CPUOperations()
        self.gpu_ops = GPUOperations()
        
        # Storage for profiling results
        self.results = []
        
        print("="*80)
        print("Heterogeneous System Profiler Initialized")
        print("="*80)
        print(f"Operations to profile: {len(self.operations)}")
        print(f"Matrix sizes: {self.sizes}")
        print(f"Data types: {self.dtypes}")
        print(f"Sparsity levels: {self.sparsity_levels}")
        print(f"Iterations per test: {self.iterations}")
        print(f"GPU available: {self.gpu_ops.gpu_available}")
        if self.gpu_ops.gpu_available:
            print(f"GPU: {self.gpu_ops.gpu_name}")
        print("="*80)
    
    def profile_single_operation(
        self,
        operation: str,
        size: int,
        dtype: str,
        sparsity: float
    ) -> Dict:
        """
        Profile a single operation configuration.
        
        Args:
            operation: Operation name (e.g., 'matrix_multiply')
            size: Matrix size
            dtype: Data type
            sparsity: Sparsity level (0.0 = dense, 0.9 = 90% zeros)
            
        Returns:
            Dictionary with profiling results
        """
        # Get operation methods
        cpu_method = getattr(self.cpu_ops, operation)
        gpu_method = getattr(self.gpu_ops, operation, None)
        
        # Profile CPU
        cpu_times = []
        cpu_memories = []
        
        for _ in range(self.iterations):
            try:
                exec_time, memory = cpu_method(size, dtype)
                cpu_times.append(exec_time)
                cpu_memories.append(memory)
            except Exception as e:
                print(f"  ⚠ CPU error for {operation}({size}): {e}")
                cpu_times.append(np.nan)
                cpu_memories.append(np.nan)
        
        avg_cpu_time = np.nanmean(cpu_times) if cpu_times else np.nan
        avg_cpu_memory = np.nanmean(cpu_memories) if cpu_memories else np.nan
        
        # Profile GPU
        if gpu_method and self.gpu_ops.gpu_available:
            gpu_times = []
            gpu_memories = []
            
            for _ in range(self.iterations):
                try:
                    result = gpu_method(size, dtype)
                    if result is not None:
                        exec_time, memory = result
                        gpu_times.append(exec_time)
                        gpu_memories.append(memory)
                except Exception as e:
                    print(f"  ⚠ GPU error for {operation}({size}): {e}")
                    gpu_times.append(np.nan)
                    gpu_memories.append(np.nan)
            
            avg_gpu_time = np.nanmean(gpu_times) if gpu_times else np.nan
            avg_gpu_memory = np.nanmean(gpu_memories) if gpu_memories else np.nan
        else:
            avg_gpu_time = np.nan
            avg_gpu_memory = np.nan
        
        # Calculate speedup
        if avg_cpu_time > 0 and avg_gpu_time > 0:
            speedup = avg_cpu_time / avg_gpu_time
        else:
            speedup = np.nan
        
        # Compile results
        result = {
            'operation': operation,
            'size': size,
            'dtype': dtype,
            'sparsity': sparsity,
            'cpu_time': avg_cpu_time,
            'gpu_time': avg_gpu_time,
            'cpu_memory': avg_cpu_memory,
            'gpu_memory': avg_gpu_memory,
            'speedup': speedup,
            'iterations': self.iterations
        }
        
        return result
    
    def profile_all(self, save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Profile all configured operation combinations.
        
        Args:
            save_path: Optional path to save results CSV
            
        Returns:
            DataFrame with all profiling results
        """
        total_tests = (
            len(self.operations) * 
            len(self.sizes) * 
            len(self.dtypes) * 
            len(self.sparsity_levels)
        )
        
        print(f"\nStarting comprehensive profiling: {total_tests} total tests\n")
        
        with tqdm(total=total_tests, desc="Profiling", unit="test") as pbar:
            for operation in self.operations:
                for size in self.sizes:
                    for dtype in self.dtypes:
                        for sparsity in self.sparsity_levels:
                            # Update progress bar
                            pbar.set_postfix({
                                'op': operation[:12],
                                'size': size,
                                'dtype': dtype
                            })
                            
                            # Profile this configuration
                            result = self.profile_single_operation(
                                operation, size, dtype, sparsity
                            )
                            self.results.append(result)
                            
                            pbar.update(1)
        
        # Convert to DataFrame
        df = pd.DataFrame(self.results)
        
        # Save if path provided
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"\n✓ Results saved to: {save_path}")
        
        # Print summary
        self._print_summary(df)
        
        return df
    
    def _print_summary(self, df: pd.DataFrame):
        """Print summary statistics of profiling results"""
        print("\n" + "="*80)
        print("PROFILING SUMMARY")
        print("="*80)
        
        print(f"\nTotal configurations profiled: {len(df)}")
        print(f"Operations: {df['operation'].nunique()}")
        print(f"Size range: {df['size'].min()} - {df['size'].max()}")
        
        if df['cpu_time'].notna().any():
            print(f"\nCPU Performance:")
            print(f"  Time range: {df['cpu_time'].min():.6f}s - {df['cpu_time'].max():.6f}s")
            print(f"  Mean time: {df['cpu_time'].mean():.6f}s")
        
        if df['gpu_time'].notna().any():
            print(f"\nGPU Performance:")
            print(f"  Time range: {df['gpu_time'].min():.6f}s - {df['gpu_time'].max():.6f}s")
            print(f"  Mean time: {df['gpu_time'].mean():.6f}s")
            print(f"\nSpeedup Statistics:")
            print(f"  Mean speedup: {df['speedup'].mean():.2f}x")
            print(f"  Max speedup: {df['speedup'].max():.2f}x")
            print(f"  Min speedup: {df['speedup'].min():.2f}x")
        
        # Operations with best GPU speedup
        if df['speedup'].notna().any():
            print(f"\nTop 3 operations by GPU speedup:")
            top_speedups = df.nlargest(3, 'speedup')[['operation', 'size', 'speedup']]
            for idx, row in top_speedups.iterrows():
                print(f"  {row['operation']:20s} (size={row['size']:5d}): {row['speedup']:.2f}x")
        
        print("\n" + "="*80)
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Get profiling results as DataFrame"""
        return pd.DataFrame(self.results)
    
    def estimate_profiling_time(self) -> float:
        """
        Estimate total profiling time in minutes.
        
        Returns:
            Estimated time in minutes
        """
        total_tests = (
            len(self.operations) * 
            len(self.sizes) * 
            len(self.dtypes) * 
            len(self.sparsity_levels)
        )
        
        # Rough estimate: 2-5 seconds per test depending on size
        avg_test_time = 3.5  # seconds
        total_seconds = total_tests * self.iterations * avg_test_time
        total_minutes = total_seconds / 60
        
        return total_minutes


def quick_profile(
    sizes: Optional[List[int]] = None,
    iterations: int = 3
) -> pd.DataFrame:
    """
    Quick profiling with minimal configuration.
    
    Useful for rapid testing or limited hardware.
    
    Args:
        sizes: Matrix sizes to test (default: [100, 500, 1000, 2000])
        iterations: Iterations per test (default: 3)
        
    Returns:
        DataFrame with profiling results
    """
    sizes = sizes or [100, 500, 1000, 2000]
    
    profiler = HeterogeneousProfiler(
        sizes=sizes,
        dtypes=['float32'],
        sparsity_levels=[0.0],
        iterations=iterations
    )
    
    print(f"\n⚡ Quick Profile Mode")
    print(f"Estimated time: {profiler.estimate_profiling_time():.1f} minutes\n")
    
    df = profiler.profile_all()
    
    return df


def full_profile(
    save_path: str = 'data/raw/profiling_results.csv'
) -> pd.DataFrame:
    """
    Comprehensive profiling with all configurations.
    
    Args:
        save_path: Path to save results
        
    Returns:
        DataFrame with profiling results
    """
    profiler = HeterogeneousProfiler(
        sizes=[100, 200, 500, 1000, 2000, 3000, 5000, 8000],
        dtypes=['float32', 'float16'],
        sparsity_levels=[0.0, 0.5, 0.9],
        iterations=5
    )
    
    print(f"\n🔬 Full Profile Mode")
    print(f"Estimated time: {profiler.estimate_profiling_time():.1f} minutes")
    print(f"Results will be saved to: {save_path}\n")
    
    df = profiler.profile_all(save_path=save_path)
    
    return df