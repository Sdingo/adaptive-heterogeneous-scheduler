"""
Adaptive Heterogeneous Scheduler

Runtime scheduler that uses ML models to predict CPU and GPU execution times
and automatically routes operations to the faster device.

Based on adaptive scheduling techniques from heterogeneous computing research.
"""

import numpy as np
import time
from typing import Dict, Tuple, Optional, Callable
from collections import deque

from .operations import CPUOperations, GPUOperations
from .models import PerformancePredictor
from .features import FeatureExtractor


class AdaptiveScheduler:
    """
    Adaptive scheduler for heterogeneous CPU-GPU systems.
    
    Makes runtime decisions about where to execute operations based on
    ML predictions of execution time.
    """
    
    def __init__(
        self,
        predictor: PerformancePredictor,
        feature_extractor: FeatureExtractor,
        logging: bool = True,
        max_log_size: int = 1000
    ):
        """
        Initialize adaptive scheduler.
        
        Args:
            predictor: Trained performance prediction models
            feature_extractor: Feature extraction system
            logging: Whether to log decisions and actual performance
            max_log_size: Maximum number of logs to keep in memory
        """
        if not predictor.is_trained:
            raise ValueError("Predictor must be trained before use in scheduler")
        
        self.predictor = predictor
        self.feature_extractor = feature_extractor
        self.logging = logging
        
        # Initialize operation handlers
        self.cpu_ops = CPUOperations()
        self.gpu_ops = GPUOperations()
        
        # Performance logging
        self.decision_log = deque(maxlen=max_log_size)
        
        # Statistics
        self.stats = {
            'total_operations': 0,
            'cpu_executions': 0,
            'gpu_executions': 0,
            'correct_decisions': 0,
            'total_time_saved': 0.0,
            'total_cpu_time': 0.0,
            'total_gpu_time': 0.0
        }
    
    def schedule(
        self,
        operation: str,
        size: int,
        dtype: str = 'float32',
        sparsity: float = 0.0,
        verbose: bool = False
    ) -> Tuple[any, str, Dict]:
        """
        Schedule and execute an operation on CPU or GPU.
        
        Args:
            operation: Operation name
            size: Matrix size
            dtype: Data type
            sparsity: Sparsity level
            verbose: Print decision details
            
        Returns:
            Tuple of (result, device_chosen, decision_info)
        """
        # 1. Extract features
        features_dict = {
            'operation': operation,
            'size': size,
            'dtype': dtype,
            'sparsity': sparsity
        }
        
        # Create temporary DataFrame for feature extraction
        import pandas as pd
        temp_df = pd.DataFrame([features_dict])
        temp_df = self.feature_extractor.extract_features(temp_df)
        
        # Get feature vector
        X, _, _, _ = self.feature_extractor.prepare_ml_features(temp_df)
        
        # 2. Predict execution times
        cpu_pred, gpu_pred = self.predictor.predict_single(X[0])
        
        # 3. Make decision
        if gpu_pred < cpu_pred:
            device = 'gpu'
            predicted_time = gpu_pred
        else:
            device = 'cpu'
            predicted_time = cpu_pred
        
        predicted_speedup = cpu_pred / gpu_pred if gpu_pred > 0 else 1.0
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Scheduling Decision for: {operation}({size}x{size})")
            print(f"{'='*60}")
            print(f"Predicted CPU time: {cpu_pred:.6f}s")
            print(f"Predicted GPU time: {gpu_pred:.6f}s")
            print(f"Decision: {device.upper()}")
            print(f"Predicted speedup: {predicted_speedup:.2f}x")
            print(f"{'='*60}\n")
        
        # 4. Execute operation
        start_time = time.perf_counter()
        
        if device == 'cpu':
            cpu_method = getattr(self.cpu_ops, operation)
            actual_time, memory = cpu_method(size, dtype)
            result = f"CPU_result_{operation}"
            self.stats['cpu_executions'] += 1
            self.stats['total_cpu_time'] += actual_time
        else:
            gpu_method = getattr(self.gpu_ops, operation)
            result_tuple = gpu_method(size, dtype)
            if result_tuple is not None:
                actual_time, memory = result_tuple
                result = f"GPU_result_{operation}"
                self.stats['gpu_executions'] += 1
                self.stats['total_gpu_time'] += actual_time
            else:
                # Fallback to CPU if GPU not available
                cpu_method = getattr(self.cpu_ops, operation)
                actual_time, memory = cpu_method(size, dtype)
                result = f"CPU_result_{operation}_fallback"
                device = 'cpu_fallback'
                self.stats['cpu_executions'] += 1
                self.stats['total_cpu_time'] += actual_time
        
        end_time = time.perf_counter()
        
        # 5. Log decision and actual performance
        decision_info = {
            'operation': operation,
            'size': size,
            'dtype': dtype,
            'device_chosen': device,
            'predicted_cpu_time': cpu_pred,
            'predicted_gpu_time': gpu_pred,
            'predicted_speedup': predicted_speedup,
            'actual_time': actual_time,
            'prediction_error': abs(predicted_time - actual_time),
            'prediction_error_pct': abs(predicted_time - actual_time) / actual_time * 100 if actual_time > 0 else 0
        }
        
        if self.logging:
            self.decision_log.append(decision_info)
        
        self.stats['total_operations'] += 1
        
        return result, device, decision_info
    
    def get_statistics(self) -> Dict:
        """Get scheduler statistics"""
        stats = self.stats.copy()
        
        if stats['total_operations'] > 0:
            stats['cpu_usage_pct'] = stats['cpu_executions'] / stats['total_operations'] * 100
            stats['gpu_usage_pct'] = stats['gpu_executions'] / stats['total_operations'] * 100
        else:
            stats['cpu_usage_pct'] = 0
            stats['gpu_usage_pct'] = 0
        
        return stats
    
    def get_decision_log(self) -> list:
        """Get logged decisions"""
        return list(self.decision_log)
    
    def print_statistics(self):
        """Print scheduler statistics"""
        stats = self.get_statistics()
        
        print("\n" + "="*80)
        print("ADAPTIVE SCHEDULER STATISTICS")
        print("="*80)
        print(f"Total operations scheduled: {stats['total_operations']}")
        print(f"\nDevice Usage:")
        print(f"  CPU executions: {stats['cpu_executions']} ({stats['cpu_usage_pct']:.1f}%)")
        print(f"  GPU executions: {stats['gpu_executions']} ({stats['gpu_usage_pct']:.1f}%)")
        print(f"\nTotal Execution Time:")
        print(f"  CPU time: {stats['total_cpu_time']:.4f}s")
        print(f"  GPU time: {stats['total_gpu_time']:.4f}s")
        print(f"  Combined: {stats['total_cpu_time'] + stats['total_gpu_time']:.4f}s")
        print("="*80)
    
    def reset_statistics(self):
        """Reset all statistics and logs"""
        self.decision_log.clear()
        self.stats = {
            'total_operations': 0,
            'cpu_executions': 0,
            'gpu_executions': 0,
            'correct_decisions': 0,
            'total_time_saved': 0.0,
            'total_cpu_time': 0.0,
            'total_gpu_time': 0.0
        }


class BaselineScheduler:
    """
    Baseline scheduling strategies for comparison.
    
    Implements:
    - Always CPU
    - Always GPU
    - Size threshold (simple heuristic)
    - Oracle (perfect predictor - theoretical upper bound)
    """
    
    def __init__(self, strategy: str = 'always_cpu', threshold: int = 1000):
        """
        Initialize baseline scheduler.
        
        Args:
            strategy: 'always_cpu', 'always_gpu', 'size_threshold', or 'oracle'
            threshold: Size threshold for 'size_threshold' strategy
        """
        self.strategy = strategy
        self.threshold = threshold
        
        self.cpu_ops = CPUOperations()
        self.gpu_ops = GPUOperations()
        
        # For oracle: need actual CPU and GPU times
        self.oracle_data = None
    
    def set_oracle_data(self, oracle_data: Dict):
        """
        Set ground truth data for oracle strategy.
        
        Args:
            oracle_data: Dict mapping (operation, size, dtype) to (cpu_time, gpu_time)
        """
        self.oracle_data = oracle_data
    
    def schedule(
        self,
        operation: str,
        size: int,
        dtype: str = 'float32'
    ) -> Tuple[any, str, float]:
        """
        Schedule operation using baseline strategy.
        
        Args:
            operation: Operation name
            size: Matrix size
            dtype: Data type
            
        Returns:
            Tuple of (result, device_used, execution_time)
        """
        # Determine device based on strategy
        if self.strategy == 'always_cpu':
            device = 'cpu'
        elif self.strategy == 'always_gpu':
            device = 'gpu'
        elif self.strategy == 'size_threshold':
            device = 'gpu' if size >= self.threshold else 'cpu'
        elif self.strategy == 'oracle':
            if self.oracle_data is None:
                raise ValueError("Oracle data not set. Call set_oracle_data() first.")
            
            key = (operation, size, dtype)
            if key in self.oracle_data:
                cpu_time, gpu_time = self.oracle_data[key]
                device = 'gpu' if gpu_time < cpu_time else 'cpu'
            else:
                # Fallback to CPU if no oracle data
                device = 'cpu'
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        # Execute
        if device == 'cpu':
            cpu_method = getattr(self.cpu_ops, operation)
            actual_time, _ = cpu_method(size, dtype)
            result = f"CPU_result_{operation}"
        else:
            gpu_method = getattr(self.gpu_ops, operation)
            result_tuple = gpu_method(size, dtype)
            if result_tuple is not None:
                actual_time, _ = result_tuple
                result = f"GPU_result_{operation}"
            else:
                # Fallback to CPU
                cpu_method = getattr(self.cpu_ops, operation)
                actual_time, _ = cpu_method(size, dtype)
                result = f"CPU_result_{operation}_fallback"
                device = 'cpu_fallback'
        
        return result, device, actual_time


def compare_schedulers(
    workload: list,
    adaptive_scheduler: AdaptiveScheduler,
    verbose: bool = True
) -> Dict:
    """
    Compare adaptive scheduler against baseline strategies.
    
    Args:
        workload: List of (operation, size, dtype) tuples
        adaptive_scheduler: Trained adaptive scheduler
        verbose: Print comparison results
        
    Returns:
        Dictionary with comparison metrics
    """
    # Strategies to compare
    strategies = {
        'adaptive_ml': adaptive_scheduler,
        'always_cpu': BaselineScheduler('always_cpu'),
        'always_gpu': BaselineScheduler('always_gpu'),
        'size_threshold_500': BaselineScheduler('size_threshold', threshold=500),
        'size_threshold_1000': BaselineScheduler('size_threshold', threshold=1000),
    }
    
    results = {}
    
    if verbose:
        print("\n" + "="*80)
        print("SCHEDULER COMPARISON")
        print("="*80)
        print(f"Workload size: {len(workload)} operations\n")
    
    for strategy_name, scheduler in strategies.items():
        total_time = 0.0
        device_counts = {'cpu': 0, 'gpu': 0}
        
        for operation, size, dtype in workload:
            if strategy_name == 'adaptive_ml':
                _, device, info = scheduler.schedule(operation, size, dtype, verbose=False)
                exec_time = info['actual_time']
            else:
                _, device, exec_time = scheduler.schedule(operation, size, dtype)
            
            total_time += exec_time
            device_counts[device] = device_counts.get(device, 0) + 1
        
        results[strategy_name] = {
            'total_time': total_time,
            'device_counts': device_counts
        }
        
        if verbose:
            print(f"{strategy_name:25s}: {total_time:.4f}s (CPU: {device_counts.get('cpu', 0)}, GPU: {device_counts.get('gpu', 0)})")
    
    # Calculate speedups
    adaptive_time = results['adaptive_ml']['total_time']
    
    if verbose:
        print(f"\n{'Speedup vs Adaptive ML':25s}:")
        for strategy_name in ['always_cpu', 'always_gpu', 'size_threshold_1000']:
            baseline_time = results[strategy_name]['total_time']
            speedup = baseline_time / adaptive_time
            print(f"  vs {strategy_name:20s}: {speedup:.2f}x")
        print("="*80)
    
    return results