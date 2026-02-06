"""
Phase 3: System Evaluation

Evaluates the adaptive scheduler against baseline strategies on test workloads.

Usage:
    python scripts/3_evaluate_system.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import pandas as pd
from src.models import PerformancePredictor
from src.features import FeatureExtractor
from src.scheduler import AdaptiveScheduler, compare_schedulers
from src.operations import AVAILABLE_OPERATIONS


def create_test_workload(workload_type='mixed'):
    """
    Create test workload.
    
    Args:
        workload_type: 'small', 'large', 'mixed'
        
    Returns:
        List of (operation, size, dtype) tuples
    """
    if workload_type == 'small':
        # Small matrices - CPU should win
        workload = [
            ('matrix_multiply', 100, 'float32'),
            ('matrix_add', 200, 'float32'),
            ('element_wise_ops', 150, 'float32'),
            ('matrix_transpose', 100, 'float32'),
        ] * 5
    
    elif workload_type == 'large':
        # Large matrices - GPU should win
        workload = [
            ('matrix_multiply', 3000, 'float32'),
            ('conv2d', 2000, 'float32'),
            ('element_wise_ops', 5000, 'float32'),
            ('matrix_multiply', 4000, 'float32'),
        ] * 5
    
    else:  # mixed
        # Mixed workload - adaptive scheduler should excel
        workload = [
            # Small (CPU favored)
            ('matrix_add', 100, 'float32'),
            ('matrix_transpose', 200, 'float32'),
            
            # Medium (borderline)
            ('matrix_multiply', 500, 'float32'),
            ('element_wise_ops', 1000, 'float32'),
            
            # Large (GPU favored)
            ('matrix_multiply', 3000, 'float32'),
            ('conv2d', 2000, 'float32'),
            
            # Very large (definitely GPU)
            ('matrix_multiply', 5000, 'float32'),
            
            # More small
            ('reduction_ops', 100, 'float32'),
            ('matrix_add', 150, 'float32'),
            
            # More large
            ('element_wise_ops', 4000, 'float32'),
        ] * 3
    
    return workload


def main():
    parser = argparse.ArgumentParser(description='Evaluate adaptive scheduler')
    parser.add_argument('--model', type=str, default='data/models/predictor',
                       help='Path prefix to trained models')
    parser.add_argument('--workload', type=str, default='mixed',
                       choices=['small', 'large', 'mixed'],
                       help='Type of test workload')
    parser.add_argument('--output', type=str, default='results/tables/evaluation_results.csv',
                       help='Output results CSV')
    
    args = parser.parse_args()
    
    print("="*80)
    print("PHASE 3: SYSTEM EVALUATION")
    print("="*80)
    
    # Load trained models
    print(f"\nLoading trained models from: {args.model}")
    predictor = PerformancePredictor()
    predictor.load(args.model)
    
    feature_extractor = FeatureExtractor()
    feature_extractor.load(args.model + '_features.pkl')
    
    print("✓ Models loaded successfully")
    
    # Create adaptive scheduler
    scheduler = AdaptiveScheduler(predictor, feature_extractor, logging=True)
    
    # Create test workload
    print(f"\nCreating {args.workload} workload...")
    workload = create_test_workload(args.workload)
    print(f"✓ Workload size: {len(workload)} operations")
    
    # Run comparison
    print("\nRunning scheduler comparison...")
    results = compare_schedulers(workload, scheduler, verbose=True)
    
    # Print scheduler statistics
    scheduler.print_statistics()
    
    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results_df = pd.DataFrame(results).T
    results_df.to_csv(args.output)
    print(f"\n✓ Results saved to: {args.output}")
    
    print(f"\n✓ Phase 3 complete!")
    print("\nNext step: python scripts/4_generate_plots.py")


if __name__ == '__main__':
    main()