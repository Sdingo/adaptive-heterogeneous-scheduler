"""
Phase 1: Data Collection

Profiles CPU and GPU performance across various operations and configurations.
Generates training dataset for ML models.

Usage:
    python scripts/1_collect_data.py
    python scripts/1_collect_data.py --quick  # Quick mode for testing
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
from src.profiler import HeterogeneousProfiler, quick_profile, full_profile


def main():
    parser = argparse.ArgumentParser(description='Collect profiling data')
    parser.add_argument('--quick', action='store_true',
                       help='Quick mode with fewer tests (for testing)')
    parser.add_argument('--output', type=str, default='data/raw/profiling_results.csv',
                       help='Output CSV file path')
    parser.add_argument('--sizes', nargs='+', type=int,
                       default=None,
                       help='Custom matrix sizes to test')
    
    args = parser.parse_args()
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    print("="*80)
    print("PHASE 1: DATA COLLECTION")
    print("="*80)
    
    if args.quick:
        print("\n⚡ Running in QUICK mode (for testing)")
        df = quick_profile(sizes=args.sizes or [100, 500, 1000, 2000])
    else:
        print("\n🔬 Running in FULL mode (comprehensive profiling)")
        if args.sizes:
            profiler = HeterogeneousProfiler(sizes=args.sizes, iterations=5)
            df = profiler.profile_all(save_path=args.output)
        else:
            df = full_profile(save_path=args.output)
    
    # Save results
    if not args.quick or args.output != 'data/raw/profiling_results.csv':
        df.to_csv(args.output, index=False)
        print(f"\n✓ Data saved to: {args.output}")
    
    print(f"\n✓ Phase 1 complete! Collected {len(df)} data points.")
    print("\nNext step: python scripts/2_train_models.py")


if __name__ == '__main__':
    main()