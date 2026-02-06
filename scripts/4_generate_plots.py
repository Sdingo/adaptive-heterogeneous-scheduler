"""
Phase 4: Generate Visualizations

Creates all plots and visualizations for the project.

Usage:
    python scripts/4_generate_plots.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")
sns.set_palette("husl")


def plot_performance_comparison(df, output_dir):
    """Plot CPU vs GPU performance"""
    operations = df['operation'].unique()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, op in enumerate(operations):
        if idx >= 6:
            break
        
        ax = axes[idx]
        op_data = df[df['operation'] == op]
        
        ax.plot(op_data['size'], op_data['cpu_time'], 
               'o-', label='CPU', linewidth=2, markersize=8)
        
        if op_data['gpu_time'].notna().any():
            ax.plot(op_data['size'], op_data['gpu_time'],
                   's-', label='GPU', linewidth=2, markersize=8)
        
        ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
        ax.set_title(op.replace('_', ' ').title(), fontsize=14, fontweight='bold')
        ax.legend()
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/performance_comparison.png")
    plt.close()


def plot_speedup_heatmap(df, output_dir):
    """Plot speedup heatmap"""
    # Check if we have GPU data
    if df['gpu_time'].isna().all():
        print("⚠ Skipping speedup heatmap - no GPU data available")
        return
    
    # Filter out rows with NaN speedup
    df_valid = df[df['speedup'].notna()]
    
    if len(df_valid) == 0:
        print("⚠ Skipping speedup heatmap - no valid speedup data")
        return
    
    pivot = df_valid.pivot_table(values='speedup', index='operation', columns='size', aggfunc='mean')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', center=1.0, 
                ax=ax, cbar_kws={'label': 'Speedup (CPU/GPU)'})
    ax.set_title('GPU Speedup by Operation and Size', fontsize=16, fontweight='bold')
    ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Operation', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/speedup_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/speedup_heatmap.png")
    plt.close()


def plot_decision_distribution(df, output_dir):
    """Plot CPU performance by operation"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for op in df['operation'].unique():
        op_data = df[df['operation'] == op].sort_values('size')
        ax.plot(op_data['size'], op_data['cpu_time'], 
               'o-', label=op, linewidth=2, markersize=8)
    
    ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('CPU Execution Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('CPU Performance by Operation and Size', fontsize=14, fontweight='bold')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cpu_performance.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/cpu_performance.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate visualizations')
    parser.add_argument('--data', type=str, default='data/raw/profiling_results.csv',
                       help='Input profiling data CSV')
    parser.add_argument('--output', type=str, default='results/figures',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    print("="*80)
    print("PHASE 4: GENERATING VISUALIZATIONS")
    print("="*80)
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load data
    print(f"\nLoading data from: {args.data}")
    df = pd.read_csv(args.data)
    print(f"✓ Loaded {len(df)} samples")
    
    # Generate plots
    print("\nGenerating plots...")
    plot_performance_comparison(df, args.output)
    plot_speedup_heatmap(df, args.output)
    plot_decision_distribution(df, args.output)
    
    print(f"\n✓ Phase 4 complete! All plots saved to: {args.output}")
    print("\n🎉 Project complete! Check results/ directory for outputs.")


if __name__ == '__main__':
    main()