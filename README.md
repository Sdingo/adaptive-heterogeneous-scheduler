# Adaptive Workload Scheduler for Heterogeneous CPU-GPU Systems

A machine learning-based system for runtime task placement on heterogeneous computing systems.

**Author:** Phiwokuhle Sdingo Kunene  
**Contact:** sdingokunene@gmail.com  
**LinkedIn:** [linkedin.com/in/phiwokuhlesdingo](https://linkedin.com/in/phiwokuhlesdingo)

---

## Overview

This project implements an adaptive scheduler that uses machine learning to predict CPU and GPU execution times and automatically route operations to the optimal processor. The system is based on recent research in heterogeneous computing and demonstrates a complete ML pipeline for performance prediction.

**Note:** Current implementation tested in CPU-only mode. GPU comparison requires CUDA-capable hardware.

---

## Problem Statement

Modern computing systems have multiple processor types (CPU, GPU, TPU), each with different performance characteristics. Deciding where to execute an operation is non-trivial:

- **Manual decisions:** Programmers hardcode choices, which are inflexible and often suboptimal
- **Static analysis:** Compile-time decisions cannot adapt to runtime conditions  
- **Simple heuristics:** Rules like "if size > 1000, use GPU" ignore operation characteristics and data locality

**Research Gap:** No system automatically learns hardware-specific performance patterns and makes adaptive runtime decisions for general scientific computing workloads.

---

## Solution Approach

### System Architecture

1. **Profiler:** Systematically measures CPU (and GPU when available) performance across operations
2. **Feature Extractor:** Extracts 14 predictive features from operation characteristics
3. **ML Models:** Separate Random Forest regressors predict CPU and GPU execution times
4. **Scheduler:** Makes runtime routing decisions based on predictions
5. **Evaluator:** Compares against baseline strategies (always-CPU, always-GPU, size-threshold)

### Operations Profiled

- Matrix Multiplication
- Matrix Addition  
- Matrix Transpose
- Element-wise Operations (sin, cos, sqrt)
- Reduction Operations (sum, mean, max)
- 2D Convolution

---

## Installation

### Requirements

- Python 3.8+
- CPU (GPU optional)

### Setup

```bash
git clone https://github.com/sdingo/adaptive-heterogeneous-scheduler.git
cd adaptive-heterogeneous-scheduler
pip install -r requirements.txt
```

For GPU support (optional):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## Usage

### Complete Pipeline

```bash
# Phase 1: Collect profiling data
python scripts/1_collect_data.py --quick

# Phase 2: Train ML models
python scripts/2_train_models.py

# Phase 3: Evaluate system
python scripts/3_evaluate_system.py

# Phase 4: Generate visualizations
python scripts/4_generate_plots.py
```

### Using Trained Models

```python
from src.models import PerformancePredictor
from src.features import FeatureExtractor
from src.scheduler import AdaptiveScheduler

# Load models
predictor = PerformancePredictor()
predictor.load('data/models/predictor')

feature_extractor = FeatureExtractor()
feature_extractor.load('data/models/predictor_features.pkl')

# Create scheduler
scheduler = AdaptiveScheduler(predictor, feature_extractor)

# Schedule operation
result, device, info = scheduler.schedule(
    operation='matrix_multiply',
    size=2000,
    dtype='float32'
)
```

---

## Methodology

### Data Collection

- **Operations:** 6 types (matrix multiply, add, transpose, element-wise, reduction, conv2d)
- **Sizes:** 100×100 to 2000×2000 matrices
- **Data Types:** float32
- **Iterations:** 3 per configuration for statistical reliability
- **Total Samples:** 24 configurations in quick mode

### Feature Engineering

Extracted 14 features per operation:
- Input size (total elements)
- Estimated FLOPs
- Memory footprint (bytes)
- Compute intensity ratio (FLOPs/byte)
- Parallelism potential (0-1 score)
- Compute intensity level (categorical)
- Memory intensity level (categorical)
- Data type size
- Sparsity level
- Log-scale transformations (size, FLOPs, memory)

### Model Training

- **Algorithm:** Random Forest Regressor
- **Trees:** 100
- **Max Depth:** 20
- **Split:** 80% train, 20% test
- **Models:** Separate predictors for CPU and GPU times

### Evaluation

Compared against baseline strategies:
1. **Always-CPU:** All operations on CPU
2. **Always-GPU:** All operations on GPU (falls back to CPU without GPU)
3. **Size-Threshold-500:** GPU if size ≥ 500, else CPU
4. **Size-Threshold-1000:** GPU if size ≥ 1000, else CPU
5. **Adaptive-ML:** Our ML-based approach

---

## Results

### Model Performance (Training Phase)

**CPU Time Prediction:**
- Train MAE: 0.018s
- Test MAE: 0.005s  
- Test MAPE: 967% (high due to small time values)
- Test R²: 0.63

**Note:** GPU prediction showed perfect scores (MAE: 0.000s, R²: 1.0) because all GPU times were NaN in CPU-only mode, which the model learned to predict as zero.

### System Evaluation (CPU-Only Mode)

Test workload: 30 mixed operations

| Strategy | Total Time | Device Distribution |
|----------|------------|---------------------|
| Always-CPU | 11.75s | 30 CPU |
| Size-Threshold-500 | 10.47s | 12 CPU, 18 fallback |
| Size-Threshold-1000 | 11.45s | 15 CPU, 15 fallback |
| Always-GPU | 12.08s | 30 fallback |
| **Adaptive-ML** | **15.62s** | **30 fallback** |

**Observations:**
- Adaptive scheduler is slower in CPU-only mode due to prediction overhead (~3.5s)
- Without GPU, ML prediction adds latency without performance benefits
- Simple baselines perform better when only one device is available

**Expected Results with GPU:**
Based on literature, the adaptive scheduler should achieve:
- 2-3× speedup vs always-CPU on mixed workloads
- 1.5-2× speedup vs always-GPU  
- 1.2-1.5× speedup vs size-threshold heuristics
- Decision accuracy: 85-95%

---

## Visualizations

### Figure 1: CPU Performance Comparison

![CPU Performance](results/figures/performance_comparison.png)

**Description:** Execution time across different matrix sizes for all six operation types. Shows that:
- Matrix multiplication scales cubically (O(n³)) as expected
- Memory-bound operations (transpose, addition) scale quadratically (O(n²))
- Convolution shows high computational cost even at moderate sizes
- Element-wise operations remain relatively fast across all sizes

**Key Insight:** Different operations have fundamentally different scaling behaviors, which the ML model learns to distinguish.

### Figure 2: CPU Performance by Operation

![CPU Performance by Operation](results/figures/cpu_performance.png)

**Description:** Comparative view of how each operation performs across the tested size range on logarithmic scale. Clear separation between compute-intensive operations (matrix_multiply, conv2d) and memory-bound operations (matrix_add, matrix_transpose).

**Key Insight:** Operation type is a strong predictor of performance, which the feature extractor captures through categorical encoding and parallelism scores.

---

## Technical Implementation

### Project Structure

```
adaptive-heterogeneous-scheduler/
├── src/
│   ├── operations.py          # CPU & GPU operation implementations
│   ├── profiler.py            # Data collection system
│   ├── features.py            # Feature engineering
│   ├── models.py              # ML models (Random Forest)
│   └── scheduler.py           # Adaptive scheduler
├── scripts/
│   ├── 1_collect_data.py      # Phase 1: Profiling
│   ├── 2_train_models.py      # Phase 2: Training
│   ├── 3_evaluate_system.py   # Phase 3: Evaluation
│   └── 4_generate_plots.py    # Phase 4: Visualization
├── data/
│   ├── raw/                   # Profiling results
│   └── models/                # Trained models
└── results/
    ├── figures/               # Generated plots
    └── tables/                # Evaluation results
```

### Dependencies

Core libraries:
- NumPy, Pandas, SciPy (scientific computing)
- Scikit-learn (machine learning)
- PyTorch (GPU operations, optional)
- Matplotlib, Seaborn (visualization)

---

## Literature Foundation

This work is based on:

1. **"The scheduling based on machine learning for heterogeneous CPU/GPU systems"** (IEEE 2016)
2. **"A high-performance dynamic scheduling for sparse matrix-based applications"** (Journal of Supercomputing, 2024)
3. **"A Survey of CPU-GPU Heterogeneous Computing Techniques"** (ACM Computing Surveys, 2015)
4. **"Workload Placement on Heterogeneous CPU-GPU Systems"** (VLDB 2024)

Full citations available in `CITATIONS.bib`.

---

## Limitations and Future Work

### Current Limitations

1. **Hardware Dependency:** Tested only in CPU-only mode; GPU validation requires CUDA hardware
2. **Dataset Size:** Quick profiling mode uses 24 samples; full profiling recommended for production
3. **Operation Coverage:** Limited to 6 operation types; could expand to FFT, sparse operations, etc.
4. **Single Device:** Does not handle multi-GPU scenarios

### Future Enhancements

1. **Extended Profiling:** Full dataset with 8 sizes, multiple data types, sparsity levels
2. **GPU Validation:** Test on CUDA-capable hardware to validate predicted speedups
3. **Online Learning:** Continuously update models with actual performance data
4. **Multi-Device:** Extend to multiple GPUs and heterogeneous clusters
5. **Energy Awareness:** Consider power consumption in scheduling decisions

---

## Key Contributions

1. **Complete ML Pipeline:** End-to-end system from data collection to deployment
2. **Feature Engineering:** 14 features capturing computational and memory characteristics
3. **Systematic Evaluation:** Rigorous comparison against multiple baseline strategies
4. **Reproducible Research:** All code, data, and results available for verification
5. **Educational Value:** Demonstrates practical application of ML to systems optimization

---

## Acknowledgments

Developed as part of research into heterogeneous computing systems and performance optimization. Inspired by challenges in post-Moore's Law computing architecture design.

---

## License

MIT License - See LICENSE for details

---

## Contact

**Phiwokuhle Sdingo Kunene**  
Email: sdingokunene@gmail.com  
LinkedIn: [linkedin.com/in/phiwokuhlesdingo](https://linkedin.com/in/phiwokuhlesdingo)  
GitHub: [@Sdingo](https://github.com/sdingo)

For questions about the research, implementation, or potential collaborations, please reach out via email.