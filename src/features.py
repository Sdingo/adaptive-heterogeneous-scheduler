"""
Feature Engineering for Heterogeneous Scheduling

Extracts meaningful features from operation characteristics to predict
CPU and GPU performance. Features are based on established principles
from heterogeneous computing literature.
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


class FeatureExtractor:
    """
    Extract features from operation characteristics.
    
    Features are designed to capture:
    - Computational intensity
    - Memory requirements
    - Parallelism potential
    - Data locality
    """
    
    # Operation characteristics (manually defined based on known properties)
    OPERATION_PROPERTIES = {
        'matrix_multiply': {
            'compute_intensity': 'high',      # O(n^3) FLOPs
            'memory_intensity': 'medium',     # O(n^2) memory
            'parallelism': 0.95,              # Highly parallelizable
            'memory_pattern': 'structured'
        },
        'matrix_add': {
            'compute_intensity': 'low',       # O(n^2) FLOPs
            'memory_intensity': 'high',       # Memory bandwidth bound
            'parallelism': 0.90,
            'memory_pattern': 'structured'
        },
        'matrix_transpose': {
            'compute_intensity': 'low',
            'memory_intensity': 'high',       # Memory reorganization
            'parallelism': 0.85,
            'memory_pattern': 'irregular'     # Non-contiguous access
        },
        'element_wise_ops': {
            'compute_intensity': 'medium',    # Transcendental functions
            'memory_intensity': 'medium',
            'parallelism': 0.95,              # Perfect parallelism
            'memory_pattern': 'structured'
        },
        'reduction_ops': {
            'compute_intensity': 'low',
            'memory_intensity': 'medium',
            'parallelism': 0.75,              # Reduction bottleneck
            'memory_pattern': 'structured'
        },
        'conv2d': {
            'compute_intensity': 'high',      # Many multiply-accumulate ops
            'memory_intensity': 'high',       # Kernel + image data
            'parallelism': 0.90,
            'memory_pattern': 'structured'
        }
    }
    
    def __init__(self):
        """Initialize feature extractor"""
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.fitted = False
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features from profiling data.
        
        Args:
            df: DataFrame with profiling results
            
        Returns:
            DataFrame with extracted features
        """
        features_df = df.copy()
        
        # 1. Basic operation characteristics
        features_df['input_size'] = features_df['size'] ** 2  # Total elements
        
        # 2. Estimated FLOPs (floating-point operations)
        features_df['estimated_flops'] = features_df.apply(
            lambda row: self._estimate_flops(row['operation'], row['size']),
            axis=1
        )
        
        # 3. Memory footprint (bytes)
        features_df['memory_footprint'] = features_df.apply(
            lambda row: self._estimate_memory(row['size'], row['dtype']),
            axis=1
        )
        
        # 4. Compute intensity (FLOPs per byte)
        features_df['compute_intensity_ratio'] = (
            features_df['estimated_flops'] / (features_df['memory_footprint'] + 1)
        )
        
        # 5. Parallelism potential (0-1 scale)
        features_df['parallelism_score'] = features_df['operation'].map(
            lambda op: self.OPERATION_PROPERTIES.get(op, {}).get('parallelism', 0.5)
        )
        
        # 6. Operation type encoding
        features_df['compute_intensity_level'] = features_df['operation'].map(
            lambda op: self.OPERATION_PROPERTIES.get(op, {}).get('compute_intensity', 'medium')
        )
        
        features_df['memory_intensity_level'] = features_df['operation'].map(
            lambda op: self.OPERATION_PROPERTIES.get(op, {}).get('memory_intensity', 'medium')
        )
        
        # 7. Data type size
        dtype_sizes = {'float32': 4, 'float16': 2, 'int32': 4}
        features_df['dtype_bytes'] = features_df['dtype'].map(dtype_sizes)
        
        # 8. Sparsity (if applicable)
        if 'sparsity' in features_df.columns:
            features_df['sparsity'] = features_df['sparsity'].fillna(0.0)
        else:
            features_df['sparsity'] = 0.0
        
        # 9. Problem scale (log scale for better ML performance)
        features_df['log_size'] = np.log10(features_df['size'] + 1)
        features_df['log_flops'] = np.log10(features_df['estimated_flops'] + 1)
        features_df['log_memory'] = np.log10(features_df['memory_footprint'] + 1)
        
        return features_df
    
    def _estimate_flops(self, operation: str, size: int) -> float:
        """
        Estimate floating-point operations for an operation.
        
        Args:
            operation: Operation name
            size: Matrix size
            
        Returns:
            Estimated FLOPs
        """
        n = size
        
        if operation == 'matrix_multiply':
            return 2 * n ** 3  # O(n^3) multiply-add operations
        elif operation == 'matrix_add':
            return n ** 2  # O(n^2) additions
        elif operation == 'matrix_transpose':
            return n ** 2  # O(n^2) memory moves (minimal compute)
        elif operation == 'element_wise_ops':
            return 3 * n ** 2 * 10  # 3 operations, ~10 FLOPs each (sin, cos, sqrt)
        elif operation == 'reduction_ops':
            return 3 * n ** 2  # sum, mean, max
        elif operation == 'conv2d':
            kernel_size = 3
            out_channels = 16
            return n ** 2 * kernel_size ** 2 * out_channels * 2  # Rough estimate
        else:
            return n ** 2  # Default
    
    def _estimate_memory(self, size: int, dtype: str) -> int:
        """
        Estimate memory footprint in bytes.
        
        Args:
            size: Matrix size
            dtype: Data type
            
        Returns:
            Memory in bytes
        """
        dtype_sizes = {'float32': 4, 'float16': 2, 'int32': 4}
        element_bytes = dtype_sizes.get(dtype, 4)
        
        # Most operations work with at least 2 matrices
        num_matrices = 2
        
        return size ** 2 * element_bytes * num_matrices
    
    def prepare_ml_features(
        self,
        df: pd.DataFrame,
        target_cols: List[str] = ['cpu_time', 'gpu_time']
    ) -> tuple:
        """
        Prepare features for machine learning.
        
        Args:
            df: DataFrame with extracted features
            target_cols: Column names for target variables
            
        Returns:
            Tuple of (X, y_cpu, y_gpu, feature_names)
        """
        # Extract features first if not already done
        if 'estimated_flops' not in df.columns:
            df = self.extract_features(df)
        
        # Select feature columns
        feature_cols = [
            'size',
            'input_size',
            'estimated_flops',
            'memory_footprint',
            'compute_intensity_ratio',
            'parallelism_score',
            'dtype_bytes',
            'sparsity',
            'log_size',
            'log_flops',
            'log_memory'
        ]
        
        # Encode categorical features
        categorical_cols = ['operation', 'compute_intensity_level', 'memory_intensity_level']
        
        df_encoded = df.copy()
        for col in categorical_cols:
            if col in df_encoded.columns:
                if not self.fitted:
                    df_encoded[col + '_encoded'] = self.label_encoder.fit_transform(df_encoded[col])
                else:
                    # Handle unseen labels gracefully
                    try:
                        df_encoded[col + '_encoded'] = self.label_encoder.transform(df_encoded[col])
                    except ValueError:
                        # If unseen label, refit the encoder
                        print(f"⚠ Refitting encoder for column '{col}' due to new labels")
                        df_encoded[col + '_encoded'] = self.label_encoder.fit_transform(df_encoded[col])
                feature_cols.append(col + '_encoded')
        
        # Get feature matrix
        X = df_encoded[feature_cols].values
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)
        
        # Scale features
        if not self.fitted:
            X = self.scaler.fit_transform(X)
            self.fitted = True
        else:
            X = self.scaler.transform(X)
        
        # Get targets
        y_cpu = df[target_cols[0]].values if target_cols[0] in df.columns else None
        y_gpu = df[target_cols[1]].values if target_cols[1] in df.columns else None
        
        # Handle missing values in targets
        if y_cpu is not None:
            y_cpu = np.nan_to_num(y_cpu, nan=0.0)
        if y_gpu is not None:
            y_gpu = np.nan_to_num(y_gpu, nan=0.0)
        
        return X, y_cpu, y_gpu, feature_cols
    
    def save(self, path: str):
        """Save feature extractor state"""
        state = {
            'label_encoder': self.label_encoder,
            'scaler': self.scaler,
            'fitted': self.fitted
        }
        joblib.dump(state, path)
        print(f"✓ Feature extractor saved to: {path}")
    
    def load(self, path: str):
        """Load feature extractor state"""
        state = joblib.load(path)
        self.label_encoder = state['label_encoder']
        self.scaler = state['scaler']
        self.fitted = state['fitted']
        print(f"✓ Feature extractor loaded from: {path}")


def analyze_feature_importance(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str]
) -> pd.DataFrame:
    """
    Analyze feature importance using Random Forest.
    
    Args:
        X: Feature matrix
        y: Target variable
        feature_names: Names of features
        
    Returns:
        DataFrame with feature importances
    """
    from sklearn.ensemble import RandomForestRegressor
    
    # Train a quick model
    rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    # Get importances
    importances = rf.feature_importances_
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df


def get_feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get statistics about extracted features.
    
    Args:
        df: DataFrame with features
        
    Returns:
        DataFrame with feature statistics
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    stats = df[numeric_cols].describe().T
    stats['missing'] = df[numeric_cols].isna().sum()
    stats['zeros'] = (df[numeric_cols] == 0).sum()
    
    return stats