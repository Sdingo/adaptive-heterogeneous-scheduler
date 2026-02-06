"""
Machine Learning Models for Performance Prediction

Implements Random Forest regressors to predict CPU and GPU execution times
based on operation characteristics. Based on ML-scheduling approaches from
heterogeneous computing literature.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings

warnings.filterwarnings('ignore')


class PerformancePredictor:
    """
    Predict CPU and GPU execution times using Random Forest models.
    
    Trains separate models for CPU and GPU to capture their distinct
    performance characteristics.
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 20,
        min_samples_split: int = 5,
        random_state: int = 42
    ):
        """
        Initialize performance predictor.
        
        Args:
            n_estimators: Number of trees in Random Forest
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples to split a node
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        
        # Separate models for CPU and GPU
        self.cpu_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,  # Use all CPU cores
            verbose=0
        )
        
        self.gpu_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,
            verbose=0
        )
        
        self.feature_names = None
        self.is_trained = False
        
        # Performance metrics storage
        self.metrics = {}
    
    def train(
        self,
        X: np.ndarray,
        y_cpu: np.ndarray,
        y_gpu: np.ndarray,
        feature_names: Optional[list] = None,
        test_size: float = 0.2,
        verbose: bool = True
    ) -> Dict:
        """
        Train CPU and GPU prediction models.
        
        Args:
            X: Feature matrix
            y_cpu: CPU execution times
            y_gpu: GPU execution times
            feature_names: Names of features
            test_size: Fraction of data for testing
            verbose: Print training progress
            
        Returns:
            Dictionary with training metrics
        """
        self.feature_names = feature_names
        
        if verbose:
            print("="*80)
            print("Training Performance Prediction Models")
            print("="*80)
            print(f"Training samples: {len(X)}")
            print(f"Features: {X.shape[1]}")
            print(f"Test split: {test_size * 100}%")
            print()
        
        # Split data
        X_train, X_test, y_cpu_train, y_cpu_test, y_gpu_train, y_gpu_test = \
            train_test_split(X, y_cpu, y_gpu, test_size=test_size, random_state=self.random_state)
        
        # Train CPU model
        if verbose:
            print("Training CPU prediction model...")
        self.cpu_model.fit(X_train, y_cpu_train)
        
        # Evaluate CPU model
        cpu_train_pred = self.cpu_model.predict(X_train)
        cpu_test_pred = self.cpu_model.predict(X_test)
        
        cpu_metrics = {
            'train_mae': mean_absolute_error(y_cpu_train, cpu_train_pred),
            'test_mae': mean_absolute_error(y_cpu_test, cpu_test_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_cpu_train, cpu_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_cpu_test, cpu_test_pred)),
            'train_r2': r2_score(y_cpu_train, cpu_train_pred),
            'test_r2': r2_score(y_cpu_test, cpu_test_pred),
            'train_mape': self._calculate_mape(y_cpu_train, cpu_train_pred),
            'test_mape': self._calculate_mape(y_cpu_test, cpu_test_pred)
        }
        
        if verbose:
            print(f"  Train MAE: {cpu_metrics['train_mae']:.6f}s")
            print(f"  Test MAE:  {cpu_metrics['test_mae']:.6f}s")
            print(f"  Test MAPE: {cpu_metrics['test_mape']:.2f}%")
            print(f"  Test R²:   {cpu_metrics['test_r2']:.4f}")
            print()
        
        # Train GPU model (if GPU data available)
        if y_gpu is not None and not np.all(np.isnan(y_gpu)):
            if verbose:
                print("Training GPU prediction model...")
            
            # Filter out NaN values for GPU training
            valid_idx = ~np.isnan(y_gpu_train)
            if valid_idx.sum() > 0:
                self.gpu_model.fit(X_train[valid_idx], y_gpu_train[valid_idx])
                
                # Evaluate GPU model
                valid_test_idx = ~np.isnan(y_gpu_test)
                if valid_test_idx.sum() > 0:
                    gpu_train_pred = self.gpu_model.predict(X_train[valid_idx])
                    gpu_test_pred = self.gpu_model.predict(X_test[valid_test_idx])
                    
                    gpu_metrics = {
                        'train_mae': mean_absolute_error(y_gpu_train[valid_idx], gpu_train_pred),
                        'test_mae': mean_absolute_error(y_gpu_test[valid_test_idx], gpu_test_pred),
                        'train_rmse': np.sqrt(mean_squared_error(y_gpu_train[valid_idx], gpu_train_pred)),
                        'test_rmse': np.sqrt(mean_squared_error(y_gpu_test[valid_test_idx], gpu_test_pred)),
                        'train_r2': r2_score(y_gpu_train[valid_idx], gpu_train_pred),
                        'test_r2': r2_score(y_gpu_test[valid_test_idx], gpu_test_pred),
                        'train_mape': self._calculate_mape(y_gpu_train[valid_idx], gpu_train_pred),
                        'test_mape': self._calculate_mape(y_gpu_test[valid_test_idx], gpu_test_pred)
                    }
                    
                    if verbose:
                        print(f"  Train MAE: {gpu_metrics['train_mae']:.6f}s")
                        print(f"  Test MAE:  {gpu_metrics['test_mae']:.6f}s")
                        print(f"  Test MAPE: {gpu_metrics['test_mape']:.2f}%")
                        print(f"  Test R²:   {gpu_metrics['test_r2']:.4f}")
                else:
                    gpu_metrics = {'error': 'No valid test data'}
            else:
                gpu_metrics = {'error': 'No valid training data'}
        else:
            gpu_metrics = {'error': 'No GPU data available'}
        
        self.metrics = {
            'cpu': cpu_metrics,
            'gpu': gpu_metrics
        }
        
        self.is_trained = True
        
        if verbose:
            print("\n" + "="*80)
            print("✓ Model training complete!")
            print("="*80)
        
        return self.metrics
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict CPU and GPU execution times.
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (cpu_predictions, gpu_predictions)
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before prediction. Call train() first.")
        
        cpu_pred = self.cpu_model.predict(X)
        gpu_pred = self.gpu_model.predict(X)
        
        return cpu_pred, gpu_pred
    
    def predict_single(self, features: np.ndarray) -> Tuple[float, float]:
        """
        Predict execution times for a single operation.
        
        Args:
            features: Feature vector (1D array)
            
        Returns:
            Tuple of (cpu_time, gpu_time)
        """
        features = features.reshape(1, -1)
        cpu_pred, gpu_pred = self.predict(features)
        return cpu_pred[0], gpu_pred[0]
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get feature importance from trained models.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first.")
        
        cpu_importance = self.cpu_model.feature_importances_
        gpu_importance = self.gpu_model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names if self.feature_names else [f'f{i}' for i in range(len(cpu_importance))],
            'cpu_importance': cpu_importance,
            'gpu_importance': gpu_importance,
            'avg_importance': (cpu_importance + gpu_importance) / 2
        }).sort_values('avg_importance', ascending=False).head(top_n)
        
        return importance_df
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Percentage Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAPE as percentage
        """
        # Avoid division by zero
        mask = y_true != 0
        if mask.sum() == 0:
            return 0.0
        
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        return mape
    
    def cross_validate(
        self,
        X: np.ndarray,
        y_cpu: np.ndarray,
        y_gpu: np.ndarray,
        cv: int = 5,
        verbose: bool = True
    ) -> Dict:
        """
        Perform cross-validation.
        
        Args:
            X: Feature matrix
            y_cpu: CPU times
            y_gpu: GPU times
            cv: Number of folds
            verbose: Print results
            
        Returns:
            Dictionary with CV scores
        """
        if verbose:
            print(f"\nPerforming {cv}-fold cross-validation...")
        
        # CPU cross-validation
        cpu_scores = cross_val_score(
            self.cpu_model, X, y_cpu,
            cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1
        )
        
        cv_results = {
            'cpu_cv_mae_mean': -cpu_scores.mean(),
            'cpu_cv_mae_std': cpu_scores.std()
        }
        
        # GPU cross-validation (if data available)
        valid_idx = ~np.isnan(y_gpu)
        if valid_idx.sum() > 0:
            gpu_scores = cross_val_score(
                self.gpu_model, X[valid_idx], y_gpu[valid_idx],
                cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1
            )
            cv_results['gpu_cv_mae_mean'] = -gpu_scores.mean()
            cv_results['gpu_cv_mae_std'] = gpu_scores.std()
        
        if verbose:
            print(f"  CPU CV MAE: {cv_results['cpu_cv_mae_mean']:.6f} ± {cv_results['cpu_cv_mae_std']:.6f}")
            if 'gpu_cv_mae_mean' in cv_results:
                print(f"  GPU CV MAE: {cv_results['gpu_cv_mae_mean']:.6f} ± {cv_results['gpu_cv_mae_std']:.6f}")
        
        return cv_results
    
    def save(self, path_prefix: str):
        """
        Save trained models.
        
        Args:
            path_prefix: Path prefix for saved files
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before saving.")
        
        cpu_path = f"{path_prefix}_cpu_model.pkl"
        gpu_path = f"{path_prefix}_gpu_model.pkl"
        meta_path = f"{path_prefix}_metadata.pkl"
        
        joblib.dump(self.cpu_model, cpu_path)
        joblib.dump(self.gpu_model, gpu_path)
        
        metadata = {
            'feature_names': self.feature_names,
            'metrics': self.metrics,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth
        }
        joblib.dump(metadata, meta_path)
        
        print(f"✓ Models saved:")
        print(f"  CPU model: {cpu_path}")
        print(f"  GPU model: {gpu_path}")
        print(f"  Metadata:  {meta_path}")
    
    def load(self, path_prefix: str):
        """
        Load trained models.
        
        Args:
            path_prefix: Path prefix for saved files
        """
        cpu_path = f"{path_prefix}_cpu_model.pkl"
        gpu_path = f"{path_prefix}_gpu_model.pkl"
        meta_path = f"{path_prefix}_metadata.pkl"
        
        self.cpu_model = joblib.load(cpu_path)
        self.gpu_model = joblib.load(gpu_path)
        
        metadata = joblib.load(meta_path)
        self.feature_names = metadata['feature_names']
        self.metrics = metadata['metrics']
        
        self.is_trained = True
        
        print(f"✓ Models loaded:")
        print(f"  CPU model: {cpu_path}")
        print(f"  GPU model: {gpu_path}")


def evaluate_decision_accuracy(
    y_cpu_true: np.ndarray,
    y_gpu_true: np.ndarray,
    y_cpu_pred: np.ndarray,
    y_gpu_pred: np.ndarray
) -> Dict:
    """
    Evaluate scheduling decision accuracy.
    
    Measures whether the model correctly predicts which device is faster.
    
    Args:
        y_cpu_true: True CPU times
        y_gpu_true: True GPU times
        y_cpu_pred: Predicted CPU times
        y_gpu_pred: Predicted GPU times
        
    Returns:
        Dictionary with decision accuracy metrics
    """
    # True faster device
    true_faster = (y_cpu_true < y_gpu_true).astype(int)  # 1 = CPU faster, 0 = GPU faster
    
    # Predicted faster device
    pred_faster = (y_cpu_pred < y_gpu_pred).astype(int)
    
    # Accuracy
    accuracy = (true_faster == pred_faster).mean()
    
    # Breakdown by true faster device
    cpu_cases = true_faster == 1
    gpu_cases = true_faster == 0
    
    cpu_accuracy = (pred_faster[cpu_cases] == 1).mean() if cpu_cases.sum() > 0 else 0
    gpu_accuracy = (pred_faster[gpu_cases] == 0).mean() if gpu_cases.sum() > 0 else 0
    
    return {
        'overall_accuracy': accuracy * 100,
        'cpu_cases_accuracy': cpu_accuracy * 100,
        'gpu_cases_accuracy': gpu_accuracy * 100,
        'total_samples': len(y_cpu_true),
        'cpu_faster_count': cpu_cases.sum(),
        'gpu_faster_count': gpu_cases.sum()
    }