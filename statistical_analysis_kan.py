#!/usr/bin/env python3
"""
Statistical Analysis of KAN Physics Discovery

This script performs rigorous statistical analysis to quantify KAN models' ability 
to automatically discover physics principles from raw kinematic measurements.

Key analyses:
1. Coefficient pattern analysis (structure vs noise quantification)
2. Physics feature correlation (learned vs known features)
3. Degree specialization analysis (polynomial degree usage patterns)
4. Statistical significance testing (permutation tests, bootstrap CIs)

Author: Statistical Analysis for KAN Physics Discovery
Date: 2025-08-26
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import permutation_test_score
import warnings
warnings.filterwarnings('ignore')

# Add paths for imports
sys.path.append('kerasModel/models/')
sys.path.append('dataLoader/')
sys.path.append('kerasModel/trainer/')

# Import custom modules
from data_loader_dask import DataLoaderDask


class KANPhysicsStatisticalAnalyzer:
    """
    Comprehensive statistical analyzer for KAN physics discovery.
    """
    
    def __init__(self, data_path: str, models_dir: str = 'kan_models'):
        self.data_path = data_path
        self.models_dir = models_dir
        
        # Physics feature definitions
        self.raw_feature_names = [
            'lepton_pT', 'lepton_eta', 'lepton_phi',
            'jet1_pT', 'jet1_eta', 'jet1_phi', 'jet1_btag',
            'jet2_pT', 'jet2_eta', 'jet2_phi', 'jet2_btag', 
            'jet3_pT', 'jet3_eta', 'jet3_phi', 'jet3_btag',
            'jet4_pT', 'jet4_eta', 'jet4_phi', 'jet4_btag',
            'MET', 'MET_phi'
        ]
        
        self.physics_feature_names = [
            'm_jj', 'm_jjj', 'm_lv', 'm_jlv', 'm_bb', 'm_wbb', 'm_wwbb'
        ]
        
        # Physics-relevant feature indices
        self.momentum_indices = [0, 3, 7, 11, 15, 18]  # pT features and MET
        self.angular_indices = [1, 2, 4, 5, 8, 9, 12, 13, 16, 17, 19]  # eta, phi features
        self.btag_indices = [6, 10, 14, 18]  # b-tagging features
        
        # Load HIGGS data
        self.load_higgs_data()
        
    def load_higgs_data(self, sample_size: int = 50000):
        """Load HIGGS dataset for statistical analysis"""
        print(f"Loading HIGGS data from {self.data_path}...")
        
        try:
            data_loader = DataLoaderDask(self.data_path)
            dataFrame = data_loader.loadData()
            
            # Sample for analysis (manageable size)
            df = dataFrame.sample(frac=sample_size/dataFrame.shape[0].compute(), 
                                 random_state=42).compute()
            
            print(f"Loaded {len(df):,} samples for analysis")
            
            # Separate features and labels
            self.labels = df.iloc[:, 0].values  # Signal/background labels
            self.raw_features = df.iloc[:, 1:22].values  # 21 raw features
            self.physics_features = df.iloc[:, 22:].values  # 7 physics features
            
            # Normalize for correlation analysis
            scaler = StandardScaler()
            self.raw_features_norm = scaler.fit_transform(self.raw_features)
            self.physics_features_norm = scaler.fit_transform(self.physics_features)
            
            print(f"Raw features shape: {self.raw_features.shape}")
            print(f"Physics features shape: {self.physics_features.shape}")
            
        except Exception as e:
            print(f"Error loading HIGGS data: {e}")
            raise
    
    def load_kan_model_coefficients(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Load KAN model and extract coefficients with metadata.
        """
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            # Extract hyperparameters
            hyper_params = checkpoint.get('hyper_parameters', {})
            input_dim = hyper_params.get('input_dim', 0)
            degree = hyper_params.get('degree', 0)
            
            # Verify this is a raw feature model
            if input_dim != 21:
                print(f"Warning: Model has {input_dim} inputs, expected 21")
                return None
                
            # Extract coefficients
            coefficients = {}
            for key, tensor in checkpoint['state_dict'].items():
                if 'kan_layers' in key and '.C' in key:
                    parts = key.split('.')
                    kan_idx = parts.index('kan_layers')
                    layer_idx = int(parts[kan_idx + 1])
                    coefficients[layer_idx] = tensor.numpy()
            
            if not coefficients:
                print(f"No KAN coefficients found in {checkpoint_path}")
                return None
                
            return {
                'coefficients': coefficients,
                'degree': degree,
                'input_dim': input_dim,
                'hyper_params': hyper_params,
                'checkpoint_path': checkpoint_path
            }
            
        except Exception as e:
            print(f"Error loading {checkpoint_path}: {e}")
            return None
    
    def calculate_coefficient_statistics(self, coefficients: np.ndarray, model_name: str) -> Dict[str, Any]:
        """
        Calculate comprehensive statistics for KAN coefficients.
        
        Args:
            coefficients: [out_dim, in_dim, degree+1] coefficient tensor
            model_name: Name of the model for reporting
            
        Returns:
            Dictionary with statistical measures
        """
        out_dim, in_dim, degree_plus_1 = coefficients.shape
        degree = degree_plus_1 - 1
        
        stats_dict = {
            'model_name': model_name,
            'shape': coefficients.shape,
            'degree': degree
        }
        
        print(f"\n{'='*60}")
        print(f"COEFFICIENT STATISTICS: {model_name}")
        print(f"{'='*60}")
        
        # 1. Basic statistics
        stats_dict['basic'] = {
            'mean': np.mean(np.abs(coefficients)),
            'std': np.std(coefficients),
            'max_abs': np.max(np.abs(coefficients)),
            'min_abs': np.min(np.abs(coefficients)),
            'median_abs': np.median(np.abs(coefficients))
        }
        
        print(f"Basic Statistics:")
        print(f"  Mean |coeff|: {stats_dict['basic']['mean']:.6f}")
        print(f"  Std coeff:    {stats_dict['basic']['std']:.6f}")
        print(f"  Max |coeff|:  {stats_dict['basic']['max_abs']:.6f}")
        print(f"  Median |coeff|: {stats_dict['basic']['median_abs']:.6f}")
        
        # 2. Sparsity measures
        threshold = 0.01 * stats_dict['basic']['max_abs']  # 1% of max as threshold
        
        stats_dict['sparsity'] = {
            'l0_norm': np.sum(np.abs(coefficients) > threshold),
            'l1_norm': np.sum(np.abs(coefficients)),
            'l2_norm': np.sqrt(np.sum(coefficients**2)),
            'sparsity_ratio': np.mean(np.abs(coefficients) <= threshold),
            'threshold': threshold
        }
        
        print(f"\nSparsity Measures (threshold={threshold:.6f}):")
        print(f"  L0 norm (active weights): {stats_dict['sparsity']['l0_norm']}")
        print(f"  L1 norm: {stats_dict['sparsity']['l1_norm']:.4f}")
        print(f"  L2 norm: {stats_dict['sparsity']['l2_norm']:.4f}")
        print(f"  Sparsity ratio: {stats_dict['sparsity']['sparsity_ratio']:.1%}")
        
        # 3. Feature importance (sum over outputs and degrees)
        feature_importance = np.sum(np.abs(coefficients), axis=(0, 2))
        feature_importance_norm = feature_importance / np.sum(feature_importance)
        
        stats_dict['feature_importance'] = {
            'raw_importance': feature_importance,
            'normalized_importance': feature_importance_norm,
            'top_features': np.argsort(feature_importance)[-10:][::-1],
            'gini_coefficient': self._calculate_gini_coefficient(feature_importance_norm)
        }
        
        print(f"\nFeature Selection Strength:")
        print(f"  Gini coefficient: {stats_dict['feature_importance']['gini_coefficient']:.4f}")
        print(f"  Top 5 features:")
        for i, idx in enumerate(stats_dict['feature_importance']['top_features'][:5]):
            fname = self.raw_feature_names[idx] if idx < len(self.raw_feature_names) else f"f_{idx}"
            print(f"    {i+1}. {fname}: {feature_importance_norm[idx]:.4f}")
        
        # 4. Degree specialization
        degree_importance = []
        for d in range(degree + 1):
            deg_sum = np.sum(np.abs(coefficients[:, :, d]))
            degree_importance.append(deg_sum)
        
        degree_importance = np.array(degree_importance)
        degree_importance_norm = degree_importance / np.sum(degree_importance)
        
        stats_dict['degree_specialization'] = {
            'raw_importance': degree_importance,
            'normalized_importance': degree_importance_norm,
            'dominant_degree': np.argmax(degree_importance),
            'degree_entropy': stats.entropy(degree_importance_norm + 1e-10)  # Add small epsilon
        }
        
        print(f"\nPolynomial Degree Usage:")
        for d, importance in enumerate(degree_importance_norm):
            print(f"  Degree {d}: {importance:.1%}")
        print(f"  Dominant degree: {stats_dict['degree_specialization']['dominant_degree']}")
        print(f"  Degree entropy: {stats_dict['degree_specialization']['degree_entropy']:.4f}")
        
        # 5. Structure vs noise quantification
        stats_dict['structure'] = self._quantify_structure_vs_noise(coefficients)
        
        print(f"\nStructure vs Noise Analysis:")
        print(f"  Vertical band strength: {stats_dict['structure']['vertical_band_strength']:.4f}")
        print(f"  Spatial correlation: {stats_dict['structure']['spatial_correlation']:.4f}")
        print(f"  Structure score: {stats_dict['structure']['structure_score']:.4f}")
        print(f"  Noise score: {stats_dict['structure']['noise_score']:.4f}")
        print(f"  Structure/Noise ratio: {stats_dict['structure']['structure_noise_ratio']:.4f}")
        
        return stats_dict
        
    def _calculate_gini_coefficient(self, values: np.ndarray) -> float:
        """Calculate Gini coefficient for feature importance distribution"""
        values = np.sort(values)
        n = len(values)
        cumsum = np.cumsum(values)
        return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n
    
    def _quantify_structure_vs_noise(self, coefficients: np.ndarray) -> Dict[str, float]:
        """
        Quantify structure vs noise in coefficient matrices using image processing techniques.
        """
        # Average over degrees to get 2D heatmap
        avg_coeffs = np.mean(np.abs(coefficients), axis=2)  # [out_dim, in_dim]
        
        # 1. Vertical band strength (structure indicator)
        # Look for consistent patterns across output neurons for same input
        column_vars = np.var(avg_coeffs, axis=0)  # Variance across output neurons
        vertical_band_strength = np.mean(column_vars)
        
        # 2. Spatial correlation (structure indicator)  
        # Calculate correlation between adjacent columns (input features)
        spatial_corr = []
        for i in range(avg_coeffs.shape[1] - 1):
            corr = np.corrcoef(avg_coeffs[:, i], avg_coeffs[:, i+1])[0, 1]
            if not np.isnan(corr):
                spatial_corr.append(abs(corr))
        spatial_correlation = np.mean(spatial_corr) if spatial_corr else 0.0
        
        # 3. Row-wise consistency (noise indicator)
        row_vars = np.var(avg_coeffs, axis=1)  # Variance across input features
        row_consistency = np.mean(row_vars)
        
        # 4. Overall uniformity (noise indicator)
        overall_uniformity = np.std(avg_coeffs.flatten())
        
        # Composite scores
        structure_score = vertical_band_strength + spatial_correlation
        noise_score = row_consistency * overall_uniformity
        
        return {
            'vertical_band_strength': vertical_band_strength,
            'spatial_correlation': spatial_correlation,
            'row_consistency': row_consistency,
            'overall_uniformity': overall_uniformity,
            'structure_score': structure_score,
            'noise_score': noise_score,
            'structure_noise_ratio': structure_score / (noise_score + 1e-10)
        }
    
    def analyze_physics_feature_correlation(self, kan_stats: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze correlation between KAN learned features and known physics features.
        """
        print(f"\n{'='*70}")
        print("PHYSICS FEATURE CORRELATION ANALYSIS")
        print(f"{'='*70}")
        
        correlation_results = {}
        
        for model_name, stats in kan_stats.items():
            if not stats:
                continue
                
            print(f"\nAnalyzing {model_name}...")
            
            # Get feature importance from KAN
            feature_importance = stats['feature_importance']['normalized_importance']
            
            # Calculate physics relevance score
            momentum_score = np.mean([feature_importance[i] for i in self.momentum_indices])
            angular_score = np.mean([feature_importance[i] for i in self.angular_indices if i < len(feature_importance)])
            
            # Correlate with known physics features
            physics_correlations = []
            
            # For each physics feature, calculate its known dependency on raw features
            # and compare with KAN feature importance
            for phys_idx, phys_name in enumerate(self.physics_feature_names):
                if phys_idx >= self.physics_features.shape[1]:
                    continue
                    
                # Calculate correlation between physics feature and raw features
                phys_raw_corr = []
                for raw_idx in range(min(21, len(feature_importance))):
                    corr = np.corrcoef(self.physics_features_norm[:, phys_idx], 
                                     self.raw_features_norm[:, raw_idx])[0, 1]
                    phys_raw_corr.append(abs(corr) if not np.isnan(corr) else 0.0)
                
                phys_raw_corr = np.array(phys_raw_corr)
                
                # Correlate physics-raw correlations with KAN feature importance
                if len(phys_raw_corr) == len(feature_importance):
                    kan_phys_corr = np.corrcoef(phys_raw_corr, feature_importance)[0, 1]
                    if not np.isnan(kan_phys_corr):
                        physics_correlations.append((phys_name, kan_phys_corr))
            
            # Calculate degree specialization for physics-relevant features
            coeffs = stats.get('coefficients', {}).get(0)  # First layer
            if coeffs is not None:
                degree_momentum_usage = []
                degree_angular_usage = []
                
                for d in range(coeffs.shape[2]):
                    mom_usage = np.mean([np.sum(np.abs(coeffs[:, i, d])) for i in self.momentum_indices])
                    ang_usage = np.mean([np.sum(np.abs(coeffs[:, i, d])) for i in self.angular_indices if i < coeffs.shape[1]])
                    degree_momentum_usage.append(mom_usage)
                    degree_angular_usage.append(ang_usage)
                
                # Test hypothesis: higher degrees focus more on momentum (for mass calculations)
                from scipy.stats import spearmanr
                momentum_degree_correlation = spearmanr(range(len(degree_momentum_usage)), 
                                                           degree_momentum_usage)[0]
                angular_degree_correlation = spearmanr(range(len(degree_angular_usage)), 
                                                          degree_angular_usage)[0]
            else:
                momentum_degree_correlation = 0.0
                angular_degree_correlation = 0.0
            
            correlation_results[model_name] = {
                'momentum_focus_score': momentum_score,
                'angular_focus_score': angular_score,
                'physics_correlations': physics_correlations,
                'momentum_degree_correlation': momentum_degree_correlation,
                'angular_degree_correlation': angular_degree_correlation,
                'overall_physics_relevance': momentum_score + angular_score
            }
            
            print(f"  Momentum feature focus: {momentum_score:.4f}")
            print(f"  Angular feature focus: {angular_score:.4f}")
            print(f"  Physics correlations found: {len(physics_correlations)}")
            print(f"  Momentum-degree correlation: {momentum_degree_correlation:.4f}")
            
        return correlation_results
    
    def perform_significance_testing(self, kan_stats: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform statistical significance tests on discovered patterns.
        """
        print(f"\n{'='*70}")
        print("STATISTICAL SIGNIFICANCE TESTING")
        print(f"{'='*70}")
        
        significance_results = {}
        
        for model_name, stats in kan_stats.items():
            if not stats:
                continue
                
            print(f"\nTesting significance for {model_name}...")
            
            coeffs = stats.get('coefficients', {}).get(0)  # First layer
            if coeffs is None:
                continue
                
            # 1. Test if vertical band pattern is significant (permutation test)
            original_structure_score = stats['structure']['structure_score']
            
            # Create null distribution by permuting coefficients
            null_structure_scores = []
            n_permutations = 1000
            
            for _ in range(n_permutations):
                # Permute within each degree separately to preserve degree structure
                permuted_coeffs = coeffs.copy()
                for d in range(coeffs.shape[2]):
                    for out_idx in range(coeffs.shape[0]):
                        permuted_coeffs[out_idx, :, d] = np.random.permutation(coeffs[out_idx, :, d])
                
                null_structure = self._quantify_structure_vs_noise(permuted_coeffs)
                null_structure_scores.append(null_structure['structure_score'])
            
            structure_p_value = np.mean(np.array(null_structure_scores) >= original_structure_score)
            
            # 2. Test if feature importance is significantly different from uniform
            feature_importance = stats['feature_importance']['normalized_importance']
            uniform_expectation = 1.0 / len(feature_importance)
            
            # Chi-squared goodness of fit test
            expected = np.full(len(feature_importance), uniform_expectation)
            chi2_stat, chi2_p_value = stats.chisquare(feature_importance, expected)
            
            # 3. Test degree specialization significance
            degree_importance = stats['degree_specialization']['normalized_importance']
            degree_uniform = 1.0 / len(degree_importance)
            degree_expected = np.full(len(degree_importance), degree_uniform)
            degree_chi2, degree_chi2_p = stats.chisquare(degree_importance, degree_expected)
            
            # 4. Bootstrap confidence intervals for structure score
            bootstrap_structure_scores = []
            n_bootstrap = 1000
            
            for _ in range(n_bootstrap):
                # Bootstrap sample of coefficients
                indices = np.random.choice(coeffs.shape[0], size=coeffs.shape[0], replace=True)
                bootstrap_coeffs = coeffs[indices]
                bootstrap_structure = self._quantify_structure_vs_noise(bootstrap_coeffs)
                bootstrap_structure_scores.append(bootstrap_structure['structure_score'])
            
            structure_ci_lower = np.percentile(bootstrap_structure_scores, 2.5)
            structure_ci_upper = np.percentile(bootstrap_structure_scores, 97.5)
            
            significance_results[model_name] = {
                'structure_permutation_test': {
                    'original_score': original_structure_score,
                    'p_value': structure_p_value,
                    'significant': structure_p_value < 0.05,
                    'null_mean': np.mean(null_structure_scores),
                    'null_std': np.std(null_structure_scores)
                },
                'feature_importance_test': {
                    'chi2_statistic': chi2_stat,
                    'p_value': chi2_p_value,
                    'significant': chi2_p_value < 0.05
                },
                'degree_specialization_test': {
                    'chi2_statistic': degree_chi2,
                    'p_value': degree_chi2_p,
                    'significant': degree_chi2_p < 0.05
                },
                'structure_confidence_interval': {
                    'lower': structure_ci_lower,
                    'upper': structure_ci_upper,
                    'mean': np.mean(bootstrap_structure_scores),
                    'contains_zero': structure_ci_lower <= 0 <= structure_ci_upper
                }
            }
            
            print(f"  Structure pattern significance:")
            print(f"    p-value: {structure_p_value:.6f} ({'significant' if structure_p_value < 0.05 else 'not significant'})")
            print(f"    95% CI: [{structure_ci_lower:.4f}, {structure_ci_upper:.4f}]")
            print(f"  Feature importance non-uniformity:")
            print(f"    p-value: {chi2_p_value:.6f} ({'significant' if chi2_p_value < 0.05 else 'not significant'})")
            print(f"  Degree specialization:")
            print(f"    p-value: {degree_chi2_p:.6f} ({'significant' if degree_chi2_p < 0.05 else 'not significant'})")
        
        return significance_results
    
    def generate_summary_statistics(self, kan_stats: Dict[str, Any], 
                                  correlation_results: Dict[str, Any],
                                  significance_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive summary statistics and rankings.
        """
        print(f"\n{'='*70}")
        print("SUMMARY STATISTICS AND MODEL RANKINGS")
        print(f"{'='*70}")
        
        summary = {
            'model_rankings': {},
            'overall_statistics': {},
            'key_findings': []
        }
        
        # Create model comparison matrix
        models = list(kan_stats.keys())
        comparison_metrics = []
        
        for model_name in models:
            if not kan_stats[model_name]:
                continue
                
            metrics = {
                'model': model_name,
                'degree': kan_stats[model_name]['degree'],
                'structure_score': kan_stats[model_name]['structure']['structure_score'],
                'structure_noise_ratio': kan_stats[model_name]['structure']['structure_noise_ratio'],
                'gini_coefficient': kan_stats[model_name]['feature_importance']['gini_coefficient'],
                'degree_entropy': kan_stats[model_name]['degree_specialization']['degree_entropy'],
                'physics_relevance': correlation_results.get(model_name, {}).get('overall_physics_relevance', 0),
                'structure_significant': significance_results.get(model_name, {}).get('structure_permutation_test', {}).get('significant', False),
                'feature_importance_significant': significance_results.get(model_name, {}).get('feature_importance_test', {}).get('significant', False)
            }
            comparison_metrics.append(metrics)
        
        # Convert to DataFrame for easy analysis
        df = pd.DataFrame(comparison_metrics)
        
        # Rank models
        df['structure_rank'] = df['structure_score'].rank(ascending=False)
        df['physics_rank'] = df['physics_relevance'].rank(ascending=False)
        df['interpretability_rank'] = df['gini_coefficient'].rank(ascending=False)
        
        # Overall score (weighted combination)
        df['overall_score'] = (0.4 * df['structure_score'] + 
                              0.3 * df['physics_relevance'] + 
                              0.2 * df['gini_coefficient'] + 
                              0.1 * df['structure_noise_ratio'])
        df['overall_rank'] = df['overall_score'].rank(ascending=False)
        
        # Print rankings
        print("\nMODEL PERFORMANCE RANKINGS:")
        print("-" * 100)
        print(f"{'Model':<20} {'Degree':<8} {'Structure':<12} {'Physics':<10} {'Interpret':<12} {'Overall':<10}")
        print("-" * 100)
        
        for _, row in df.sort_values('overall_rank').iterrows():
            print(f"{row['model']:<20} {row['degree']:<8} "
                  f"{row['structure_score']:<12.4f} {row['physics_relevance']:<10.4f} "
                  f"{row['gini_coefficient']:<12.4f} {row['overall_score']:<10.4f}")
        
        # Statistical summary
        summary['model_rankings'] = df.to_dict('records')
        
        summary['overall_statistics'] = {
            'best_structure_model': df.loc[df['structure_score'].idxmax(), 'model'],
            'best_physics_model': df.loc[df['physics_relevance'].idxmax(), 'model'],
            'most_interpretable_model': df.loc[df['gini_coefficient'].idxmax(), 'model'],
            'overall_best_model': df.loc[df['overall_score'].idxmax(), 'model'],
            'mean_structure_score': df['structure_score'].mean(),
            'std_structure_score': df['structure_score'].std(),
            'correlation_structure_physics': df['structure_score'].corr(df['physics_relevance']),
            'models_with_significant_structure': df['structure_significant'].sum(),
            'models_with_significant_features': df['feature_importance_significant'].sum()
        }
        
        # Key findings
        best_overall = df.loc[df['overall_score'].idxmax()]
        
        summary['key_findings'] = [
            f"Best overall model: {best_overall['model']} (degree {best_overall['degree']})",
            f"Structure scores range: {df['structure_score'].min():.4f} - {df['structure_score'].max():.4f}",
            f"Physics relevance range: {df['physics_relevance'].min():.4f} - {df['physics_relevance'].max():.4f}",
            f"{df['structure_significant'].sum()}/{len(df)} models show statistically significant structure",
            f"Structure-physics correlation: {df['structure_score'].corr(df['physics_relevance']):.4f}",
            f"Higher degrees {'tend to' if df['degree'].corr(df['structure_score']) > 0.3 else 'do not'} show better structure"
        ]
        
        print(f"\nKEY FINDINGS:")
        for finding in summary['key_findings']:
            print(f"  • {finding}")
            
        return summary

    def run_complete_analysis(self) -> Dict[str, Any]:
        """
        Run the complete statistical analysis pipeline.
        """
        print("="*80)
        print("KAN PHYSICS DISCOVERY: COMPREHENSIVE STATISTICAL ANALYSIS")
        print("="*80)
        
        # 1. Load and analyze KAN models
        model_files = [
            ('last-v29.ckpt', 'KAN_degree_3'),
            ('last-v30.ckpt', 'KAN_degree_5'),
            ('last-v31.ckpt', 'KAN_degree_7'),
            ('last-v32.ckpt', 'KAN_degree_10')
        ]
        
        kan_models = {}
        kan_stats = {}
        
        print(f"\nLoading KAN models from {self.models_dir}...")
        for filename, model_name in model_files:
            filepath = os.path.join(self.models_dir, filename)
            if os.path.exists(filepath):
                model_data = self.load_kan_model_coefficients(filepath)
                if model_data:
                    kan_models[model_name] = model_data
                    # Calculate coefficient statistics
                    coeffs = model_data['coefficients'].get(0)  # First layer
                    if coeffs is not None:
                        stats = self.calculate_coefficient_statistics(coeffs, model_name)
                        stats['coefficients'] = model_data['coefficients']  # Store for later use
                        kan_stats[model_name] = stats
                    else:
                        print(f"Warning: No coefficients found for {model_name}")
                        kan_stats[model_name] = None
                else:
                    print(f"Failed to load {model_name}")
                    kan_stats[model_name] = None
            else:
                print(f"File not found: {filepath}")
                kan_stats[model_name] = None
        
        # 2. Physics feature correlation analysis
        correlation_results = self.analyze_physics_feature_correlation(kan_stats)
        
        # 3. Statistical significance testing
        significance_results = self.perform_significance_testing(kan_stats)
        
        # 4. Generate summary statistics
        summary = self.generate_summary_statistics(kan_stats, correlation_results, significance_results)
        
        # 5. Compile complete results
        complete_results = {
            'coefficient_statistics': kan_stats,
            'physics_correlations': correlation_results,
            'significance_tests': significance_results,
            'summary_statistics': summary,
            'metadata': {
                'analysis_date': pd.Timestamp.now().isoformat(),
                'data_samples': self.raw_features.shape[0],
                'models_analyzed': len([k for k, v in kan_stats.items() if v is not None])
            }
        }
        
        print(f"\n✅ ANALYSIS COMPLETE!")
        print(f"   Models analyzed: {complete_results['metadata']['models_analyzed']}")
        print(f"   Data samples used: {complete_results['metadata']['data_samples']:,}")
        
        return complete_results
    
    def save_results(self, results: Dict[str, Any], output_dir: str = 'kan_statistical_analysis'):
        """
        Save analysis results to files.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save complete results as JSON (numpy arrays need special handling)
        import json
        
        def numpy_serializer(obj):
            """JSON serializer for numpy objects"""
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, np.bool_):
                return bool(obj)
            return obj
        
        # Create JSON-safe version
        json_results = {}
        for key, value in results.items():
            if key == 'coefficient_statistics':
                # Skip coefficient arrays for JSON (too large)
                json_results[key] = {k: {k2: v2 for k2, v2 in v.items() if k2 != 'coefficients'} 
                                   if v else None for k, v in value.items()}
            else:
                json_results[key] = value
        
        # Save JSON results
        with open(os.path.join(output_dir, 'statistical_analysis_results.json'), 'w') as f:
            json.dump(json_results, f, default=numpy_serializer, indent=2)
        
        # Save summary statistics as CSV
        if 'summary_statistics' in results and 'model_rankings' in results['summary_statistics']:
            df = pd.DataFrame(results['summary_statistics']['model_rankings'])
            df.to_csv(os.path.join(output_dir, 'model_rankings.csv'), index=False)
        
        print(f"\n📊 Results saved to {output_dir}/")
        print(f"   - statistical_analysis_results.json (complete analysis)")
        print(f"   - model_rankings.csv (model performance rankings)")


def main():
    """
    Main execution function for KAN physics discovery statistical analysis.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Statistical Analysis of KAN Physics Discovery')
    parser.add_argument('--data-path', type=str, default='../higgs/prepared-higgs_train.csv',
                       help='Path to HIGGS dataset')
    parser.add_argument('--models-dir', type=str, default='kan_models',
                       help='Directory containing KAN model checkpoints')
    parser.add_argument('--output-dir', type=str, default='kan_statistical_analysis',
                       help='Output directory for analysis results')
    parser.add_argument('--sample-size', type=int, default=50000,
                       help='Number of samples to use for analysis')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = KANPhysicsStatisticalAnalyzer(args.data_path, args.models_dir)
    
    # Run complete analysis
    results = analyzer.run_complete_analysis()
    
    # Save results
    analyzer.save_results(results, args.output_dir)
    
    print(f"\n🎯 STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"   Check {args.output_dir}/ for detailed results and visualizations")
    
    return results


if __name__ == "__main__":
    results = main()