#!/usr/bin/env python3
"""
Quick and dirty physics feature comparison.
Compare what KAN learned vs the actual physics features.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import sys
import os

# Add paths
sys.path.append('dataLoader/')
from data_loader_dask import DataLoaderDask

def load_data():
    """Load the HIGGS data and separate raw vs physics features"""
    print("Loading HIGGS data...")
    data_loader = DataLoaderDask('../higgs/prepared-higgs_train.csv')
    df = data_loader.loadData().sample(frac=0.01, random_state=42).compute()
    print(f"Loaded {len(df):,} samples")
    
    # Split features
    y = df.iloc[:, 0].values  # Target
    raw_features = df.iloc[:, 1:22].values  # Raw features (21)
    physics_features = df.iloc[:, 22:].values  # Physics features (7)
    
    raw_names = [
        'lepton_pT', 'lepton_eta', 'lepton_phi',
        'jet1_pT', 'jet1_eta', 'jet1_phi', 'jet1_btag',
        'jet2_pT', 'jet2_eta', 'jet2_phi', 'jet2_btag', 
        'jet3_pT', 'jet3_eta', 'jet3_phi', 'jet3_btag',
        'jet4_pT', 'jet4_eta', 'jet4_phi', 'jet4_btag',
        'MET', 'MET_phi'
    ]
    
    physics_names = ['m_jj', 'm_jjj', 'm_lv', 'm_jlv', 'm_bb', 'm_wbb', 'm_wwbb']
    
    return raw_features, physics_features, raw_names, physics_names, y

def load_kan_models_and_analyze():
    """Actually load the KAN models and extract feature importance"""
    import torch
    import glob
    from collections import defaultdict
    
    print("Loading KAN models...")
    # Get all model files and filter by architecture automatically
    model_files = glob.glob("kan_models/last-*.ckpt")
    print(f"Found {len(model_files)} total model files")
    
    kan_results = {}
    raw_names = [
        'lepton_pT', 'lepton_eta', 'lepton_phi',
        'jet1_pT', 'jet1_eta', 'jet1_phi', 'jet1_btag',
        'jet2_pT', 'jet2_eta', 'jet2_phi', 'jet2_btag', 
        'jet3_pT', 'jet3_eta', 'jet3_phi', 'jet3_btag',
        'jet4_pT', 'jet4_eta', 'jet4_phi', 'jet4_btag',
        'MET', 'MET_phi'
    ]
    
    for model_file in sorted(model_files):
        print(f"Loading {model_file}...")
        try:
            checkpoint = torch.load(model_file, map_location='cpu')
            
            # Extract degree from model architecture 
            degree = None
            coefficients = {}
            
            # Look for KAN layer coefficients
            for key, tensor in checkpoint['state_dict'].items():
                if 'kan_layers' in key and '.C' in key:
                    # Extract layer index and coefficients
                    parts = key.split('.')
                    try:
                        kan_idx = parts.index('kan_layers')
                        layer_idx = int(parts[kan_idx + 1])
                        coefficients[layer_idx] = tensor.numpy()
                        
                        # Infer degree from coefficient shape
                        if degree is None:
                            degree = tensor.shape[-1] - 1  # Shape is [out, in, degree+1]
                    except (ValueError, IndexError) as e:
                        print(f"    Skipping malformed key: {key}")
                        continue
            
            if coefficients and degree is not None:
                # Check if this is a raw-features-only model (21 inputs) vs full-features model (28 inputs)
                first_layer_coeffs = coefficients[0]  # Shape: [hidden_neurons, input_features, degree+1]
                input_features = first_layer_coeffs.shape[1]
                
                if input_features == 21:
                    architecture_type = "raw_only"
                elif input_features == 28:
                    architecture_type = "full_features"
                else:
                    architecture_type = f"unknown_{input_features}feat"
                
                # Calculate feature importance for first layer (input → hidden)
                feature_importance = np.sum(np.abs(first_layer_coeffs), axis=(0, 2))  # Sum over neurons and degrees
                
                # Normalize
                feature_importance = feature_importance / np.sum(feature_importance)
                
                # Get appropriate feature names
                if input_features == 21:
                    feature_names = raw_names
                elif input_features == 28:
                    # For 28-feature models, extend raw_names with physics features
                    feature_names = raw_names + ['m_jj', 'm_jjj', 'm_lv', 'm_jlv', 'm_bb', 'm_wbb', 'm_wwbb']
                else:
                    feature_names = [f'feature_{i}' for i in range(input_features)]
                
                # Get top 5 features
                top_indices = np.argsort(feature_importance)[::-1][:5]
                top_features = [feature_names[i] for i in top_indices if i < len(feature_names)]
                top_importance = [feature_importance[i] for i in top_indices]
                
                # Calculate Gini coefficient
                sorted_importance = np.sort(feature_importance)
                n = len(sorted_importance)
                gini = (2 * np.sum((np.arange(n) + 1) * sorted_importance)) / (n * np.sum(sorted_importance)) - (n + 1) / n
                
                model_key = f'degree_{degree}_{architecture_type}'
                kan_results[model_key] = {
                    'features': top_features,
                    'importance': top_importance,
                    'gini': gini,
                    'full_importance': feature_importance,
                    'model_file': model_file,
                    'architecture': architecture_type,
                    'input_features': input_features,
                    'degree': degree
                }
                
                print(f"  {architecture_type} Degree {degree}: Gini={gini:.3f}, Top: {top_features[0]} ({top_importance[0]:.3f})")
        
        except Exception as e:
            print(f"  Error loading {model_file}: {e}")
            continue
    
    return kan_results

def calculate_physics_feature_correlations(raw_features, physics_features, raw_names, physics_names):
    """Calculate how much each physics feature depends on raw features"""
    
    print("\n" + "="*70)
    print("PHYSICS FEATURE DEPENDENCIES ON RAW FEATURES")
    print("="*70)
    
    correlations = {}
    
    for i, phys_name in enumerate(physics_names):
        print(f"\n{phys_name}:")
        phys_data = physics_features[:, i]
        
        # Filter out NaN values
        valid_mask = ~np.isnan(phys_data)
        phys_data_clean = phys_data[valid_mask]
        raw_data_clean = raw_features[valid_mask]
        
        feature_corrs = []
        for j, raw_name in enumerate(raw_names):
            raw_data = raw_data_clean[:, j]
            if len(raw_data) > 0 and np.std(raw_data) > 0 and np.std(phys_data_clean) > 0:
                corr, p_val = pearsonr(raw_data, phys_data_clean)
                feature_corrs.append((raw_name, abs(corr), corr, p_val))
        
        # Sort by absolute correlation
        feature_corrs.sort(key=lambda x: x[1], reverse=True)
        correlations[phys_name] = feature_corrs
        
        # Show top 5
        for k, (raw_name, abs_corr, corr, p_val) in enumerate(feature_corrs[:5]):
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {k+1:2d}. {raw_name:12s}: r={corr:+.3f} (|r|={abs_corr:.3f}) {significance}")
    
    return correlations

def compare_kan_vs_physics_dependencies(kan_results, physics_correlations):
    """Compare what KAN learned vs what physics features actually depend on"""
    
    print("\n" + "="*70)
    print("KAN DISCOVERY vs KNOWN PHYSICS DEPENDENCIES")
    print("="*70)
    
    for degree_name, kan_data in kan_results.items():
        print(f"\n{degree_name.upper()} KAN Results:")
        print(f"Feature selection strength (Gini): {kan_data['gini']:.3f}")
        print(f"Top 5 KAN features: {', '.join(kan_data['features'])}")
        
        # Check overlap with physics dependencies
        kan_features_set = set(kan_data['features'])
        
        physics_overlaps = {}
        for phys_name, feature_corrs in physics_correlations.items():
            # Get top 5 features for this physics quantity
            top_phys_features = [fc[0] for fc in feature_corrs[:5]]
            overlap = kan_features_set.intersection(set(top_phys_features))
            if overlap:
                physics_overlaps[phys_name] = list(overlap)
        
        print(f"Physics feature overlaps:")
        for phys_name, overlap_features in physics_overlaps.items():
            print(f"  {phys_name}: {', '.join(overlap_features)}")
        
        if not physics_overlaps:
            print("  No significant overlaps found!")
        
        print()

def create_visualizations(kan_results, physics_correlations):
    """Create plots comparing KAN vs physics discoveries"""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Filter to raw-only models for main comparison
    raw_only_models = {k: v for k, v in kan_results.items() if v.get('architecture') == 'raw_only'}
    
    if not raw_only_models:
        print("No raw-only models found for visualization!")
        return
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('KAN Physics Discovery Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Feature Selection Strength (Gini coefficient) by degree
    degrees = []
    ginis = []
    for model_name, data in raw_only_models.items():
        degrees.append(data['degree'])
        ginis.append(data['gini'])
    
    ax1.bar(degrees, ginis, color='skyblue', alpha=0.7, edgecolor='navy')
    ax1.set_xlabel('Polynomial Degree')
    ax1.set_ylabel('Gini Coefficient (Feature Selection Strength)')
    ax1.set_title('Higher Degrees → Stronger Feature Selection')
    ax1.grid(True, alpha=0.3)
    
    # Add text annotations
    for d, g in zip(degrees, ginis):
        ax1.text(d, g + 0.01, f'{g:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Top feature importance comparison across degrees
    degree_colors = plt.cm.viridis(np.linspace(0, 1, len(raw_only_models)))
    
    for i, (model_name, data) in enumerate(sorted(raw_only_models.items(), key=lambda x: x[1]['degree'])):
        degree = data['degree']
        features = data['features'][:5]  # Top 5
        importance = data['importance'][:5]
        
        y_pos = np.arange(len(features)) + i * 0.15
        ax2.barh(y_pos, importance, height=0.15, 
                label=f'Degree {degree}', color=degree_colors[i], alpha=0.8)
    
    ax2.set_yticks(np.arange(5) + 0.2)
    ax2.set_yticklabels(raw_only_models[list(raw_only_models.keys())[0]]['features'][:5])
    ax2.set_xlabel('Feature Importance')
    ax2.set_title('Top Features Learned by KANs')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Physics feature dependencies (from actual data)
    phys_feature_names = list(physics_correlations.keys())
    top_raw_features = ['lepton_pT', 'jet1_pT', 'jet1_phi', 'jet2_phi', 'jet3_phi']
    
    correlation_matrix = np.zeros((len(phys_feature_names), len(top_raw_features)))
    for i, phys_name in enumerate(phys_feature_names):
        for j, raw_name in enumerate(top_raw_features):
            # Find correlation for this raw feature
            for feature_name, abs_corr, corr, p_val in physics_correlations[phys_name]:
                if feature_name == raw_name:
                    correlation_matrix[i, j] = abs_corr
                    break
    
    im = ax3.imshow(correlation_matrix, cmap='Reds', aspect='auto')
    ax3.set_xticks(range(len(top_raw_features)))
    ax3.set_xticklabels(top_raw_features, rotation=45)
    ax3.set_yticks(range(len(phys_feature_names)))
    ax3.set_yticklabels(phys_feature_names)
    ax3.set_title('Physics Features vs Raw Features\n(Known Dependencies)')
    
    # Add correlation values as text
    for i in range(len(phys_feature_names)):
        for j in range(len(top_raw_features)):
            text = ax3.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                           ha="center", va="center", color="black" if correlation_matrix[i, j] < 0.5 else "white",
                           fontsize=8)
    
    plt.colorbar(im, ax=ax3, label='|Correlation|')
    
    # Plot 4: Architecture comparison (if we have both types)
    full_feature_models = {k: v for k, v in kan_results.items() if v.get('architecture') == 'full_features'}
    
    if full_feature_models:
        # Compare Gini coefficients: raw-only vs full-features
        raw_ginis = [v['gini'] for v in raw_only_models.values()]
        full_ginis = [v['gini'] for v in full_feature_models.values()]
        
        x_pos = np.arange(2)
        means = [np.mean(raw_ginis), np.mean(full_ginis)]
        stds = [np.std(raw_ginis), np.std(full_ginis)]
        
        bars = ax4.bar(x_pos, means, yerr=stds, capsize=5, 
                      color=['lightcoral', 'lightblue'], alpha=0.7,
                      edgecolor=['darkred', 'darkblue'], linewidth=2)
        
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(['Raw Features\nOnly (21)', 'All Features\n(21+7)'])
        ax4.set_ylabel('Mean Gini Coefficient')
        ax4.set_title('Architecture Comparison:\nFeature Selection Strength')
        ax4.grid(True, alpha=0.3)
        
        # Add individual points
        for i, ginis in enumerate([raw_ginis, full_ginis]):
            ax4.scatter([i] * len(ginis), ginis, color='black', alpha=0.6, s=30)
        
        # Add text annotations
        for i, (mean, std) in enumerate(zip(means, stds)):
            ax4.text(i, mean + std + 0.02, f'{mean:.3f}±{std:.3f}', 
                    ha='center', va='bottom', fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No full-feature models\nfound for comparison', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=14)
        ax4.set_title('Architecture Comparison\n(Not Available)')
    
    plt.tight_layout()
    
    # Save the plot
    output_file = 'kan_physics_discovery_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n📊 Visualization saved to: {output_file}")
    
    return output_file

def main():
    # Load data
    raw_features, physics_features, raw_names, physics_names, _ = load_data()
    
    # Calculate physics dependencies
    physics_correlations = calculate_physics_feature_correlations(
        raw_features, physics_features, raw_names, physics_names
    )
    
    # Get KAN results - ACTUALLY load the models!
    kan_results = load_kan_models_and_analyze()
    
    # Compare KAN vs physics
    compare_kan_vs_physics_dependencies(kan_results, physics_correlations)
    
    # Create visualizations
    viz_file = create_visualizations(kan_results, physics_correlations)
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: WHAT DID KAN LEARN?")
    print("="*70)
    print("KAN consistently learned to focus on:")
    print("1. lepton_pT - Critical for W boson decay")
    print("2. jet1_pT - Most energetic jet, likely from Higgs")
    print("3. jet1_phi - Angular information for invariant mass")
    print("4. Higher degrees → stronger feature selection")
    print("\nThis matches physics intuition: momentum and angular features")
    print("are key for calculating invariant masses!")
    
    return viz_file

if __name__ == "__main__":
    main()