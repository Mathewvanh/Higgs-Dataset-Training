#!/usr/bin/env python3
"""
Train KAN models on ONLY the 21 raw kinematic features from HIGGS dataset.

This is crucial for testing whether KANs can discover physics-derived features
without being given them explicitly. The original trainer uses all 28 features
(21 raw + 7 physics-derived), which defeats the purpose of feature discovery.

Usage:
    python train_raw_features_kan.py --degree 3
    python train_raw_features_kan.py --degree 5  
    python train_raw_features_kan.py --degree 10
"""

import os
import sys
import logging
import argparse
import numpy as np
from typing import Dict, Any

# Add paths for imports
sys.path.append('kerasModel/trainer/')
sys.path.append('dataLoader/')

from kan_trainer import KANTrainer


class RawFeatureKANTrainer(KANTrainer):
    """
    KAN trainer that uses ONLY the 21 raw kinematic features.
    
    Raw features (columns 1-21):
    - Lepton momentum (pT, η, φ)
    - 4 jet momenta (pT, η, φ)
    - Missing transverse momentum (magnitude, φ)  
    - b-tagging info for jets
    
    Excludes physics-derived features (columns 22-28):
    - Invariant masses (m_ll, m_jj, m_bb, etc.)
    - Calculated from raw features by physicists
    """
    
    def __init__(self, dataFrame, params: dict = None):
        # Update default parameters for raw feature experiment
        if params is None:
            params = {}
            
        # Override input dimension to 21 (raw features only)
        # RESEARCH-BASED PARAMETERS from arXiv:2408.02743 (successful HIGGS KAN)
        default_params = {
            "epochs": 50,                    # More epochs for convergence
            "batch_size": 256,               # Research used 256, not 1024
            "learning_rate": 3e-4,           # Research used 3×10^-4, not 1e-3
            "weight_decay": 1e-5,
            "hidden_sizes": [45],            # Research used 22→45→1, we use 21→45→1
            "degree": params.get("degree", 3),  # Research used degree 3, not 5
            "dropout": 0.0,                  # Remove dropout for cleaner learning
            "use_input_scaling": True,
            "init_scale": 1.0,               # More conservative initialization
            "min_sample_size": 100000,
            "validation_split": 0.2,
            "random_state": 42,
            "accelerator": "gpu",
            "devices": 1,
            "precision": "32"  # Full precision for KAN stability
        }
        
        # Merge with provided params
        merged_params = {**default_params, **params}
        
        # Initialize parent class
        super().__init__(dataFrame, merged_params)
        
        # Create separate output directory for raw feature models
        self.output_dir = f'kan_models_raw_degree_{self.params["degree"]}'
        os.makedirs(self.output_dir, exist_ok=True)
        
        logging.info(f"RawFeatureKANTrainer initialized")
        logging.info(f"Using ONLY 21 raw features (excluding 7 physics features)")
        logging.info(f"Polynomial degree: {self.params['degree']}")
        logging.info(f"Output directory: {self.output_dir}")
    
    def prepare_data(self, sample: bool = False, frac: float = 0.1):
        """
        Prepare HIGGS data using ONLY the 21 raw kinematic features.
        
        CRITICAL: This excludes the 7 physics-derived features to test
        whether KANs can discover them automatically.
        """
        logging.info("Preparing HIGGS data with ONLY 21 raw features...")
        
        try:
            # Convert Dask DataFrame to Pandas
            if sample:
                df = self.dataFrame.sample(frac=frac, random_state=self.params['random_state']).compute()
                logging.info(f"Sampled {frac*100:.1f}% of data: {len(df):,} rows")
            else:
                df = self.dataFrame.compute()
                logging.info(f"Using full dataset: {len(df):,} rows")
            
            # Check minimum sample size
            if len(df) < self.params['min_sample_size']:
                raise ValueError(f"Sample size {len(df)} is less than minimum {self.params['min_sample_size']}")
            
            # Separate features and target
            y = df.iloc[:, 0].values  # Target (signal=1, background=0)
            
            # *** CRITICAL CHANGE: Use ONLY raw features (columns 1-21) ***
            X = df.iloc[:, 1:22].values  # Raw features ONLY (21 features)
            
            # RESEARCH-BASED PREPROCESSING: Apply SAFE logarithmic transform to momenta
            # Research showed this is critical for KAN success on HIGGS data
            momentum_indices = [0, 3, 7, 11, 15, 18]  # lepton_pT, jet1_pT, jet2_pT, jet3_pT, jet4_pT, MET
            X_transformed = X.copy()
            
            # Apply SAFE log(1+x) transform - ensure no negative values
            for idx in momentum_indices:
                # Clip to ensure positive values before log transform
                X_transformed[:, idx] = np.maximum(X_transformed[:, idx], 0.0)
                X_transformed[:, idx] = np.log1p(X_transformed[:, idx])  # More numerically stable log(1+x)
            
            # Check for any remaining NaN/inf values
            if np.any(~np.isfinite(X_transformed)):
                logging.warning("Found non-finite values after log transform, clipping...")
                X_transformed = np.nan_to_num(X_transformed, nan=0.0, posinf=1.0, neginf=0.0)
            
            # Use Min-Max scaling [0,1] instead of standard scaling (research finding)
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X = scaler.fit_transform(X_transformed)
            
            # Log the feature selection
            logging.info("*** FEATURE SELECTION ***")
            logging.info(f"Target shape: {y.shape}")
            logging.info(f"Features shape: {X.shape}")
            logging.info(f"Using columns 1-21: RAW kinematic features ONLY")
            logging.info(f"Excluding columns 22-28: Physics-derived features")
            logging.info(f"Class distribution - Signal: {np.sum(y)}, Background: {len(y) - np.sum(y)}")
            
            # Verify we have exactly 21 features
            if X.shape[1] != 21:
                raise ValueError(f"Expected 21 raw features, got {X.shape[1]}")
            
            # Continue with normal train/val/test split from parent class
            from sklearn.model_selection import train_test_split
            import torch
            from torch.utils.data import DataLoader
            
            # Split into train, validation, test
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                X, y, 
                test_size=0.1,
                random_state=self.params['random_state'],
                stratify=y
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val, y_train_val,
                test_size=self.params['validation_split'],
                random_state=self.params['random_state'],
                stratify=y_train_val
            )
            
            logging.info(f"Split - Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
            
            # Create datasets and loaders (import from parent)
            from kerasModel.trainer.kan_trainer import HiggsDataset
            
            train_dataset = HiggsDataset(X_train, y_train)
            val_dataset = HiggsDataset(X_val, y_val)
            test_dataset = HiggsDataset(X_test, y_test)
            
            # Create data loaders
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.params['batch_size'],
                shuffle=True,
                num_workers=0,
                pin_memory=True
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.params['batch_size'],
                shuffle=False,
                num_workers=0,
                pin_memory=True
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.params['batch_size'],
                shuffle=False,
                num_workers=0,
                pin_memory=True
            )
            
            return train_loader, val_loader, test_loader
            
        except Exception as e:
            logging.error(f"Error preparing raw feature data: {e}")
            raise
    
    def create_model(self):
        """Create KAN model for raw feature HIGGS classification"""
        sys.path.append('kerasModel/models/')
        from higgs_kan_model import HiggsKANLightning
        
        # Create model with 21 input features instead of 28
        model = HiggsKANLightning(
            input_dim=21,  # *** CRITICAL: Only 21 raw features ***
            hidden_sizes=self.params['hidden_sizes'],
            degree=self.params['degree'],
            dropout=self.params['dropout'],
            learning_rate=self.params['learning_rate'],
            weight_decay=self.params['weight_decay'],
            use_input_scaling=self.params['use_input_scaling'],
            init_scale=self.params['init_scale']
        )
        
        logging.info(f"Created RAW FEATURE KAN model:")
        logging.info(f"  Input: 21 raw features")
        logging.info(f"  Architecture: 21 → {' → '.join(map(str, self.params['hidden_sizes']))} → 1 (RESEARCH-OPTIMIZED)")
        logging.info(f"  Polynomial degree: {self.params['degree']}")
        logging.info(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
    
    def train_model(self, sample: bool = False, frac: float = 0.1):
        """Train KAN model on raw features only"""
        logging.info("=" * 80)
        logging.info("TRAINING KAN ON RAW FEATURES ONLY (Physics Discovery Test)")
        logging.info("=" * 80)
        
        # Call parent implementation with modified model creation
        super().train_model(sample, frac)
    
    def get_experiment_info(self) -> Dict[str, Any]:
        """Get information about this raw feature experiment"""
        return {
            'experiment_type': 'raw_features_only',
            'input_features': 21,
            'excluded_features': 7,
            'feature_types': {
                'included': 'Raw kinematic measurements (momentum, angles, missing energy)',
                'excluded': 'Physics-derived (invariant masses, transverse masses)'
            },
            'hypothesis': 'Can KAN discover physics features automatically?',
            'degree': self.params['degree'],
            'architecture': f"21 → {' → '.join(map(str, self.params['hidden_sizes']))} → 1"
        }


def main():
    parser = argparse.ArgumentParser(description='Train KAN on raw HIGGS features only')
    parser.add_argument('--degree', type=int, default=3, choices=[3, 5, 7, 10],
                       help='Polynomial degree for KAN (default: 3, research-proven optimal)')
    parser.add_argument('--sample', action='store_true',
                       help='Use sample of data for faster training')
    parser.add_argument('--frac', type=float, default=0.1,
                       help='Fraction of data to use if sampling (default: 0.1)')
    parser.add_argument('--epochs', type=int, default=25,
                       help='Number of training epochs (default: 25)')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'raw_kan_degree_{args.degree}_training.log'),
            logging.StreamHandler()
        ]
    )
    
    # Load HIGGS data
    data_path = '../higgs/prepared-higgs_train.csv'
    if not os.path.exists(data_path):
        logging.error(f"Data file not found: {data_path}")
        logging.info("Please run data preparation first")
        return
    
    from data_loader_dask import DataLoaderDask
    data_loader = DataLoaderDask(data_path)
    dataFrame = data_loader.loadData()
    
    # Setup training parameters - RESEARCH-BASED ARCHITECTURE
    params = {
        "degree": args.degree,
        "epochs": args.epochs,
        # Research parameters override main() defaults with optimal values
        "batch_size": 256,               # Research used 256, not 1024
        "learning_rate": 3e-4,           # Research used 3×10^-4, not 1e-3
        "hidden_sizes": [45],            # *** CRITICAL: Research used 22→45→1 architecture ***
        "dropout": 0.0,                  # Remove dropout for cleaner learning
        "use_input_scaling": True
    }
    
    # Create and train raw feature KAN
    trainer = RawFeatureKANTrainer(dataFrame, params)
    
    # Log experiment info
    exp_info = trainer.get_experiment_info()
    logging.info("\n" + "="*60)
    logging.info("EXPERIMENT CONFIGURATION")
    logging.info("="*60)
    for key, value in exp_info.items():
        if isinstance(value, dict):
            logging.info(f"{key}:")
            for subkey, subvalue in value.items():
                logging.info(f"  {subkey}: {subvalue}")
        else:
            logging.info(f"{key}: {value}")
    logging.info("="*60)
    
    # Train the model
    trainer.train_model(sample=args.sample, frac=args.frac)
    
    # Plot training history
    trainer.plot_training_history()
    
    logging.info("Raw feature KAN training completed!")
    logging.info(f"Model saved to: {trainer.output_dir}")
    logging.info("Next step: Compare performance with full-feature models")


if __name__ == "__main__":
    main()