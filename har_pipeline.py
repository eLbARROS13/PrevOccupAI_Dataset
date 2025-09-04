#!/usr/bin/env python3
"""
HAR Model Selection and Training Pipeline

This script orchestrates the complete Human Activity Recognition (HAR) model selection and training pipeline. It performs the following steps:

1. Load extracted features from different normalization schemes
2. Perform nested cross-validation to compare Random Forest, KNN, and SVM models
3. Analyze results to determine the best performing model
4. Train the production model using the best performing algorithm
5. Evaluate the production model on the test set

Usage:
    python har_pipeline.py

Configuration:
    Modify the CONFIGURATION section below to adjust parameters for your specific dataset.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the project root to Python path to import HAR modules
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import configuration
from har_config import *

# HAR package imports
from HAR.model_selection import perform_model_selection, train_production_model

# ------------------------------------------------------------------------------------------------------------------- #
# HELPER FUNCTIONS
# ------------------------------------------------------------------------------------------------------------------- #

def validate_configuration():
    """Validate the configuration parameters."""
    
    print("🔍 Validating configuration...")
    
    # Check if data path exists
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data path does not exist: {DATA_PATH}")
    
    # Check if expected normalization folders exist
    expected_folders = [f"w_{WINDOW_SIZE_SAMPLES}_sc_{norm}" for norm in ['none', 'minmax', 'standard']]
    missing_folders = []
    
    for folder in expected_folders:
        folder_path = os.path.join(DATA_PATH, folder)
        if not os.path.exists(folder_path):
            missing_folders.append(folder) 

    if missing_folders:
        print(f"⚠️  Warning: Missing normalization folders: {missing_folders}")
        print("   The pipeline will only run for available normalization schemes.")
    
    # Validate parameters
    if BALANCING_TYPE not in ["main_classes", "sub_classes", None]:
        raise ValueError(f"Invalid balancing_type: {BALANCING_TYPE}")
    
    if BEST_NORMALIZATION not in ["minmax", "standard", "none"]:
        raise ValueError(f"Invalid normalization type: {BEST_NORMALIZATION}")
    
    if NUM_FEATURES_RETAIN <= 0:
        raise ValueError(f"num_features_retain must be positive: {NUM_FEATURES_RETAIN}")
    
    print("✅ Configuration validated successfully!")

def create_results_directory():
    """Create directory for storing results analysis."""
    
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"📁 Created results directory: {RESULTS_DIR}")
    else:
        print(f"📁 Using existing results directory: {RESULTS_DIR}")


def analyze_nested_cv_results():
    """
    Analyze the nested cross-validation results to determine the best model.
    
    Returns:
        str: Name of the best performing model
    """
    
    print("\n📊 Analyzing nested cross-validation results...")
    
    # Look for CSV result files in HAR directory
    har_results_dir = os.path.join("HAR", "results")
    
    if not os.path.exists(har_results_dir):
        print(f"⚠️  Warning: Results directory not found: {har_results_dir}")
        print("   Make sure to run model selection first!")
        return "Random Forest"  # Default fallback
    
    # Find all CSV files with results
    csv_files = []
    for file in os.listdir(har_results_dir):
        if file.endswith('.csv') and str(WINDOW_SIZE_SAMPLES) in file:
            csv_files.append(os.path.join(har_results_dir, file))
    
    if not csv_files:
        print(f"⚠️  Warning: No result files found for window size {WINDOW_SIZE_SAMPLES}")
        print("   Make sure to run model selection first!")
        return "Random Forest"  # Default fallback
    
    # Aggregate results from all CSV files
    all_results = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            all_results.append(df)
            print(f"   📄 Loaded results from: {os.path.basename(csv_file)}")
        except Exception as e:
            print(f"   ❌ Error loading {csv_file}: {e}")
    
    if not all_results:
        print("   ❌ No valid result files found!")
        return "Random Forest"  # Default fallback
    
    # Combine all results
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # Group by model and calculate mean accuracy
    model_performance = combined_results.groupby('estimator_name')['test_accuracy'].agg(['mean', 'std', 'count'])
    model_performance = model_performance.sort_values('mean', ascending=False)
    
    print(f"\n📈 Model Performance Summary:")
    print(f"{'Model':<15} {'Mean Accuracy':<15} {'Std Dev':<10} {'Count':<8}")
    print("-" * 55)
    
    for model, row in model_performance.iterrows():
        print(f"{model:<15} {row['mean']:<15.4f} {row['std']:<10.4f} {row['count']:<8}")
    
    # Get the best model
    best_model = model_performance.index[0]
    best_accuracy = model_performance.iloc[0]['mean']
    
    print(f"\n🏆 Best performing model: {best_model}")
    print(f"   📊 Mean accuracy: {best_accuracy:.4f}")
    
    # Save analysis to file
    analysis_file = os.path.join(RESULTS_DIR, f"model_analysis_w{WINDOW_SIZE_SAMPLES}.csv")
    model_performance.to_csv(analysis_file)
    print(f"   💾 Analysis saved to: {analysis_file}")
    
    return best_model


def print_pipeline_summary(best_model):
    """Print a summary of the pipeline configuration and results."""
    
    print("\n" + "="*70)
    print("🎯 HAR PIPELINE SUMMARY")
    print("="*70)
    print(f"📁 Data Path: {DATA_PATH}")
    print(f"🪟 Window Size: {WINDOW_SIZE_SAMPLES} samples")
    print(f"⚖️  Balancing Type: {BALANCING_TYPE}")
    print(f"🔧 Normalization: {BEST_NORMALIZATION}")
    print(f"📊 Features Retained: {NUM_FEATURES_RETAIN}")
    print(f"🏆 Best Model: {best_model}")
    print("="*70)


# ------------------------------------------------------------------------------------------------------------------- #
# MAIN PIPELINE
# ------------------------------------------------------------------------------------------------------------------- #

def run_model_selection():
    """
    Run the nested cross-validation model selection process.
    
    This evaluates Random Forest, KNN, and SVM models across different
    normalization schemes and feature counts.
    """
    
    print("\n🔬 STEP 1: Running Model Selection (Nested Cross-Validation)")
    print("-" * 60)
    
    try:
        perform_model_selection(
            data_path=DATA_PATH,
            balancing_type=BALANCING_TYPE,
            window_size_samples=WINDOW_SIZE_SAMPLES
        )
        print("✅ Model selection completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during model selection: {e}")
        raise


def run_production_training(best_model):
    """
    Train the production model using the best performing algorithm.
    
    Args:
        best_model (str): Name of the best performing model from nested CV
    """
    
    print(f"\n🏭 STEP 2: Training Production Model ({best_model})")
    print("-" * 60)
    
    try:
        train_production_model(
            data_path=DATA_PATH,
            num_features_retain=NUM_FEATURES_RETAIN,
            balancing_type=BALANCING_TYPE,
            norm_type=BEST_NORMALIZATION,
            window_size_samples=WINDOW_SIZE_SAMPLES,
            best_model_name=best_model
        )
        print("✅ Production model training completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during production training: {e}")
        raise


def main():
    """Main pipeline execution function."""
    
    print("🚀 Starting HAR Model Selection and Training Pipeline")
    print("="*70)
    
    try:
        # Step 0: Validate configuration
        validate_configuration()
        create_results_directory()
        
        # Step 1: Run nested cross-validation for model selection
        print("\n" + "="*70)
        run_model_selection()
        
        # Step 2: Analyze results to find the best model
        print("\n" + "="*70)
        best_model = analyze_nested_cv_results()
        
        # Step 3: Train production model with the best algorithm
        print("\n" + "="*70)
        run_production_training(best_model)
        
        # Step 4: Print summary
        print("\n" + "="*70)
        print_pipeline_summary(best_model)
        
        print(f"\n🎉 Pipeline completed successfully!")
        print(f"📁 Check the HAR/production_models/{WINDOW_SIZE_SAMPLES}_w_size/ directory for trained models")
        print(f"📊 Check the {RESULTS_DIR}/ directory for analysis results")
        
    except Exception as e:
        print(f"\n💥 Pipeline failed with error: {e}")
        print("Please check your configuration and data paths.")
        sys.exit(1)


# ------------------------------------------------------------------------------------------------------------------- #
# SCRIPT ENTRY POINT
# ------------------------------------------------------------------------------------------------------------------- #

if __name__ == "__main__":
    # You can modify these parameters here or at the top of the file
    
    # Example: Override configuration for different experiments
    # DATA_PATH = "/path/to/your/feature/data"
    # WINDOW_SIZE_SAMPLES = 1000
    # BALANCING_TYPE = "sub_classes"
    # NUM_FEATURES_RETAIN = 15
    # BEST_NORMALIZATION = "standard"
    
    main()
