#!/usr/bin/env python3
"""
Simple HAR Pipeline Example

This is a simplified example showing how to run the HAR model selection and training pipeline.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import the main pipeline
from har_pipeline import main

# Import and modify configuration
import har_config

# ================================================================================================================= #
# QUICK CONFIGURATION
# ================================================================================================================= #

# Update these paths for your specific setup
har_config.DATA_PATH = "/Users/goncalobarros/Documents/projects/PrevOccupAI_Dataset/extracted_features"
har_config.WINDOW_SIZE_SAMPLES = 5000
har_config.BALANCING_TYPE = "main_classes"
har_config.NUM_FEATURES_RETAIN = 20
har_config.BEST_NORMALIZATION = "minmax"

# ================================================================================================================= #
# PIPELINE EXECUTION
# ================================================================================================================= #

if __name__ == "__main__":
    print("🎯 Running HAR Pipeline with the following configuration:")
    print(f"   📁 Data Path: {har_config.DATA_PATH}")
    print(f"   🪟 Window Size: {har_config.WINDOW_SIZE_SAMPLES}")
    print(f"   ⚖️  Balancing: {har_config.BALANCING_TYPE}")
    print(f"   🔧 Features: {har_config.NUM_FEATURES_RETAIN}")
    print(f"   📊 Normalization: {har_config.BEST_NORMALIZATION}")
    print()
    
    # Run the pipeline
    main()
