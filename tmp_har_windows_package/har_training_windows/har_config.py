"""
HAR Pipeline Configuration

Modify the parameters below to configure your HAR model selection and training pipeline.
"""

import os


def _parse_env_list(env_name: str, default: list[str]) -> list[str]:
    value = os.getenv(env_name)
    if not value:
        return default
    return [item.strip() for item in value.split(',') if item.strip()]


# ================================================================================================================= #
# DATA CONFIGURATION
# ================================================================================================================= #

# Path to your extracted features directory
# This should contain folders like: w_500_sc_none, w_500_sc_minmax, w_500_sc_standard
DATA_PATH = os.getenv(
    "HAR_DATA_PATH",
    '/Volumes/USB DISK/Backup PrevOccupAI data/Prevoccupai_HAR/subject_data/output_features/extracted_features'
)

# Window size used during feature extraction
WINDOW_SIZE_SAMPLES = int(os.getenv("HAR_WINDOW_SIZE", "5000"))

# List of normalization folders to evaluate during model selection
AVAILABLE_NORMALIZATIONS = _parse_env_list("HAR_AVAILABLE_NORMALIZATIONS", ["standard", "none"])

# ================================================================================================================= #
# MODEL SELECTION CONFIGURATION  
# ================================================================================================================= #

# Data balancing strategy
# Options:
#   "main_classes"  - Balance main activity classes (recommended for general activity recognition)
#   "sub_classes"   - Balance all sub-activity classes (more detailed classification)
#   None            - No balancing applied
BALANCING_TYPE = os.getenv("HAR_BALANCING_TYPE", "main_classes")

# Number of features to retain after feature selection
# The pipeline will test multiple values, but this is used for production training
NUM_FEATURES_RETAIN = int(os.getenv("HAR_NUM_FEATURES_RETAIN", "20"))

# Best normalization scheme to use for production model
# Options: "minmax", "standard", "none"
# Note: The model selection will test all three, this is just for the final production model
BEST_NORMALIZATION = os.getenv("HAR_BEST_NORMALIZATION", "minmax")

# ================================================================================================================= #
# ADVANCED CONFIGURATION (Optional)
# ================================================================================================================= #

# Cross-validation splits for production model hyperparameter tuning
CV_SPLITS = int(os.getenv("HAR_CV_SPLITS", "5"))

# Directory to store analysis results
RESULTS_DIR = os.getenv("HAR_RESULTS_DIR", "HAR_results")

# Random seed for reproducibility (should match constants.py)
RANDOM_SEED = 42

# ================================================================================================================= #
# FEATURE SELECTION THRESHOLDS
# ================================================================================================================= #

# Low variance feature removal threshold
LOW_VARIANCE_THRESHOLD = 0.1

# Highly correlated features removal threshold  
CORRELATION_THRESHOLD = 0.9

# ================================================================================================================= #
# MODEL HYPERPARAMETER RANGES
# ================================================================================================================= #

# Random Forest parameters
RF_N_ESTIMATORS = [50, 100, 500, 1000]
RF_MAX_DEPTH = [2, 5, 10, 20, 30]
RF_CRITERION = ['gini', 'entropy']

# KNN parameters
KNN_N_NEIGHBORS = list(range(1, 15))
KNN_P_VALUES = [1, 2]  # 1=Manhattan, 2=Euclidean

# SVM parameters
SVM_C_VALUES = [10**i for i in range(-4, 4)]  # [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
SVM_GAMMA_VALUES = [10**i for i in range(-5, 0)]  # [0.00001, 0.0001, 0.001, 0.01, 0.1]
SVM_KERNELS = ['rbf', 'linear']
