"""
HAR Pipeline Configuration

Modify the parameters below to configure your HAR model selection and training pipeline.
"""

# ================================================================================================================= #
# DATA CONFIGURATION
# ================================================================================================================= #

# Path to your extracted features directory
# This should contain folders like: w_500_sc_none, w_500_sc_minmax, w_500_sc_standard
DATA_PATH = "path/to/your/extracted/features"

# Window size used during feature extraction
WINDOW_SIZE_SAMPLES = 500

# ================================================================================================================= #
# MODEL SELECTION CONFIGURATION  
# ================================================================================================================= #

# Data balancing strategy
# Options:
#   "main_classes"  - Balance main activity classes (recommended for general activity recognition)
#   "sub_classes"   - Balance all sub-activity classes (more detailed classification)
#   None            - No balancing applied
BALANCING_TYPE = "main_classes"

# Number of features to retain after feature selection
# The pipeline will test multiple values, but this is used for production training
NUM_FEATURES_RETAIN = 20

# Best normalization scheme to use for production model
# Options: "minmax", "standard", "none"
# Note: The model selection will test all three, this is just for the final production model
BEST_NORMALIZATION = "minmax"

# ================================================================================================================= #
# ADVANCED CONFIGURATION (Optional)
# ================================================================================================================= #

# Cross-validation splits for production model hyperparameter tuning
CV_SPLITS = 5

# Directory to store analysis results
RESULTS_DIR = "HAR_results"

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
