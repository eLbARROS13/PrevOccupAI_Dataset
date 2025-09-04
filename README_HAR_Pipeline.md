# HAR Model Selection and Training Pipeline

This pipeline orchestrates the complete Human Activity Recognition (HAR) model selection and training process using your HAR package.

## 📋 Overview

The pipeline performs the following steps:

1. **Model Selection**: Evaluates Random Forest, KNN, and SVM using nested cross-validation
2. **Result Analysis**: Determines which model performed best across different configurations
3. **Production Training**: Trains the final model using the best-performing algorithm
4. **Evaluation**: Tests the production model on held-out test data

## 🚀 Quick Start

### 1. Update Configuration

Edit `har_config.py` to match your setup:

```python
# Path to your extracted features
DATA_PATH = "/path/to/your/extracted/features"

# Window size used during feature extraction  
WINDOW_SIZE_SAMPLES = 500

# Balancing strategy
BALANCING_TYPE = "main_classes"  # or "sub_classes" or None

# Number of features for production model
NUM_FEATURES_RETAIN = 20

# Best normalization (will be determined automatically)
BEST_NORMALIZATION = "minmax"
```

### 2. Run the Pipeline

**Option A: Use the example script**
```bash
python run_har_example.py
```

**Option B: Run the main pipeline directly**
```bash
python har_pipeline.py
```

**Option C: Import and customize**
```python
from har_pipeline import main
import har_config

# Customize configuration
har_config.DATA_PATH = "/your/path"
har_config.WINDOW_SIZE_SAMPLES = 1000

# Run pipeline
main()
```

## 📁 Expected Data Structure

Your `DATA_PATH` should contain subdirectories for different normalization schemes:

```
extracted_features/
├── w_500_sc_none/           # No normalization
│   ├── features.csv
│   └── ...
├── w_500_sc_minmax/         # Min-max normalization
│   ├── features.csv
│   └── ...
└── w_500_sc_standard/       # Standard normalization
    ├── features.csv
    └── ...
```

## 🎯 Configuration Options

### Data Configuration
- `DATA_PATH`: Path to extracted features directory
- `WINDOW_SIZE_SAMPLES`: Number of samples per window
- `BALANCING_TYPE`: Data balancing strategy
  - `"main_classes"`: Balance main activity classes (recommended)
  - `"sub_classes"`: Balance all sub-activity classes  
  - `None`: No balancing

### Model Selection
- `NUM_FEATURES_RETAIN`: Features to keep after selection (tested: 5, 10, 15, 20, 25, 30, 35)
- `BEST_NORMALIZATION`: Normalization for production model
  - `"minmax"`: Min-max scaling
  - `"standard"`: Z-score normalization
  - `"none"`: No normalization

### Feature Selection Thresholds
- `LOW_VARIANCE_THRESHOLD`: Remove features with variance below this (default: 0.1)
- `CORRELATION_THRESHOLD`: Remove highly correlated features above this (default: 0.9)

## 📊 Output

### During Execution
The pipeline provides detailed progress information:
- Data loading and validation
- Model evaluation progress
- Feature selection results  
- Training progress
- Performance metrics

### Generated Files

**Model Selection Results** (in `HAR/results/`):
- CSV files with nested CV results for each configuration
- Performance metrics for all tested models

**Production Models** (in `HAR/production_models/{window_size}_w_size/`):
- `HAR_model_{model_name}_{window_size}.joblib`: Trained production model
- `cfg_file_production_model.json`: Model configuration
- Confusion matrices and performance reports
- Individual subject evaluation results

**Analysis Results** (in `HAR_results/`):
- `model_analysis_w{window_size}.csv`: Aggregated model performance comparison

## 🔧 Advanced Usage

### Running Only Model Selection
```python
from HAR.model_selection import perform_model_selection

perform_model_selection(
    data_path="path/to/features",
    balancing_type="main_classes", 
    window_size_samples=500
)
```

### Running Only Production Training
```python
from HAR.model_selection import train_production_model

train_production_model(
    data_path="path/to/features",
    num_features_retain=20,
    balancing_type="main_classes",
    norm_type="minmax",
    window_size_samples=500,
    best_model_name="Random Forest"  # or "SVM" or "KNN"
)
```

### Custom Model Analysis
```python
from har_pipeline import analyze_nested_cv_results

best_model = analyze_nested_cv_results()
print(f"Best model: {best_model}")
```

## 🚨 Troubleshooting

### Common Issues

**1. Data Path Not Found**
```
FileNotFoundError: Data path does not exist: /path/to/data
```
- Update `DATA_PATH` in `har_config.py`
- Ensure the path contains the expected normalization subdirectories

**2. Missing Normalization Folders**
```
Warning: Missing normalization folders: ['w_500_sc_minmax']
```
- Check that feature extraction was run for all normalization schemes
- Pipeline will continue with available schemes

**3. No Result Files Found**
```
Warning: No result files found for window size 500
```
- Run model selection first before production training
- Check that `WINDOW_SIZE_SAMPLES` matches your extracted features

**4. Import Errors**
```
ModuleNotFoundError: No module named 'HAR'
```
- Ensure you're running from the project root directory
- Check that the HAR package directory exists

### Performance Tips

1. **Start with fewer features**: Begin with `NUM_FEATURES_RETAIN = 10` for faster testing
2. **Use subset for testing**: Test with smaller datasets first
3. **Monitor memory usage**: Large datasets may require more RAM
4. **Parallel processing**: The nested CV will use available CPU cores

## 📈 Understanding Results

### Model Performance Metrics
- **Accuracy**: Primary metric for model comparison
- **Precision/Recall**: Available in detailed reports
- **Confusion Matrix**: Visual performance breakdown

### Best Model Selection
The pipeline automatically selects the model with highest mean accuracy across all tested configurations. Consider:
- **Consistency**: Models with lower standard deviation are more reliable
- **Computational cost**: Random Forest typically trains faster than SVM
- **Interpretability**: Random Forest provides feature importance

## 🎛️ Customization

You can extend the pipeline by:
1. Adding new models to the `model_dict` in `_evaluate_models()`
2. Modifying hyperparameter ranges in `har_config.py`
3. Adding custom feature selection methods
4. Implementing custom evaluation metrics

## 📞 Support

If you encounter issues:
1. Check the configuration in `har_config.py`
2. Verify your data structure matches expectations
3. Review the console output for specific error messages
4. Ensure all dependencies are installed
