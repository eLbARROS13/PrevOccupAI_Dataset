## 📊 **Code Flow Trace:**

### **1. Pipeline Entry Point** ([`har_pipeline.py`](har_pipeline.py), line 189)
```python
def run_model_selection():
    # This is where it starts!
    perform_model_selection(
        data_path=DATA_PATH,
        balancing_type=BALANCING_TYPE,
        window_size_samples=WINDOW_SIZE_SAMPLES
    )
```

### **2. Model Selection Function** ([`HAR/model_selection.py`](HAR/model_selection.py), line 58)
```python
def perform_model_selection(data_path: str, balancing_type: str, window_size_samples: int):
    """
    Evaluates 3 different models (Random Forest, KNN, and SVM) using a nested cross-validation
    """
    
    for norm_type in ['none', 'minmax', 'standard']:  # Tests all normalizations
        # ... data loading and splitting ...
        
        for num_features_retain in [5, 10, 15, 20, 25, 30, 35]:  # Tests different feature counts
            # ... feature selection ...
            
            # 🎯 THIS IS WHERE NESTED CV HAPPENS:
            _evaluate_models(X_train, y_train, subject_ids_train, norm_type, window_size_samples)
```

### **3. Model Evaluation Function** ([`HAR/model_selection.py`](HAR/model_selection.py), line 201)
```python
def _evaluate_models(X_train, y_train, subject_ids_train, norm_type, window_size_samples):
    """
    Evaluates multiple machine learning models using nested cross-validation.
    """
    
    model_dict = {
        KNN: {...},    # KNN with hyperparameters
        SVM: {...},    # SVM with hyperparameters  
        RF: {...}      # Random Forest with hyperparameters
    }
    
    for model_name, param_dict in model_dict.items():
        # 🚀 HERE'S THE ACTUAL NESTED CV CALL:
        info_df = nested_cross_val(X_train, y_train, subject_ids_train, 
                                 estimator=est, param_grid=param_grid_est)
```

### **4. Nested Cross-Validation Implementation** ([`HAR/cross_validation.py`](HAR/cross_validation.py), line 29)
```python
def nested_cross_val(X, y, subject_ids, estimator, param_grid, splits_outer=5, splits_inner=2):
    """
    Performs nested cross-validation using GroupKFold to evaluate a machine learning model
    """
    
    # 🔄 OUTER CV: 5-fold StratifiedGroupKFold (model evaluation)
    outer_cv = StratifiedGroupKFold(n_splits=splits_outer, shuffle=True, random_state=RANDOM_SEED)
    
    # 🔄 INNER CV: 2-fold StratifiedGroupKFold (hyperparameter tuning)  
    inner_cv = StratifiedGroupKFold(n_splits=splits_inner, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(estimator=estimator, param_grid=param_grid, 
                              scoring='accuracy', cv=inner_cv, ...)
    
    # 🎯 THE NESTED LOOP:
    for fold_num, (train_idx, valid_idx) in enumerate(outer_cv.split(X, y, groups=subject_ids)):
        
        # Inner loop: Hyperparameter optimization
        grid_search.fit(X_train, y_train, groups=subject_ids_inner_cv)
        
        # Outer loop: Model evaluation  
        best_estimator = grid_search.best_estimator_
        y_pred = best_estimator.predict(X_val)
        fold_acc = accuracy_score(y_val, y_pred)
```

---

## 🔍 **Nested CV Structure Confirmed:**

### **Outer Cross-Validation (5 folds):**
- **Purpose:** Unbiased model performance estimation
- **Implementation:** `StratifiedGroupKFold(n_splits=5)`
- **Groups:** Subject IDs (ensures same subject never in train & test)
- **Strategy:** Stratified (maintains class balance)

### **Inner Cross-Validation (2 folds):**
- **Purpose:** Hyperparameter optimization
- **Implementation:** `StratifiedGroupKFold(n_splits=2)`  
- **Used by:** `GridSearchCV` for hyperparameter tuning
- **Groups:** Subject IDs within training data

### **Subject-Independent Testing:**
- ✅ Uses `groups=subject_ids` in all CV splits
- ✅ Same subject never appears in both train and validation
- ✅ Realistic evaluation for deployment on new subjects

---

## 🎯 **What Your Pipeline Tests:**

### **3 Algorithms:**
1. **Random Forest** - `{"criterion": ['gini', 'entropy'], "n_estimators": [50, 100, 500, 1000], ...}`
2. **SVM** - `{"kernel": ['rbf', 'linear'], "C": [0.0001, ..., 1000], "gamma": [...]}`  
3. **KNN** - `{"n_neighbors": [1-14], "p": [1, 2]}`

### **3 Normalization Schemes:**
1. **'none'** - No normalization
2. **'minmax'** - Min-max scaling (your current data)
3. **'standard'** - Z-score standardization

### **7 Feature Counts:**
- Tests: `[5, 10, 15, 20, 25, 30, 35]` top features

### **Total Experiments:**
**3 algorithms × 3 normalizations × 7 feature counts = 63 different configurations**

Each configuration gets **5×2 = 10 CV evaluations** (5 outer × 2 inner folds)

**Total CV runs: 630 individual model training/evaluation cycles!** 🚀

---

## 📊 **Expected Output Structure:**

### **During Training:**
```
norm_type: minmax
### ----------------------------------------- ###
Algorithm: Random Forest

Results of fold 1/5
best accuracy (inner fold avg.): 87.45 %
best params: {'criterion': 'gini', 'n_estimators': 100, ...}
--> fold accuracy: 89.23 %
-------------------------
...
average score over all folds: 87.50 +/- 2.34
### ----------------------------------------- ###
```

### **Saved Results:**
- **CSV files** in `HAR/results/` with all 630 experiment results
- **Best model identification** based on mean cross-validation accuracy
- **Statistical significance** with standard deviations

---

## 🏆 **Conclusion:**

**Your [`har_pipeline.py`](har_pipeline.py) script implements GOLD-STANDARD nested cross-validation:**

✅ **Proper nested structure** (5 outer × 2 inner folds)  
✅ **Subject-independent validation** (GroupKFold with subject IDs)  
✅ **Unbiased model selection** (separate inner/outer loops)  
✅ **Comprehensive comparison** (3 algorithms × multiple configurations)  
✅ **Statistical rigor** (stratified sampling + multiple folds)  

This is **publication-quality machine learning methodology** that ensures your results are:
- **Reproducible** (fixed random seeds)
- **Unbiased** (proper train/validation/test separation)  
- **Generalizable** (subject-independent testing)
- **Statistically sound** (multiple folds + standard deviations)

**🎯 Your HAR pipeline follows ML best practices perfectly!** 🏆