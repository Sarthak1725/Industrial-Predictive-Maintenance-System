# End-to-End Workflow Guide

This guide explains how to run the complete predictive maintenance project from data preparation to interactive dashboard.

## Project Components

### 1. **Notebook Analysis** (`notebooks/predictive_maintenance.ipynb`)
- Performs exploratory data analysis (EDA)
- Trains three ML models:
  - Calibrated Logistic Regression
  - Random Forest Classifier  
  - LightGBM Classifier
- Generates comparison metrics and visualizations
- **Saves trained model** to `models/lightgbm_pipeline.pkl`

### 2. **Streamlit Dashboard** (`app/predictive_maintenance_app.py`)
- Loads the trained LightGBM model
- Provides interactive inference interface
- Accepts machine parameters as input
- Returns failure risk predictions

### 3. **Project Structure**
```
Industrial-Predictive-Maintenance-System/
├── app/                           # Dashboard application
│   └── predictive_maintenance_app.py
├── assets/                        # Exported charts and metrics
├── data/                          # Raw dataset (ai4i2020.csv)
├── models/                        # Trained model artifacts
├── notebooks/                     # Analysis notebook
│   └── predictive_maintenance.ipynb
├── README.md                      # Project overview
├── requirements.txt               # Python dependencies
├── verify_setup.py               # Setup verification script
└── .gitignore
```

## Complete Workflow

### Step 1: Setup Environment

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Prepare Data

1. Download the AI4I 2020 dataset from [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset)
2. Save as `data/ai4i2020.csv`

### Step 3: Train Model (Run Notebook)

```bash
# Launch Jupyter
jupyter notebook

# Open and run: notebooks/predictive_maintenance.ipynb
# Execute all cells end-to-end
```

**What happens:**
- Loads and validates dataset
- Performs feature engineering (removes leakage, extracts categories)
- Splits data into train/test sets
- Trains 3 models with evaluation metrics
- Saves trained LightGBM pipeline to `models/lightgbm_pipeline.pkl`
- Exports visualizations to `assets/`

### Step 4: Launch Dashboard

```bash
# Activate environment (if not already active)
.venv\Scripts\Activate.ps1

# Start Streamlit app
streamlit run app/predictive_maintenance_app.py
```

**What to expect:**
- Dashboard opens in browser at `http://localhost:8501`
- Interactive sliders for machine parameters
- Real-time failure risk prediction
- Professional UI demonstrating production deployment

## Key Technical Changes

### Notebook Path Detection
The notebook now **auto-detects the project root** regardless of where it's executed from:

```python
cwd = Path.cwd()
if cwd.name == "notebooks":
    ROOT = cwd.parent
else:
    ROOT = cwd
```

This means:
- Works when running from project root: `jupyter notebook notebooks/predictive_maintenance.ipynb`
- Works when running from notebooks folder: `cd notebooks && jupyter notebook`

### Streamlit App Path Resolution
The dashboard automatically locates the project root:

```python
APP_DIR = Path(__file__).parent        # app/
PROJECT_ROOT = APP_DIR.parent          # project root
MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_pipeline.pkl"
```

## Model Artifacts

After running the notebook, these files are created:

| File | Purpose |
|------|---------|
| `models/lightgbm_pipeline.pkl` | Trained LightGBM model (loaded by dashboard) |
| `models/best_model_pipeline.pkl` | Best performing model from comparison |
| `assets/model_comparison_metrics.csv` | Performance metrics for all 3 models |
| `assets/*.png` | EDA and evaluation visualizations |

## Verification

Run the setup verification script anytime:

```bash
python verify_setup.py
```

This checks:
- ✓ Project directories exist
- ✓ Path detection logic works correctly
- ✓ All required packages are installed

## Troubleshooting

### "Model not found" error in dashboard

**Cause:** Notebook hasn't been run yet  
**Solution:** Execute `notebooks/predictive_maintenance.ipynb` completely

### Path errors in notebook

**Cause:** Working directory is not set correctly  
**Solution:** The notebook now auto-detects paths; ensure you're in project root or notebooks folder

### Missing dependencies

**Cause:** Dependencies not installed  
**Solution:** Run `pip install -r requirements.txt`

### Streamlit port already in use

**Cause:** Another Streamlit app is running  
**Solution:** Specify different port:
```bash
streamlit run app/predictive_maintenance_app.py --server.port=8502
```

## Machine Learning Pipeline

### Model Comparison Results
The notebook trains and compares three production-ready models:

1. **Calibrated Logistic Regression**
   - Pros: Interpretable, calibrated probabilities
   - Cons: Linear decision boundary

2. **Random Forest Classifier**
   - Pros: Handles non-linearity well
   - Cons: Black-box predictions

3. **LightGBM Classifier** (Selected for production)
   - Pros: Fast, accurate, explainable with SHAP
   - Cons: Requires careful hyperparameter tuning

### Explainability
The notebook includes SHAP value analysis for the LightGBM model, showing:
- Feature importance for predictions
- Individual prediction explanations
- Business-interpretable insights

## Interview-Ready Aspects

This project demonstrates:

✓ **Data Engineering:** Leakage control, feature engineering, stratified splitting  
✓ **ML Best Practices:** Model comparison, metrics selection, cross-validation  
✓ **Explainability:** SHAP analysis, feature importance visualization  
✓ **Production Readiness:** Model serialization, path management, robust error handling  
✓ **Deployment:** Streamlit dashboard, interactive inference interface  
✓ **Code Quality:** Clean structure, proper dependencies, verification scripts  

## Next Steps for Enhancement

- Add temporal cross-validation for time-series data
- Implement threshold calibration for business cost optimization
- Deploy dashboard to cloud platform (Heroku, AWS, GCP)
- Add REST API for model serving
- Create data drift monitoring pipeline
