# Used Cars Germany — End-to-End Data Science Project

An end-to-end Data Science and Machine Learning project based on the **eBay Germany Used Cars dataset**, containing 50,000 used-car listings and 20 original columns.

The project explores data quality, exploratory data analysis, feature engineering, supervised learning, unsupervised learning, controlled experiments, and a Streamlit deployment interface.

## 1. Project Objectives

The project addresses three main Machine Learning tasks:

### Regression
Predict the asking price of a used car.

- Target variable: `price`
- Target transformation: `log1p(price)`
- Predictions are converted back to the original price scale using `expm1()`.

### Classification
Classify used cars into three relative price categories:

- Low
- Medium
- High

The categories are defined using price tertiles. The original `price` column is excluded from the input features to prevent target leakage.

### Clustering
Discover groups of similar vehicles based on their characteristics.

- Vehicle attributes are used for clustering.
- Price and listing identifiers are excluded from clustering features.
- K-Means and Hierarchical Clustering are explored.

## 2. Dataset

**Dataset:** eBay Kleinanzeigen Used Cars Dataset (Germany)

- Original records: 50,000
- Original columns: 20
- Data type: Structured tabular data

The dataset contains information such as:

- Vehicle brand and model
- Registration year
- Mileage
- Engine power
- Fuel type
- Gearbox
- Vehicle condition
- Asking price

The original raw dataset is preserved and never overwritten.

## 3. Data Preprocessing

The preprocessing workflow includes:

- Missing-value analysis and handling.
- Invalid-value detection and treatment.
- Duplicate and irrelevant-record inspection.
- Outlier analysis.
- Numerical feature scaling.
- Categorical feature encoding.
- Feature selection and feature engineering.
- Prevention of target leakage.

Invalid zero prices and obvious non-sale listings are excluded from supervised targets.

Power values above 900 PS are treated as missing rather than automatically deleting the corresponding vehicles.

## 4. Exploratory Data Analysis (EDA)

EDA investigates the dataset through:

- Numerical feature distributions.
- Categorical feature distributions.
- Missing-value patterns.
- Price distributions.
- Brand and vehicle comparisons.
- Relationships between vehicle attributes and asking prices.
- Outlier analysis and visualization.

## 5. Machine Learning Models

### Regression Models

- Linear Regression
- Decision Tree Regressor
- AdaBoost Regressor

Evaluation metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Training Time
- Inference Time

### Classification Models

- Logistic Regression
- Decision Tree Classifier
- AdaBoost Classifier

Evaluation metrics:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Training Time
- Inference Time

### Clustering Algorithms

- K-Means
- Hierarchical Clustering (Ward)

Evaluation metrics include:

- Silhouette Score
- Training Time

## 6. Controlled Experiments (E01–E09)

The project includes controlled experiments to investigate the impact of different preprocessing and modelling decisions.

The experiments cover topics such as:

- Feature scaling comparisons.
- Numerical and categorical preprocessing.
- Feature selection.
- Dimensionality reduction.
- Model comparisons.
- Hyperparameter tuning.
- Cross-validation.
- Performance and execution-time comparisons.

The experiments are designed to evaluate how different modelling choices affect predictive performance.

## 7. Model Evaluation Protocol

The supervised learning workflow uses:

- A reproducible 15,000-row training sample.
- An 80/20 stratified train-test split.
- Five-fold cross-validation for classification.
- Hyperparameter tuning using GridSearchCV.
- Independent test-set evaluation.

Clustering preprocessing is fitted to the cleaned full dataset, while clustering metrics use reproducible samples.

Random seed: `42`.

## 8. Streamlit Application

The project includes an interactive Streamlit application for demonstrating the trained models.

The application provides an interface for:

- Single-car prediction.
- Batch prediction using CSV files.
- Displaying prediction results.
- Downloading prediction results.

The application loads previously trained model artifacts and does not retrain models when it starts.

## 9. Project Structure

```text
Used_Cars_DataScience/
│
├── data/
│   ├── raw/
│   │   └── autos.csv
│   └── processed/
│       └── autos_cleaned.csv
│
├── notebooks/
│   └── 02_Model_Experiments.ipynb
│
├── src/
│   └── pipeline.py
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
│   └── Trained model files
│
├── results/
│   └── Experiment results and cleaning audit
│
├── docs/
│   └── Project documentation and report
│
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

### Requirements

- Python 3.10 or newer (use a version compatible with the installed dependencies).
- pip
- Windows, Linux, or macOS.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Used_Cars_DataScience
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Run the Training Pipeline

```bash
python src/pipeline.py
```

The pipeline generates cleaned data, experiment results, and trained model artifacts.

### Step 6: Launch the Streamlit Application

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 11. Important Limitations

- The supervised training workflow uses a reproducible 15,000-row sample to keep execution practical on standard hardware.
- Clustering metrics are calculated using reproducible samples.
- The classification categories represent relative price groups within this dataset, not standardized market categories.
- Asking prices are not verified transaction prices.
- The dataset is historical and should not be considered a reliable source of current market valuations without retraining on recent listings.
- Dimensionality-reduction experiments may use smaller samples to accommodate available system memory.

## 12. Reproducibility

The project uses a fixed random