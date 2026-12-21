# End-to-End Machine Learning System for Used Cars in Germany

## Abstract
This project develops a reproducible data-science workflow for used-car listings in Germany. It uses numerical and categorical vehicle attributes to estimate asking prices, classify listings into relative price segments, and explore vehicle groups. The workflow includes data-quality checks, missing-value handling inside pipelines, controlled experiments, model evaluation, and a local Streamlit application.

## Dataset and problem definition
The original CSV contains 50,000 records and 20 fields, including vehicle type, registration year, gearbox, horsepower, model, mileage, fuel type, brand, repair status and asking price. The data includes missing categorical/numerical values, numeric values stored as strings, zero prices, invalid registration-year placeholders and extreme horsepower/listing values. Asking price is the regression target. For classification, valid asking prices are divided into three quantile-based classes (Low, Medium, High); the price column is removed from model inputs to prevent leakage. Clustering uses vehicle attributes and excludes price and listing identifiers.

## Preprocessing decisions
The raw CSV is preserved. Price and odometer strings are converted to numeric values. Zero/invalid prices are excluded from supervised target rows. Zero horsepower and values above 900 PS are set missing; registration month zero and registration years outside 1911–2016 are set missing. Obvious wanted/trade/parts listings are excluded from supervised price targets. Missing numeric values are imputed using training-fold median (with mean compared in E01); categorical values use most-frequent imputation and one-hot encoding. Imputers and encoders are fitted inside scikit-learn pipelines to avoid leakage. Rare but plausible classic and performance vehicles are not removed solely because they are statistical outliers.

## Experimental setup
A fixed random seed (42) and stratified 80/20 holdout are used. For execution on modest hardware, supervised model development uses a reproducible sample of 15,000 valid records. The classification target is derived from price tertiles. Clustering uses all cleaned records for preprocessing and reproducible samples for expensive clustering metrics. All generated metrics are in `results/`.

## Supervised results
The packaged execution produced the following results:

### Regression
See `results/regression_comparison.csv` for MAE, MSE, RMSE, R², training time and inference time for Linear Regression, Decision Tree and AdaBoost. The best model is selected by MAE and saved as `artifacts/regression_pipeline.joblib`.

### Classification
See `results/classification_comparison.csv` for accuracy, macro precision, macro recall, macro F1 and timings for Logistic Regression, Decision Tree and AdaBoost. A tuned Decision Tree pipeline is saved for deployment.

## Required experiments
- E01: mean vs median numeric imputation.
- E02: retaining valid extremes vs clipping numeric predictors at training-set 1st/99th percentiles.
- E03: no scaling vs StandardScaler vs MinMaxScaler.
- E04: original features vs a reduced set with engineered vehicle age.
- E05: PCA retaining 95% variance vs no PCA (bounded sample due memory constraints).
- E06: Decision Tree hyperparameter search using cross-validation.
- E07: Decision Tree vs AdaBoost classifier.
- E08: random vs K-Means++ initialization over repeated seeds.
- E09: K-Means++ vs hierarchical clustering on a common sample and representation.

The detailed numerical outputs are saved as separate CSV files in `results/`. Clustering K-sweep, initialization comparisons and hierarchical metrics are also saved there.

## Deployment
The Streamlit application supports manual vehicle entry, CSV batch prediction, price estimate, price-band label/probability, cluster assignment, model comparison tables, dataset profile and CSV export. Saved preprocessing/model pipelines are loaded at startup; retraining is not required to use the app.

## Limitations
The source records are historical asking prices rather than confirmed sale prices. Price tertiles are dataset-relative. The dataset contains noisy listing text and extreme values. A 15,000-row supervised sample was used for practical execution; final evaluation on all valid rows and repeated external validation would strengthen the study. Hierarchical clustering is sample-limited because of its computational cost. Model performance should not be interpreted as guaranteed real-world valuation accuracy.

## Measured results from the packaged run

### Regression holdout results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 2,404.00 | 6,285.95 | 0.3077 |
| Decision Tree | 1,996.29 | 4,596.33 | 0.6299 |
| AdaBoost | 2,037.45 | 4,326.58 | 0.6720 |

AdaBoost achieved the lowest RMSE and highest R², while Decision Tree achieved the lowest MAE. The packaged regression artifact is selected by MAE, so it is the Decision Tree pipeline.

### Classification holdout results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7470 | 0.7469 | 0.7479 | 0.7474 |
| Decision Tree | 0.7693 | 0.7700 | 0.7701 | 0.7701 |
| AdaBoost | 0.7860 | 0.7912 | 0.7866 | 0.7883 |

AdaBoost achieved the best baseline classification score. The tuned Decision Tree was retained as the saved classification pipeline for a consistent tuning demonstration; its independent test accuracy was 0.7693 and macro F1 was 0.7696. Five-fold development CV accuracy was 0.7642 ± 0.0101.

### Experiment findings

- **E01:** Median imputation (accuracy 0.7693, macro F1 0.7701) slightly outperformed mean imputation (0.7650, 0.7658).
- **E02:** Retaining valid extremes gave MAE 1,996.29 and R² 0.6299; clipping numeric predictors at the training 1st/99th percentiles gave MAE 2,005.66 and R² 0.6230. This supports retaining plausible extreme observations.
- **E03:** Standard scaling gave accuracy 0.7470; MinMax gave 0.7367; no scaling gave 0.6593.
- **E04:** Original features achieved accuracy 0.7693; reduced/engineered features achieved 0.7653. The original feature set was marginally better in this run.
- **E05:** PCA retained 27 components to preserve 95% variance on the bounded sample. Training time was approximately 0.0418 s vs 0.0406 s without PCA; PCA did not provide a meaningful speed advantage in this small experiment.
- **E06:** The search selected max depth 10 and minimum leaf size 10; CV macro F1 was 0.7607.
- **E07:** AdaBoost outperformed the single Decision Tree on baseline classification accuracy (0.7860 vs 0.7693) and macro F1 (0.7883 vs 0.7701).
- **E08:** Across five seeds, K-Means++ achieved mean silhouette 0.1182 vs 0.0826 for random initialization, with slightly lower mean inertia.
- **E09:** On the same sample, K-Means++ silhouette was 0.2367 and hierarchical silhouette was 0.2188. Davies–Bouldin was 1.7392 vs 1.7064 respectively; the two methods show only moderate cluster separation.

## Visual evidence

- `figures/regression_actual_vs_predicted.png`
- `figures/regression_residuals.png`
- `figures/classification_confusion_matrix.png`
- `figures/classification_roc.png`
- `figures/classification_feature_importance.png`

The figures are generated by `python src/make_figures.py` after the model artifacts exist.
