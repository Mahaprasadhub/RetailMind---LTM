# RetailMind AI

RetailMind AI is an incremental retail intelligence platform. Its product vision is to turn customer and transaction data into practical predictions that help teams make better-informed business decisions.

## Day 1 objective

Build and run the first end-to-end machine-learning module: a Logistic Regression baseline that predicts whether a telecommunications customer will churn. This establishes reusable data-loading, preprocessing, training, evaluation, persistence, and prediction patterns for later RetailMind increments.

## Problem statement

Customer churn reduces recurring revenue and can be costly to address after the customer has already left. This module estimates churn from customer demographics, subscribed services, contract details, and charges. The prediction is a baseline decision-support signal, not a guarantee of future behavior.

## Dataset

The project uses the Telco Customer Churn dataset, `WA_Fn-UseC_-Telco-Customer-Churn.csv`, available from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

Place the CSV at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The supplied dataset contains 7,043 records and 21 columns, including `customerID` and the `Churn` target. `customerID` is excluded from model features. The 11 blank `TotalCharges` values are converted to missing numeric values and imputed within the training pipeline.

Observed target distribution:

| Churn | Records |
|---|---:|
| No | 5,174 |
| Yes | 1,869 |

## Technologies

- Python 3
- pandas
- scikit-learn
- joblib
- TensorFlow/Keras (Day 5 neural-network examples)
- TensorFlow/Keras image utilities and `tf.data` (Day 6 vision module)
- Ultralytics YOLO (Day 7 object detection)
- requests (download helper for remote image inputs)
- Python standard library

The classical churn models use scikit-learn. TensorFlow/Keras is used for the separate Day 5 neural-network examples.

## Project structure

```text
RetailMind/
|-- data/
|   `-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|-- src/
|   |-- __init__.py
|   |-- data_preprocessing.py
|   |-- train.py
|   |-- evaluate.py
|   |-- train_models.py
|   |-- compare_models.py
|   |-- hyperparameter_tuning.py
|   |-- bias_variance.py
|   |-- learning_curves.py
|   |-- run_day3.py
|   |-- feature_engineering.py
|   |-- train_ensembles.py
|   |-- mnist_demo.py
|   |-- train_ann.py
|   |-- predict.py
|   `-- vision/
|       |-- __init__.py
|       |-- fashion_mnist_cnn.py
|       |-- product_image_loader.py
|       |-- transfer_learning.py
|       |-- yolo_detector.py
|       |-- train_product_cnn.py
|       |-- evaluate_product_cnn.py
|       |-- predict_product.py
|       |-- segmentation.py
|       |-- background_removal.py
|       |-- gradcam.py
|       |-- cv_pipeline.py
|       `-- test_day8.py
|-- models/
|   |-- churn_pipeline.joblib
|   |-- churn_metrics.json
|   |-- decision_tree.joblib
|   |-- random_forest.joblib
|   |-- svm.joblib
|   |-- champion_model.joblib
|   |-- model_evaluation_results.json
|   |-- model_comparison.json
|   |-- champion_metadata.json
|   |-- tuned_logistic_regression.joblib
|   |-- tuned_decision_tree.joblib
|   |-- tuned_random_forest.joblib
|   |-- tuned_svm.joblib
|   |-- tuning_results.json
|   |-- bias_variance_report.json
|   |-- learning_curve_results.json
|   |-- churn_v3.joblib
|   |-- churn_v3_test_results.json
|   |-- churn_v3_metadata.json
|   |-- day_4_*.joblib
|   |-- day4_comparison.json
|   |-- churn_v4.joblib
|   |-- churn_v4_metadata.json
|   |-- churn_ann_v5.keras
|   |-- churn_ann_preprocessor.joblib
|   |-- churn_ann_v5_metadata.json
|   `-- vision/
|       |-- fashion_mnist_cnn.keras
|       |-- fashion_mnist_cnn_metadata.json
|       |-- fashion_resnet50_transfer.keras
|       |-- fashion_resnet50_transfer_metadata.json
|       |-- product_cnn_v1.keras
|       |-- product_class_mapping.json
|       `-- product_cnn_v1_metadata.json
|-- notebooks/
|-- Docs/
|   `-- devlogs/
|       |-- day1.md
|       |-- day2.md
|       |-- day3.md
|       |-- day4.md
|       |-- day5.md
|       |-- day6.md
|       `-- day7.md
|-- .gitignore
|-- project-documentation.md
|-- README.md
`-- requirements.txt
```

## ML pipeline

1. Load and inspect the CSV, convert `TotalCharges` to numeric, and separate the binary `Churn` target from the features.
2. Exclude `customerID`; split the data into 80% training and 20% testing partitions with `random_state=42` and stratification.
3. Fit preprocessing only on the training data: median imputation and standardization for numerical columns; most-frequent imputation and one-hot encoding for categorical columns. Unknown categories are ignored by the encoder.
4. Fit Logistic Regression (`max_iter=1000`) in the same scikit-learn `Pipeline` as preprocessing.
5. Save the complete fitted pipeline with joblib; evaluate the saved pipeline on the deterministic test partition.

The numeric features are `SeniorCitizen`, `tenure`, `MonthlyCharges`, and `TotalCharges`. The remaining 15 model features are categorical.

## Baseline evaluation

These are the actual results from the held-out test set (1,409 customers), not hardcoded values:

| Metric | Result |
|---|---:|
| Accuracy | 0.8055 |
| Precision (churn = Yes) | 0.6572 |
| Recall (churn = Yes) | 0.5588 |
| ROC-AUC | 0.8419 |

Confusion matrix, with rows as actual `[No, Yes]` and columns as predicted `[No, Yes]`:

```text
[[926, 109],
 [165, 209]]
```

The detailed classification report and unrounded metrics are saved in `models/churn_metrics.json`.

## Install and run

Run these commands from the `RetailMind` directory. Ensure the dataset is in `data/` before training.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
```

Training saves the complete pipeline to `models/churn_pipeline.joblib`. Evaluation reloads that artifact and saves its measured results to `models/churn_metrics.json`.

## Prediction service

Import `predict` and pass all 19 feature values as a dictionary. Do not include `customerID` or `Churn`. The service loads the saved pipeline, validates the feature names, and returns a prediction, churn probability, and risk band. Unknown categorical values are supported.

```python
from src.predict import predict

customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}

print(predict(customer))
```

Example output from the Day 4 default pipeline:

```python
{
    "prediction": "Yes",
    "churn_probability": 0.4665435873402918,
    "status": "Medium Risk",
    "model_used": "Day 3 tuned champion",
    "model_version": "v4",
}
```

Risk bands are High Risk at probability `>= 0.70`, Medium Risk at `>= 0.40` and `< 0.70`, and Low Risk below `0.40`.

## Limitations

The models and cross-validation results use one historical dataset, and final performance is measured on one hold-out split. Probabilities and risk bands are not calibrated business decisions. The prediction function expects all feature columns, and performance may change as customer behavior or data collection changes. Validate on current external data and monitor performance before operational use.

## Day 2 – Model Comparison and Champion Selection

### Objective and algorithms

Day 2 adds three classifiers and compares them with the saved Day 1 Logistic Regression baseline. All use the same stratified 80:20 split and the existing Day 1 preprocessing pipeline. Imputers and encoders are fitted on training records only.

- **Decision Tree:** a class-weighted tree that learns feature-based decision rules.
- **Random Forest:** an ensemble of 100 class-weighted decision trees whose predictions are combined.
- **SVM:** an RBF-kernel, class-weighted Support Vector Machine with probability estimates enabled.

No tuning or threshold changes were performed. Recall for actual churners (`Churn = Yes`) determines the champion, followed by ROC-AUC and precision as tie-breakers. All metrics below are measured on the same 1,409 test records; metrics use positive label `Yes`.

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (Day 1) | 0.8055 | 0.6572 | 0.5588 | 0.8419 |
| Decision Tree | 0.7317 | 0.4946 | 0.4866 | 0.6537 |
| Random Forest | 0.7679 | 0.5566 | 0.6176 | 0.8206 |
| SVM | 0.7438 | 0.5115 | 0.7727 | 0.8211 |

**Champion: SVM.** It has the highest churn recall (0.7727), meaning it identified the largest share of actual churners on this test split. Its accuracy and precision are lower than the Day 1 Logistic Regression baseline, so the recall-focused choice is a trade-off rather than a universal winner.

### Train and compare

From the `RetailMind` directory, train the Day 2 models and evaluate them alongside the saved Day 1 baseline:

```powershell
python -m src.train_models
python -m src.compare_models
```

Training saves the complete fitted model pipelines to `models/decision_tree.joblib`, `models/random_forest.joblib`, and `models/svm.joblib`, and writes model evaluations to `models/model_evaluation_results.json`. Comparison selects the champion by recall, ROC-AUC, then precision; it saves the full champion pipeline to `models/champion_model.joblib`, metadata to `models/champion_metadata.json`, and the comparison to `models/model_comparison.json`. The original `models/churn_pipeline.joblib` is evaluated but not modified.

### Use the champion prediction service

The existing prediction input still takes all 19 feature fields. The default model is now the latest tuned v3 model; the returned dictionary includes `model_used` and `model_version`:

```python
from src.predict import predict

customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 1, "PhoneService": "No",
    "MultipleLines": "No phone service", "InternetService": "DSL",
    "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}

print(predict(customer))  # latest tuned v3 model
print(predict(customer, model="champion"))  # Day 2 champion
print(predict(customer, model="logistic_regression"))
```

The model selector retains access to the Day 3 v3 model, Day 2 champion, and Day 1 Logistic Regression baseline. Prediction requires the requested model artifact to exist.

## Day 3 – Hyperparameter Tuning and Generalisation

Day 3 tunes Logistic Regression, Decision Tree, Random Forest, and SVM using `GridSearchCV` with a shuffled, five-fold `StratifiedKFold` on training data only. Recall for `Churn = Yes` is the primary search score; fold-level precision and ROC-AUC are calculated for the selected settings. Preprocessing remains inside each pipeline, so imputers, scaling, and one-hot encoding are refit within each fold. The 20% hold-out partition is reserved for final evaluation and historical-model comparison after the CV champion is selected.

The grids explore:

- Logistic Regression: `C=[0.01, 0.1, 1, 10]`, `class_weight=[None, "balanced"]`.
- Decision Tree: `max_depth=[5, 10, 20, None]`, `min_samples_split=[2, 5, 10]`, `min_samples_leaf=[1, 2, 5]`, `class_weight=[None, "balanced"]`.
- Random Forest: `n_estimators=[100, 200]`, `max_depth=[10, 20, None]`, `min_samples_split=[2, 5]`, `min_samples_leaf=[1, 2]`, `class_weight=["balanced"]`.
- SVM: `C=[0.1, 1, 10]`, `kernel=["rbf", "linear"]`, `gamma=["scale", "auto"]`, `class_weight=[None, "balanced"]`.

Logistic Regression uses `max_iter=2000` and `random_state=42`; the tree-based models use `random_state=42`, and SVM uses `probability=True` and `random_state=42`. Numerical imputation, scaling, and categorical encoding are part of each pipeline and are fitted within each CV fold.

The actual best parameters, cross-validation comparison, recall-based bias/variance report, and numerical learning curve are saved under `models/`. The diagnostics are relative indications across these candidates, not statistical proof. The final model is selected by mean CV recall, with mean CV ROC-AUC and precision as tie-breakers; test metrics do not affect selection.

Run the complete Day 3 workflow from the `RetailMind` directory:

```powershell
python -m src.run_day3
```

This writes `models/tuning_results.json`, `models/bias_variance_report.json`, `models/learning_curve_results.json`, `models/churn_v3_test_results.json`, and `models/churn_v3_metadata.json`, and saves the fitted versioned pipeline to `models/churn_v3.joblib`. Existing Day 1 and Day 2 model files are preserved.

The prediction service now defaults to v3 and returns a `model_version` field. Day 2 and Day 1 predictions remain available explicitly:

```python
from src.predict import predict

print(predict(customer))  # latest tuned v3 model
print(predict(customer, model="champion"))  # Day 2 champion
print(predict(customer, model="logistic_regression"))  # Day 1 baseline
```

### Actual tuning results

The full parameter counts were 8 Logistic Regression, 72 Decision Tree, 24 Random Forest, and 24 SVM configurations (640 five-fold candidate fits total). All searches used the training split only. The table shows measured mean training and validation recall for each best configuration; precision and ROC-AUC are cross-validated on the same training partition.

| Model | Best parameters | Train recall | CV recall | CV precision | CV ROC-AUC | Recall gap | Relative diagnosis |
|---|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | `C=1`, balanced | 0.8062 | 0.8013 | 0.5165 | 0.8459 | 0.0048 | Relatively good generalisation |
| Decision Tree | depth 5, leaf 5, split 2, balanced | 0.8125 | 0.7806 | 0.5098 | 0.8296 | 0.0319 | Potential high bias (relative) |
| Random Forest | 100 trees, depth 10, leaf 2, split 2, balanced | 0.9435 | 0.7645 | 0.5384 | 0.8429 | 0.1789 | Potential high variance (relative) |
| SVM | `C=0.1`, linear, `gamma=scale`, balanced | 0.8355 | **0.8355** | 0.4661 | 0.8304 | 0.0000 | Relatively good generalisation |

The bias/variance report compares each model with this candidate cohort's median train recall (0.8240), validation recall (0.7910), and absolute gap (0.0184). Its labels are relative practical indications, not universal cutoffs or statistical proof. The Random Forest has the largest recall gap; the Decision Tree has both recall scores in the lower half and a larger-than-median gap, so its signals are mixed; SVM and Logistic Regression have relatively small gaps.

### Champion selection and learning curve

**Final champion: SVM.** It achieved the highest mean cross-validation recall, **0.8355**, so it wins under the primary selection rule. Logistic Regression was the runner-up with recall 0.8013, higher CV ROC-AUC (0.8459 versus 0.8304) and precision (0.5165 versus 0.4661). SVM's 0.0341 recall advantage was prioritized as specified; this does not imply it is best under every business objective.

The SVM learning curve used training data only:

| Training rows | Mean train recall | Mean validation recall | Gap |
|---:|---:|---:|---:|
| 901 | 0.8164 | 0.8181 | -0.0017 |
| 1,802 | 0.8376 | 0.8355 | 0.0021 |
| 2,704 | 0.8358 | 0.8348 | 0.0010 |
| 3,605 | 0.8353 | 0.8355 | -0.0001 |
| 4,507 | 0.8355 | 0.8355 | 0.0000 |

Validation recall improved by 0.0174 from the smallest to largest sample, then was effectively flat at the final sizes. The consistently close train and validation scores suggest stable generalisation within these folds; more data may help, but this curve does not establish that.

### Final hold-out results

After selection, the best pipeline was refit on all 5,634 training rows and evaluated on the reserved 1,409-row test set. The previous Day 1 and Day 2 artifacts were also evaluated on those same test records, without changing them.

| Model | Accuracy | Precision (Yes) | Recall (Yes) | ROC-AUC |
|---|---:|---:|---:|---:|
| Tuned SVM (v3) | 0.6941 | 0.4575 | **0.8209** | 0.8093 |
| Day 2 SVM champion | 0.7438 | 0.5115 | 0.7727 | 0.8211 |
| Day 1 Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.8419 |

The tuned champion identified 307 of 374 actual churners (confusion matrix `[[671, 364], [67, 307]]`). It improved test recall versus the earlier models but traded off precision, accuracy, and ROC-AUC. The decision was made using CV results, not this test comparison.

The versioned model is saved as `models/churn_v3.joblib`; its parameters, CV and test metrics, and selection metadata are in `models/churn_v3_metadata.json`. Full results are in `models/tuning_results.json`, `models/bias_variance_report.json`, `models/learning_curve_results.json`, and `models/churn_v3_test_results.json`. Day 1 and Day 2 model files remain in place.

**Compatibility note:** scikit-learn 1.9.1 reports that `SVC(probability=True)` is deprecated and will be removed in 1.11. It is required by this day's SVM specification and is retained; `requirements.txt` caps the version below 1.11. The SVM grid also includes `gamma` for the linear kernel as specified, though gamma does not affect a linear SVM.

## Day 4 – Feature Engineering and Ensembles

Day 4 compares the unchanged Day 3 champion with Random Forest and XGBoost pipelines. All model/preprocessing variants use the common stratified 80:20 split and the same five-fold training-only stratified CV for candidate selection. The hold-out test set is evaluated only after selection and is not used to select the model.

The reusable `ChurnFeatureEngineer` adds:

- `tenure_group`: new (0–6 months), short-term (7–12), medium-term (13–36), or long-term (37+).
- `is_month_to_month`, security and tech-support indicators, and `has_multiple_services`, a count across phone, internet, line, security, backup, protection, support, and streaming subscriptions.
- `average_charge_per_tenure` and `monthly_to_average_charge_ratio`; zero tenure and invalid charges become missing and are handled by pipeline imputers.

The engineered features are computed by the same pipeline during training and prediction. No target or customer identifier is used. Experiments include both original and engineered inputs for Random Forest and XGBoost, an XGBoost `SelectKBest(f_classif, k=20)` variant, and an XGBoost PCA variant. PCA is applied only after imputation and scaling to the numeric features; one-hot encoded categorical features are kept outside the PCA branch. PCA retains enough numeric components to explain 95% of variance.

Random Forest combines trees trained on resampled feature/data subsets and is used here as a bagging ensemble. XGBoost builds trees sequentially to correct prior errors and is the boosting ensemble; it uses the binary-logistic objective, `aucpr` training metric, and training-only negative-to-positive class ratio as `scale_pos_weight`. The Day 4 configurations are intentionally fixed, not hyperparameter-tuned.

### Same-split comparison

Primary selection uses mean CV recall for churners. Test metrics below are reported for comparison after CV-based selection; they did not choose the champion.

| Candidate | CV Recall | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Day 3 tuned champion (SVM) | **0.8355** | 0.6941 | 0.4575 | **0.8209** | 0.5876 | 0.8093 |
| Random Forest (original) | 0.7191 | 0.7601 | 0.5361 | 0.7139 | 0.6124 | 0.8351 |
| XGBoost (original) | 0.7753 | 0.7523 | 0.5224 | 0.7781 | 0.6251 | 0.8428 |
| Random Forest (engineered) | 0.7204 | 0.7644 | 0.5432 | 0.7059 | 0.6140 | 0.8355 |
| XGBoost (engineered) | 0.7686 | 0.7544 | 0.5256 | 0.7674 | 0.6239 | 0.8414 |
| XGBoost (feature selection, 20 retained) | 0.7759 | 0.7410 | 0.5080 | 0.7620 | 0.6096 | 0.8370 |
| XGBoost (numeric PCA, 6 components) | 0.7572 | 0.7615 | 0.5356 | 0.7647 | 0.6300 | 0.8421 |

The baseline transformed representation has 45 columns; adding engineered features results in 55. SelectKBest retains 20 of the 55 transformed columns. The PCA variant reduces the seven numeric columns to six components while retaining the encoded categorical columns (51 combined columns). On this dataset, feature engineering modestly changed CV recall but did not improve it over the Day 3 champion. Feature selection and PCA also did not beat the champion's CV recall.

**Final v4 selection: retain the Day 3 tuned SVM pipeline.** Its training-only CV recall of 0.8355 exceeded every Day 4 RF/XGBoost candidate (best Day 4 CV recall was 0.7759). On the shared hold-out set it also had the highest recall, 0.8209, though XGBoost and PCA variants had higher accuracy, F1, and ROC-AUC. This choice prioritizes finding churners and explicitly avoids promoting an ensemble that performed worse on the primary validation metric.

The complete v4 pipeline is saved as `models/churn_v4.joblib`, with metadata in `models/churn_v4_metadata.json` and all validation/test comparisons in `models/day4_comparison.json`. Day 1–3 artifacts remain unchanged.

Run Day 4 from this project directory:

```powershell
python -m pip install -r requirements.txt
python -m src.train_ensembles
python src\predict.py
```

The Day 4 script reports classification reports and confusion matrices for each test-set candidate, then saves all candidate pipelines and the selected v4 pipeline. XGBoost is an additional dependency from Day 4 onward.

## Phase 2 — Day 5: Neural networks

Phase 2 adds a small neural-network lesson and a churn ANN experiment. It does not replace the saved Day 4 SVM or any earlier classical model.

### What is an ANN?

An artificial neural network (ANN) is a set of connected layers that learn patterns from examples. Each layer transforms the numbers it receives; training adjusts the connections to reduce prediction error. An ANN can learn useful combinations of input features, but it does not automatically outperform simpler methods.

### MNIST learning demo

`src/mnist_demo.py` loads handwritten digits using Keras' built-in MNIST loader. It shows a few images as small text pixel previews, rescales pixel values from 0–255 to 0–1, flattens each 28-by-28 image to 784 numbers, and trains Dense ReLU layers followed by a 10-class Softmax output. It evaluates real test accuracy and predicts labels for five test images. MNIST is a separate teaching example and is not part of churn training.

### Churn ANN and preprocessing

The churn model uses a feed-forward network with Dense(64, ReLU), Dropout(0.3), Dense(32, ReLU), and Dense(1, sigmoid). Adam and binary cross-entropy train it to predict `Churn` (`No=0`, `Yes=1`).

The ANN uses the same original 19 customer features as the Phase-1 champion and Day 4 SVM: numeric `SeniorCitizen`, `tenure`, `MonthlyCharges`, and `TotalCharges`; categorical `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, and `PaymentMethod`. `customerID` and `Churn` are not model inputs. Blank `TotalCharges` is converted to missing. Numeric columns are median-imputed and standardized; categorical columns are most-frequent-imputed and one-hot encoded with unknown categories ignored. Preprocessing is fitted on training records only.

The models share the stratified 80:20 test split (`random_state=42`). A validation set is carved from the training records. Early stopping monitors validation loss, stops after 10 epochs without improvement, and restores the best weights; the held-out test set is not used to make training decisions. ANN churn predictions use a probability threshold of 0.50. The classical SVMs retain their own saved `predict()` decision rule because thresholding their calibrated probabilities would change their existing behavior. Risk bands in the prediction service continue to use 0.40 and 0.70.

### Day 5 measured results

The table below is populated from the run's actual predictions on the same 1,409 test customers. Recall is for `Churn=Yes`. The Phase-1 champion and Day 4 production model are listed separately because they are distinct saved SVM artifacts. Full confusion matrices, classification reports, training history, and split fingerprint are in `models/churn_ann_v5_metadata.json`.

| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1 (Yes) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Phase-1 champion (SVM) | 0.7438 | 0.5115 | 0.7727 | 0.6155 | 0.8211 |
| Day 4 production model (SVM) | 0.6941 | 0.4575 | **0.8209** | 0.5876 | 0.8093 |
| Day 5 Keras ANN | **0.7956** | **0.6593** | 0.4759 | 0.5528 | **0.8390** |

The ANN had higher accuracy, precision, and ROC-AUC, but it found fewer actual churners at the selected threshold: its recall was 0.4759, compared with 0.8209 for the Day 4 production SVM. Because churn recall is the primary business metric here, keep the classical Day 4 model as the production choice. This single split is not proof that an ANN is never useful; it shows that this ANN did not improve the agreed primary metric in this experiment.

The MNIST demonstration reached **0.9657 test accuracy** after five epochs. For the churn ANN, early stopping triggered after 14 epochs (best validation-loss epoch: 4); the last recorded training/validation loss was 0.4067/0.4254, and accuracy was 0.8070/0.8121. The model restores best-epoch weights before evaluation. It has 5,057 trainable parameters and needs the TensorFlow runtime plus a separate fitted preprocessing artifact.

**Practical note:** Classical ML models such as Random Forest and XGBoost are often strong choices for structured tabular datasets. ANNs can be valuable when the data size, complexity, and learned representations justify their additional training and deployment complexity.

### Install, train, and predict with Day 5

From the `RetailMind` directory:

```powershell
python -m pip install -r requirements.txt
python -m src.mnist_demo
python -m src.train_ann
```

The MNIST dataset is downloaded by Keras into its normal local cache and is not copied into the repository. Churn training saves `models/churn_ann_v5.keras`, its fitted preprocessor in `models/churn_ann_preprocessor.joblib`, and measured configuration/results in `models/churn_ann_v5_metadata.json`. The saved Keras model is reloaded and re-evaluated by the training script.

Select `model="ann"` to use ANN inference or `model="classical"` to use the unchanged Day 4 production SVM. The existing default (`model="v4"`) and previous selectors remain available. ANN inference applies the saved preprocessor before calling Keras:

```python
from src.predict import predict

result = predict(customer, model="ann")
```

Both models return the existing prediction fields, including `prediction`, `churn_probability`, `status`, and model version/name.

## RetailMind AI — Computer Vision Module (Day 6)

Computer Vision helps software learn from images. A Convolutional Neural Network (CNN) processes an image in small regions, learning visual patterns such as edges, shapes, and object details before predicting a class. This module is separate from the customer churn pipeline and does not change its models or prediction service.

### Fashion-MNIST demonstration

`src/vision/fashion_mnist_cnn.py` uses Keras' built-in Fashion-MNIST dataset. It scales grayscale pixels to 0–1, adds the single image-channel dimension, and trains a small CNN to classify ten clothing types. It prints the actual test loss/accuracy and comparisons of actual and predicted labels for ten test images. Fashion-MNIST labels are only used for this demonstration; they are not the product catalog's category names.

In the executed five-epoch run, test loss was **0.2871** and test accuracy was **0.8940**. Final training/validation accuracy was 0.8968/0.9030. In the first five sample predictions, all five actual and predicted labels matched.

### Fashion Product Images (Small)

The separate real-catalog classifier is prepared for the Kaggle [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) dataset. This dataset was **not present locally** when Day 6 was implemented, so no real product categories, test scores, confusion results, or example predictions are claimed yet.

Download and extract the dataset so its metadata CSV (usually `styles.csv`) and `images/` folder are under:

```text
data/fashion-product-images-small/
```

The downloaded dataset folder is excluded from Git. The loader inspects the actual CSV columns and image files; it prefers `articleType`, then `subCategory`, `masterCategory`, or `category` when present. Override the actual metadata fields with `--label-column`, `--image-column`, or `--product-id-column` if needed. No category names are assumed in advance. Missing and unreadable images are counted and skipped. Duplicate image contents are detected and removed before splitting. Categories with fewer than three usable images are excluded because they cannot appear in all three splits.

Images are decoded and resized to 128x128 RGB tensors and divided by 255. Images stream from disk through `tf.data`; the pipeline does not load the complete image collection into memory. A seeded per-category 70/15/15 split is used. Duplicate product identifiers and identical image hashes are checked so records do not cross training, validation, and test splits.

### CNN, augmentation, and training

The product CNN uses light training-time horizontal flips, rotations, zoom, and translation, followed by Conv2D(32), MaxPooling2D, Conv2D(64), MaxPooling2D, Conv2D(128), MaxPooling2D, Flatten, Dropout(0.5), Dense(128, ReLU), and a Softmax output with one unit per catalog category. Augmentation is inside the model and is active only during training; validation, test, and prediction images are not augmented. Adam, sparse categorical cross-entropy, and EarlyStopping on validation loss (patience 5, restoring the best weights) are used.

After the real dataset is supplied and training completes, the script will write actual test loss/accuracy, per-category precision/recall/F1, confusion matrix, and most-confused category pairs to the metadata file. These results are not available yet because the product-image dataset is missing.

### Run the vision examples

From the `RetailMind` directory:

```powershell
python -m src.vision.fashion_mnist_cnn
python -m src.vision.product_image_loader
python -m src.vision.train_product_cnn
python -m src.vision.evaluate_product_cnn
```

Training saves the product model, class mapping, and run metadata under `models/vision/`. For a trained model, `predict_product(image_path)` returns the actual mapped category, confidence, and model version. It reports clear errors for a missing dataset, image, model, or unsupported image file. The prediction service and product model are separate from churn inference.

## Day 7 — Transfer learning and object detection

Day 7 adds two more vision tools inside `src/vision/`. Transfer learning starts from a ResNet50 whose visual features were learned from ImageNet, freezes those layers while a new fashion-classification head learns, then optionally fine-tunes the final backbone layers with a smaller learning rate. The saved Day 6 Fashion-MNIST CNN is evaluated on the exact same test images for comparison. Because the Kaggle product dataset is still not installed, this is a Fashion-MNIST transfer-learning experiment, **not real catalog accuracy**.

The runnable demo downloads the ResNet50 ImageNet weights if needed:

```powershell
python -m src.vision.transfer_learning
```

By default it trains the classification head for three epochs, fine-tunes the top 20 ResNet layers for one epoch, and uses a balanced 12,000-image subset for training, 6,000 validation images, and the 10,000 official test images. Adjust with `--head-epochs`, `--fine-tune-epochs`, `--training-limit`, and `--batch-size`. It saves the transfer model and its measured comparison/learning history under `models/vision/`.

Measured on the same 10,000 Fashion-MNIST test images:

| Model | Test accuracy | Test loss | Macro F1 |
|---|---:|---:|---:|
| Day 6 scratch CNN | 0.8940 | 0.2871 | 0.8923 |
| Day 7 ResNet50 transfer | 0.8759 | 0.3467 | 0.8757 |

The transfer model was 1.81 percentage points lower in accuracy in this run. This comparison uses the same held-out images, but it is not a perfectly controlled training comparison: Day 7 trained on 12,000 examples, while Day 6 used the full training split. The result is a measured learning experiment, not evidence that transfer learning is generally worse. The weakest ResNet class was Shirt (F1 0.6718), often confused with T-shirt/top and Coat. Training history, class metrics, and confusion matrices are in `models/vision/fashion_resnet50_transfer_metadata.json`.

The separate object detector uses Ultralytics' pretrained YOLO11n model. It can try the official Ultralytics COCO bus sample by default, or accept a local image/URL:

```powershell
python -m src.vision.yolo_detector
python -m src.vision.yolo_detector --image data/fashion-product-images-small/images/12345.jpg
```

On the bundled COCO bus sample (810x1080), YOLO11n found five objects: one bus (confidence 0.9402) and four people (0.8882, 0.8783, 0.8558, and 0.6219). The annotated image is written to `models/vision/detection_outputs/predictions/bus.jpg`. Other URL inputs are cached under `models/vision/pretrained/`; generated detection output and that cache are excluded from Git. YOLO11n's default COCO classes are general objects such as people, bags, and buses, not the catalog's `articleType` classes. Therefore a box can help find objects or flag catalog images containing people/multiple objects, but it does not by itself identify a retail taxonomy category. A real product-detection dataset with bounding-box labels is required to train or measure a product-specific detector.

Object detection differs from classification: classification gives a label for an image, while detection gives a label and box coordinates for each visible object. Boxes can support catalog quality checks and multi-product/shelf analysis, but actual shelf analytics need representative shelf images and validation. Detection results must not be interpreted as product-classifier accuracy.

## Day 8 — Segmentation, background removal, and explainability

Day 8 connects OpenCV GrabCut segmentation, white-background catalog image generation, Grad-CAM explanations, and the existing Day 6 classifier and Day 7 YOLO detector. It does not retrain either model. The Fashion-MNIST classifier has not been trained or validated on the Kaggle catalog. The catalog dataset is not present under `data/`, so catalog accuracy is unavailable.

Install the requirements and run the automated checks:

```powershell
python -m pip install -r requirements.txt
python -m src.vision.test_day8
```

Analyze an image with the unified pipeline:

```powershell
python -m src.vision.cv_pipeline --image bus.jpg
python -m src.vision.cv_pipeline --image "data/fashion-product-images-small/images/12345.jpg" --rectangle 20 20 300 400
```

The optional `--rectangle X Y WIDTH HEIGHT` helps GrabCut when automatic initialization misses the product. Use `--help` to see options, including the optional Day 7 classifier checkpoint. The Day 6 CNN is the default explainable classifier; its image is converted to grayscale, resized to 28x28, and scaled to `[0, 1]`, matching its Fashion-MNIST input. The output also states the classifier's training dataset and that it is not catalog-validated.

GrabCut does not learn a mask from labeled training examples. It estimates foreground/background from the image and a rectangle, so the resulting masks are approximate pseudo-labels that should be reviewed before reuse. No pixel-level ground-truth masks are in the available dataset; no supervised segmentation model or segmentation accuracy is claimed.

Generated files go under `data/processed/` (`masks/`, `segmented/`, `gradcam/`, and detection output). The original image is never overwritten, and this generated directory is ignored by Git.

## Day 9 — RNN / LSTM Demand Forecasting

Continue developing my existing RetailMind AI repository. This is Day 9 of a 35-day incremental project. Do not create a separate project or replace previous implementations.

### Main objective

Build an LSTM-based time-series forecasting module that predicts future product demand for individual stores.

Primary dataset:
[https://www.kaggle.com/competitions/demand-forecasting-kernels-only](https://www.kaggle.com/competitions/demand-forecasting-kernels-only)

Alternative dataset:
[https://www.kaggle.com/c/rossmann-store-sales](https://www.kaggle.com/c/rossmann-store-sales)

Prefer Store Item Demand Forecasting because it provides daily sales for store-item combinations.

### Strict library requirements

Use only the libraries taught for this increment:

- TensorFlow / Keras
- pandas

Python standard-library modules are allowed.

Do not introduce NumPy directly, scikit-learn, matplotlib, seaborn, Prophet, statsmodels, PyTorch, or other new third-party libraries.

TensorFlow may use its own internal dependencies. Do not add unnecessary packages.

For visualisation, create an SVG predicted-versus-actual chart using Python standard-library file and string operations, or provide an equivalent CSV output if SVG generation is not practical. Do not install matplotlib.

### Task 1: Inspect the existing project

Before writing code:

- Inspect the existing RetailMind directory structure.
- Identify existing requirements.txt and project-documentation.md.
- Check whether TensorFlow and pandas are installed.
- Locate the downloaded dataset, if available.
- Inspect the dataset's actual columns, date range, missing values, duplicates, and sales distribution.
- Preserve all Day 1–8 files and functionality.
- Do not overwrite existing models.

Do not assume dataset paths or columns without checking them.

If the dataset is missing, create the data-loading module and provide clear instructions to download and place the dataset. Do not fabricate data or training results.

### Task 2: Load and prepare the sales dataset

For Store Item Demand Forecasting, expect columns similar to:

- date
- store
- item
- sales

Verify these columns before processing.

Requirements:

- Parse date correctly.
- Sort records chronologically.
- Check duplicate store-item-date records.
- Aggregate duplicate records only when justified.
- Inspect missing values.
- Inspect negative or unusual sales values without silently deleting them.
- Ensure the time series is daily.
- Preserve each store-item combination as an independent time series.
- Do not mix sales from different stores or products.
- Handle missing dates carefully. Do not automatically assume every missing date means zero sales without documenting the dataset assumption.
- Create a clean daily time-series representation.

For Rossmann, inspect its different schema and adapt the loader. Do not assume its data has an item column.

### Task 3: Exploratory analysis

Use pandas to produce:

- Total sales by date.
- Sales by store.
- Sales by item.
- Date range.
- Number of stores and products.
- Missing date checks.
- Basic sales statistics.
- Trend and seasonality observations where visible.

Save useful summary tables as CSV files.

Do not generate invented conclusions or metrics.

### Task 4: Convert time series into supervised learning windows

Implement a reusable sliding-window function.

Example:

Look-back = 7 days.

Input:
Previous seven daily sales observations.

Target:
Next day's sales.

Illustration:

[20, 25, 22, 30, 35, 40, 38] -> predict next day's sales.

Requirements:

- Make look-back configurable.
- Do not allow a window to cross from one store-item series into another.
- Maintain chronological ordering.
- Create training, validation, and test windows.
- Ensure each target belongs to its correct chronological split.
- Historical observations before a validation or test target may be used as its look-back context, but no future observations may enter an input window.
- Avoid random train-test splitting.

### Task 5: Scaling and leakage prevention

Scale sales values before training.

Requirements:

- Fit scaling parameters using training-period sales observations only.
- Apply the same fitted scaling parameters to validation and test data.
- Never fit a scaler on the complete dataset.
- Preserve scaling parameters for inference.
- Inverse-transform predictions before calculating final MAE and RMSE.
- Document the scaling method and parameters.

Use pandas and Python standard-library functionality for scaler handling if possible. Do not introduce scikit-learn.

### Task 6: Build the LSTM model

Build an LSTM model using TensorFlow/Keras.

Suggested architecture:

- Input: look-back sequence with one sales feature.
- LSTM layer: 64 units.
- Dropout: 0.2 if appropriate.
- Dense layer: 32 units with ReLU.
- Output layer: Dense(1).

Use:

- Adam optimizer.
- Mean Squared Error training loss.
- MAE as an additional training metric.
- A reasonable configurable epoch count and batch size.
- Early stopping using validation loss, restoring best weights.

Keep the model configuration documented and configurable.

The model should be trained on sequences from multiple store-item series while ensuring windows never cross series boundaries.

If the dataset is too large for available memory, support configurable series sampling or chunked preprocessing. Record which stores/items were used. Do not silently train on an arbitrary small subset and describe it as the full dataset.

### Task 7: Chronological evaluation

Use a time-based split.

- Training: earlier observations.
- Validation: the period immediately after training.
- Test: the most recent weeks.

Choose and document explicit date boundaries based on the actual dataset.

Use validation for model selection and early stopping.

Keep the final test period untouched until model decisions are complete.

Evaluate the LSTM on the final test period using:

1. MAE — Mean Absolute Error.
2. RMSE — Root Mean Squared Error.

Calculate both in original sales units, not scaled units.

Also create a simple naive baseline:

Predict the next period's demand using the most recent observed sales value.

Compare the LSTM against this baseline using the same test records.

Do not claim the LSTM is better unless the actual test metrics support that conclusion.

### Task 8: Predicted versus actual visualisation

Create a predicted-versus-actual comparison for a few representative store-item combinations.

Requirements:

- Keep dates in chronological order.
- Show actual and predicted sales.
- Make it easy to identify forecast errors.
- Generate an SVG chart using Python standard-library operations, without matplotlib or other plotting libraries.
- Also save the underlying actual-versus-predicted values as CSV.

If SVG output cannot be generated reliably, provide the CSV and clearly document the limitation.

### Task 9: Save the forecasting model

Save the trained Keras model under:

`models/demand/lstm_demand_v1.keras`

Also save:

- Scaling parameters.
- Look-back window.
- Feature configuration.
- Training date range.
- Validation date range.
- Test date range.
- Dataset name.
- Series included.
- Model architecture and hyperparameters.
- Actual evaluation metrics.
- Training configuration.

Use a JSON metadata file alongside the model.

Do not commit the raw dataset or large unnecessary generated files.

### Task 10: Create a reusable demand forecasting module

Create a reusable function similar to:

`forecast_demand(store_id, item_id, historical_sales, horizon=1)`

It should:

- Load the saved model and scaling metadata.
- Validate the supplied historical sales.
- Require sufficient history for the look-back window.
- Apply the same scaling used during training.
- Generate the requested forecast where supported.
- Inverse-transform the predicted sales.
- Return a structured result with store ID, item ID, forecast horizon, predicted demand, and model version.

For this increment, support one-step-ahead forecasting as the reliable core. If supporting multiple future steps, use recursive forecasting and clearly document that later steps depend on earlier predictions.

## Day 10 — Seq2Seq and Attention Demand Forecasting

Day 10 adds a 14-day encoder-decoder forecast beside Day 9. The encoder reads the previous 30 daily sales values and their calendar features. The decoder receives future calendar inputs and emits one sales estimate for each of the next 14 days. Additive attention scores all 30 encoder outputs for every decoder day, then combines the weighted history with the decoder state. Those weights are exposed for inspection; they are an interpretability aid, not a causal explanation.

### Data and validation

The loader supports the existing Store Item Demand schema (`date`, `store`, `item`, `sales`) and Rossmann (`Date`, `Store`, `Sales`), including optional Rossmann `store.csv` metadata. Rossmann `Promo`, `SchoolHoliday`, and `StateHoliday`, when present, are decoder calendar features; future predictions therefore require the caller to supply these values. Day of week and cyclic month features are derived from dates. Known closed Rossmann rows with missing sales are assigned zero; other missing sales are dropped with a warning. Existing zero sales are retained. The loader does not fill missing dates with zero: windows crossing a date gap are excluded.

All stores (and items where present) are separate series. A shared 80/20 chronological date boundary is used. The MinMax scaler is fit only from sales on or before that boundary. Training windows are capped at 64 per series with deterministic even spacing to control memory; the cap is stored in model metadata. Validation forecasts are non-overlapping 14-day windows after the split. Validation is used for early stopping and comparison; there is no separate final test metric in this increment.

### Architecture, training, and fair baseline

The encoder is an LSTM with 64 units and returns its sequence and hidden states. A 64-unit LSTM decoder initializes from the encoder states. Additive attention produces a 14-by-30 weight matrix, and a dense output predicts each horizon step. Training uses Adam, mean squared error, MAE tracking, and early stopping on validation loss with best-model checkpointing.

The comparison baseline is the Day 9 LSTM architecture trained one step at a time on the same series, training dates, validation dates, and sales scaler. Its validation forecast is rolled forward recursively for 14 days, so later baseline steps depend on earlier baseline predictions. Both models are scored on the same validation dates with MAE, RMSE, and MAPE; zero actuals are excluded from the MAPE denominator.

### Run the pipeline

From the `RetailMind` directory, put Rossmann `train.csv` and optional `store.csv` in `data/`, or put a compatible Store Item Demand CSV named `train.csv` there. The Day 9 dataset and pipeline are not replaced.

```powershell
python -m src.demand.train_seq2seq
python -m src.demand.evaluate_seq2seq
python -m unittest tests.test_day10_demand -v
```

For custom paths, call `train_seq2seq(dataset_path=..., store_path=...)` and `evaluate_seq2seq(dataset_path=..., store_path=...)` from Python. The reusable `forecast_demand_14(store_id, historical_sales, future_calendar=None, item_id=None)` function takes a pandas DataFrame with `date` and `sales` for at least 30 consecutive days, and returns 14 dates, predicted sales, and attention weights. Supply 14 future calendar rows when the model was trained with Rossmann promo/holiday inputs.

### Outputs and current results

Training saves `models/demand/day10/seq2seq_attention.keras`, the compatible `day9_lstm_baseline.keras`, and `seq2seq_attention_metadata.json`. Evaluation writes `model_comparison.csv`, `evaluation_metrics.json`, `actual_vs_predicted.csv`, `attention_heatmap.svg`, `actual_vs_predicted.svg`, `forecast.svg`, and `training_loss.svg` under `data/processed/day10/`. Generated models and outputs are ignored by Git; raw datasets should not be committed.

No Rossmann or Store Item Demand CSV is currently present in this checkout, so no real-data training run or real evaluation metrics are available. The Day 10 tests use a temporary generated fixture only to validate shapes, normalized attention, Rossmann preprocessing, model save/load, evaluation output generation, and inference; those fixture metrics are not reported as project results.

## Day 11 — GAN Synthetic Augmentation for Fashion Categories

Day 11 extends the vision pipeline with a small DCGAN for under-represented fashion categories. The goal is to inspect the real Fashion Product Images Small dataset, find rare labels, train a generator/discriminator pair on a small subset of those images, generate synthetic samples, and check whether the synthetic augmentation helps a catalog classifier or at least creates a documented augmentation workflow.

### What this increment adds

- `src/vision/analyze_categories.py`: counts labels and flags rare categories below a configurable threshold.
- `src/vision/preprocess_images.py`: loads representative product images, normalizes them to 64x64x3, and prepares train/validation tensors.
- `src/vision/generator.py` and `src/vision/discriminator.py`: compact DCGAN components for synthetic image generation.
- `src/vision/train_gan.py`: trains the GAN on a selected under-represented category subset and saves the model and training metadata.
- `src/vision/generate_images.py`: produces synthetic examples from the trained generator.
- `src/vision/evaluate_generated_images.py`: checks image dimensions, file counts, and basic image statistics for the generated set.
- `src/vision/augment_dataset.py`: writes an augmentation manifest CSV for later retraining or auditing.
- `src/vision/evaluate_classifier.py`: compares the baseline product CNN against an augmented variant when one is available.

### Dataset handling and fair use

The project follows the real dataset rule: if `data/fashion-product-images-small/` is not present, the code fails with a clear instruction rather than inventing a result. The loader expects the extracted Kaggle folder structure, including the metadata CSV and the `images/` directory. The catalog image loader inspects the actual metadata and discovers the product category column (`articleType`, `subCategory`, `masterCategory`, or `category`) and image path columns automatically.

### Training workflow

From the project root, run:

```powershell
python -m src.vision.analyze_categories
python -m src.vision.train_gan
python -m src.vision.generate_images
python -m src.vision.evaluate_generated_images
python -m src.vision.augment_dataset
```

The pipeline is intentionally modular. The first step identifies rare categories; the second trains a GAN on a small set of them; the third generates synthetic images; the fourth checks image quality; and the fifth produces the manifest used for augmentation and retraining.

### Requirements and limitations

- The real Fashion Product Images Small dataset is not checked into Git. It must be downloaded separately and placed under `data/fashion-product-images-small/`.
- The generated images are synthetic and should be reviewed before being treated as high-quality product samples.
- Gains from synthetic augmentation are only valid when measured on the actual dataset split for the trained classifier.
- This increment adds the augmentation workflow, but it does not claim real model superiority without actual execution on the real dataset.

### Day 11 devlog

See `Docs/devlogs/day11.md` for the narrative implementation record and constraints that apply to this increment.

## Day 12 — NLP and Classical Text Processing

Day 12 adds classical NLP sentiment analysis for Amazon product reviews. The module loads local review data, cleans and tokenizes text, preserves important negation words, builds TF-IDF features, trains both Logistic Regression and Linear SVM, evaluates the models, extracts positive and negative terms, and saves all artifacts for future BERT integration.

### What this increment adds

- `src/nlp/load_reviews.py`: finds a local Amazon polarity/review CSV and loads a configurable review sample.
- `src/nlp/preprocess_text.py`: cleans text, removes HTML/URLs, tokenizes with NLTK, and removes stopwords while preserving negations.
- `src/nlp/vectorize_text.py`: builds a reusable TF-IDF vectorizer with unigram and bigram features.
- `src/nlp/train_sentiment.py`: trains both classifiers, saves the pipelines, and writes comparison outputs.
- `src/nlp/evaluate_sentiment.py`: calculates accuracy, precision, recall, F1, confusion matrices, and classification reports.
- `src/nlp/extract_keywords.py`: identifies the most important positive and negative words.
- `src/nlp/predict_sentiment.py`: predicts sentiment for one review or a list of reviews.

### Dataset and constraints

The project uses the Amazon Polarity review dataset when it is already present locally. The loader looks for a CSV under `data/` or a known subfolder such as `data/amazon-polarity/` and inspects the real columns instead of assuming a fixed schema. If the dataset is missing, the code raises a clear error instead of fabricating performance measurements or review examples.

This Day 12 implementation uses only scikit-learn and NLTK, as required. It does not introduce TensorFlow, PyTorch, Hugging Face, pandas, or other unrelated dependencies.

### Run the pipeline

From the `RetailMind` folder:

```powershell
python -m src.nlp.train_sentiment
python -m src.nlp.predict_sentiment
python -m unittest tests.test_day12_nlp -v
```

The training script writes artifacts under `models/day12/` and `outputs/day12/`.

### Limitations

- Real Amazon review metrics are only available when the actual dataset exists locally.
- This is a classical TF-IDF baseline; Day 13 can build a transformer-based upgrade on top of the same review-loading and prediction interfaces.
- Important sentiment words are statistical associations and should be interpreted as hints rather than as absolute proof of a product issue.

### Day 12 devlog

See `Docs/devlogs/day12.md` for the narrative record and implementation constraints for this increment.

## Day 13 — Transformers and BERT for Review Intelligence

Day 13 upgrades the review pipeline from classical TF-IDF models to pretrained BERT. The module reuses the existing Amazon review loader and prediction interfaces, keeps the Day 12 baselines as a comparison point, and adds a review-derived support-ticket routing task. The outputs stay modular and are saved under `models/day13/` and `outputs/day13/`.

### Why BERT now?

Day 12 uses a classical pipeline: TF-IDF vectorization plus Logistic Regression or Linear SVM. Those models are fast and interpretable, but they learn from token frequencies and miss contextual meaning such as "not good" or "not late". BERT uses a Transformer encoder that captures bidirectional context, making it better suited to nuanced sentiment and text-classification tasks when adequate training data and hardware are available.

### What changed

- `src/nlp/bert_sentiment.py`: loads `bert-base-uncased`, prepares text batches, and exposes reusable BERT prediction utilities.
- `src/nlp/train_bert_sentiment.py`: fine-tunes a binary sentiment classifier and saves the model and tokenizer.
- `src/nlp/evaluate_bert_sentiment.py`: computes test metrics for BERT and saves them under `outputs/day13/sentiment/`.
- `src/nlp/prepare_ticket_data.py`: creates a proxy support-ticket dataset from review text using explicit keyword rules.
- `src/nlp/train_ticket_classifier.py`: fine-tunes a BERT model for support-ticket routing.
- `src/nlp/predict_ticket.py`: predicts a ticket category with confidence information.
- `src/nlp/integrate_nlp_pipeline.py`: chooses the default sentiment pipeline and keeps the Day 12 model as a fallback.
- `src/nlp/predict_sentiment.py`: prefers the BERT sentiment model when available and otherwise falls back to the Day 12 pipeline.

### Dataset requirement

The project expects the Amazon Polarity dataset in a local folder such as `data/amazon-polarity/` or another `data/` subfolder. The code inspects the CSV header and accepts either title/content or review text columns. If the dataset is missing, the scripts raise a clear `FileNotFoundError` instead of fabricating results.

### Training and evaluation

From the `RetailMind` directory:

```powershell
python -m src.nlp.train_bert_sentiment
python -m src.nlp.evaluate_bert_sentiment
python -m src.nlp.prepare_ticket_data
python -m src.nlp.train_ticket_classifier
python -m src.nlp.predict_sentiment
python -m src.nlp.predict_ticket
python -m unittest tests.test_day13_bert -v
```

The model artifacts are saved under:

- `models/day13/bert_sentiment/`
- `models/day13/bert_ticket_routing/`
- `outputs/day13/sentiment/`
- `outputs/day13/ticket_routing/`

### Model and runtime notes

- Preferred model: `bert-base-uncased`.
- Required backend: PyTorch and Hugging Face `transformers`.
- The Day 13 scripts currently use the standard BERT backbone and do not introduce other NLP libraries such as spaCy or Hugging Face Datasets.
- If the model cannot be downloaded because the environment lacks internet or the cache is not available, the script prints a clear resolution message. It does not pretend the model trained or evaluated.

### Dataset limitation for ticket routing

The support-ticket task is a review-derived proxy, not a real customer-support ticket dataset. The category rules are explicit and auditable, but they are not a substitute for real support tickets. Labels are only assigned when the review contains enough clear evidence and ambiguous examples are excluded.

### Day 13 devlog

See `Docs/devlogs/day13.md` for the narrative record, implementation notes, and reproducibility steps for this increment.

## Day 14 — LLM Review Summaries and Support Assistant

Day 14 adds a grounded customer-support assistant and a review-summarization layer on top of the existing RetailMind NLP stack. The aim is to keep the earlier day-by-day work intact while adding a modular assistant package that can summarize product reviews and answer policy questions without breaking the forecasting, vision, or NLP modules already in the project.

### What changed

- `src/assistant/knowledge_retriever.py`: loads product metadata and support policy text and finds the best matching local knowledge snippets.
- `src/assistant/review_summarizer.py`: summarizes a batch of review text using a Hugging Face summarization model when a cached model is available, with a deterministic fallback when the model is not installed or the environment is offline.
- `src/assistant/support_chatbot.py`: answers support questions with grounded retrieval and per-session conversation state.
- `src/assistant/conversation_manager.py`: stores chat history by session and supports starting a fresh conversation or clearing the current history.
- `src/assistant/llm_client.py`: provides a safe wrapper for OpenAI-compatible APIs and raises a clear error if the environment is not configured.
- `src/assistant/assistant_pipeline.py`: exposes top-level functions for review summaries and support answers.
- `data/knowledge_base/product_information.json`: sample catalog metadata for the support assistant.
- `data/knowledge_base/support_policies.txt`: local grounding policy text.
- `.env.example`: template for the optional live LLM configuration.

### How it works

The assistant uses three layers:

1. The knowledge retriever reads local catalog and policy files and identifies the best matches for a user question.
2. The summarizer compresses a list of review strings into one business-friendly summary, avoiding remote downloads by default and falling back to a deterministic lexical summary when needed.
3. The chat bot combines the retrieved context with the current conversation history to answer support questions grounded in the local knowledge base.

The live LLM path is optional and is only used when `RETAILMIND_LLM_API_KEY` and `RETAILMIND_LLM_BASE_URL` are configured. Without those values, the module keeps running in offline mode.

### Run the assistant

From the `RetailMind` directory:

```powershell
python -m src.assistant.assistant_pipeline
python -m unittest tests.test_day14_assistant -v
```

### Environment variables

Create a local `.env` file using the template in `.env.example` if you want to enable live API requests. The key names are:

```text
RETAILMIND_LLM_API_KEY=
RETAILMIND_LLM_BASE_URL=https://api.openai.com/v1
RETAILMIND_LLM_MODEL=gpt-4o-mini
RETAILMIND_SUMMARY_MODEL=sshleifer/distilbart-cnn-12-6
```

Do not commit a real secret to Git. The repository ignores `.env` files and keeps the example template intentionally empty.

### Real-vs-mocked verification

This session did not configure a valid production API key, so no real external LLM request was claimed as successful. The implementation is therefore verified with offline tests and clearly documented fallback behavior. If a real key and endpoint are provided later, the same `LLMClient` can issue the live requests without changing the rest of the assistant pipeline.

### Day 14 devlog

See `Docs/devlogs/day14.md` for the implementation narrative, limitations, and execution notes for this increment.

## Day 15 — Diffusion-Based Marketing Imagery

Day 15 adds a marketing-image generation workflow built on Hugging Face Diffusers and the pretrained Stable Diffusion model `runwayml/stable-diffusion-v1-5`. The goal is to convert product metadata into compelling promotional prompts, generate product marketing visuals, and save the image files plus metadata without disturbing earlier project modules.

### What changed

- `src/marketing/diffusion_pipeline.py`: loads the diffusion model once, resolves the active device, and provides clear error handling for missing model access or unsupported runtime conditions.
- `src/marketing/product_prompt_builder.py`: turns product metadata into a polished positive prompt while keeping the output realistic and grounded in known product information.
- `src/marketing/prompt_templates.py`: loads a local prompt library for premium, minimalist, lifestyle, festive, and social-marketing prompts.
- `src/marketing/generate_images.py`: validates generation parameters, creates the output folders, and generates the marketing image.
- `src/marketing/save_assets.py`: writes image metadata and keeps the asset index in sync for later reproduction.
- `src/marketing/marketing_image_generator.py`: provides a reusable wrapper for future image-to-image and video work.
- `data/marketing/prompt_library.json`: editable prompt-library definitions for common marketing scenarios.
- `outputs/day15/`: generated-image and metadata folders for the Day 15 workflow.

### Model and runtime notes

The requested pretrained model is `runwayml/stable-diffusion-v1-5`, loaded through the Diffusers pipeline. The pipeline will use CUDA whenever available and otherwise fall back to CPU, which is much slower but still clearly reported in the metadata. The implementation does not claim GPU success without actual verification.

### Run the generator

From the `RetailMind` directory:

```powershell
python -m unittest tests.test_day15_marketing -v
python -m src.marketing.generate_images --product-id SKU-1001 --template premium_studio --seed 42
```

### Output locations

Generated outputs are saved under:

- `outputs/day15/generated_images/`
- `outputs/day15/asset_metadata/`
- `outputs/day15/asset_index.json`

These locations keep the generated assets local and separate from the trained model weights, which remain cached in the standard Hugging Face cache and are not committed to Git.

### Day 15 devlog

See `Docs/devlogs/day15.md` for the implementation narrative, limitations, and future extension notes for this increment.

## Day 16 — Product Image Variations and Promo Clips

The existing marketing module now supports Diffusers img2img with catalog-image
initialization, bounded strength/guidance sweeps, fixed seeds, an offline HTML
review gallery, persisted ordered selections, and downloadable campaign ZIPs.
Each bundle contains selected images, source initialization, an MP4 crossfade
clip and a reproducibility manifest. The clip interpolates generated stills;
it does not claim model-generated motion.

From the repository root, using your own local product image:

```powershell
python -m src.marketing.day16 generate --image "path/to/product.jpg" --prompt "Premium studio product photo" --strengths 0.3 0.5 --guidance-scales 5 7.5
# Replace the run directory below with the exact value printed by generate.
python -m src.marketing.day16 review --run-dir "outputs/day16/runs/YOUR_RUN_ID" --select v004 v001
python -m src.marketing.day16 curate --run-dir "outputs/day16/runs/YOUR_RUN_ID" --duration 6 --fps 12
python -m unittest discover -s tests -p 'test_day1[56]*.py' -v
```

Open the run's `review.html` to compare images, download selections and, after
curation, preview/download the clip and asset set. The browser's downloaded
selection can be imported with `curate --selection-file <path>` instead of IDs.
Refresh the page after curation. Review product identity, logos and colors before
campaign use.

Model: `stable-diffusion-v1-5/stable-diffusion-v1-5` by default, configurable with
`--model-id` (including local checkpoints). PyTorch uses CUDA when available or
CPU otherwise. Existing OpenCV handles MP4 encoding; no video model or additional
video library is required. Pillow, NumPy and PyTorch are explicit requirements.
Model access may require a shell `HF_TOKEN`; the CLI does not auto-load `.env`.

See the [Day 16 devlog](Docs/devlogs/day16.md) for the complete walkthrough,
output layout, dependencies, real-versus-mocked verification and limitations.

## Day 17 — Voice Support and Multimodal Product Search

The existing assistant now supports optional English TTS replies, while a local
CLIP index enables search by description or reference image. Image and text
embeddings remain separate, with configurable text-query weighting and exact
NumPy cosine ranking. Static review pages show thumbnails/ranks and provide WAV
playback/download. Speech failures preserve successful text answers and history.

From the repository root, after supplying local catalog images and metadata:

```powershell
python -m src.multimodal.day17 prepare --metadata "data/fashion-product-images-small/styles.csv" --limit 100
python -m src.multimodal.day17 build --batch-size 8
python -m src.multimodal.day17 inspect
python -m src.multimodal.day17 search --text "red t-shirt" --top-k 5
python -m src.multimodal.day17 search --image "path/to/product.jpg" --top-k 5
python -m src.multimodal.day17 support --question "What is the return window?" --speak
```

The repository's support catalog currently has no image paths; preparation reports
missing images until real references are supplied. Kaggle IDs are namespaced and
are not treated as RetailMind SKUs. No dataset is downloaded automatically.

Default models are `openai/clip-vit-base-patch32` and `facebook/mms-tts-eng`.
The latter has a noncommercial license: commercial use requires an appropriate
replacement or permission. No additional audio library is required. See
`python -m src.multimodal.day17 --help` and individual subcommand help for model,
device, offline-cache and output options. Similarity scores are ranking signals,
not probabilities or guaranteed product recognition.

See the [Day 17 devlog](Docs/devlogs/day17.md) for setup, dataset formats, the full
walkthrough, safe index persistence, verification evidence and limitations.

## Day 18 — Persistent Semantic Knowledge Base

Day 18 indexes real product metadata and policy/FAQ documents with
sentence-transformers, LangChain Documents/token-aware chunking, and native
FAISS cosine search. JSON stores passage text/provenance without pickle reloads.
Full rebuilds publish verified generations atomically; source hashes identify
stale stores. The existing assistant retains its default behavior and gains an
explicit semantic-passage retrieval method. Day 17 CLIP search stays separate.

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m src.rag.day18 corpus
python -m src.rag.day18 build --device cpu
python -m src.rag.day18 inspect
python -m src.rag.day18 query --text "What is the return window?" --source-type policy --top-k 3
python -m src.rag.day18 evaluate --top-k 1
```

The existing catalog/policies work without images or the Fashion dataset. Open
the printed review page to inspect passages, ranks and provenance. Higher cosine
scores rank first; scores do not establish confidence or answerability. This
increment provides retrieval only; Day 19 adds grounded answer generation.

See the [Day 18 devlog](Docs/devlogs/day18.md) for dependencies, token limits,
custom sources, rebuilds, LangChain integration, real-model evidence and evaluation.

## Day 19 — Grounded Q&A over the Day 18 Knowledge Base

Support answers now default to a LangChain RAG pipeline: retrieve Day 18 passages,
pack whole-source context, call the configured LLM, and validate JSON/source labels.
Reports show answer/status, citations, exact passages and provenance. Valid labels
do not prove factual support; semantic verification is not claimed. Missing API
configuration and generation/retrieval failures return explicit statuses, without
falling back to the old responder.

```powershell
python -m src.rag.day18 inspect
python -m src.rag.day19 ask --question "What is the return window?" --mode retrieval_only --source-type policy
# After exporting the existing RETAILMIND_LLM_API_KEY, BASE_URL and MODEL settings:
python -m src.rag.day19 ask --question "Does the Smart Speaker support stereo pairing?"
python -m src.rag.day19 evaluate --retrieval-only
```

Use the full environment names `RETAILMIND_LLM_API_KEY`,
`RETAILMIND_LLM_BASE_URL`, and `RETAILMIND_LLM_MODEL`; `.env` is not auto-loaded.
The same public support methods now use RAG even with `use_llm=False`.
Historical behavior requires explicit `mode="legacy"` or CLI `--mode legacy`.
Optional `--speak` uses the existing TTS service only for final accepted answers
or canonical evidence abstentions. CLIP catalog search remains separate.

See the [Day 19 devlog](Docs/devlogs/day19.md) for configuration, budgets, statuses,
citation limitations, evaluation and real-versus-mocked execution evidence.

## Day 20 — Hybrid Retrieval, Reranking and Evaluation

Day 20 adds BM25-style keyword/vector RRF fusion, a reusable cross-encoder
reranker, fixed dev/test evaluation, persisted configuration selection and
explicit opt-in RAGAS judging. It reuses the Day 19 answer/citation/TTS pipeline;
the original vector-only baseline remains available.

```powershell
python -m pip install -r requirements.txt
python -m src.rag.day20 ask --question "Does SKU-1001 support stereo pairing?" --strategy reranked --top-k 1
python -m src.rag.day20 compare --top-k 1
python -m src.rag.day20 ask --config outputs/day20/selected_config.json --question "What is the return window?"
python -m src.rag.day20 heldout
```

These commands default to retrieval-only. `--generate` explicitly enables the
configured LLM; judged comparisons additionally require `--judge`, with a bounded
sample cap. Missing judge scores are reported, not invented. The held-out command
admits one run per frozen selection; this workspace has already completed it.

Real dev retrieval coverage was 90% vector, 70% hybrid and 90% reranked. The declared
tie-break selected vector; its one-time held-out coverage was 60%. This is a tiny
three-chunk corpus, and live answer quality/RAGAS scores remain unmeasured without
API configuration. See the [Day 20 devlog](Docs/devlogs/day20.md) for metrics,
dependencies, timings, selection evidence, commands and limitations.

## Day 21 — Read-Only Order and Inventory Agent

Day 21 adds typed LangChain order/inventory tools and one bounded function-calling
agent connected to the existing RAG assistant. Transaction history stays distinct
from fulfillment/current stock, which require separately supplied as-of snapshots.
The default support path remains RAG; agent mode is explicit. Final lookup facts
are rendered from returned fields rather than unconstrained model wording.

```powershell
python -m pip install -r requirements.txt
python -m src.agents.day21 tools
python -m src.agents.day21 demo
python -m src.agents.day21 evaluate
# After supplying a local dataset:
python -m src.agents.day21 prepare --source "data/online_retail_II.xlsx" --limit 10000 --currency GBP
python -m src.agents.day21 order --invoice-id YOUR_INVOICE_ID
# After configuring the existing tool-capable LLM API:
python -m src.agents.day21 ask --question "Look up invoice YOUR_INVOICE_ID and explain the general return policy."
```

`demo` and `evaluate` are explicitly synthetic/scripted, not live model evaluation.
The actual UCI dataset is not downloaded automatically. There is no customer
authentication layer: this is a local staff/demo workflow. No purchasing,
cancellation, refund or stock mutation tool exists. See the
[Day 21 devlog](Docs/devlogs/day21.md) for data schemas, snapshots, limits,
configuration, execution evidence and remaining limitations.

## Day 22 — Multi-Agent Orchestration

A LangGraph supervisor coordinates support, order and inventory specialists with
strict tool permissions, validated dependencies, shared execution limits and
task-specific evidence references. The existing assistant exposes explicit
`mode="orchestration"`; RAG remains the default. Order-to-inventory handoffs use
only returned stock codes, and unavailable live stock/fulfillment stays explicit.
Lookup arguments must exactly match the active task before a tool can execute.

```powershell
python -m src.agents.day22 graph
python -m src.agents.day22 demo
python -m src.agents.day22 evaluate
# After preparing actual Day 21 transactions and configuring the existing LLM API:
python -m src.agents.day22 ask --question "Look up invoice YOUR_INVOICE_ID, check inventory for its products, and explain the general return policy."
python -m unittest discover -s tests -p test_day22_workflow.py -v
```

The demo and 24 evaluation scenarios use explicitly scripted routing/function
calls and synthetic transaction fixtures with real graph/tool execution. Real
Day 18 retrieval was also exercised with mocked generation; live orchestration
was unavailable without API configuration. This is a read-only local staff/demo
workflow with no durable graph resume or customer authentication. See the
[Day 22 devlog](Docs/devlogs/day22.md) for architecture, permissions, budgets,
commands, test evidence, data limitations and the Day 23 boundary.

## Day 23 — Experimental Retail LoRA Adapter

Day 23 adds explicit/redacted instruction preparation, grouped splits,
assistant-only loss masking, Transformers + PEFT adapter training, safe reload,
base/adapter/API comparisons and opt-in `local_lora` grounded support generation.
The API-backed assistant and tool/supervisor paths retain their defaults.

```powershell
python -m src.finetuning.day23 prepare --source data/finetuning/synthetic_support.json --output outputs/day23/my_prepared --exclude-eval data/finetuning/heldout_cases.json
python -m src.finetuning.day23 inspect-model --allow-model-download
python -m src.finetuning.day23 train --data outputs/day23/my_prepared --output outputs/day23/my_adapter --max-steps 2 --accumulation 1
python -m src.finetuning.day23 ask --adapter outputs/day23/my_adapter --question "What is the return window for unopened items?"
python -m unittest discover -s tests -p test_day23_lora.py -v
```

A real two-step CPU run trained and reloaded a 1.86 MB SmolLM2-135M adapter. Both
base and adapter failed structural JSON/citation checks on the nine grounded
comparison cases, so replacement is **not justified**. API comparison was unavailable;
no cost-saving or quality-improvement claim is made. The existing RAG validator
rejects unsupported output rather than falling back to invented answers. See the
[Day 23 devlog](Docs/devlogs/day23.md) for full setup, privacy caveats, commands,
measured results, 134 passing regression tests and limitations.
