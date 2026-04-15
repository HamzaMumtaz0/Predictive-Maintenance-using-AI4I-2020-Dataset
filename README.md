
### Predictive Maintenance using AI4I 2020 Dataset

---

## About

This assignment explores machine learning on a real-world industrial dataset — the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository. The core idea is simple but important: can we predict when a machine is about to fail *before* it actually does?

Unplanned machine failures in manufacturing cost enormous amounts of time and money. Predictive maintenance is the practice of using sensor data to anticipate failures ahead of time, allowing engineers to intervene early. This project builds and evaluates three models that tackle this problem from two angles — classification (did the machine fail or not?) and regression (what torque value should we expect?).

---

## Dataset

| Property | Value |
|---|---|
| **Source** | UCI ML Repository — AI4I 2020 |
| **Rows** | 10,000 machine operation cycles |
| **Features used** | 6 numerical / categorical columns |
| **Task types** | Binary Classification + Regression |

Each row in the dataset represents one cycle of machine operation, recorded with the following sensor readings:

- **Air temperature [K]** — ambient temperature around the machine
- **Process temperature [K]** — temperature during the actual machining operation
- **Rotational speed [rpm]** — how fast the spindle is spinning
- **Torque [Nm]** — the rotational force being applied
- **Tool wear [min]** — cumulative time the cutting tool has been in use
- **Type** — product quality category: L (Low), M (Medium), or H (High)
- **Machine failure** — the target variable: 1 if the machine failed, 0 if not

One important thing to note about this dataset: it is **heavily imbalanced**. Roughly 97% of cycles result in no failure, and only about 3% are actual failures. This matters a lot when interpreting model results — a model that always says "no failure" would still be 97% accurate, which is misleading.

---

## Project Structure

The notebook walks through seven tasks in sequence:

```
ML_assignment_01.ipynb
│
├── Task 1 — Dataset Selection & Description
├── Task 2 — Library Imports
├── Task 3 — Data Preprocessing
├── Task 4 — Exploratory Data Analysis (EDA)
├── Task 5 — Model Training
├── Task 6 — Model Evaluation
└── Task 7 — Comparison & Conclusion
```

---

## Models Used

Three models are trained and evaluated in this project:

### 1. Naïve Bayes (GaussianNB) — Classification
Naïve Bayes is a probabilistic classifier based on Bayes' theorem. It assumes that all features are statistically independent of each other — which is a strong simplifying assumption. In practice, features like torque and rotational speed are physically related (power = torque × speed), so this assumption is violated here. Despite that, NB is fast, requires very little training data, and often works surprisingly well as a baseline.

### 2. Decision Tree — Classification
A decision tree learns a series of if-else rules directly from the training data. For example, it might learn something like: "if tool wear > 200 minutes AND torque > 60 Nm → predict failure." This makes it a natural fit for threshold-based industrial processes. The tree is capped at a max depth of 5 to prevent overfitting.

### 3. Linear Regression — Regression
Instead of predicting failure, linear regression is used here to predict the **Torque [Nm]** value based on the other sensor readings. It fits a weighted linear combination of input features. The model is simple and interpretable but is limited by its inability to capture non-linear relationships.

---

## How to Run

**Requirements:**
```
Python 3.8+
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**Steps:**
1. Download the AI4I 2020 dataset from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and save it as `ai4i2020.csv` in the same directory as the notebook.
2. Open the notebook in Jupyter or Google Colab.
3. Run all cells top to bottom.

> **Colab note:** If you're running on Google Colab, uncomment the file upload lines in Task 3 to upload the CSV directly.

---

## Data Preprocessing Steps

Before any model sees the data, several cleaning and preparation steps are applied:

1. **Drop identifier columns** — `UDI` and `Product ID` are row identifiers with no predictive value, so they are removed.
2. **Encode categorical data** — The `Type` column (L/M/H) is converted to numbers using Label Encoding: H→0, L→1, M→2.
3. **Check for missing values** — The AI4I dataset is clean with no missing values, so no imputation is needed.
4. **Feature scaling** — All numerical features are standardized using `StandardScaler` (zero mean, unit variance). This is especially important for Naïve Bayes, which is sensitive to feature scale.
5. **Train/test split** — Data is split 80% training / 20% testing. The classification split uses stratification to preserve the failure class ratio.

Two separate pipelines are prepared — one for classification (predicting machine failure) and one for regression (predicting torque).

---

## Visualizations

Task 4 produces four EDA plots saved as `eda_plots.png`:

| Plot | What it shows |
|---|---|
| Histogram of Torque | The spread and distribution of torque values across all cycles |
| Box plot of Rotational Speed by Failure | Whether failed machines tend to run at different speeds |
| Correlation heatmap | Which features are related to each other and to failure |
| Failure class count | The degree of class imbalance in the dataset |

A second figure `model_evaluation.png` is generated in Task 6, showing confusion matrices for both classifiers and an actual-vs-predicted scatter plot for linear regression.

---

## Results & Evaluation

### Classification Models

| Model | Primary Metric |
|---|---|
| Naïve Bayes | Accuracy + Confusion Matrix + F1-score |
| Decision Tree | Accuracy + Confusion Matrix + F1-score |

Because the dataset is imbalanced, **accuracy alone is misleading**. The more meaningful metrics are:
- **Recall for the failure class** — are we catching actual failures?
- **F1-score** — balances precision and recall

The Decision Tree generally outperforms Naïve Bayes on this dataset because machine failures follow complex, threshold-based rules that trees handle naturally. Naïve Bayes struggles here because its feature independence assumption doesn't hold in a physical system.

### Regression Model

| Metric | Meaning |
|---|---|
| RMSE | Average prediction error in Nm — lower is better |
| R² | How much variance is explained — 1.0 is perfect |

Linear regression achieves a moderate R² score. Torque does have a physical relationship with rotational speed, but it's non-linear — which is the main limitation of a linear model here.

---

## Key Takeaways

- **Decision Trees are well-suited for this kind of problem** — they mirror how domain experts think about failure conditions ("if X and Y exceed these thresholds, then...") and produce interpretable rules.
- **Class imbalance is a real challenge.** A classifier that ignores failures will still look good on accuracy. In a real deployment, techniques like **SMOTE** (Synthetic Minority Over-sampling Technique) or **class weighting** would be essential to improve recall on actual failure cases.
- **Linear regression is interpretable but limited.** It captures the general direction of the torque-speed relationship but misses non-linear dynamics. A polynomial regression or tree-based regressor would likely perform better.
- **For production-grade predictive maintenance**, ensemble methods like Random Forest or Gradient Boosting would be the next natural step, combined with careful threshold tuning to balance false alarms vs. missed failures.

---

## Model Comparison Summary

| Model | Type | Key Metric | Notes |
|---|---|---|---|
| Naïve Bayes | Classification | Accuracy (%) | Fast; independence assumption is a limitation |
| Decision Tree | Classification | Accuracy (%) | Better fit; interpretable rules |
| Linear Regression | Regression | RMSE + R² | Simple but limited by non-linearity |

---

## Author

This notebook was completed as part of a Machine Learning course assignment. The dataset is publicly available from the UCI Machine Learning Repository.

**Dataset citation:**
> Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.
