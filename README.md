# ShopSmart – E-commerce Purchase Prediction

## Project Overview

This project builds a **Supervised Machine Learning classification model** to predict whether an e-commerce website visitor will make a purchase based on their browsing-session behaviour.

The project uses the ShopSmart e-commerce session dataset and a **Decision Tree Classifier** to predict the target variable, `Revenue`.

## Problem Statement

ShopSmart wants to identify visitors who are likely to complete a purchase. By analysing visitors' browsing activities and session information, the company can better understand customer behaviour and support more effective marketing decisions.

The dataset contains **12,330 user sessions** collected over one year. Each row represents a unique visitor session.

## Dataset Description

- **Dataset file:** `shop_smart_ecommerce.csv`
- **Total records:** 12,330
- **Total columns:** 18
- **Input features:** 17
- **Target variable:** `Revenue`

The dataset contains numerical and categorical features.

### Features

| Feature | Description |
|---|---|
| `Administrative` | Number of administrative pages visited |
| `Administrative_Duration` | Time spent on administrative pages (seconds) |
| `Informational` | Number of informational pages visited |
| `Informational_Duration` | Time spent on informational pages (seconds) |
| `ProductRelated` | Number of product-related pages visited |
| `ProductRelated_Duration` | Time spent on product-related pages (seconds) |
| `BounceRates` | Percentage of visitors who leave after viewing one page |
| `ExitRates` | Percentage of exits from a page |
| `PageValues` | Average value of pages visited before a transaction |
| `SpecialDay` | Closeness of the visit date to a special day |
| `Month` | Month of the visit |
| `OperatingSystems` | Operating system used by the visitor (encoded) |
| `Browser` | Browser used by the visitor (encoded) |
| `Region` | Geographic region of the visitor (encoded) |
| `TrafficType` | Source/type of website traffic |
| `VisitorType` | Visitor category, such as Returning_Visitor, New_Visitor, or Other |
| `Weekend` | Whether the visit occurred on a weekend |
| `Revenue` | **Target variable:** whether the visitor made a purchase |

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook

## Machine Learning Workflow

1. **Load the dataset** using Pandas.
2. **Separate features and target:** `Revenue` is used as the target variable, while the remaining columns are used as input features.
3. **Identify feature types:** numerical and categorical columns are selected separately.
4. **Split the data:** 80% for training and 20% for testing, using stratified sampling and `random_state=42`.
5. **Preprocess the features:**
   - `StandardScaler` scales numerical features.
   - `OneHotEncoder(handle_unknown="ignore")` encodes categorical features.
   - `ColumnTransformer` applies the appropriate transformation to each feature group.
6. **Build the model:** a `DecisionTreeClassifier` is used with:
   - `max_depth=6`
   - `min_samples_leaf=30`
   - `class_weight="balanced"`
   - `random_state=42`
7. **Create a Pipeline:** preprocessing and classification are combined into one Scikit-learn Pipeline.
8. **Evaluate the model** on the test set.
9. **Tune hyperparameters** using `GridSearchCV` with 5-fold cross-validation.

## Handling Class Imbalance

The target variable is imbalanced:

- `Revenue = False`: 10,422 sessions
- `Revenue = True`: 1,908 sessions

The Decision Tree uses `class_weight="balanced"` to give additional weight to the minority class during training.

## Model Evaluation

Because the dataset is imbalanced, the **F1 score** is used as the main evaluation metric.

The notebook also reports:

- F1 Score
- Classification Report
- Confusion Matrix

The assignment specifies **0.55 as the benchmark F1 score**.

> The final test F1 score is not included here because no evaluation output is saved in the provided notebook. Run the notebook to obtain the actual score.

## Hyperparameter Tuning

`GridSearchCV` is used to search for a better Decision Tree configuration.

| Parameter | Values |
|---|---|
| `model__max_depth` | 4, 6, 8 |
| `model__min_samples_leaf` | 20, 30, 50 |
| Scoring | F1 |
| Cross-validation | 5 folds |

The notebook prints the best cross-validation F1 score and the best parameter combination.

## Project Files

```text
ShopSmart/
│
├── Smart_Shop_ecommerce.ipynb
├── shop_smart_ecommerce.csv
└── README.md
```

## How to Run

1. Clone or download this repository.
2. Make sure Python and Jupyter Notebook are installed.
3. Install the required libraries:

```bash
pip install pandas numpy scikit-learn jupyter
```

4. Keep `Smart_Shop_ecommerce.ipynb` and `shop_smart_ecommerce.csv` in the same folder.
5. Open Jupyter Notebook and run `Smart_Shop_ecommerce.ipynb` cell by cell.

## Note

The Decision Tree settings `max_depth` and `min_samples_leaf` restrict tree growth and act as **pre-pruning controls**. The provided notebook uses these settings and GridSearchCV for tuning; it does not implement a separate cost-complexity post-pruning step.

---

**Project Type:** Supervised Machine Learning – Binary Classification  
**Model:** Decision Tree Classifier  
**Evaluation Metric:** F1 Score
