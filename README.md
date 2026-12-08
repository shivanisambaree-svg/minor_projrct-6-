# QuickCart Warehouse Inventory Stockout Risk Prediction

A supervised machine learning project that predicts daily inventory stockout risk for each product (SKU) at each QuickCart store. The model classifies inventory conditions into **Safe**, **At-Risk**, and **Imminent**.

## Project overview

Quick-commerce businesses need to keep products available while avoiding unnecessary overstock. This project uses inventory, sales velocity, supplier reliability, store, product, and event information to identify products that may run out before the next supplier delivery arrives.

The business objective is to help inventory teams prioritize replenishment decisions and reduce the risk of lost sales and poor customer experience.

## Business problem

QuickCart operates:

- **12** dark stores across **6** Indian metro areas
- **60** SKUs across **8** product categories
- **15** suppliers

The task is to classify each store–SKU–date observation into one of three stockout-risk levels:

| Class | Meaning |
|---|---|
| **Safe** | Stock cover comfortably exceeds the expected replenishment wait |
| **At-Risk** | Stock cover is getting close to the replenishment lead time |
| **Imminent** | Stock may run out before the next delivery arrives, or has already run out |

## Dataset

The project specification describes five related CSV tables:

| File | Rows | Purpose |
|---|---:|---|
| `fact_inventory_daily.csv` | 21,600 | Daily inventory observations and target |
| `dim_stores.csv` | 12 | Store attributes |
| `dim_skus.csv` | 60 | Product and category attributes |
| `dim_suppliers.csv` | 15 | Supplier reliability and lead-time attributes |
| `dim_events.csv` | 30 | Daily festival and promotion calendar |

The fact table has one record for each store–SKU–date combination:

`12 stores × 60 SKUs × 30 days = 21,600 rows`

The supplied project data covers **1 October 2026 to 30 October 2026**. It includes a Diwali demand period and a Weekend Flash Sale to represent demand spikes.

> The dataset is custom-built for the project. If you publish this repository, make sure you have permission to redistribute the CSV files. If not, publish the notebook/code and describe how to obtain the data instead.

## Workflow

1. **Load and inspect the data** — read the five CSV files, inspect data types, missing values, duplicates, and target distribution.
2. **Clean the data** — standardize date fields and inconsistent text values; convert supplier reliability values such as `N/A` into proper missing values.
3. **Integrate the tables** — join the store, SKU, supplier, and event dimensions to the daily inventory fact table using their keys.
4. **Validate the joins** — check key uniqueness and confirm that dimension joins do not unexpectedly multiply the fact-table row count.
5. **Engineer features** — prepare inventory and demand signals such as reorder gap, stock-cover ratio, supplier reliability, product attributes, and event-related demand indicators, where available in the notebook.
6. **Prepare the model data** — separate predictors from the target and handle missing or categorical feature values.
7. **Split by store–SKU group** — keep each store–SKU pair entirely in either training or test data to evaluate generalization to unseen pairs.
8. **Train and evaluate** — fit a `HistGradientBoostingClassifier` and review precision, recall, and F1-score for each class.

## Model and evaluation

**Model:** `HistGradientBoostingClassifier`

The reported experiment used:

- `max_iter = 300`
- `learning_rate = 0.08`
- `random_state = 42`
- `GroupShuffleSplit` with a 20% test size and `random_state = 42`

The group identifier is created from the combination of `store_id` and `sku_id`. The reported holdout contains **144 of 720 store–SKU pairs** and **4,320 test observations**.

### Reported classification results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Safe | 0.999 | 0.993 | 0.996 | 2,746 |
| At-Risk | 0.867 | 0.852 | 0.859 | 1,026 |
| Imminent | 0.745 | 0.788 | 0.766 | 548 |
| **Accuracy** |  |  | **0.934** | **4,320** |
| Macro average | 0.870 | 0.878 | 0.874 | 4,320 |
| Weighted average | 0.935 | 0.934 | 0.934 | 4,320 |

**Reported accuracy: 93.4%.**

The model performs especially well on the Safe class. The Imminent class has a lower F1-score, making it an important area for further improvement. In an operational stockout setting, recall for Imminent cases deserves particular attention because missed stockout warnings can be costly.

These are the results reported from the current notebook run. Re-running the project with different preprocessing, feature columns, data versions, or library versions may produce different scores.

## Important data-quality considerations

- Two `city_display` values intentionally use inconsistent capitalization. Standardize display text before grouping or reporting by that field.
- Some supplier `reliability_score` entries are represented as `N/A`. Convert these to missing numeric values and apply a documented imputation strategy.
- `lead_time_days_actual` is missing for most rows by design because it is only populated when a reorder is placed. Do not treat this as ordinary random missingness; consider whether it is available at prediction time before using it as a feature.
- Use merge validation (for example, `validate="m:1"`) and inspect duplicate keys rather than dropping duplicates blindly.
- Avoid data leakage: fit imputers and encoders on the training data only, then apply them to the test data.

## Tech stack

- **Python**
- **Pandas** — data loading, cleaning, and joins
- **NumPy** — numerical operations
- **Scikit-learn** — preprocessing, group-based splitting, classification, and evaluation
- **Jupyter Notebook / Google Colab** — development environment

## Repository structure

A suggested repository layout:

```text
quickcart-stockout-risk/
├── README.md
├── notebooks/
│   └── quickcart_stockout_risk.ipynb
├── data/
│   ├── dim_stores.csv
│   ├── dim_skus.csv
│   ├── dim_suppliers.csv
│   ├── dim_events.csv
│   └── fact_inventory_daily.csv
└── images/
    └── quickcart-linkedin-poster.png
```

Adjust the filenames and folders to match the files you actually upload. Do not commit private, restricted, or course-provided data unless redistribution is permitted.

## How to run

1. Clone or download this repository.
2. Install the required packages:

   ```bash
   pip install pandas numpy scikit-learn jupyter
   ```

3. Place the permitted project CSV files in the `data/` directory (or update the notebook paths).
4. Open the notebook:

   ```bash
   jupyter notebook
   ```

5. Run the notebook cells in order, checking the data-validation outputs before model training.

## Future improvements

- Compare the current model with a majority-class baseline, logistic regression, random forest, and other gradient-boosting approaches.
- Tune class-sensitive decision thresholds and evaluate recall for the Imminent class.
- Use time-based validation to test performance on future dates and demand spikes.
- Add confusion-matrix and feature-importance or explainability analysis.
- Evaluate operational costs, such as missed stockouts versus unnecessary replenishment alerts.

## Project takeaway

This project demonstrates an end-to-end tabular machine learning workflow: multi-table data integration, data-quality handling, feature preparation, group-aware validation, multiclass classification, and business-focused model evaluation.

**Goal:** turn inventory and demand signals into earlier, more useful stockout-risk warnings.

