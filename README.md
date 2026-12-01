# Forest Covertype Prediction

Predicting forest **elevation** (regression) and **cover type** (7-class classification) from cartographic data, and comparing **traditional machine learning** with **deep learning** (TensorFlow and PyTorch) in a structured, validation-first workflow.

> **Final test results (measured once):** Extra Trees reaches **MAE 11.76 m** on elevation (a mean-only baseline gives 216.6 m) and **macro F1 0.9590** on cover type (a majority-class baseline gives 0.094).

---

## Contents

- [Project at a glance](#project-at-a-glance)
- [Dataset](#dataset)
- [Notebooks](#notebooks)
- [Results](#results)
- [Key findings](#key-findings)
- [Limitations](#limitations)
- [Skills demonstrated](#skills-demonstrated)
- [How to run](#how-to-run)
- [AI assistance](#ai-assistance)
- [License and author](#license-and-author)

---

## Project at a glance

- **Data:** 581,012 forest cells (30 m x 30 m) from the Roosevelt National Forest in Colorado, loaded with [`sklearn.datasets.fetch_covtype`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_covtype.html). The original dataset is the [UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype).
- **Two tasks:** predict `Elevation` from 53 features, and predict `Cover_Type` from 54 features.
- **Models:** Dummy baselines, linear models, Decision Tree, KNN, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM, and dense neural networks in TensorFlow and PyTorch.
- **Workflow:** audit the data, split once (70/15/15), tune on the validation set, engineer features, then measure the test set a single time.
- **Result:** tree ensembles beat the neural networks on this dataset, and engineered features help the trees much more than the networks.

## Dataset

Each row is a 30 m x 30 m forest cell with 54 features and a label.

| Group | Columns | Notes |
|---|---|---|
| Numeric (10) | `Elevation`, `Aspect`, `Slope`, 3 distance columns to hydrology and roadways and fire points (with a vertical hydrology distance), 3 `Hillshade` columns | `Elevation` is the regression target |
| Wilderness area (4) | `Wilderness_Area_0..3` | one-hot, exactly one per row |
| Soil type (40) | `Soil_Type_0..39` | one-hot, exactly one per row |
| Target | `Cover_Type` | 7 classes, imbalanced (48.76% Lodgepole Pine, 36.46% Spruce/Fir, 0.47% Cottonwood/Willow) |

**Split:** 70/15/15 stratified on `Cover_Type`, seed 42 (406,708 train, 87,152 validation, 87,152 test rows). It is created once in Notebook 02 and reused everywhere.

**Dataset citation:** Blackard, J. (1998). Covertype [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50K5N

<p align="center">
  <img src="images/class_distribution.png" width="48%" alt="Rows per cover type">
  <img src="images/elevation_by_class.png" width="48%" alt="Elevation distribution and elevation by cover type">
</p>

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_data_audit_eda.ipynb` | Data audit (missing values, duplicates, ranges, one-hot checks) and exploratory analysis |
| 02 | `02_regression_ml.ipynb` | Creates the split; 11 traditional ML models for `Elevation` |
| 03 | `03_classification_ml.ipynb` | 10 traditional ML models for `Cover_Type` |
| 04 | `04_regression_dl.ipynb` | Dense networks for `Elevation` in TensorFlow and PyTorch, about 26 experiments each |
| 05 | `05_classification_dl.ipynb` | Dense networks for `Cover_Type` in TensorFlow and PyTorch, about 25 experiments each |
| 06 | `06_feature_engineering.ipynb` | 12 engineered features and feature selection (RFE) for the networks |
| 07 | `07_feature_engineering_ml.ipynb` | The same features and selection for the tree models |
| 08 | `08_final_test_error_analysis.ipynb` | Final one-time test evaluation and error analysis |

Every experiment follows the same pattern: define the model, change one variable, train, and compare on the validation set. Seed noise was measured first, so only changes larger than the noise count as improvements.

## Results

### Traditional ML (validation set)

| Task | Best model | Score | Baseline |
|---|---|---|---|
| Regression | Extra Trees (100 trees) | MAE 16.90 m, R² 0.985 | Dummy: MAE 214.4 m |
| Classification | Extra Trees (200 trees) | macro F1 0.9504, accuracy 0.9713 | Dummy: accuracy 0.4876, macro F1 0.094 |

Linear models underfit (MAE 104.5 m, identical on train and validation). Tree models and boosting are close to each other.

<p align="center">
  <img src="images/regression_ml_comparison.png" width="48%" alt="Best setting of each regression model (MAE)">
  <img src="images/classification_ml_comparison.png" width="48%" alt="Best setting of each classification model (macro F1)">
</p>

### Deep learning (validation set)

| Task | TensorFlow | PyTorch | Seed noise |
|---|---|---|---|
| Regression (MAE) | 22.7 m | 22.0 m | 1.41 m / 0.70 m |
| Classification (macro F1) | 0.9309 | 0.9205 | 0.0088 / 0.0069 |

Network size was the most important factor (a [64] network gives 71.9 m MAE, a [1024, 512, 256, 128, 64] network gives 25.2 m). The best setting combines a [512, 256, 128, 64] network, a learning-rate scheduler and 100 epochs.

### Feature engineering and selection

- **Trees:** engineered features improved all 6 tree models well beyond the noise. Extra Trees went from 16.90 m to **11.74 m** MAE and from 0.9504 to **0.9600** macro F1.
- **Neural networks:** only 2 of 12 retrained networks improved beyond the noise, and the best models barely moved.
- **Feature selection** did not help, so all features were kept.
- **Most important feature groups:** distances and soil. Removing the distance features drops classification macro F1 from 0.9498 to 0.7095.

<p align="center">
  <img src="images/feature_groups_regression.png" width="48%" alt="Feature group ablation for regression">
  <img src="images/feature_groups_classification.png" width="48%" alt="Feature group ablation for classification">
</p>

### Final test set (measured once)

| Task | Model | Test result | Validation result |
|---|---|---|---|
| Regression | Extra Trees | MAE **11.76 m**, R² 0.991 | MAE 11.74 m |
| Regression | Neural network (TF) | MAE 22.80 m, R² 0.981 | MAE 22.87 m |
| Classification | Extra Trees | macro F1 **0.9590**, accuracy 0.9774 | macro F1 0.9600 |
| Classification | Neural network (TF) | macro F1 0.9286, accuracy 0.9559 | macro F1 0.9289 |

Test scores are almost identical to validation scores, so choosing settings on the validation set did not overfit it.

<p align="center">
  <img src="images/final_regression_test.png" width="48%" alt="Final regression results">
  <img src="images/final_classification_test.png" width="48%" alt="Final classification results">
</p>

### Error analysis (Extra Trees)

- **Regression:** half of the rows have an error below 3.76 m; 5.18% are above 50 m and 1.55% above 100 m. Errors are larger at the lowest elevations.
- **Classification:** F1 per class ranges from 0.911 (Cottonwood/Willow, the rarest class) to 0.981. About two thirds of the mistakes are Spruce/Fir confused with Lodgepole Pine.
- **Confidence is informative:** rows with confidence of 0.7 or less (4.6% of rows) are only 54% to 67% correct, while rows above 0.9 confidence are 99.86% correct.

<p align="center">
  <img src="images/regression_errors.png" width="55%" alt="Predicted vs actual elevation and error histogram">
  <img src="images/confusion_matrix.png" width="40%" alt="Confusion matrix of the final classifier (counts)">
</p>

## Key findings

1. Tree ensembles (Extra Trees) beat tuned neural networks on this tabular dataset.
2. Network depth and width matter far more than regularization or optimizer choices.
3. Distance features and soil type carry most of the information; elevation alone is not enough for classification.
4. Engineered features (sums and differences of distances) help trees a lot and networks very little.
5. Feature selection does not help; keeping all features is best.
6. Tree models memorize the training rows (train error 0) and still generalize to the test set, because neighboring cells look alike (see limitations).
7. Class weights did not help either family of models.

## Limitations

- **Neighboring cells look alike.** The split is random and each row is a 30 m cell, so most test cells have a very similar cell in the training set. The scores are therefore optimistic for **new, unseen areas**. A split by geographic area would be harder, but the data has no coordinates. The engineered distance sums and differences may also act like a position of the cell, which could increase this effect (not tested).
- Results come from one fixed split; the tree models were not re-run with multiple seeds.
- The final test evaluation uses one neural-network library (TensorFlow); PyTorch gave a similar level in earlier notebooks.

## Skills demonstrated

- Exploratory data analysis and data validation
- Supervised machine learning (regression and multi-class classification)
- Deep learning with TensorFlow and PyTorch
- Feature engineering and feature selection
- Controlled hyperparameter experiments with a measured noise level
- Imbalanced classification (macro F1)
- Model evaluation, error analysis and honest reporting of limitations

## How to run

```bash
pip install pandas numpy scikit-learn xgboost lightgbm tensorflow torch matplotlib
```

1. Run the notebooks **in order, from 01 to 08**. Notebook 01 saves the cleaned data and Notebook 02 creates the split in `data/processed/`; the later notebooks read those files.
2. The first run downloads the dataset through `sklearn.datasets.fetch_covtype`, so internet access is needed once.
3. Some cells are slow on 400K rows (KNN takes a few minutes per run; large forests need several GB of memory). TensorFlow runs on CPU in my setup.

The notebooks read from `../data/processed/`, so keep them inside a `notebooks/` folder next to `data/`.

```text
Covertype_Forest_Prediction/
├── notebooks/        # 01 to 08
├── data/processed/   # created by the notebooks (not committed)
├── images/           # figures used in this README
└── README.md
```

## AI assistance

I wrote the code of this project myself. I used two AI assistants, ChatGPT and Claude, as helpers, and **I made every final decision**. The AI was only an assistant, and I am responsible for the project.

- **Reviewers (ChatGPT and Claude):** they reviewed my code, my results and my reasoning. For example, one review caught a Random Forest setting written as `max_features=1` (one feature per split) instead of `1.0` (all features), and two notebook summaries with numbers that did not match the outputs. I fixed both and re-ran the notebook, which reproduced the original result.
- **Suggestions:** during the reviews they gave me suggestions, such as "do this, do not do that", or "add these values to an experiment so you can compare it with another one". Examples are the feature-group experiments, using HistGradientBoosting as a model, and the final "combined" experiment in the deep learning notebooks. A few suggestions came as small pieces of code. I reviewed every suggestion, edited it where needed, and kept only what I understood and agreed with. I cannot point to the exact lines that started as a suggestion, because I changed and approved them myself.
- **Writing (Claude only):** Claude helped me write the Markdown text (this README and the notebooks) and the code comments, in one pass, so that the style and formatting are consistent everywhere. I then read all of it, checked it against my results, and approved it.
- **ChatGPT** was used only as a reviewer. It did not write any text or code for this project.

I ran all the experiments myself on my own machine, and every number in this README comes from the saved notebook outputs.

## License and author

Released under the MIT License (see `LICENSE`).

**Abdullah Al-Duwaihy** · GitHub: [abdullah7777139](https://github.com/abdullah7777139)
