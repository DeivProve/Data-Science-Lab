# Article Classification — Ensemble Classifier (Fake News Detection)

This repository contains a single Python script that trains a text classification model to predict the label of news articles. The model combines **TF-IDF features** extracted from the article text, title, and source with **engineered numerical features** (source indicators, page rank, capitalization ratio, non-alphanumeric ratio), and uses a **hard-voting ensemble** of a `LinearSVC` and a `RidgeClassifier`.

## Input Files

The script expects two CSV files, which unfortunately are now unavailable:

- `development.csv` — labeled training data, containing at least the columns `article`, `title`, `source`, `page_rank`, and `label`.
- `evaluation.csv` — unlabeled data to predict, containing the same feature columns plus an `Id` column.

Both files are loaded with `pandas.read_csv`.

## Methodology

The script performs the following steps:

1. **Data cleaning**
   - Drops rows with missing values in the development set.
   - Fills missing values in the evaluation set.
   - Normalizes text encoding (`latin1` → `utf-8`), collapses whitespace, and strips leading/trailing spaces.

2. **Feature engineering**
   - `cap_ratio`: fraction of uppercase characters in the article text.
   - `non_alpha_ratio`: fraction of non-alphanumeric, non-space characters.
   - `log_rank`: `log1p(page_rank)` to compress the skew of the page rank values.
   - **Source one-hot encoding**: the 50 most frequent sources in the development set are encoded as binary indicator columns.

3. **Text representation**
   - The fields `source`, `title`, and `article` are concatenated into a single `topic` string.
   - A `TfidfVectorizer` is fitted on the training set with:
     - `max_features=150000`
     - `ngram_range=(1, 2)`
     - `min_df=2`, `max_df=0.8`
     - `sublinear_tf=True`
     - `strip_accents='unicode'`

4. **Scaling**
   - The numerical features (source indicators, `log_rank`, `cap_ratio`, `non_alpha_ratio`) are scaled with `MinMaxScaler`.

5. **Model**
   - The sparse TF-IDF matrix and the scaled numerical features are combined with `scipy.sparse.hstack`.
   - A `VotingClassifier` with **hard voting** combines:
     - `LinearSVC(C=0.28, class_weight='balanced', dual=True)`
     - `RidgeClassifier(class_weight='balanced')`
   - The ensemble is trained on an 80/20 train/test split of the development set (`random_state=123`).

6. **Prediction and output**
   - The trained ensemble predicts labels for the evaluation set.
   - The predictions are written to `submission.csv` with columns `Id` and `Predicted`.
