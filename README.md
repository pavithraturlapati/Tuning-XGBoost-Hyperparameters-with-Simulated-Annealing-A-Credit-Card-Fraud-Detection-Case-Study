# Tuning XGBoost Hyperparameters with Simulated Annealing
### An Example in Credit Card Fraud Detection

## Overview

This project demonstrates how **Simulated Annealing**, a heuristic optimization technique, can be used to efficiently tune the hyperparameters of an **XGBoost** classifier — using credit card fraud detection as a case study.

Rather than exhaustively searching every possible combination of hyperparameters (grid search) or tuning each parameter independently, this project shows that a smarter, guided search can find near-optimal parameter combinations while training only a small fraction of the total possible models.

## Why Simulated Annealing?

XGBoost has many interacting hyperparameters, which makes exhaustive grid search computationally expensive and tuning parameters one at a time suboptimal (since parameters often interact with each other). Simulated Annealing offers a middle ground:

- It explores the parameter space intelligently rather than randomly.
- It occasionally accepts "worse" solutions early in the search (when the "temperature" is high) to avoid getting stuck in local optima.
- As the search progresses, the "temperature" cools, and the algorithm becomes more selective — converging on strong parameter combinations.

## Dataset

- Source: [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/dalpozz/creditcardfraud)
- ~284,800 transactions, with only ~492 labeled as fraud (a highly imbalanced dataset, typical of real-world fraud detection).
- Features V1–V28 are anonymized principal components derived from the original transaction data; `Time` and `Amount` are also included.

Exploratory analysis shows that most features are significantly associated with the fraud label, with distinct distributions between fraud and non-fraud transactions:

<img width="795" height="816" alt="output_3_1" src="https://github.com/user-attachments/assets/440ebcf0-5815-4cb1-a733-6e3e71ca19b7" />


## Approach

1. **Data preparation** — standardize `Time` and `Amount`, and split the data into training (40%), validation (30%), and test (30%) sets.
2. **Baseline XGBoost setup** — fix core parameters (objective, evaluation metric, number of boosting rounds) and define the search space for six key hyperparameters:
   - `max_depth`
   - `subsample`
   - `colsample_bytree`
   - `eta` (learning rate)
   - `gamma`
   - `scale_pos_weight` (to handle class imbalance)
3. **Simulated Annealing search** — out of 43,200 possible hyperparameter combinations, only 100 are evaluated. Each iteration:
   - Trains an XGBoost model on the training set with the current parameters.
   - Evaluates performance (F-score) on the validation set.
   - Accepts better solutions automatically; accepts worse ones probabilistically based on the current "temperature."
   - Gradually cools the temperature to focus the search over time.
4. **Evaluation** — the best-found parameter combination is evaluated on a held-out test set.

## Results

- **Test F-score: 0.86** — a strong result given the extreme class imbalance in the data.
- The confusion matrix shows very few false positives and false negatives relative to the size of the dataset.
- The best hyperparameters found fell within the ranges recommended by standard XGBoost tuning guidance, validating the approach.

**F-score progression across search iterations:**

<img width="791" height="491" alt="output_17_1" src="https://github.com/user-attachments/assets/b558c6dc-92c3-47df-be2f-a0b4a697ab69" />


**Feature importance from the best model:**

<img width="575" height="402" alt="output_17_3" src="https://github.com/user-attachments/assets/87483263-0dfc-4788-af25-752f0cfbc49b" />
