# Penalty Shootout Prediction — 1st Place, Data Leaders 2.0

**1st Place** winning solution for the **Data Leaders 2.0** Kaggle hackathon (`penalty-kick-outcome-prediction-challenge`, January 2026).

## Pipeline & Results

- **Dataset**: 20,000 training penalty kicks / 6,000 test kicks (`is_scored` target: `45.01%` scored / `54.99%` missed).
- **Data Cleaning & Imputation**: Removed identifier leakage (`kicker_id`, `keeper_id`, `match_id`, `referee_strictness`, `jersey_color`) and applied train-median imputation to numerical features on both train and test.
- **Domain Feature Engineering**:
  - `skill_advantage = player_last5_scored_percent - goalkeeper_last5_saved_percent`
  - `foot_diff = strong_foot_usage - weak_foot_usage`
  - `is_close_game`, `match_status`, and ordinal context encodings (`match_type`, `pitch_condition`, `home_or_away`, `crowd_behind_goal`).
- **Validation Results (80/20 Stratified Split, 4,000 validation samples)**:
  - **CatBoost**: Accuracy `0.9555` | ROC-AUC `0.9937`
  - **LightGBM**: Accuracy `0.9555` | ROC-AUC `0.9927`
  - **XGBoost**: Accuracy `0.9548` | ROC-AUC `0.9922`
- **Inference**: Probability averaging ensemble between CatBoost and XGBoost on the 6,000-kick test set.

## Repository Structure

```text
.
├── Data_Leaders_2_Penalty_Prediction.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```
