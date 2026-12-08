# Penalty Shootout Prediction — 1st Place, Data Leaders 2.0

**1st Place** winning solution for the **Data Leaders 2.0** Kaggle hackathon (`penalty-kick-outcome-prediction-challenge`, January 2026), reaching **0.94248 Public / 0.94246 Private** on the Kaggle leaderboard (`submission14`).

## Pipeline & Architecture

1. **Exploratory Data Analysis & Cleaning**
   - Analyzed numerical distributions, minute-by-minute scoring rates, match score differentials, and categorical predictors.
   - Dropped noisy features (`jersey_color`) and imputed numerical missing values (`stadium_capacity`, `temperature`, `weather_humidity`, `minute_taken`) using training medians.
2. **Feature Engineering & Leakage-Safe Encoding**
   - `skill_advantage = player_last5_scored_percent - goalkeeper_last5_saved_percent`
   - `is_close_game = (abs(current_score_diff) <= 1)` and `pressure_skill = is_close_game * player_last5_scored_percent`
   - Out-of-fold **5-fold smoothed target encoding** (`target_encode`) for high-cardinality identifiers (`kicker_id`, `keeper_id`, `match_id`) + ordinal context encodings (`match_type`, `pitch_condition`, `home_or_away`, `crowd_behind_goal`).
3. **5-Fold Stacking Ensemble**
   - **Base Models (5-fold `StratifiedKFold`, `random_state=42`)**:
     - `CatBoostClassifier` (`iterations=2000`, `learning_rate=0.02`, `depth=7`, `early_stopping_rounds=150`)
     - `XGBClassifier` (`n_estimators=2000`, `learning_rate=0.02`, `max_depth=7`, `subsample=0.8`, `colsample_bytree=0.8`)
     - `LGBMClassifier` (`n_estimators=2000`, `learning_rate=0.02`, `num_leaves=64`, `early_stopping(150)`)
   - **Meta-Learner**: Out-of-fold base probabilities transformed via `logit(p)` and stacked with `LogisticRegression(C=0.5, max_iter=2000)` across 5 folds.
   - **Post-Processing**: Grid search over `[0.30, 0.70)` to select the optimal decision threshold before exporting `submission.csv`.

## Repository Structure

```text
.
├── Data_Leaders_2_Penalty_Prediction.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```
