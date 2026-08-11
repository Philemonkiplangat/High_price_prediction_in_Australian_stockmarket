"""
SP500 Next-High Prediction — Ensemble Model v3
═══════════════════════════════════════════════════════════════════════════
KEY IMPROVEMENTS OVER v1/v2
─────────────────────────────
① TARGET = residual from persistence baseline (high[t+1] - high[t])
    → Forces the model to learn DEVIATIONS, not just carry-forward.
    → Eliminates the "R²=0.9977 but directional R²≈0" trap.

② DIRECTIONAL LOSS component added to the custom loss
    → Penalises sign errors explicitly, improving directional accuracy.

③ PERSISTENCE BASELINE evaluated first — model must beat it, not just
    beat zero. Any model that doesn't beat persistence has no edge.

④ LOOKBACK = 30 retained for real sequence context in LSTM/GRU/CNN.

⑤ SINGLE scaler + SINGLE saved model (walk-forward model overwrites
    final model path so inference always loads one file).

⑥ Leakage audit:
    - All rolling/EMA windows use only past bars.
    - Lag features use shift ≥ 1.
    - Scaler fitted on train fold only inside CV.
    - Sequences built INSIDE each fold to prevent boundary leakage.
    - Target is computed BEFORE any scaling.

⑦ Overfitting guards:
    - L2 regularisation on all weight layers.
    - Dropout after every branch.
    - BatchNorm after Dropout.
    - EarlyStopping (patience=7) + ReduceLROnPlateau.
    - Validation split is the last 15% (chronological, no shuffle).

⑧ Walk-forward refit every REFIT_EVERY bars with expanding window.

OUTPUTS (single set of files)
──────────────────────────────
  ensemble_model_v3.h5          — Keras model (walk-forward overwrite)
  scaler_v3.pkl                 — One StandardScaler for everything
  feature_columns_v3.pkl        — Ordered feature list
  best_params_v3.pkl            — Best hyperparameters
"""
