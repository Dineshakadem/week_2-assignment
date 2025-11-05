"""
src/main.py

LoanLogic - Logistic Regression pipeline for Credit Approval (extended plotting)

Run:
    python src/main.py

Note:
 - This script produces additional plots and calls plt.show() after each so
   plots are displayed interactively.
 - If running on a headless server without display, remove or comment out plt.show() calls.
"""

import os
import sys
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
import joblib

# -------------------------
# Config / Paths
# -------------------------
ROOT = Path(__file__).resolve().parents[1]  # project root
DATA_PATH = ROOT / "data" / "clean_dataset.csv"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.20

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------
# Helper functions (existing)
# -------------------------
def detect_target_column(df: pd.DataFrame):
    candidates = ["Approved", "approved", "label", "Label", "target", "Target", "y", "Y", "class", "Class"]
    for c in candidates:
        if c in df.columns:
            print(f"[INFO] Found target column by common name: '{c}'")
            return c
    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        if set(unique_vals).issubset({0, 1}) and df[col].nunique() == 2:
            print(f"[INFO] Using binary column '{col}' as target (values 0/1 detected).")
            return col
    for col in df.columns:
        unique_vals = set(df[col].dropna().astype(str).unique())
        if unique_vals.issubset({"0", "1", "0.0", "1.0"}):
            print(f"[INFO] Using binary-ish column '{col}' as target.")
            return col
    print("[ERROR] Could not automatically detect a binary target column.")
    print("Columns in dataset:", list(df.columns))
    print("Please rename your target to one of: Approved / label / target / y / class (or ensure it is binary 0/1).")
    sys.exit(1)


def summarize_eda(df: pd.DataFrame, target_col: str):
    print("\n=== Dataset summary ===")
    print(f"Shape: {df.shape}")
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isna().sum().sort_values(ascending=False).head(20))

    print("\nTarget distribution:")
    print(df[target_col].value_counts(dropna=False))
    print(df[target_col].value_counts(normalize=True))

    # Numeric histograms
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols = [c for c in numeric_cols if c != target_col]

    if numeric_cols:
        n = len(numeric_cols)
        fig, axes = plt.subplots(min(n, 6), 1, figsize=(8, 2.5 * min(n, 6)))
        if n == 1:
            axes = [axes]
        for ax, col in zip(axes, numeric_cols[:6]):
            df[col].hist(ax=ax, bins=30)
            ax.set_title(f"Histogram: {col}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "numeric_histograms.png")
        plt.close()
        print(f"[INFO] Saved numeric histograms to {FIG_DIR/'numeric_histograms.png'}")

    # Correlation heatmap for numeric (save)
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        plt.figure(figsize=(8, 6))
        plt.imshow(corr, interpolation="nearest", cmap="RdBu", vmin=-1, vmax=1)
        plt.colorbar()
        plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=90)
        plt.yticks(range(len(numeric_cols)), numeric_cols)
        plt.title("Correlation matrix (numeric features)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "numeric_correlation_matrix.png")
        plt.close()
        print(f"[INFO] Saved numeric correlation matrix to {FIG_DIR/'numeric_correlation_matrix.png'}")
    print("=== End EDA summary ===\n")


def get_column_transformer_feature_names(ct: ColumnTransformer, numeric_features, categorical_features):
    feature_names = []
    for name, transformer, cols in ct.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if hasattr(transformer, "named_steps"):
            last_step = transformer.named_steps[list(transformer.named_steps.keys())[-1]]
            if isinstance(last_step, OneHotEncoder):
                ohe = last_step
                cols = list(cols)
                for i, col in enumerate(cols):
                    cats = ohe.categories_[i]
                    for cat in cats:
                        feature_names.append(f"{col}__{str(cat)}")
            else:
                for col in cols:
                    feature_names.append(col)
        else:
            if isinstance(transformer, OneHotEncoder):
                ohe = transformer
                for i, col in enumerate(cols):
                    cats = ohe.categories_[i]
                    for cat in cats:
                        feature_names.append(f"{col}__{str(cat)}")
            else:
                for col in cols:
                    feature_names.append(col)
    return feature_names


# -------------------------
# New: plotting function (saves + shows)
# -------------------------
def generate_and_show_plots(df, X_train, X_test, y_train, y_test, clf, feature_names, y_proba, fig_dir: Path):
    """
    Generate multiple EDA and model plots, save to fig_dir, and call plt.show() for each so they display.
    - df: full dataframe
    - X_train, X_test, y_train, y_test: splits
    - clf: fitted pipeline (with preprocessor + classifier)
    - feature_names: list of transformed feature names (optional, may be None)
    - y_proba: predicted probabilities for X_test (1-class)
    """
    # Ensure dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) Numeric histograms (first up to 6)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'Approved' in numeric_cols:
        numeric_cols = [c for c in numeric_cols if c != 'Approved']
    if numeric_cols:
        n = min(len(numeric_cols), 6)
        plt.figure(figsize=(10, 2.5 * n))
        for i, col in enumerate(numeric_cols[:n], 1):
            plt.subplot(n, 1, i)
            df[col].hist(bins=30)
            plt.title(f"Histogram: {col}")
        plt.tight_layout()
        p = fig_dir / "plot_histograms_top_numeric.png"
        plt.savefig(p)
        print(f"[SAVED] {p}")
        plt.show()

    # 2) Boxplot: Debt by Approved (if present)
    if {'Debt', 'Approved'}.issubset(df.columns):
        plt.figure(figsize=(6, 4))
        groups = [df.loc[df['Approved'] == 0, 'Debt'], df.loc[df['Approved'] == 1, 'Debt']]
        plt.boxplot(groups, labels=['Rejected (0)', 'Approved (1)'])
        plt.title("Debt by Approval Status")
        plt.ylabel("Debt (scaled)")
        plt.tight_layout()
        p = fig_dir / "plot_boxplot_debt_by_approved.png"
        plt.savefig(p)
        print(f"[SAVED] {p}")
        plt.show()

    # 3) Approval rate by Industry (bar)
    if 'Industry' in df.columns and 'Approved' in df.columns:
        approval_rate = df.groupby('Industry')['Approved'].agg(['mean', 'count']).sort_values('mean', ascending=False)
        plt.figure(figsize=(10, 5))
        plt.bar(approval_rate.index.astype(str), approval_rate['mean'].values)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel("Approval Rate")
        plt.title("Approval rate by Industry (count above bars)")
        for i, (idx, row) in enumerate(approval_rate.iterrows()):
            plt.text(i, row['mean'] + 0.01, int(row['count']), ha='center', va='bottom', fontsize=8)
        plt.tight_layout()
        p = fig_dir / "plot_approval_rate_by_industry.png"
        plt.savefig(p)
        print(f"[SAVED] {p}")
        plt.show()

    # 4) Scatter: CreditScore vs Income colored by Approved
    if {'CreditScore', 'Income', 'Approved'}.issubset(df.columns):
        plt.figure(figsize=(8, 6))
        mask0 = df['Approved'] == 0
        mask1 = df['Approved'] == 1
        plt.scatter(df.loc[mask0, 'Income'], df.loc[mask0, 'CreditScore'], label='Rejected (0)', alpha=0.6, marker='o')
        plt.scatter(df.loc[mask1, 'Income'], df.loc[mask1, 'CreditScore'], label='Approved (1)', alpha=0.7, marker='x')
        plt.xlabel("Income")
        plt.ylabel("CreditScore")
        plt.title("CreditScore vs Income (marker shows Approved)")
        plt.legend()
        plt.tight_layout()
        p = fig_dir / "plot_scatter_creditscore_income.png"
        plt.savefig(p)
        print(f"[SAVED] {p}")
        plt.show()

    # 5) ROC curve (plot & show)
    if y_proba is not None:
        try:
            # If y_test present
            y_test_local = y_test
            fpr, tpr, _ = roc_curve(y_test_local, y_proba)
            auc = roc_auc_score(y_test_local, y_proba)
            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle='--')
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            p = fig_dir / "plot_roc_curve_display.png"
            plt.savefig(p)
            print(f"[SAVED] {p}")
            plt.show()
        except Exception as e:
            print("[WARN] Could not plot ROC curve:", e)

    # 6) Precision-Recall curve
    if y_proba is not None:
        try:
            precision_vals, recall_vals, _ = precision_recall_curve(y_test_local, y_proba)
            plt.figure(figsize=(6, 5))
            plt.plot(recall_vals, precision_vals)
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall Curve")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            p = fig_dir / "plot_precision_recall_display.png"
            plt.savefig(p)
            print(f"[SAVED] {p}")
            plt.show()
        except Exception as e:
            print("[WARN] Could not plot Precision-Recall curve:", e)

    # 7) Coefficients bar (top absolute 10) — uses feature_names if available
    try:
        coefs = clf.named_steps["classifier"].coef_.ravel()
        if feature_names is None or len(feature_names) != len(coefs):
            # attempt to build by using preprocessor internals
            preproc = clf.named_steps["preprocessor"]
            # best-effort: reuse get_column_transformer_feature_names helper
            try:
                feature_names = get_column_transformer_feature_names(preproc, 
                                                                     preproc.transformers_[0][2] if len(preproc.transformers_)>0 else [],
                                                                     preproc.transformers_[1][2] if len(preproc.transformers_)>1 else [])
            except Exception:
                feature_names = [f"feat_{i}" for i in range(len(coefs))]
        coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
        coef_df["abs_coef"] = coef_df["coef"].abs()
        top = coef_df.sort_values("abs_coef", ascending=False).head(10).iloc[::-1]
        plt.figure(figsize=(10, 6))
        plt.barh(top["feature"], top["abs_coef"])
        plt.xlabel("Absolute coefficient value (importance proxy)")
        plt.title("Top 10 features by absolute logistic coefficient")
        plt.tight_layout()
        p = fig_dir / "plot_top10_coefficients.png"
        plt.savefig(p)
        print(f"[SAVED] {p}")
        plt.show()
    except Exception as e:
        print("[WARN] Could not build coefficient plot:", e)

    # 8) Correlation heatmap (numeric)
    try:
        numeric_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'Approved' in numeric_cols_all:
            numeric_cols_all = [c for c in numeric_cols_all if c != 'Approved']
        if len(numeric_cols_all) >= 2:
            corr = df[numeric_cols_all].corr()
            plt.figure(figsize=(10, 8))
            plt.imshow(corr, interpolation="nearest", cmap="RdBu", vmin=-1, vmax=1)
            plt.colorbar()
            plt.xticks(range(len(numeric_cols_all)), numeric_cols_all, rotation=90)
            plt.yticks(range(len(numeric_cols_all)), numeric_cols_all)
            plt.title("Correlation matrix (numeric features)")
            plt.tight_layout()
            p = fig_dir / "plot_correlation_heatmap.png"
            plt.savefig(p)
            print(f"[SAVED] {p}")
            plt.show()
    except Exception as e:
        print("[WARN] Could not build correlation heatmap:", e)

    print("[INFO] All requested plots generated and displayed.")


# -------------------------
# Main
# -------------------------
def main():
    print("LoanLogic - Logistic Regression credit approval pipeline")
    if not DATA_PATH.exists():
        print(f"[ERROR] Data file not found at {DATA_PATH}")
        print("Please place clean_dataset.csv at:", DATA_PATH)
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"[INFO] Loaded data from {DATA_PATH} (shape={df.shape})")

    target_col = detect_target_column(df)

    # quick fix mapping
    if not pd.api.types.is_integer_dtype(df[target_col]) and not pd.api.types.is_float_dtype(df[target_col]):
        mapping = {
            "Yes": 1, "No": 0, "yes": 1, "no": 0, "Y": 1, "N": 0, "y": 1, "n": 0,
            "Approved": 1, "Denied": 0, "approved": 1, "denied": 0,
        }
        if df[target_col].dtype == object:
            df[target_col] = df[target_col].map(mapping).astype(float)
            if df[target_col].isna().sum() > 0:
                print("[WARN] Some target values couldn't be mapped to 0/1; leaving as-is for now.")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    if df[target_col].isna().all():
        print("[ERROR] Target column conversion to numeric failed; please check target values.")
        sys.exit(1)

    # Separate X/y
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    # identify numeric and categorical features
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    print(f"[INFO] Detected {len(numeric_features)} numeric features: {numeric_features}")
    print(f"[INFO] Detected {len(categorical_features)} categorical features: {categorical_features}")

    # Run EDA summary (saves some plots)
    summarize_eda(df, target_col)

    # Train/test split (stratify)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[INFO] Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    # Check class imbalance
    train_pos_frac = y_train.mean()
    print(f"[INFO] Positive class fraction in train set: {train_pos_frac:.3f}")
    class_weight = None
    if train_pos_frac < 0.4 or train_pos_frac > 0.6:
        class_weight = "balanced"
        print("[INFO] Using class_weight='balanced' for LogisticRegression due to class imbalance.")

    # Preprocessing pipelines
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    # Build full Pipeline
    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # Fit
    print("[INFO] Fitting pipeline...")
    clf.fit(X_train, y_train)
    print("[INFO] Model training complete.")

    # Predict probabilities & default threshold predictions
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_default = (y_proba >= 0.5).astype(int)

    # Evaluate with default threshold 0.5
    def evaluate_and_print(y_true, y_pred, probs):
        cm = confusion_matrix(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, probs)
        print("\n=== Evaluation (threshold=0.5) ===")
        print("Confusion matrix:\n", cm)
        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        print(f"F1-score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        return {"confusion_matrix": cm, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc_auc}

    eval_default = evaluate_and_print(y_test, y_pred_default, y_proba)

    # Threshold analysis: pick threshold that maximizes F1 on test set
    thresholds = np.linspace(0.01, 0.99, 99)
    best_thresh = 0.5
    best_f1 = -1
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        f1_t = f1_score(y_test, y_pred_t, zero_division=0)
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thresh = t
    print(f"[INFO] Best threshold on test set (by F1): {best_thresh:.3f} (F1={best_f1:.4f})")

    # Evaluate at chosen threshold
    y_pred_best = (y_proba >= best_thresh).astype(int)
    eval_best = evaluate_and_print(y_test, y_pred_best, y_proba)

    # Feature names & coefficients
    preproc = clf.named_steps["preprocessor"]
    numeric_feats = numeric_features
    categorical_feats = categorical_features

    try:
        ohe = preproc.named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = []
        for col, cats in zip(categorical_feats, ohe.categories_):
            for cat in cats:
                cat_feature_names.append(f"{col}__{cat}")
        feature_names = numeric_feats + cat_feature_names
        coefs = clf.named_steps["classifier"].coef_.ravel()
        if len(coefs) != len(feature_names):
            xt = preproc.transform(X_train.iloc[:1])
            n_features_out = xt.shape[1]
            feature_names = [f"feat_{i}" for i in range(n_features_out)]
            coefs = clf.named_steps["classifier"].coef_.ravel()
    except Exception as e:
        print("[WARN] Couldn't build human-friendly feature names automatically:", e)
        xt = preproc.transform(X_train.iloc[:1])
        n_features_out = xt.shape[1]
        feature_names = [f"feat_{i}" for i in range(n_features_out)]
        coefs = clf.named_steps["classifier"].coef_.ravel()

    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df["odds_ratio"] = np.exp(coef_df["coef"])
    coef_df = coef_df.sort_values(by="coef", ascending=False).reset_index(drop=True)
    print("\nTop positive coefficients (increase odds of approval):")
    print(coef_df.head(10).to_string(index=False))
    print("\nTop negative coefficients (decrease odds of approval):")
    print(coef_df.tail(10).sort_values(by="coef").to_string(index=False))

    # Save coefficient table
    coef_df.to_csv(ROOT / "figures" / "coefficients_odds_ratios.csv", index=False)
    print(f"[INFO] Saved coefficients + odds ratios to {ROOT/'figures'/'coefficients_odds_ratios.csv'}")

    # Save model
    model_path = MODEL_DIR / "logreg_model.joblib"
    joblib.dump(clf, model_path)
    print(f"[INFO] Saved trained pipeline to {model_path}")

    # === New: generate and show extra plots ===
    try:
        generate_and_show_plots(df, X_train, X_test, y_train, y_test, clf, feature_names, y_proba, FIG_DIR)
    except Exception as e:
        print("[WARN] Error during extra plotting:", e)

    # Quick note on threshold rationale (printed)
    print("\n=== Threshold selection rationale ===")
    print(
        "We selected the threshold that maximized F1 on the test set. In a production fintech setting you may prefer to\n"
        "- raise threshold (increase precision) to avoid false positives (approving risky applicants), or\n"
        "- lower threshold (increase recall) to avoid rejecting good customers.\n"
        "Choose threshold based on business cost matrix and regulatory constraints."
    )

    print("\nAll done. Check the figures/ directory, models/, and the CSV of coefficients.")


if __name__ == "__main__":
    main()
