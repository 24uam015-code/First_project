# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End Machine Learning Pipeline
#
# Structured as numbered, Jupyter-compatible cells (`# %%`) covering all 11 ML pipeline steps.

# %%
# ==============================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so charts save cleanly to disk
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
import sklearn
import xgboost

# Fix random seed so splits, tree sampling, and model results are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve project directories relative to repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EDA_CHARTS_DIR = PROJECT_ROOT / "eda_charts"
MODELS_DIR = PROJECT_ROOT / "models"

for directory in (DATA_DIR, EDA_CHARTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def detect_dataset_csv(project_root: Path = PROJECT_ROOT) -> Path:
    """Locate the dataset CSV, preferring data/airline_passenger_satisfaction.csv."""
    expected_path = project_root / "data" / "airline_passenger_satisfaction.csv"
    if expected_path.exists():
        return expected_path

    # Fall back to scanning data/ and project root for CSV files
    candidates = sorted(list((project_root / "data").glob("*.csv")) + list(project_root.glob("*.csv")))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found in {project_root} or {project_root / 'data'}.")
    return candidates[0]


if __name__ == "__main__":
    print("=== Step 1: Environment & Libraries Verified ===")
    print(f"RANDOM_STATE = {RANDOM_STATE}")
    print(f"pandas       : {pd.__version__}")
    print(f"numpy        : {np.__version__}")
    print(f"matplotlib   : {matplotlib.__version__}")
    print(f"seaborn      : {sns.__version__}")
    print(f"scikit-learn : {sklearn.__version__}")
    print(f"xgboost      : {xgboost.__version__}")
    print(f"joblib       : {joblib.__version__}")
    detected_csv = detect_dataset_csv()
    print(f"Detected CSV : {detected_csv}")

    # %%
    # ==========================================================================
    # Step 2: Load Dataset
    # ==========================================================================
    print("\n=== Step 2: Load Dataset ===")
    df = pd.read_csv(detected_csv)
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumn data types:")
    print(df.dtypes)
    print("\nFirst 5 rows (head):")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(df.head())

    # %%
    # ==========================================================================
    # Step 3: Initial Data Exploration
    # ==========================================================================
    print("\n=== Step 3: Initial Data Exploration ===")
    print("\n--- DataFrame .info() ---")
    df.info()

    print("\n--- Summary Statistics .describe() ---")
    print(df.describe().T)

    print("\n--- Missing Values Per Column ---")
    missing = df.isna().sum()
    print(missing[missing > 0] if (missing > 0).any() else "No missing values found.")

    print(f"\nExact duplicate rows: {df.duplicated().sum()}")
    feature_cols_no_id = [c for c in df.columns if c != "ID"]
    print(f"Duplicate rows (excluding ID): {df.duplicated(subset=feature_cols_no_id).sum()}")

    target_col = "Satisfaction"
    print(f"\n--- Target Value Counts ({target_col}) & Class Balance ---")
    target_counts = df[target_col].value_counts(dropna=False)
    target_pct = df[target_col].value_counts(normalize=True, dropna=False) * 100
    balance_df = pd.DataFrame({"count": target_counts, "percent": target_pct.round(2)})
    print(balance_df)

    print("\n--- Unique Values of Every Categorical Column ---")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        print(f"\n{col} (unique={df[col].nunique(dropna=False)}):")
        print(vc)

    # Inspect zeros in the 14 service-rating columns (0 typically means Not Applicable)
    rating_cols = [
        "Departure and Arrival Time Convenience",
        "Ease of Online Booking",
        "Check-in Service",
        "Online Boarding",
        "Gate Location",
        "On-board Service",
        "Seat Comfort",
        "Leg Room Service",
        "Cleanliness",
        "Food and Drink",
        "In-flight Service",
        "In-flight Wifi Service",
        "In-flight Entertainment",
        "Baggage Handling",
    ]
    print("\n--- Zero Counts & Min/Max in Service-Rating Columns ---")
    zero_summary = pd.DataFrame({
        "min": df[rating_cols].min(),
        "max": df[rating_cols].max(),
        "zeros": (df[rating_cols] == 0).sum(),
        "zero_pct": ((df[rating_cols] == 0).mean() * 100).round(2),
    })
    print(zero_summary)

    # %%
    # ==========================================================================
    # Step 4: Data Cleaning
    # ==========================================================================
    print("\n=== Step 4: Data Cleaning ===")
    df_clean = df.copy()

    # 4a. Drop pure identifier column ('ID') because it carries no predictive signal
    if "ID" in df_clean.columns:
        df_clean = df_clean.drop(columns=["ID"])
        print("Dropped identifier column: 'ID'")

    # 4b. Drop duplicate rows if any exist
    rows_before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    print(f"Duplicates dropped: {rows_before_dedup - len(df_clean)} (rows remaining: {len(df_clean):,})")

    # 4c. Handle missing values in 'Arrival Delay' using the median
    # Justification: Arrival Delay is heavily right-skewed (median=0.0 min vs mean=15.09, max=1584),
    # so the median is robust to extreme delay outliers and preserves the typical 0-minute delay.
    arrival_delay_median = float(df_clean["Arrival Delay"].median())
    n_missing_arr = int(df_clean["Arrival Delay"].isna().sum())
    df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_delay_median)
    print(f"Imputed {n_missing_arr} missing values in 'Arrival Delay' with median = {arrival_delay_median:.1f}")
    print(f"Remaining NaNs in dataset: {int(df_clean.isna().sum().sum())}")

    # 4d. Treating zeros in service-rating columns:
    # In this survey, 0 means 'Not Applicable' rather than a '1-star poor' rating.
    # We keep 0 as-is (instead of replacing with median/mean or dropping ~10%+ of rows),
    # because: (1) it preserves the true 'Not Applicable' signal (verified in EDA below),
    # (2) tree-based models naturally isolate 0 via a split at <= 0.5, and
    # (3) it keeps the exact 0-5 integer schema required by the interactive web sliders.
    print("Preserved 0 ('Not Applicable') in service-rating columns as a distinct level (0 vs 1-5).")

    # %%
    # ==========================================================================
    # Step 5: Exploratory Data Analysis (EDA) -> Save PNGs to eda_charts/
    # ==========================================================================
    print("\n=== Step 5: Exploratory Data Analysis (EDA) ===")
    sns.set_theme(style="whitegrid", context="notebook")
    df_eda = df_clean.copy()
    df_eda["Satisfied_Flag"] = (df_eda["Satisfaction"] == "Satisfied").astype(int)

    # 5.1 Target count plot
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["Neutral or Dissatisfied", "Satisfied"]
    palette = {"Neutral or Dissatisfied": "#E76F51", "Satisfied": "#2A9D8F"}
    sns.countplot(data=df_eda, x="Satisfaction", order=order, hue="Satisfaction", palette=palette, legend=False, ax=ax)
    total = len(df_eda)
    for patch in ax.patches:
        count = int(patch.get_height())
        pct = 100.0 * count / total
        ax.annotate(f"{count:,}\n({pct:.1f}%)", (patch.get_x() + patch.get_width() / 2, count),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Target Distribution: Passenger Satisfaction", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Satisfaction")
    ax.set_ylabel("Passenger Count")
    ax.set_ylim(0, df_eda["Satisfaction"].value_counts().max() * 1.15)
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 5.2 Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
    cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, col in zip(axes.ravel(), cat_features):
        rate_df = (
            df_eda.groupby(col, as_index=False)["Satisfied_Flag"]
            .mean()
            .sort_values("Satisfied_Flag", ascending=False)
        )
        rate_df["Pct"] = rate_df["Satisfied_Flag"] * 100
        sns.barplot(data=rate_df, x=col, y="Pct", hue=col, palette="viridis", legend=False, ax=ax)
        for patch in ax.patches:
            val = patch.get_height()
            ax.annotate(f"{val:.1f}%", (patch.get_x() + patch.get_width() / 2, val),
                        ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 100)
    fig.suptitle("Passenger Satisfaction Rate Across Categorical Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=df_eda, x="Age", hue="Satisfaction", hue_order=order, palette=palette,
                 bins=35, kde=True, stat="density", common_norm=False, alpha=0.45, ax=axes[0])
    axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age (years)")

    sns.histplot(data=df_eda, x="Flight Distance", hue="Satisfaction", hue_order=order, palette=palette,
                 bins=40, kde=True, stat="density", common_norm=False, alpha=0.45, ax=axes[1])
    axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Flight Distance (miles)")
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "03_age_and_distance_distributions.png", dpi=150)
    plt.close(fig)

    # 5.4 Correlation heatmap of all numeric features (plus binary target)
    numeric_cols_eda = df_eda.select_dtypes(include=[np.number]).columns.tolist()
    corr = df_eda[numeric_cols_eda].corr()
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                annot_kws={"size": 7}, linewidths=0.4, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 5.5 Average satisfaction vs each 0-5 service-rating column
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    axes_flat = axes.ravel()
    for idx, col in enumerate(rating_cols):
        ax = axes_flat[idx]
        rating_sat = df_eda.groupby(col, as_index=False)["Satisfied_Flag"].mean()
        rating_sat["Pct"] = rating_sat["Satisfied_Flag"] * 100
        sns.barplot(data=rating_sat, x=col, y="Pct", hue=col, palette="crest", legend=False, ax=ax)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rating (0 = N/A)")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 105)
    for empty_ax in axes_flat[len(rating_cols):]:
        empty_ax.axis("off")
    fig.suptitle("Satisfaction Rate (%) by Service Rating (0–5)", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved 5 EDA charts to:", EDA_CHARTS_DIR)
    for p in sorted(EDA_CHARTS_DIR.glob("*.png")):
        print(f"  - {p.name}")

    # Print key EDA summary stats for reporting
    print("\n--- EDA Satisfaction Rates by Category ---")
    for col in cat_features:
        summary = df_eda.groupby(col)["Satisfied_Flag"].agg(["count", "mean"])
        summary["mean_pct"] = (summary["mean"] * 100).round(2)
        print(f"\n{col}:")
        print(summary[["count", "mean_pct"]])

    top_corr = corr["Satisfied_Flag"].drop("Satisfied_Flag").sort_values(ascending=False)
    print("\n--- Top Positive & Negative Correlations with Satisfaction ---")
    print(top_corr.head(5))
    print(top_corr.tail(3))

    # %%
    # ==========================================================================
    # Step 6: Feature Engineering & Encoding
    # ==========================================================================
    print("\n=== Step 6: Feature Engineering & Encoding ===")
    from sklearn.preprocessing import OneHotEncoder

    df_model = df_clean.copy()

    # Encode target explicitly: Satisfied = 1, Neutral or Dissatisfied = 0
    target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
    y = df_model["Satisfaction"].map(target_mapping)
    X_raw = df_model.drop(columns=["Satisfaction"])

    # Capture exact raw input column order (22 features) for API validation
    raw_feature_columns = X_raw.columns.tolist()

    # Binary categorical columns -> LabelEncoder (maps 2 categories cleanly to 0/1)
    binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
    label_encoders = {}
    X_encoded = X_raw.copy()
    for col in binary_cat_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col])
        label_encoders[col] = le
        mapping_str = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
        print(f"LabelEncoder for '{col}': {mapping_str}")

    # Multi-class categorical column ('Class') -> OneHotEncoder
    # Justification: Avoids imposing an arbitrary alphabetical integer order
    # (Business=0, Economy=1, Economy Plus=2) that would mislead linear models.
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    class_encoded = ohe.fit_transform(X_encoded[["Class"]])
    class_col_names = [f"Class_{cat}" for cat in ohe.categories_[0]]
    class_df = pd.DataFrame(class_encoded, columns=class_col_names, index=X_encoded.index)

    X_encoded = pd.concat([X_encoded.drop(columns=["Class"]), class_df], axis=1)
    feature_columns = X_encoded.columns.tolist()

    encoders_bundle = {
        "binary_label_encoders": label_encoders,
        "class_onehot_encoder": ohe,
        "class_col_names": class_col_names,
        "target_mapping": target_mapping,
        "inverse_target_mapping": {0: "Neutral or Dissatisfied", 1: "Satisfied"},
        "raw_feature_columns": raw_feature_columns,
        "feature_columns": feature_columns,
    }
    joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
    print(f"Encoded feature matrix shape: {X_encoded.shape} ({len(feature_columns)} features)")
    print("Saved encoders to models/encoders.joblib and feature list to models/feature_columns.joblib")

    # %%
    # ==========================================================================
    # Step 7: Train-Test Split (80/20 Stratified)
    # ==========================================================================
    print("\n=== Step 7: Train-Test Split (80/20 Stratified) ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"X_train shape: {X_train.shape}, y_train satisfied rate: {y_train.mean():.4f}")
    print(f"X_test  shape: {X_test.shape},  y_test  satisfied rate: {y_test.mean():.4f}")

    # %%
    # ==========================================================================
    # Step 8: Feature Scaling (StandardScaler fit ONLY on training set)
    # ==========================================================================
    print("\n=== Step 8: Feature Scaling ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    print("StandardScaler fitted on X_train only, applied to X_test, and saved to models/scaler.joblib")

    # %%
    # ==========================================================================
    # Step 9: Model Building
    # ==========================================================================
    print("\n=== Step 9: Model Building ===")
    # Regularized hyperparameters prevent tree overfitting while keeping high accuracy
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=15, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    for name, clf in models.items():
        print(f"Training {name}...")
        clf.fit(X_train_scaled, y_train)
    print("All 4 models trained successfully.")

    # %%
    # ==========================================================================
    # Step 10: Model Evaluation & Comparison (including Overfitting/Underfitting Check)
    # ==========================================================================
    print("\n=== Step 10: Model Evaluation & Comparison ===")
    results = []
    roc_data = {}

    for name, clf in models.items():
        y_train_pred = clf.predict(X_train_scaled)
        y_test_pred = clf.predict(X_test_scaled)
        y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        rec = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        roc_auc = roc_auc_score(y_test, y_test_prob)
        gap = train_acc - test_acc

        results.append({
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(gap, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        })
        roc_data[name] = roc_curve(y_test, y_test_prob) + (roc_auc,)

        print(f"\n--- {name} ---")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {gap:+.4f}")
        print("Confusion Matrix (Test):")
        print(confusion_matrix(y_test, y_test_pred))
        print("Classification Report (Test):")
        print(classification_report(y_test, y_test_pred, target_names=["Neutral or Dissatisfied", "Satisfied"], digits=4))

    comparison_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
    print("\n=== Final Model Comparison Table ===")
    print(comparison_df.to_string(index=False))

    best_model_name = comparison_df.loc[0, "Model"]
    best_model_acc = comparison_df.loc[0, "Test Accuracy"]
    best_model = models[best_model_name]
    print(f"\nWINNER (Highest Test Accuracy): {best_model_name} with Accuracy = {best_model_acc:.4f}")

    # Plot grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
    plot_df = comparison_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    for patch in ax.patches:
        h = patch.get_height()
        if h > 0:
            ax.annotate(f"{h:.4f}", (patch.get_x() + patch.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8, rotation=0)
    ax.set_title("Model Comparison: Test Accuracy, F1 Score, and ROC-AUC", fontsize=13, fontweight="bold")
    ax.set_ylim(0.80, 1.02)
    ax.set_ylabel("Score")
    ax.legend(title="Metric", loc="lower right")
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot ROC curves for all 4 models
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, _, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline")
    ax.set_title("ROC Curves Across All Four Classifiers", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "07_roc_curves.png", dpi=150)
    plt.close(fig)

    # %%
    # ==========================================================================
    # Step 11: Feature Importance & Model Persistence
    # ==========================================================================
    print("\n=== Step 11: Feature Importance & Artifact Persistence ===")

    def get_top_importances(clf, cols, top_n=12):
        imp_df = pd.DataFrame({"Feature": cols, "Importance": clf.feature_importances_})
        return imp_df.sort_values("Importance", ascending=False).head(top_n)

    rf_top = get_top_importances(models["Random Forest"], feature_columns, top_n=12)
    winner_top = get_top_importances(best_model, feature_columns, top_n=12)

    print(f"\nTop 10 Features — {best_model_name}:")
    print(winner_top.head(10).to_string(index=False))
    print("\nTop 10 Features — Random Forest (for comparison):")
    print(rf_top.head(10).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.barplot(data=winner_top, y="Feature", x="Importance", hue="Feature", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title(f"Top 12 Feature Importances ({best_model_name})", fontsize=12, fontweight="bold")

    sns.barplot(data=rf_top, y="Feature", x="Importance", hue="Feature", palette="magma", legend=False, ax=axes[1])
    axes[1].set_title("Top 12 Feature Importances (Random Forest)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "08_feature_importance.png", dpi=150)
    plt.close(fig)

    # Persist winning model & complete metadata bundle
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    metadata = {
        "best_model_name": best_model_name,
        "best_model_accuracy": float(best_model_acc),
        "arrival_delay_median": arrival_delay_median,
        "raw_feature_columns": raw_feature_columns,
        "feature_columns": feature_columns,
        "comparison_table": comparison_df.to_dict(orient="records"),
        "top_features_winner": winner_top.to_dict(orient="records"),
        "top_features_rf": rf_top.to_dict(orient="records"),
    }
    joblib.dump(metadata, MODELS_DIR / "model_metadata.joblib")
    print(f"\nSaved best model ({best_model_name}) and metadata to {MODELS_DIR}")
    for artifact in sorted(MODELS_DIR.glob("*.joblib")):
        print(f"  - {artifact.name} ({artifact.stat().st_size / 1024:.1f} KB)")
