from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import linear_model, preprocessing
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def load_data(train_path: str = "data/Train_data.csv", test_path: str = "data/test_data.csv"):
    """Memuat dataset latih dan uji serta menghapus kolom indeks tak perlu."""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    if "Unnamed: 0" in df_test.columns:
        df_test = df_test.drop("Unnamed: 0", axis=1)
    return df_train, df_test


def preprocess(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """Memisahkan fitur/target dan melakukan encoding kolom kategorikal."""
    X_train = df_train.drop("xAttack", axis=1).copy()
    Y_train = df_train["xAttack"].copy()
    X_test = df_test.drop("xAttack", axis=1).copy()
    Y_test = df_test["xAttack"].copy()

    le_proto = preprocessing.LabelEncoder()
    X_train["protocol_type"] = le_proto.fit_transform(X_train["protocol_type"])
    X_test["protocol_type"] = le_proto.transform(X_test["protocol_type"])

    for col in ("service", "flag"):
        if X_train[col].dtype == "object":
            le_col = preprocessing.LabelEncoder()
            X_train[col] = le_col.fit_transform(X_train[col].astype(str))
            X_test[col] = X_test[col].astype(str).map(
                lambda v: le_col.transform([v])[0] if v in le_col.classes_ else -1
            )

    le_target = preprocessing.LabelEncoder()
    y_train = le_target.fit_transform(Y_train)
    y_test = le_target.transform(Y_test)

    return X_train, y_train, X_test, y_test, le_target


def get_models():
    """Menginisialisasi model baseline, ensemble, dan MLP."""
    return {
        "Linear Regression": linear_model.LinearRegression(),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=100,
            learning_rate=1.0,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=10,
            criterion="entropy",
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=10,
            criterion="gini",
            max_features="sqrt",
            bootstrap=False,
            random_state=42,
        ),
        "GradientBoost": GradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.1,
            n_estimators=200,
            max_features="sqrt",
            random_state=42,
        ),
    }


def evaluate_models(models: dict, X_tr, y_tr, X_te, y_te, stage_name: str):
    """Melatih setiap model dan mengembalikan skor serta objek terlatih."""
    scores = {}
    print(f"\n=== {stage_name} ({X_tr.shape[1]} fitur) ===")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        score = model.score(X_te, y_te)
        scores[name] = score
        print(f"{name:20s}: {score:.6f} ({score * 100:.2f}%)")
    return scores


def plot_scores(scores: dict, title: str, out_file: Path):
    """Menyimpan grafik batang perbandingan akurasi model."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    names = list(scores.keys())
    vals = [scores[n] for n in names]
    bars = ax.bar(names, vals, color="#2B5B84", width=0.6)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Skor / Akurasi")
    ax.set_ylim(0, max(vals) + 0.12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(rotation=25, ha="right")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    df_train, df_test = load_data()
    X_train, y_train, X_test, y_test, le_target = preprocess(df_train, df_test)

    X_train = X_train.drop(["num_outbound_cmds"], axis=1)
    X_test = X_test.drop(["num_outbound_cmds"], axis=1)

    stdrop_list = [
        "urgent", "num_shells", "root_shell", "num_failed_logins",
        "num_access_files", "dst_host_srv_diff_host_rate",
        "diff_srv_rate", "dst_host_diff_srv_rate", "wrong_fragment",
    ]
    X_train_stdrop = X_train.drop(stdrop_list, axis=1)
    X_test_stdrop = X_test.drop(stdrop_list, axis=1)

    # eksp 1: First Model (40 fitur) 
    models_1 = get_models()
    scores_1 = evaluate_models(models_1, X_train, y_train, X_test, y_test, "First Model")
    plot_scores(scores_1, "First Model Accuracy (40 Fitur)", out_dir / "first_model.png")

    # ekstrak 12 fitur teratas dari tiap model ensemble lalu gabung tanpa duplikat
    feature_df = pd.DataFrame({
        "features": X_train.columns.values,
        "AdaBoost": models_1["AdaBoost"].feature_importances_,
        "RandomForest": models_1["RandomForest"].feature_importances_,
        "ExtraTree": models_1["ExtraTrees"].feature_importances_,
        "GradientBoost": models_1["GradientBoost"].feature_importances_,
    })
    selected_parts = [
        feature_df.nlargest(12, col)
        for col in ("AdaBoost", "ExtraTree", "GradientBoost", "RandomForest")
    ]
    selected_features = pd.concat(selected_parts).drop_duplicates()["features"].tolist()
    print(f"\nJumlah fitur terpilih gabungan (top-12 tiap ensemble): {len(selected_features)}")

    # eksp 2 - second Model (stdrop, 31 fitur) 
    models_2 = {k: v for k, v in get_models().items() if k != "Linear Regression"}
    scores_2 = evaluate_models(models_2, X_train_stdrop, y_train, X_test_stdrop, y_test, "Second Model (stdrop)")
    plot_scores(scores_2, "Second Model Accuracy (31 Fitur)", out_dir / "second_model.png")

    # eksp 3 - final Model (seleksi ensemble + hapus fitur berkorelasi tinggi) 
    X_train_ens = X_train[selected_features]
    X_test_ens = X_test[selected_features]

    #  heatmap
    fig, ax = plt.subplots(figsize=(14, 12), dpi=120)
    sns.heatmap(X_train_ens.iloc[:10000].astype(float).corr(), cmap="viridis", linewidths=0.1, ax=ax)
    ax.set_title("Correlation Heatmap (10.000 Sampel Pertama)")
    plt.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png")
    plt.close(fig)

    drop_corr = [c for c in ("flag", "dst_host_serror_rate", "serror_rate") if c in X_train_ens.columns]
    X_train_cordrop = X_train_ens.drop(drop_corr, axis=1)
    X_test_cordrop = X_test_ens.drop(drop_corr, axis=1)

    models_3 = get_models()
    models_3["MLP"] = MLPClassifier(
        hidden_layer_sizes=(1000, 300, 300),
        solver="adam",
        shuffle=False,
        tol=1e-4,
        random_state=42,
    )
    scores_3 = evaluate_models(models_3, X_train_cordrop, y_train, X_test_cordrop, y_test, "Final Model (cordrop)")
    plot_scores(scores_3, "Final Model Accuracy (Setelah Hapus Korelasi)", out_dir / "final_model.png")

    best_name = max((k for k in scores_3 if k != "Linear Regression"), key=lambda k: scores_3[k])
    preds = models_3[best_name].predict(X_test_cordrop)
    print(f"\n=== Classification Report: {best_name} (Final Model) ===")
    print(classification_report(y_test, preds, target_names=le_target.classes_, zero_division=0))


if __name__ == "__main__":
    main()