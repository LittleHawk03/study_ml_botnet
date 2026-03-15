"""
=============================================================
FILE 2: train_model.py
Mục đích: Huấn luyện nhiều mô hình ML, so sánh và lưu mô hình tốt nhất
Các mô hình:
  1. Random Forest
  2. XGBoost
  3. LightGBM
  4. MLP (Neural Network)
  5. LSTM (Deep Learning - cho dữ liệu chuỗi)
=============================================================
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, accuracy_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

import xgboost as xgb
import lightgbm as lgb

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization,
    Conv1D, GlobalMaxPooling1D, Input, Bidirectional
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "processed_dir":  "processed",
    "model_dir":      "models",
    "random_state":   42,
    "cv_folds":       5,           # Cross-validation folds
    "n_jobs":         -1,          # Dùng toàn bộ CPU

    # Mô hình nào muốn train (True/False)
    "train_rf":       True,
    "train_xgb":      True,
    "train_lgbm":     True,
    "train_mlp":      True,
    "train_lstm":     True,

    # LSTM config
    "lstm_epochs":    50,
    "lstm_batch":     512,

    # Metric để chọn mô hình tốt nhất
    "best_metric":    "f1",   # "f1" | "auc" | "accuracy"
}

tf.random.set_seed(CONFIG["random_state"])
np.random.seed(CONFIG["random_state"])


# ─────────────────────────────────────────────────────────────
# TẢI DỮ LIỆU ĐÃ XỬ LÝ
# ─────────────────────────────────────────────────────────────
def load_processed_data(processed_dir: str) -> dict:
    print("=" * 60)
    print("📂 TẢI DỮ LIỆU ĐÃ XỬ LÝ")
    print("=" * 60)
    data = {
        "X_train": np.load(f"{processed_dir}/X_train.npy"),
        "X_test":  np.load(f"{processed_dir}/X_test.npy"),
        "y_train": np.load(f"{processed_dir}/y_train.npy"),
        "y_test":  np.load(f"{processed_dir}/y_test.npy"),
    }
    print(f"  X_train: {data['X_train'].shape}")
    print(f"  X_test : {data['X_test'].shape}")
    print(f"  y_train: Normal={np.sum(data['y_train']==0):,} | Botnet={np.sum(data['y_train']==1):,}")
    print(f"  y_test : Normal={np.sum(data['y_test']==0):,}  | Botnet={np.sum(data['y_test']==1):,}")
    return data


# ─────────────────────────────────────────────────────────────
# HÀM ĐÁNH GIÁ NHANH
# ─────────────────────────────────────────────────────────────
def quick_evaluate(model_name: str, y_true: np.ndarray,
                   y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average='binary')
    auc  = roc_auc_score(y_true, y_prob)
    print(f"\n  {'Accuracy':<12}: {acc:.4f}")
    print(f"  {'F1-Score':<12}: {f1:.4f}")
    print(f"  {'AUC-ROC':<12}: {auc:.4f}")
    return {"model": model_name, "accuracy": acc, "f1": f1, "auc": auc}


# ─────────────────────────────────────────────────────────────
# MÔ HÌNH 1: RANDOM FOREST
# ─────────────────────────────────────────────────────────────
def train_random_forest(X_train, y_train, X_test, y_test, cfg) -> dict:
    print("\n" + "="*60)
    print("🌲 RANDOM FOREST")
    print("="*60)
    start = time.time()

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        n_jobs=cfg["n_jobs"],
        random_state=cfg["random_state"],
        verbose=0
    )

    # Cross-validation
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True,
                         random_state=cfg["random_state"])
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring='f1', n_jobs=cfg["n_jobs"])
    print(f"  CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_train, y_train)
    elapsed = time.time() - start

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"  ⏱️  Thời gian: {elapsed:.1f}s")
    metrics = quick_evaluate("RandomForest", y_test, y_pred, y_prob)
    metrics["train_time"] = elapsed
    metrics["model_obj"]  = model
    return metrics


# ─────────────────────────────────────────────────────────────
# MÔ HÌNH 2: XGBOOST
# ─────────────────────────────────────────────────────────────
def train_xgboost(X_train, y_train, X_test, y_test, cfg) -> dict:
    print("\n" + "="*60)
    print("🚀 XGBOOST")
    print("="*60)
    start = time.time()

    scale_pos = np.sum(y_train == 0) / np.sum(y_train == 1)

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=cfg["random_state"],
        n_jobs=cfg["n_jobs"],
        verbosity=0,
        early_stopping_rounds=30,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    elapsed = time.time() - start

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"  ⏱️  Thời gian: {elapsed:.1f}s | Best iter: {model.best_iteration}")
    metrics = quick_evaluate("XGBoost", y_test, y_pred, y_prob)
    metrics["train_time"] = elapsed
    metrics["model_obj"]  = model
    return metrics


# ─────────────────────────────────────────────────────────────
# MÔ HÌNH 3: LIGHTGBM
# ─────────────────────────────────────────────────────────────
def train_lightgbm(X_train, y_train, X_test, y_test, cfg) -> dict:
    print("\n" + "="*60)
    print("⚡ LIGHTGBM")
    print("="*60)
    start = time.time()

    scale_pos = np.sum(y_train == 0) / np.sum(y_train == 1)

    model = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=-1,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=cfg["random_state"],
        n_jobs=cfg["n_jobs"],
        verbose=-1,
    )
    callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False),
                 lgb.log_evaluation(period=-1)]
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=callbacks
    )
    elapsed = time.time() - start

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"  ⏱️  Thời gian: {elapsed:.1f}s")
    metrics = quick_evaluate("LightGBM", y_test, y_pred, y_prob)
    metrics["train_time"] = elapsed
    metrics["model_obj"]  = model
    return metrics


# ─────────────────────────────────────────────────────────────
# MÔ HÌNH 4: MLP (NEURAL NETWORK TRUYỀN THỐNG)
# ─────────────────────────────────────────────────────────────
def train_mlp(X_train, y_train, X_test, y_test, cfg) -> dict:
    print("\n" + "="*60)
    print("🧠 MLP NEURAL NETWORK")
    print("="*60)
    start = time.time()

    n_features = X_train.shape[1]

    inp = Input(shape=(n_features,))
    x = Dense(256, activation='relu')(inp)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    out = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=0),
        ModelCheckpoint(f"{cfg['model_dir']}/mlp_best.h5",
                        save_best_only=True, verbose=0)
    ]

    # Tính class weights
    neg, pos = np.bincount(y_train.astype(int))
    class_weight = {0: 1.0, 1: neg / pos}

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=100,
        batch_size=512,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0
    )
    elapsed = time.time() - start

    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # Vẽ learning curve
    _plot_learning_curve(history, "MLP", cfg["model_dir"])

    print(f"  ⏱️  Thời gian: {elapsed:.1f}s | Epochs: {len(history.history['loss'])}")
    metrics = quick_evaluate("MLP", y_test, y_pred, y_prob)
    metrics["train_time"] = elapsed
    metrics["model_obj"]  = model
    return metrics


# ─────────────────────────────────────────────────────────────
# MÔ HÌNH 5: LSTM (DEEP LEARNING CHO CHUỖI)
# ─────────────────────────────────────────────────────────────
def train_lstm(X_train, y_train, X_test, y_test, cfg) -> dict:
    print("\n" + "="*60)
    print("🔄 BIDIRECTIONAL LSTM")
    print("="*60)
    start = time.time()

    # Reshape: (samples, timesteps=1, features)
    n_features  = X_train.shape[1]
    Xtr = X_train.reshape(-1, 1, n_features)
    Xte = X_test.reshape(-1, 1, n_features)

    inp = Input(shape=(1, n_features))

    # Conv1D để trích xuất pattern cục bộ
    x = Conv1D(64, kernel_size=1, activation='relu', padding='same')(inp)
    x = BatchNormalization()(x)

    # Bidirectional LSTM
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(32))(x)
    x = Dropout(0.3)(x)

    # Fully connected
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    out = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=0),
        ModelCheckpoint(f"{cfg['model_dir']}/lstm_best.keras",
                        save_best_only=True, verbose=0)
    ]

    neg, pos = np.bincount(y_train.astype(int))
    class_weight = {0: 1.0, 1: neg / pos}

    history = model.fit(
        Xtr, y_train,
        validation_split=0.1,
        epochs=cfg["lstm_epochs"],
        batch_size=cfg["lstm_batch"],
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    elapsed = time.time() - start

    y_prob = model.predict(Xte, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    _plot_learning_curve(history, "LSTM", cfg["model_dir"])

    print(f"  ⏱️  Thời gian: {elapsed:.1f}s | Epochs: {len(history.history['loss'])}")
    metrics = quick_evaluate("LSTM", y_test, y_pred, y_prob)
    metrics["train_time"] = elapsed
    metrics["model_obj"]  = model
    return metrics


# ─────────────────────────────────────────────────────────────
# HELPER: VẼ LEARNING CURVE
# ─────────────────────────────────────────────────────────────
def _plot_learning_curve(history, model_name: str, model_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['loss'],     label='Train Loss', color='steelblue')
    ax1.plot(history.history['val_loss'], label='Val Loss',   color='tomato')
    ax1.set_title(f'{model_name} – Loss')
    ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(history.history['accuracy'],     label='Train Acc', color='steelblue')
    ax2.plot(history.history['val_accuracy'], label='Val Acc',   color='tomato')
    ax2.set_title(f'{model_name} – Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, f'{model_name.lower()}_learning_curve.png'), dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────
# SO SÁNH MÔ HÌNH & CHỌN TỐT NHẤT
# ─────────────────────────────────────────────────────────────
def compare_models(results: list, model_dir: str, metric: str = "f1"):
    print("\n" + "="*60)
    print("📊 SO SÁNH CÁC MÔ HÌNH")
    print("="*60)

    df = pd.DataFrame([{
        "Model":    r["model"],
        "Accuracy": r["accuracy"],
        "F1-Score": r["f1"],
        "AUC-ROC":  r["auc"],
        "Time (s)": r["train_time"],
    } for r in results])

    df = df.set_index("Model")
    print(df.to_string(float_format="{:.4f}".format))

    # Biểu đồ so sánh
    metrics_to_plot = ["Accuracy", "F1-Score", "AUC-ROC"]
    df[metrics_to_plot].plot(kind='bar', figsize=(12, 5), colormap='Set2', rot=15)
    plt.title('So sánh hiệu suất các mô hình', fontsize=13)
    plt.ylabel('Score')
    plt.ylim(0.8, 1.01)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, 'model_comparison.png'), dpi=150)
    plt.close()

    # Chọn mô hình tốt nhất
    col_map = {"f1": "F1-Score", "auc": "AUC-ROC", "accuracy": "Accuracy"}
    best_name = df[col_map[metric]].idxmax()
    print(f"\n🏆 Mô hình tốt nhất ({metric.upper()}): {best_name} = {df.loc[best_name, col_map[metric]]:.4f}")
    return best_name, df


# ─────────────────────────────────────────────────────────────
# LƯU MÔ HÌNH
# ─────────────────────────────────────────────────────────────
def save_models(results: list, best_name: str, model_dir: str):
    print("\n" + "="*60)
    print("💾 LƯU MÔ HÌNH")
    print("="*60)
    for r in results:
        name = r["model"]
        obj  = r["model_obj"]
        if name in ("MLP", "LSTM"):
            obj.save(f"{model_dir}/{name.lower()}_final.keras")
            print(f"  ✅ {name} → {model_dir}/{name.lower()}_final.keras")
        else:
            joblib.dump(obj, f"{model_dir}/{name.lower()}_final.pkl")
            print(f"  ✅ {name} → {model_dir}/{name.lower()}_final.pkl")

    # Đánh dấu mô hình tốt nhất
    best_result = next(r for r in results if r["model"] == best_name)
    joblib.dump({"name": best_name, "result": best_result},
                f"{model_dir}/best_model_info.pkl")
    print(f"\n🏆 Best model info saved → {model_dir}/best_model_info.pkl")


# ─────────────────────────────────────────────────────────────
# PIPELINE CHÍNH
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("🚀 PIPELINE HUẤN LUYỆN MÔ HÌNH BOTNET DETECTION")
    print("=" * 60)

    os.makedirs(CONFIG["model_dir"], exist_ok=True)

    # Tải dữ liệu
    data = load_processed_data(CONFIG["processed_dir"])
    X_train = data["X_train"]
    X_test  = data["X_test"]
    y_train = data["y_train"]
    y_test  = data["y_test"]

    results = []

    # Huấn luyện từng mô hình
    if CONFIG["train_rf"]:
        results.append(train_random_forest(X_train, y_train, X_test, y_test, CONFIG))

    if CONFIG["train_xgb"]:
        results.append(train_xgboost(X_train, y_train, X_test, y_test, CONFIG))

    if CONFIG["train_lgbm"]:
        results.append(train_lightgbm(X_train, y_train, X_test, y_test, CONFIG))

    if CONFIG["train_mlp"]:
        results.append(train_mlp(X_train, y_train, X_test, y_test, CONFIG))

    if CONFIG["train_lstm"]:
        results.append(train_lstm(X_train, y_train, X_test, y_test, CONFIG))

    if not results:
        print("[ERR] Không có mô hình nào được huấn luyện!")
        return

    # So sánh & chọn tốt nhất
    best_name, comparison_df = compare_models(results, CONFIG["model_dir"],
                                               CONFIG["best_metric"])

    # Lưu kết quả so sánh
    comparison_df.to_csv(f"{CONFIG['model_dir']}/comparison_results.csv")

    # Lưu tất cả mô hình
    save_models(results, best_name, CONFIG["model_dir"])

    print("\n🎉 Huấn luyện hoàn tất!")
    print(f"   → Kết quả lưu tại '{CONFIG['model_dir']}/'")
    print("   → Chạy file tiếp theo: python 3_evaluate_model.py")


if __name__ == "__main__":
    main()