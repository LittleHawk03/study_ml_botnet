"""
=============================================================
FILE 3: evaluate_model.py
Mục đích: Đánh giá toàn diện mô hình đã huấn luyện
  - Confusion Matrix
  - Classification Report chi tiết
  - ROC Curve, Precision-Recall Curve
  - Phân tích ngưỡng (Threshold Analysis)
  - Feature Importance
  - SHAP Explanation (nếu có)
  - Báo cáo PDF/HTML tổng hợp
=============================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
    balanced_accuracy_score,
)

import tensorflow as tf

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "processed_dir": "processed",
    "model_dir":     "models",
    "report_dir":    "reports",

    # Mô hình muốn đánh giá ('all' hoặc tên cụ thể: 'XGBoost', 'RandomForest', ...)
    "evaluate":      "all",

    # Ngưỡng phân loại mặc định
    "default_threshold": 0.5,

    # Có dùng SHAP không (cần pip install shap)
    "use_shap":      True,
}

COLORS = {
    "RandomForest": "#2196F3",
    "XGBoost":      "#FF9800",
    "LightGBM":     "#4CAF50",
    "MLP":          "#9C27B0",
    "LSTM":         "#F44336",
}

plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})


# ─────────────────────────────────────────────────────────────
# TẢI DỮ LIỆU & MÔ HÌNH
# ─────────────────────────────────────────────────────────────
def load_all(cfg: dict) -> tuple:
    print("=" * 60)
    print("📂 TẢI DỮ LIỆU & MÔ HÌNH")
    print("=" * 60)

    X_test  = np.load(f"{cfg['processed_dir']}/X_test.npy")
    y_test  = np.load(f"{cfg['processed_dir']}/y_test.npy")
    meta    = joblib.load(f"{cfg['processed_dir']}/metadata.pkl")

    print(f"  X_test  : {X_test.shape}")
    print(f"  y_test  : Normal={np.sum(y_test==0):,} | Botnet={np.sum(y_test==1):,}")

    # Tải tất cả mô hình có trong model_dir
    models = {}
    model_files = {
        "RandomForest": f"{cfg['model_dir']}/randomforest_final.pkl",
        "XGBoost":      f"{cfg['model_dir']}/xgboost_final.pkl",
        "LightGBM":     f"{cfg['model_dir']}/lightgbm_final.pkl",
        "MLP":          f"{cfg['model_dir']}/mlp_final.keras",
        "LSTM":         f"{cfg['model_dir']}/lstm_final.keras",
    }

    for name, path in model_files.items():
        if not os.path.exists(path):
            continue
        if cfg["evaluate"] != "all" and name != cfg["evaluate"]:
            continue
        try:
            if path.endswith('.pkl'):
                models[name] = joblib.load(path)
            else:
                models[name] = tf.keras.models.load_model(path)
            print(f"  ✅ Tải: {name}")
        except Exception as e:
            print(f"  ❌ Lỗi tải {name}: {e}")

    return X_test, y_test, meta, models


# ─────────────────────────────────────────────────────────────
# DỰ ĐOÁN
# ─────────────────────────────────────────────────────────────
def get_predictions(model, model_name: str,
                    X_test: np.ndarray, threshold: float = 0.5) -> tuple:
    """Trả về (y_pred, y_prob)."""
    if model_name in ("MLP", "LSTM"):
        if model_name == "LSTM":
            X_input = X_test.reshape(-1, 1, X_test.shape[1])
        else:
            X_input = X_test
        y_prob = model.predict(X_input, verbose=0).ravel()
    else:
        y_prob = model.predict_proba(X_test)[:, 1]

    y_pred = (y_prob >= threshold).astype(int)
    return y_pred, y_prob


# ─────────────────────────────────────────────────────────────
# 1. CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name: str,
                          report_dir: str) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Absolute values
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Normal', 'Botnet'],
                yticklabels=['Normal', 'Botnet'])
    axes[0].set_title(f'{model_name} – Confusion Matrix (Số lượng)')
    axes[0].set_ylabel('Thực tế')
    axes[0].set_xlabel('Dự đoán')

    # Percentage
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues', ax=axes[1],
                xticklabels=['Normal', 'Botnet'],
                yticklabels=['Normal', 'Botnet'])
    axes[1].set_title(f'{model_name} – Confusion Matrix (%)')
    axes[1].set_ylabel('Thực tế')
    axes[1].set_xlabel('Dự đoán')

    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, f'{model_name}_confusion_matrix.png'))
    plt.close()

    print(f"\n  Confusion Matrix [{model_name}]:")
    print(f"    True Negative  (TN): {tn:,}  | False Positive (FP): {fp:,}")
    print(f"    False Negative (FN): {fn:,}  | True Positive  (TP): {tp:,}")
    return cm


# ─────────────────────────────────────────────────────────────
# 2. CLASSIFICATION REPORT CHI TIẾT
# ─────────────────────────────────────────────────────────────
def detailed_classification_report(y_true, y_pred, y_prob, model_name: str) -> dict:
    print(f"\n  Classification Report [{model_name}]:")
    print("  " + "-"*50)
    report_str = classification_report(y_true, y_pred,
                                       target_names=['Normal', 'Botnet'])
    for line in report_str.split('\n'):
        print(f"  {line}")

    # Tính thêm các metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        "model":             model_name,
        "accuracy":          (tp + tn) / len(y_true),
        "precision":         tp / (tp + fp) if (tp + fp) > 0 else 0,
        "recall":            tp / (tp + fn) if (tp + fn) > 0 else 0,
        "f1":                f1_score(y_true, y_pred),
        "auc_roc":           roc_auc_score(y_true, y_prob),
        "avg_precision":     average_precision_score(y_true, y_prob),
        "mcc":               matthews_corrcoef(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
        "specificity":         tn / (tn + fp) if (tn + fp) > 0 else 0,
    }
    print(f"\n  Matthews Corr. Coef: {metrics['mcc']:.4f}")
    print(f"  Balanced Accuracy  : {metrics['balanced_accuracy']:.4f}")
    print(f"  False Positive Rate: {metrics['false_positive_rate']:.4f}")
    print(f"  False Negative Rate: {metrics['false_negative_rate']:.4f}")
    return metrics


# ─────────────────────────────────────────────────────────────
# 3. ROC CURVE (tất cả mô hình trên 1 biểu đồ)
# ─────────────────────────────────────────────────────────────
def plot_roc_curves(all_probs: dict, y_true: np.ndarray, report_dir: str):
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.50)')

    for name, y_prob in all_probs.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        color = COLORS.get(name, 'gray')
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f'{name} (AUC = {auc_val:.4f})')

    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)')
    ax.set_title('ROC Curve – So sánh tất cả mô hình')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, 'roc_curves_all.png'))
    plt.close()
    print(f"\n💾 ROC curves → {report_dir}/roc_curves_all.png")


# ─────────────────────────────────────────────────────────────
# 4. PRECISION-RECALL CURVE
# ─────────────────────────────────────────────────────────────
def plot_pr_curves(all_probs: dict, y_true: np.ndarray, report_dir: str):
    fig, ax = plt.subplots(figsize=(9, 7))
    baseline = np.sum(y_true) / len(y_true)
    ax.axhline(y=baseline, color='gray', linestyle='--', linewidth=1,
               label=f'Baseline (P = {baseline:.2f})')

    for name, y_prob in all_probs.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        color = COLORS.get(name, 'gray')
        ax.plot(recall, precision, color=color, linewidth=2.5,
                label=f'{name} (AP = {ap:.4f})')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve – So sánh tất cả mô hình')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, 'pr_curves_all.png'))
    plt.close()
    print(f"💾 PR curves → {report_dir}/pr_curves_all.png")


# ─────────────────────────────────────────────────────────────
# 5. PHÂN TÍCH NGƯỠNG (THRESHOLD ANALYSIS)
# ─────────────────────────────────────────────────────────────
def plot_threshold_analysis(y_true: np.ndarray, y_prob: np.ndarray,
                             model_name: str, report_dir: str) -> float:
    """Tìm ngưỡng tối ưu theo F1-Score và vẽ biểu đồ."""
    thresholds = np.arange(0.01, 1.0, 0.01)
    metrics_list = []
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_t,
                                           labels=[0, 1]).ravel()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        fpr  = fp / (fp + tn + 1e-9)
        metrics_list.append({"threshold": t, "precision": prec,
                              "recall": rec, "f1": f1, "fpr": fpr})

    df_t = pd.DataFrame(metrics_list)
    best_idx = df_t['f1'].idxmax()
    best_t   = df_t.loc[best_idx, 'threshold']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    ax1.plot(df_t['threshold'], df_t['precision'], label='Precision', color='steelblue')
    ax1.plot(df_t['threshold'], df_t['recall'],    label='Recall',    color='tomato')
    ax1.plot(df_t['threshold'], df_t['f1'],        label='F1-Score',  color='green', linewidth=2)
    ax1.axvline(x=best_t, color='purple', linestyle='--', linewidth=1.5,
                label=f'Optimal Threshold = {best_t:.2f}')
    ax1.set_title(f'{model_name} – Threshold vs Metrics')
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Score')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(df_t['threshold'], df_t['fpr'], color='orange', linewidth=2,
             label='False Positive Rate')
    ax2.axvline(x=best_t, color='purple', linestyle='--', linewidth=1.5,
                label=f'Optimal = {best_t:.2f}')
    ax2.set_title(f'{model_name} – Threshold vs False Positive Rate')
    ax2.set_xlabel('Threshold')
    ax2.set_ylabel('FPR')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, f'{model_name}_threshold_analysis.png'))
    plt.close()

    print(f"\n  Ngưỡng tối ưu (F1): {best_t:.2f}")
    print(f"  F1 tại ngưỡng tối ưu: {df_t.loc[best_idx, 'f1']:.4f}")
    return best_t


# ─────────────────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────
def plot_feature_importance(model, model_name: str,
                             feature_names: list, report_dir: str):
    """Vẽ feature importance (chỉ áp dụng cho tree-based models)."""
    if model_name not in ("RandomForest", "XGBoost", "LightGBM"):
        return

    try:
        importance = model.feature_importances_
        df_imp = pd.DataFrame({
            'feature':    feature_names[:len(importance)],
            'importance': importance
        }).sort_values('importance', ascending=False).head(20)

        plt.figure(figsize=(10, 7))
        sns.barplot(data=df_imp, y='feature', x='importance',
                    palette='viridis_r', orient='h')
        plt.title(f'{model_name} – Top 20 Feature Importance', fontsize=13)
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, f'{model_name}_feature_importance.png'))
        plt.close()
        print(f"💾 Feature importance → {report_dir}/{model_name}_feature_importance.png")
    except Exception as e:
        print(f"  [WARN] Không thể vẽ feature importance: {e}")


# ─────────────────────────────────────────────────────────────
# 7. SHAP EXPLANATION
# ─────────────────────────────────────────────────────────────
def plot_shap_explanation(model, model_name: str,
                           X_sample: np.ndarray, feature_names: list,
                           report_dir: str):
    """Giải thích mô hình bằng SHAP values."""
    if model_name not in ("RandomForest", "XGBoost", "LightGBM"):
        return
    try:
        import shap
        print(f"\n  Đang tính SHAP values cho {model_name}...")

        # Lấy mẫu nhỏ để tính nhanh
        sample_size = min(500, len(X_sample))
        idx = np.random.choice(len(X_sample), sample_size, replace=False)
        X_s = X_sample[idx]

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_s)

        # Nếu là list (multi-class), lấy class Botnet
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        plt.sca(axes[0])
        shap.summary_plot(shap_values, X_s,
                           feature_names=feature_names[:X_s.shape[1]],
                           plot_type='bar', show=False, max_display=15)
        axes[0].set_title(f'{model_name} – SHAP Bar')

        plt.sca(axes[1])
        shap.summary_plot(shap_values, X_s,
                           feature_names=feature_names[:X_s.shape[1]],
                           show=False, max_display=15)
        axes[1].set_title(f'{model_name} – SHAP Summary')

        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, f'{model_name}_shap.png'), dpi=150)
        plt.close()
        print(f"💾 SHAP plot → {report_dir}/{model_name}_shap.png")
    except ImportError:
        print("  [WARN] SHAP chưa được cài. Chạy: pip install shap")
    except Exception as e:
        print(f"  [WARN] Lỗi SHAP: {e}")


# ─────────────────────────────────────────────────────────────
# 8. PHÂN PHỐI XÁC SUẤT DỰ ĐOÁN
# ─────────────────────────────────────────────────────────────
def plot_score_distribution(y_true: np.ndarray, y_prob: np.ndarray,
                              model_name: str, report_dir: str):
    """Vẽ histogram phân phối xác suất dự đoán theo từng lớp."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(y_prob[y_true == 0], bins=50, alpha=0.6,
            color='steelblue', label='Normal (True)')
    ax.hist(y_prob[y_true == 1], bins=50, alpha=0.6,
            color='tomato',    label='Botnet (True)')
    ax.axvline(x=0.5, color='black', linestyle='--', linewidth=1.5, label='Threshold=0.5')
    ax.set_xlabel('Prediction Probability (Botnet)')
    ax.set_ylabel('Count')
    ax.set_title(f'{model_name} – Score Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, f'{model_name}_score_distribution.png'))
    plt.close()


# ─────────────────────────────────────────────────────────────
# 9. RADAR CHART SO SÁNH
# ─────────────────────────────────────────────────────────────
def plot_radar_chart(all_metrics: list, report_dir: str):
    """Vẽ radar chart so sánh tổng hợp các metrics."""
    categories = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC', 'Specificity']
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # đóng vòng

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for m in all_metrics:
        values = [
            m['accuracy'], m['precision'], m['recall'],
            m['f1'], m['auc_roc'], m['specificity']
        ]
        values += values[:1]
        color = COLORS.get(m['model'], 'gray')
        ax.plot(angles, values, 'o-', linewidth=2, color=color, label=m['model'])
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_ylim(0.7, 1.0)
    ax.set_title('Radar Chart – So sánh tổng hợp', y=1.08, fontsize=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1))
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, 'radar_chart_comparison.png'), dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"💾 Radar chart → {report_dir}/radar_chart_comparison.png")


# ─────────────────────────────────────────────────────────────
# 10. BÁO CÁO TỔNG HỢP HTML
# ─────────────────────────────────────────────────────────────
def generate_html_report(all_metrics: list, report_dir: str):
    """Tạo báo cáo HTML tổng hợp."""
    df = pd.DataFrame(all_metrics)
    cols_display = ['model', 'accuracy', 'precision', 'recall', 'f1',
                    'auc_roc', 'mcc', 'balanced_accuracy',
                    'false_positive_rate', 'false_negative_rate']
    df_display = df[cols_display].copy()
    df_display.columns = ['Mô hình', 'Accuracy', 'Precision', 'Recall', 'F1-Score',
                           'AUC-ROC', 'MCC', 'Balanced Acc',
                           'False Positive Rate', 'False Negative Rate']

    # Format số
    numeric_cols = df_display.columns[1:]
    df_display[numeric_cols] = df_display[numeric_cols].applymap(lambda x: f"{x:.4f}")

    table_html = df_display.to_html(index=False, classes='metrics-table', border=0)

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <title>Botnet Detection – Evaluation Report</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; margin: 40px; background: #f5f7fa; color: #333; }}
    h1   {{ color: #1a237e; border-bottom: 3px solid #1a237e; padding-bottom: 10px; }}
    h2   {{ color: #283593; margin-top: 40px; }}
    .metrics-table {{ border-collapse: collapse; width: 100%; background: white;
                      box-shadow: 0 2px 8px rgba(0,0,0,0.1); border-radius: 8px; overflow: hidden; }}
    .metrics-table th {{ background: #1a237e; color: white; padding: 12px 16px; text-align: left; }}
    .metrics-table td {{ padding: 10px 16px; border-bottom: 1px solid #e8eaf6; }}
    .metrics-table tr:hover td {{ background: #e8eaf6; }}
    .img-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-top: 20px; }}
    .img-card {{ background: white; border-radius: 8px; padding: 15px;
                 box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
    .img-card img {{ width: 100%; border-radius: 4px; }}
    .img-card p   {{ text-align: center; color: #555; margin: 8px 0 0; font-size: 13px; }}
    .badge {{ display: inline-block; background: #1a237e; color: white;
              padding: 3px 10px; border-radius: 12px; font-size: 12px; margin-left: 8px; }}
    .summary-box {{ background: white; border-left: 4px solid #1a237e;
                    padding: 15px 20px; border-radius: 4px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.07); margin-bottom: 20px; }}
  </style>
</head>
<body>
  <h1>🔍 Botnet Traffic Detection – Báo cáo đánh giá mô hình</h1>

  <div class="summary-box">
    <strong>Số mô hình được đánh giá:</strong> {len(all_metrics)}
    &nbsp;|&nbsp;
    <strong>Mô hình tốt nhất (F1):</strong>
    <span class="badge">{max(all_metrics, key=lambda x: x['f1'])['model']}</span>
    &nbsp;|&nbsp;
    <strong>F1-Score cao nhất:</strong> {max(m['f1'] for m in all_metrics):.4f}
  </div>

  <h2>📊 Bảng kết quả tổng hợp</h2>
  {table_html}

  <h2>📈 Biểu đồ phân tích</h2>
  <div class="img-grid">
    <div class="img-card">
      <img src="roc_curves_all.png" alt="ROC Curves">
      <p>ROC Curves – Tất cả mô hình</p>
    </div>
    <div class="img-card">
      <img src="pr_curves_all.png" alt="PR Curves">
      <p>Precision-Recall Curves</p>
    </div>
    <div class="img-card">
      <img src="radar_chart_comparison.png" alt="Radar Chart">
      <p>Radar Chart – So sánh tổng hợp</p>
    </div>
  </div>

  {''.join(f'''
  <h2>🔬 Chi tiết: {m["model"]}</h2>
  <div class="img-grid">
    <div class="img-card">
      <img src="{m["model"]}_confusion_matrix.png" alt="CM">
      <p>Confusion Matrix</p>
    </div>
    <div class="img-card">
      <img src="{m["model"]}_threshold_analysis.png" alt="Threshold">
      <p>Threshold Analysis</p>
    </div>
    <div class="img-card">
      <img src="{m["model"]}_score_distribution.png" alt="Score Dist">
      <p>Score Distribution</p>
    </div>
  </div>
  ''' for m in all_metrics)}

  <p style="margin-top:50px; color:#999; font-size:12px;">
    Báo cáo tự động sinh bởi evaluate_model.py | Botnet Detection System
  </p>
</body>
</html>"""

    path = os.path.join(report_dir, 'evaluation_report.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n📄 Báo cáo HTML → {path}")


# ─────────────────────────────────────────────────────────────
# 11. LƯU BẢNG METRICS RA CSV
# ─────────────────────────────────────────────────────────────
def save_metrics_csv(all_metrics: list, report_dir: str):
    df = pd.DataFrame(all_metrics).drop(columns=['model_obj'], errors='ignore')
    path = os.path.join(report_dir, 'all_metrics.csv')
    df.to_csv(path, index=False, float_format='%.6f')
    print(f"💾 Metrics CSV → {path}")


# ─────────────────────────────────────────────────────────────
# PIPELINE CHÍNH
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("🚀 PIPELINE ĐÁNH GIÁ MÔ HÌNH BOTNET DETECTION")
    print("=" * 60)

    os.makedirs(CONFIG["report_dir"], exist_ok=True)

    # Tải dữ liệu & mô hình
    X_test, y_test, meta, models = load_all(CONFIG)

    if not models:
        print("\n[ERR] Không tìm thấy mô hình nào. Chạy file 2_train_model.py trước!")
        return

    feature_names = meta.get("features", [f"f{i}" for i in range(X_test.shape[1])])

    all_probs   = {}
    all_metrics = []

    for model_name, model in models.items():
        print("\n" + "=" * 60)
        print(f"🔍 ĐÁNH GIÁ: {model_name}")
        print("=" * 60)

        # Dự đoán
        y_pred, y_prob = get_predictions(
            model, model_name, X_test, CONFIG["default_threshold"]
        )
        all_probs[model_name] = y_prob

        # 1. Confusion matrix
        plot_confusion_matrix(y_test, y_pred, model_name, CONFIG["report_dir"])

        # 2. Classification report
        metrics = detailed_classification_report(y_test, y_pred, y_prob, model_name)
        all_metrics.append(metrics)

        # 3. Phân tích ngưỡng
        optimal_t = plot_threshold_analysis(
            y_test, y_prob, model_name, CONFIG["report_dir"]
        )

        # 4. Phân phối điểm số
        plot_score_distribution(y_test, y_prob, model_name, CONFIG["report_dir"])

        # 5. Feature importance (tree-based)
        plot_feature_importance(model, model_name, feature_names, CONFIG["report_dir"])

        # 6. SHAP
        if CONFIG["use_shap"]:
            plot_shap_explanation(model, model_name, X_test,
                                   feature_names, CONFIG["report_dir"])

        # Lưu metrics với ngưỡng tối ưu
        y_pred_opt, y_prob_opt = get_predictions(model, model_name, X_test, optimal_t)
        metrics_opt = detailed_classification_report(
            y_test, y_pred_opt, y_prob_opt, f"{model_name} (threshold={optimal_t:.2f})"
        )
        print(f"\n  → Cải thiện khi dùng ngưỡng tối ưu ({optimal_t:.2f}):")
        print(f"     F1: {metrics['f1']:.4f} → {metrics_opt['f1']:.4f}")

    # So sánh tất cả mô hình
    print("\n" + "="*60)
    print("📊 SO SÁNH TỔNG HỢP")
    print("="*60)

    # ROC curves
    plot_roc_curves(all_probs, y_test, CONFIG["report_dir"])

    # PR curves
    plot_pr_curves(all_probs, y_test, CONFIG["report_dir"])

    # Radar chart
    plot_radar_chart(all_metrics, CONFIG["report_dir"])

    # Bảng tổng kết
    df_summary = pd.DataFrame(all_metrics)
    print("\n  Bảng tóm tắt:")
    print("  " + "-"*75)
    cols = ['model', 'accuracy', 'precision', 'recall', 'f1', 'auc_roc', 'mcc']
    print(df_summary[cols].to_string(index=False, float_format='{:.4f}'.format))

    # Mô hình tốt nhất
    best = df_summary.loc[df_summary['f1'].idxmax()]
    print(f"\n🏆 Mô hình tốt nhất: {best['model']}")
    print(f"   F1-Score: {best['f1']:.4f} | AUC-ROC: {best['auc_roc']:.4f} | MCC: {best['mcc']:.4f}")

    # Lưu kết quả
    save_metrics_csv(all_metrics, CONFIG["report_dir"])
    generate_html_report(all_metrics, CONFIG["report_dir"])

    print(f"\n🎉 Đánh giá hoàn tất! Xem báo cáo tại '{CONFIG['report_dir']}/'")
    print(f"   → Mở file: {CONFIG['report_dir']}/evaluation_report.html")


if __name__ == "__main__":
    main()