"""
=============================================================
FILE 1: data_preprocessing.py
Mục đích: Xử lý dữ liệu thô (CSV từ CICFlowMeter/CTU-13/CICIDS)
          → làm sạch, chuẩn hóa, lưu ra file sẵn sàng cho training
=============================================================
Dataset được hỗ trợ:
  - CICIDS 2017/2018 (*.csv)
  - CTU-13 (*.csv)
  - UNSW-NB15 (*.csv)
  - Bất kỳ CSV nào có cột Label/label cuối
=============================================================
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from imblearn.over_sampling import SMOTE
import joblib

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# CẤU HÌNH – chỉnh theo dataset của bạn
# ─────────────────────────────────────────────────────────────
CONFIG = {
    # Đường dẫn tới file CSV (có thể dùng wildcard: "data/*.csv")
    "data_path": "data/*.csv",

    # Tên cột nhãn trong dataset
    "label_column": "Label",

    # Nhãn nào là BOTNET (các giá trị còn lại = Normal)
    # Ví dụ CICIDS: ['Bot'], CTU-13: ['Botnet'], UNSW: ['backdoor','shellcode']
    "botnet_labels": ["Bot", "Botnet", "botnet", "BOTNET", "1"],

    # Tỉ lệ test set
    "test_size": 0.2,

    # Số lượng features tốt nhất giữ lại (None = giữ tất cả)
    "top_k_features": 30,

    # Xử lý mất cân bằng bằng SMOTE
    "use_smote": True,

    # Thư mục lưu output
    "output_dir": "processed",

    # Gieo hạt ngẫu nhiên
    "random_state": 42,
}


# ─────────────────────────────────────────────────────────────
# BƯỚC 1: TẢI DỮ LIỆU
# ─────────────────────────────────────────────────────────────
def load_data(data_path: str) -> pd.DataFrame:
    """Tải một hoặc nhiều file CSV và gộp lại."""
    files = glob.glob(data_path)
    if not files:
        # Tạo dataset giả để demo nếu chưa có data thật
        print(f"[WARN] Không tìm thấy file tại '{data_path}'. Tạo dataset demo...")
        df = _generate_demo_dataset()
        return df

    dfs = []
    for f in files:
        print(f"  → Đang tải: {f}")
        try:
            chunk = pd.read_csv(f, low_memory=False)
            dfs.append(chunk)
        except Exception as e:
            print(f"  [ERR] Lỗi tải {f}: {e}")

    df = pd.concat(dfs, ignore_index=True)
    print(f"\n✅ Tải xong: {df.shape[0]:,} dòng × {df.shape[1]} cột")
    return df


def _generate_demo_dataset(n_samples: int = 10_000) -> pd.DataFrame:
    """Tạo dataset giả để chạy demo khi chưa có data thật."""
    np.random.seed(42)
    n_normal  = int(n_samples * 0.8)
    n_botnet  = n_samples - n_normal

    def make_flows(n, is_botnet):
        return pd.DataFrame({
            "Flow Duration":        np.random.exponential(5000 if is_botnet else 50000, n),
            "Total Fwd Packets":    np.random.poisson(10 if is_botnet else 50, n),
            "Total Bwd Packets":    np.random.poisson(8  if is_botnet else 40, n),
            "Total Length Fwd":     np.random.exponential(200  if is_botnet else 2000, n),
            "Total Length Bwd":     np.random.exponential(150  if is_botnet else 1800, n),
            "Fwd Packet Len Mean":  np.random.normal(50  if is_botnet else 400, 20, n),
            "Bwd Packet Len Mean":  np.random.normal(40  if is_botnet else 350, 20, n),
            "Flow Bytes/s":         np.random.exponential(500  if is_botnet else 5000, n),
            "Flow Packets/s":       np.random.exponential(5    if is_botnet else 50, n),
            "Flow IAT Mean":        np.random.exponential(1000 if is_botnet else 100, n),
            "Flow IAT Std":         np.random.exponential(500  if is_botnet else 50, n),
            "Fwd IAT Mean":         np.random.exponential(800  if is_botnet else 80, n),
            "Bwd IAT Mean":         np.random.exponential(900  if is_botnet else 90, n),
            "PSH Flag Count":       np.random.binomial(1, 0.8 if is_botnet else 0.3, n),
            "SYN Flag Count":       np.random.binomial(5, 0.6 if is_botnet else 0.1, n),
            "ACK Flag Count":       np.random.binomial(5, 0.7 if is_botnet else 0.5, n),
            "FIN Flag Count":       np.random.binomial(1, 0.3 if is_botnet else 0.7, n),
            "RST Flag Count":       np.random.binomial(1, 0.5 if is_botnet else 0.1, n),
            "Avg Packet Size":      np.random.normal(60  if is_botnet else 500, 30, n),
            "Subflow Fwd Pkts":     np.random.poisson(10 if is_botnet else 50, n),
            "Init Fwd Win Byts":    np.random.choice([8192, 16384, 65535], n),
            "Init Bwd Win Byts":    np.random.choice([8192, 16384, 65535], n),
            "Active Mean":          np.random.exponential(500  if is_botnet else 5000, n),
            "Idle Mean":            np.random.exponential(2000 if is_botnet else 500, n),
            "Destination Port":     np.random.choice([80, 443, 6667, 1080, 3128] if is_botnet
                                                     else [80, 443, 22, 25, 53], n),
            "Protocol":             np.random.choice([6, 17], n),
            "Label":                ["Botnet" if is_botnet else "Normal"] * n,
        })

    df = pd.concat([make_flows(n_normal, False), make_flows(n_botnet, True)],
                   ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Dataset demo: {df.shape[0]:,} dòng × {df.shape[1]} cột")
    return df


# ─────────────────────────────────────────────────────────────
# BƯỚC 2: KHÁM PHÁ DỮ LIỆU (EDA)
# ─────────────────────────────────────────────────────────────
def exploratory_analysis(df: pd.DataFrame, label_col: str, output_dir: str):
    """In thống kê cơ bản và vẽ biểu đồ phân phối nhãn."""
    print("\n" + "="*60)
    print("📊 KHÁM PHÁ DỮ LIỆU (EDA)")
    print("="*60)
    print(f"Kích thước: {df.shape[0]:,} dòng × {df.shape[1]} cột")
    print(f"\nPhân phối nhãn:\n{df[label_col].value_counts()}")
    print(f"\nKiểu dữ liệu:\n{df.dtypes.value_counts()}")
    print(f"\nGiá trị thiếu:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # Biểu đồ phân phối nhãn
    plt.figure(figsize=(8, 4))
    df[label_col].value_counts().plot(kind='bar', color=['steelblue', 'tomato'])
    plt.title('Phân phối nhãn trong dataset', fontsize=13)
    plt.xlabel('Nhãn')
    plt.ylabel('Số lượng')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'label_distribution.png'), dpi=150)
    plt.close()
    print(f"\n💾 Đã lưu biểu đồ → {output_dir}/label_distribution.png")


# ─────────────────────────────────────────────────────────────
# BƯỚC 3: LÀM SẠCH DỮ LIỆU
# ─────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Làm sạch: xóa cột không cần, xử lý inf/nan, loại outlier."""
    print("\n" + "="*60)
    print("🧹 LÀM SẠCH DỮ LIỆU")
    print("="*60)

    original_shape = df.shape

    # Xóa cột hoàn toàn trùng lặp
    df = df.loc[:, ~df.columns.duplicated()]

    # Xóa cột không phải số (ngoại trừ label)
    non_numeric = [c for c in df.columns
                   if c != label_col and df[c].dtype == 'object']
    print(f"  Xóa {len(non_numeric)} cột phi số: {non_numeric}")
    df = df.drop(columns=non_numeric)

    # Thay inf bằng NaN rồi xóa
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    print(f"  Xóa {before - len(df):,} dòng chứa NaN/Inf")

    # Xóa dòng trùng lặp hoàn toàn
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"  Xóa {before - len(df):,} dòng trùng lặp")

    # Xóa cột phương sai = 0 (không có thông tin)
    feature_cols = [c for c in df.columns if c != label_col]
    zero_var = [c for c in feature_cols if df[c].var() == 0]
    df = df.drop(columns=zero_var)
    print(f"  Xóa {len(zero_var)} cột phương sai 0: {zero_var}")

    print(f"\n  Trước: {original_shape} → Sau: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────
# BƯỚC 4: MÃ HÓA NHÃN
# ─────────────────────────────────────────────────────────────
def encode_labels(df: pd.DataFrame, label_col: str,
                  botnet_labels: list) -> tuple[pd.DataFrame, dict]:
    """Chuyển nhãn thành nhị phân: 1=Botnet, 0=Normal."""
    print("\n" + "="*60)
    print("🏷️  MÃ HÓA NHÃN")
    print("="*60)

    # Map mọi nhãn botnet → 1, còn lại → 0
    df['binary_label'] = df[label_col].apply(
        lambda x: 1 if str(x).strip() in botnet_labels else 0
    )
    df = df.drop(columns=[label_col])

    mapping = {0: "Normal", 1: "Botnet"}
    counts  = df['binary_label'].value_counts()
    print(f"  Normal  (0): {counts.get(0, 0):,}")
    print(f"  Botnet  (1): {counts.get(1, 0):,}")
    ratio = counts.get(1, 0) / len(df) * 100
    print(f"  Tỉ lệ Botnet: {ratio:.1f}%")
    return df, mapping


# ─────────────────────────────────────────────────────────────
# BƯỚC 5: CHỌN ĐẶC TRƯNG
# ─────────────────────────────────────────────────────────────
def select_features(X: pd.DataFrame, y: pd.Series,
                    top_k: int, output_dir: str) -> tuple[pd.DataFrame, list]:
    """Chọn top-K đặc trưng bằng Mutual Information."""
    print("\n" + "="*60)
    print("🔍 CHỌN ĐẶC TRƯNG")
    print("="*60)

    if top_k is None or top_k >= X.shape[1]:
        print(f"  Giữ tất cả {X.shape[1]} features")
        return X, list(X.columns)

    selector = SelectKBest(score_func=mutual_info_classif, k=top_k)
    selector.fit(X, y)
    selected_cols = X.columns[selector.get_support()].tolist()

    # Biểu đồ tầm quan trọng
    scores = pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    scores.head(30).plot(kind='bar', color='steelblue')
    plt.title('Top 30 Features theo Mutual Information', fontsize=13)
    plt.xlabel('Feature')
    plt.ylabel('MI Score')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=150)
    plt.close()

    print(f"  Đã chọn {len(selected_cols)}/{X.shape[1]} features")
    print(f"  Top 10: {selected_cols[:10]}")
    return X[selected_cols], selected_cols


# ─────────────────────────────────────────────────────────────
# BƯỚC 6: CHUẨN HÓA
# ─────────────────────────────────────────────────────────────
def scale_features(X_train: np.ndarray,
                   X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Chuẩn hóa bằng StandardScaler (fit trên train, transform cả 2)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("\n✅ Chuẩn hóa xong (StandardScaler)")
    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────────────────────
# BƯỚC 7: XỬ LÝ MẤT CÂN BẰNG (SMOTE)
# ─────────────────────────────────────────────────────────────
def apply_smote(X_train: np.ndarray, y_train: pd.Series,
                random_state: int) -> tuple[np.ndarray, np.ndarray]:
    """Cân bằng dữ liệu bằng SMOTE (chỉ áp dụng trên tập train)."""
    print("\n" + "="*60)
    print("⚖️  XỬ LÝ MẤT CÂN BẰNG (SMOTE)")
    print("="*60)
    print(f"  Trước: {np.bincount(y_train)}")
    sm = SMOTE(random_state=random_state, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"  Sau  : {np.bincount(y_res)}")
    return X_res, y_res


# ─────────────────────────────────────────────────────────────
# BƯỚC 8: VẼ CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────
def plot_correlation(X: pd.DataFrame, output_dir: str, top_n: int = 20):
    """Vẽ heatmap tương quan giữa các features."""
    cols = X.columns[:top_n].tolist()
    corr = X[cols].corr()
    plt.figure(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap='coolwarm',
                vmin=-1, vmax=1, linewidths=0.3)
    plt.title(f'Correlation Matrix (top {top_n} features)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=150)
    plt.close()
    print(f"💾 Đã lưu heatmap → {output_dir}/correlation_heatmap.png")


# ─────────────────────────────────────────────────────────────
# PIPELINE CHÍNH
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("🚀 PIPELINE TIỀN XỬ LÝ DỮ LIỆU BOTNET DETECTION")
    print("=" * 60)

    # Tạo thư mục output
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # 1. Tải dữ liệu
    df = load_data(CONFIG["data_path"])

    # 2. EDA
    exploratory_analysis(df, CONFIG["label_column"], CONFIG["output_dir"])

    # 3. Làm sạch
    df = clean_data(df, CONFIG["label_column"])

    # 4. Mã hóa nhãn
    df, label_mapping = encode_labels(df, CONFIG["label_column"],
                                      CONFIG["botnet_labels"])

    # 5. Tách X, y
    X = df.drop(columns=["binary_label"])
    y = df["binary_label"]

    # 6. Vẽ correlation heatmap
    plot_correlation(X, CONFIG["output_dir"])

    # 7. Chọn features
    X, selected_features = select_features(
        X, y, CONFIG["top_k_features"], CONFIG["output_dir"]
    )

    # 8. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=y
    )
    print(f"\nTrain: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

    # 9. Chuẩn hóa
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # 10. SMOTE
    if CONFIG["use_smote"]:
        X_train_scaled, y_train = apply_smote(
            X_train_scaled, y_train.values, CONFIG["random_state"]
        )

    # 11. Lưu dữ liệu đã xử lý
    print("\n" + "="*60)
    print("💾 LƯU KẾT QUẢ")
    print("="*60)

    out = CONFIG["output_dir"]
    np.save(f"{out}/X_train.npy", X_train_scaled)
    np.save(f"{out}/X_test.npy",  X_test_scaled)
    np.save(f"{out}/y_train.npy", np.array(y_train))
    np.save(f"{out}/y_test.npy",  y_test.values)
    joblib.dump(scaler,            f"{out}/scaler.pkl")
    joblib.dump(selected_features, f"{out}/selected_features.pkl")
    joblib.dump(label_mapping,     f"{out}/label_mapping.pkl")

    # Lưu thông tin metadata
    meta = {
        "n_features": len(selected_features),
        "n_train":    len(X_train_scaled),
        "n_test":     len(X_test_scaled),
        "features":   selected_features,
    }
    joblib.dump(meta, f"{out}/metadata.pkl")

    print(f"  ✅ X_train : {X_train_scaled.shape}")
    print(f"  ✅ X_test  : {X_test_scaled.shape}")
    print(f"  ✅ y_train : {np.bincount(np.array(y_train).astype(int))}")
    print(f"  ✅ y_test  : {np.bincount(y_test.values.astype(int))}")
    print(f"\n🎉 Tiền xử lý hoàn tất! Dữ liệu đã lưu vào '{out}/'")
    print("   → Chạy file tiếp theo: python 2_train_model.py")


if __name__ == "__main__":
    main()