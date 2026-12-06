
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, confusion_matrix

print("1. กำลังโหลดและแบ่งข้อมูล creditcard.csv (60% Train / 20% Val / 20% Test)...")
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"].values
amounts = df["Amount"].values

X_temp, X_test, y_temp, y_test, amt_temp, amt_test = train_test_split(
    X, y, amounts, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val, amt_train, amt_val = train_test_split(
    X_temp, y_temp, amt_temp, test_size=0.25, stratify=y_temp, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc = scaler.transform(X_val)
X_test_sc = scaler.transform(X_test)

# เทรน Autoencoder เฉพาะธุรกรรมปกติ (Class == 0)
X_train_normal = X_train_sc[y_train == 0]

def get_mse_scores(model, X_data):
    recon = model.predict(X_data)
    return np.mean((X_data - recon) ** 2, axis=1)

def calc_cost(y_true, y_pred, amt, fp_cost=175.0):
    fn_loss = amt[(y_true == 1) & (y_pred == 0)].sum()
    fp_count = np.sum((y_true == 0) & (y_pred == 1))
    return fn_loss + (fp_count * fp_cost)

def find_best_threshold(scores, y_true, amt, fp_cost=175.0):
    candidates = np.percentile(scores, np.linspace(90, 99.9, 200))
    best_th, min_cost = candidates[0], float("inf")
    for th in candidates:
        preds = (scores >= th).astype(int)
        cost = calc_cost(y_true, preds, amt, fp_cost)
        if cost < min_cost:
            min_cost = cost
            best_th = th
    return best_th

experiments = [
    {
        "name": "1. Baseline (SGD, Shallow, No Reg)",
        "params": dict(hidden_layer_sizes=(16,), solver="sgd", learning_rate_init=0.01, alpha=0.0, max_iter=30, batch_size=256, random_state=42),
        "tune_threshold": False
    },
    {
        "name": "2. Optimizer Tuning (Adam, lr=0.001)",
        "params": dict(hidden_layer_sizes=(16,), solver="adam", learning_rate_init=0.001, alpha=0.0, max_iter=30, batch_size=256, random_state=42),
        "tune_threshold": False
    },
    {
        "name": "3. Deep Bottleneck + L2 + EarlyStop",
        "params": dict(hidden_layer_sizes=(16, 8, 16), solver="adam", learning_rate_init=0.001, alpha=0.01, max_iter=50, batch_size=256, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, random_state=42),
        "tune_threshold": False
    },
    {
        "name": "4. Final Tuned (+Cost Threshold)",
        "params": dict(hidden_layer_sizes=(16, 8, 16), solver="adam", learning_rate_init=0.001, alpha=0.01, max_iter=50, batch_size=256, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, random_state=42),
        "tune_threshold": True
    }
]

results = []
models_trained = {}

for exp in experiments:
    print(f"กำลังรัน: {exp['name']} ...")
    if exp["name"].startswith("4."):
        model = models_trained["3. Deep Bottleneck + L2 + EarlyStop"]
    else:
        model = MLPRegressor(**exp["params"])
        model.fit(X_train_normal, X_train_normal)
        models_trained[exp["name"]] = model

    train_scores = get_mse_scores(model, X_train_normal)
    val_scores = get_mse_scores(model, X_val_sc)
    test_scores = get_mse_scores(model, X_test_sc)

    if exp["tune_threshold"]:
        th = find_best_threshold(val_scores, y_val, amt_val)
    else:
        # Default threshold ก่อนจูน (99th percentile ของข้อมูลปกติ)
        th = np.percentile(train_scores, 99.0)

    y_pred = (test_scores >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    val_pr_auc = average_precision_score(y_val, val_scores)
    prec = precision_score(y_test, y_pred, zero_division=0) * 100
    rec = recall_score(y_test, y_pred, zero_division=0) * 100
    f1 = f1_score(y_test, y_pred, zero_division=0) * 100
    total_cost = calc_cost(y_test, y_pred, amt_test)

    results.append({
        "Experiment": exp["name"],
        "Final_Train_Loss": round(model.loss_, 5),
        "Val_PR_AUC": round(val_pr_auc, 4),
        "Threshold": round(th, 4),
        "Precision(%)": round(prec, 2),
        "Recall(%)": round(rec, 2),
        "F1_Score(%)": round(f1, 2),
        "FP": int(fp),
        "FN": int(fn),
        "Total_Cost(EUR)": round(total_cost, 2)
    })

df_res = pd.DataFrame(results)
df_res.to_csv("tuning_results.csv", index=False, encoding="utf-8-sig")
print("\n=== สรุปผลก่อนและหลังจูน Autoencoder ===")
print(df_res.to_string(index=False))

# วาดกราฟเปรียบเทียบ Training Loss (SGD vs Adam)
plt.figure(figsize=(9, 5))
plt.plot(models_trained["1. Baseline (SGD, Shallow, No Reg)"].loss_curve_, label="Baseline: SGD (lr=0.01, No Reg)", linestyle="--", color="red")
plt.plot(models_trained["2. Optimizer Tuning (Adam, lr=0.001)"].loss_curve_, label="Exp 1: Adam (lr=0.001)", linestyle="-.", color="orange")
plt.plot(models_trained["3. Deep Bottleneck + L2 + EarlyStop"].loss_curve_, label="Tuned: Adam (lr=0.001) + Bottleneck (16-8-16) + L2 + EarlyStopping", linewidth=2.5, color="green")
plt.title("Autoencoder Training Loss Curve: Baseline (SGD) vs Tuned (Adam)")
plt.xlabel("Epochs")
plt.ylabel("Reconstruction Loss (MSE)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("loss_comparison.png", dpi=300)
print("\nบันทึกไฟล์สำเร็จ: 'tuning_results.csv' และรูปกราฟ 'loss_comparison.png'")
