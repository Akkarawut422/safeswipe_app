import io
import os
import uuid
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, confusion_matrix
from models import build_models


FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
MODEL_ORDER = ["Autoencoder", "Logistic Regression", "Random Forest", "Isolation Forest"]


class SafeSwipeEngine:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.dataset_name = ""
        self.is_synthetic = True

        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None
        self.df_test = None
        self.amount_val = None
        self.counts = {
            "train": {"rows": 0, "fraud": 0},
            "val": {"rows": 0, "fraud": 0},
            "test": {"rows": 0, "fraud": 0},
        }

        self.val_scores_cache = {}
        self.val_normal_scores = {}
        self.sessions = {}

        self.metadata = {
            "Autoencoder": {
                "name": "Autoencoder",
                "type": "Unsupervised",
                "ready": False,
                "val_pr_auc": None,
                "default_threshold": 0.5,
                "score_min": 0.0,
                "score_max": 5.0,
            },
            "Logistic Regression": {
                "name": "Logistic Regression",
                "type": "Supervised",
                "ready": False,
                "val_pr_auc": None,
                "default_threshold": 0.5,
                "score_min": 0.0,
                "score_max": 1.0,
            },
            "Random Forest": {
                "name": "Random Forest",
                "type": "Supervised",
                "ready": False,
                "val_pr_auc": None,
                "default_threshold": 0.5,
                "score_min": 0.0,
                "score_max": 1.0,
            },
            "Isolation Forest": {
                "name": "Isolation Forest",
                "type": "Unsupervised",
                "ready": False,
                "val_pr_auc": None,
                "default_threshold": 0.5,
                "score_min": 0.0,
                "score_max": 1.0,
            },
        }

    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        work = df.copy()
        for col in FEATURE_COLS:
            if col not in work.columns:
                work[col] = 0.0
        work = work[FEATURE_COLS].fillna(0.0)
        work["Amount"] = np.log1p(np.maximum(0.0, work["Amount"].values))
        return work.values.astype(np.float64)

    def _get_scores(self, name: str, X_scaled: np.ndarray) -> np.ndarray:
        model = self.models[name]
        for method_name in ("score", "predict_score", "predict_scores", "anomaly_score"):
            if hasattr(model, method_name):
                return np.asarray(getattr(model, method_name)(X_scaled), dtype=np.float64).ravel()

        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(X_scaled)[:, 1], dtype=np.float64)

        inner = getattr(model, "model", None) or getattr(model, "clf", None) or getattr(model, "estimator", None)
        if inner is not None:
            if hasattr(inner, "predict_proba"):
                return np.asarray(inner.predict_proba(X_scaled)[:, 1], dtype=np.float64)
            if hasattr(inner, "decision_function"):
                raw = -inner.decision_function(X_scaled)
                return 1.0 / (1.0 + np.exp(-raw))

        if name == "Isolation Forest" and hasattr(model, "decision_function"):
            raw = -model.decision_function(X_scaled)
            return 1.0 / (1.0 + np.exp(-raw))
        elif name == "Autoencoder" and hasattr(model, "predict"):
            recon = model.predict(X_scaled)
            return np.mean((X_scaled - recon) ** 2, axis=1)

        raise AttributeError(f"ไม่พบเมธอดคำนวณคะแนนใน {type(model).__name__}")

    def _compute_best_threshold(self, name: str, fp_cost: float = 175.0) -> float:
        scores = self.val_scores_cache.get(name)
        if scores is None or len(scores) == 0:
            return self.metadata[name]["default_threshold"]

        candidates = np.quantile(scores, np.linspace(0.01, 0.995, 160))
        best_th = float(np.median(scores))
        min_cost = float("inf")

        for th in candidates:
            preds = (scores >= th).astype(int)
            fp = int(np.sum((preds == 1) & (self.y_val == 0)))
            fn_loss = float(np.sum(self.amount_val[(preds == 0) & (self.y_val == 1)]))
            total_cost = fp * fp_cost + fn_loss
            if total_cost < min_cost:
                min_cost = total_cost
                best_th = float(th)
        return round(best_th, 4)

    def get_best_threshold(self, model_name: str, fp_cost: float = 175.0) -> float:
        if model_name not in self.metadata:
            raise ValueError(f"ไม่พบโมเดล {model_name}")
        th = self._compute_best_threshold(model_name, fp_cost=fp_cost)
        self.metadata[model_name]["default_threshold"] = th
        return th

    def get_all_best_thresholds(self, fp_cost: float = 175.0) -> dict:
        out = {}
        for name, meta in self.metadata.items():
            if meta["ready"]:
                out[name] = self.get_best_threshold(name, fp_cost=fp_cost)
        return out

    def fit(self, data_path: str, train_all: bool = False):
        self.dataset_name = os.path.basename(data_path)
        self.is_synthetic = "synthetic" in self.dataset_name.lower()

        df = pd.read_csv(data_path)
        X = self._prepare_features(df)
        y = df["Class"].values.astype(int)
        amounts = df["Amount"].fillna(0.0).values.astype(np.float64)

        indices = np.arange(len(df))
        idx_temp, idx_test = train_test_split(
            indices, test_size=0.20, stratify=y, random_state=42
        )
        idx_train, idx_val = train_test_split(
            idx_temp, test_size=0.25, stratify=y[idx_temp], random_state=42
        )

        self.df_test = df.iloc[idx_test].reset_index(drop=True)
        self.X_test, self.y_test = X[idx_test], y[idx_test]

        test_out_path = os.path.join(
            os.path.dirname(os.path.abspath(data_path)), "test_20_percent.csv"
        )
        self.df_test.to_csv(test_out_path, index=False)
        print(f"[SafeSwipe] บันทึกชุดทดสอบ 20% ({len(self.df_test)} แถว) ไปที่ {test_out_path}")

        self.scaler = StandardScaler()
        normal_train_mask = y[idx_train] == 0
        self.scaler.fit(X[idx_train][normal_train_mask])

        self.X_train = self.scaler.transform(X[idx_train])
        self.y_train = y[idx_train]

        self.X_val = self.scaler.transform(X[idx_val])
        self.y_val = y[idx_val]
        self.amount_val = amounts[idx_val]

        self.counts = {
            "train": {"rows": int(len(idx_train)), "fraud": int(np.sum(self.y_train == 1))},
            "val": {"rows": int(len(idx_val)), "fraud": int(np.sum(self.y_val == 1))},
            "test": {"rows": int(len(idx_test)), "fraud": int(np.sum(self.y_test == 1))},
        }

        self.models = build_models()
        self.val_scores_cache.clear()
        self.val_normal_scores.clear()
        for name in self.metadata:
            self.metadata[name]["ready"] = False
            self.metadata[name]["val_pr_auc"] = None

        if train_all:
            self.train(train_all=True)
        else:
            self.train(model_name="Logistic Regression", train_all=False)

    def _fit_single(self, name: str, fp_cost: float = 175.0):
        model = self.models[name]
        if name in ("Logistic Regression", "Random Forest"):
            model.fit(self.X_train, self.y_train)
        elif name == "Isolation Forest":
            try:
                model.fit(self.X_train, self.y_train)
            except TypeError:
                model.fit(self.X_train)
        elif name == "Autoencoder":
            try:
                model.fit(self.X_train, self.y_train)
            except TypeError:
                normal_X = self.X_train[self.y_train == 0]
                try:
                    model.fit(normal_X)
                except TypeError:
                    model.fit(normal_X, normal_X)

        val_scores = self._get_scores(name, self.X_val)
        self.val_scores_cache[name] = val_scores
        self.val_normal_scores[name] = np.sort(val_scores[self.y_val == 0])

        pr_auc = float(average_precision_score(self.y_val, val_scores))
        best_th = self._compute_best_threshold(name, fp_cost=fp_cost)

        self.metadata[name]["ready"] = True
        self.metadata[name]["val_pr_auc"] = round(pr_auc, 4)
        self.metadata[name]["default_threshold"] = best_th
        self.metadata[name]["score_min"] = float(np.min(val_scores))
        self.metadata[name]["score_max"] = float(np.max(val_scores))

    def train(self, model_name: str = None, train_all: bool = False, fp_cost: float = 175.0):
        if train_all:
            for name in MODEL_ORDER:
                if name in self.models:
                    self._fit_single(name, fp_cost=fp_cost)
        elif model_name and model_name in self.models:
            self._fit_single(model_name, fp_cost=fp_cost)

    def get_meta(self, fp_cost: float = 175.0) -> dict:
        models_list = []
        for name in MODEL_ORDER:
            m = dict(self.metadata[name])
            if m["ready"]:
                m["default_threshold"] = self._compute_best_threshold(name, fp_cost=fp_cost)
            models_list.append(m)

        return {
            "data_file": self.dataset_name,
            "is_synthetic": self.is_synthetic,
            "counts": self.counts,
            "limits": {"max_mb": 250},
            "models": models_list,
        }

    def _compute_metrics_for_scores(
        self,
        model_name: str,
        scores: np.ndarray,
        y_true: np.ndarray,
        amounts: np.ndarray,
        threshold: float,
        fp_cost: float,
    ) -> dict:
        n_rows = len(scores)
        preds = (scores >= threshold).astype(int)
        flagged = int(np.sum(preds == 1))
        alert_rate = float(flagged / n_rows) if n_rows > 0 else 0.0
        flagged_amount = float(np.sum(amounts[preds == 1]))
        review_cost = float(flagged * fp_cost)

        has_label = y_true is not None
        out = {
            "model": model_name,
            "threshold": float(threshold),
            "n_rows": int(n_rows),
            "has_label": has_label,
            "flagged": flagged,
            "alert_rate": alert_rate,
            "flagged_amount": round(flagged_amount, 2),
            "review_cost": round(review_cost, 2),
        }

        if has_label:
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            fn_loss = float(np.sum(amounts[(preds == 0) & (y_true == 1)]))
            total_cost = float(fp * fp_cost + fn_loss)
            no_system_cost = float(np.sum(amounts[y_true == 1]))
            net_saved = float(no_system_cost - total_cost)

            out.update({
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "total_cost": round(total_cost, 2),
                "no_system_cost": round(no_system_cost, 2),
                "net_saved": round(net_saved, 2),
            })

        return out

    def analyze(
        self,
        file_bytes: bytes = None,
        filename: str = None,
        use_sample: bool = False,
        active_model: str = "Logistic Regression",
        thresholds: dict = None,
        fp_cost: float = 175.0,
    ) -> dict:
        thresholds = thresholds or {}

        if use_sample or not file_bytes:
            fraud_df = self.df_test[self.df_test["Class"] == 1]
            normal_df = self.df_test[self.df_test["Class"] == 0]
            n_fraud = min(40, len(fraud_df))
            n_normal = 400 - n_fraud
            df_eval = pd.concat([
                fraud_df.sample(n=n_fraud, random_state=42),
                normal_df.sample(n=n_normal, random_state=42),
            ]).sample(frac=1, random_state=42).reset_index(drop=True)
            source_name = "ข้อมูลตัวอย่าง (Test Sample)"
        else:
            df_eval = pd.read_csv(io.BytesIO(file_bytes))
            source_name = filename or "uploaded.csv"

        missing = [c for c in ["Amount"] + [f"V{i}" for i in range(1, 29)] if c not in df_eval.columns]
        if missing:
            raise ValueError(f"ไฟล์ขาดคอลัมน์ที่จำเป็น: {', '.join(missing[:5])}")

        has_label = "Class" in df_eval.columns
        X_eval = self.scaler.transform(self._prepare_features(df_eval))
        amounts = df_eval["Amount"].fillna(0.0).values.astype(np.float64)
        y_true = df_eval["Class"].values.astype(int) if has_label else None

        scores_by_model = {}
        results = {}
        used_thresholds = {}

        for name in MODEL_ORDER:
            meta = self.metadata[name]
            if not meta["ready"]:
                continue
            scores = self._get_scores(name, X_eval)
            scores_by_model[name] = scores
            th = float(thresholds.get(name, meta["default_threshold"]))
            used_thresholds[name] = th
            results[name] = self._compute_metrics_for_scores(
                model_name=name,
                scores=scores,
                y_true=y_true,
                amounts=amounts,
                threshold=th,
                fp_cost=fp_cost,
            )

        if not results:
            raise ValueError("ยังไม่มีโมเดลที่พร้อมใช้งาน กรุณากดเทรนโมเดลก่อน")

        session_id = uuid.uuid4().hex[:12]
        self.sessions[session_id] = {
            "source": source_name,
            "df": df_eval,
            "y_true": y_true,
            "amounts": amounts,
            "scores": scores_by_model,
        }
        if len(self.sessions) > 10:
            oldest = next(iter(self.sessions))
            del self.sessions[oldest]

        return {
            "session_id": session_id,
            "source": source_name,
            "model": active_model,
            "results": results,
            "thresholds": used_thresholds,
        }

    def get_single_result(self, session_id: str, model_name: str, threshold: float, fp_cost: float) -> dict:
        sess = self.sessions.get(session_id)
        if not sess:
            raise ValueError("ไม่พบ Session การทดสอบ กรุณากดวิเคราะห์ใหม่อีกครั้ง")
        if model_name not in sess["scores"]:
            raise ValueError(f"โมเดล {model_name} ยังไม่ได้ถูกคำนวณในรอบนี้")

        return self._compute_metrics_for_scores(
            model_name=model_name,
            scores=sess["scores"][model_name],
            y_true=sess["y_true"],
            amounts=sess["amounts"],
            threshold=threshold,
            fp_cost=fp_cost,
        )

    def get_flagged(self, session_id: str, model_name: str, threshold: float, limit: int = 50) -> dict:
        sess = self.sessions.get(session_id)
        if not sess or model_name not in sess["scores"]:
            return {"total": 0, "rows": []}

        scores = sess["scores"][model_name]
        y_true = sess["y_true"]
        flagged_idx = np.where(scores >= threshold)[0]
        sorted_idx = flagged_idx[np.argsort(-scores[flagged_idx])]
        total = int(len(sorted_idx))

        norm_ref = self.val_normal_scores.get(model_name)
        rows = []
        for idx in sorted_idx[:limit]:
            sc = float(scores[idx])
            if norm_ref is not None and len(norm_ref) > 0:
                pct_val = float(np.searchsorted(norm_ref, sc, side="right") / len(norm_ref) * 100.0)
            else:
                pct_val = float(np.mean(scores <= sc) * 100.0)

            rows.append({
                "id": int(idx) + 1,
                "actual": int(y_true[idx]) if y_true is not None else None,
                "score": sc,
                "percentile": pct_val,
            })

        return {"total": total, "rows": rows}

    def export_flagged_csv(self, session_id: str, model_name: str, threshold: float):
        sess = self.sessions.get(session_id)
        if not sess or model_name not in sess["scores"]:
            raise ValueError("ไม่พบข้อมูลสำหรับส่งออก")

        scores = sess["scores"][model_name]
        flagged_idx = np.where(scores >= threshold)[0]
        sorted_idx = flagged_idx[np.argsort(-scores[flagged_idx])]

        df_out = sess["df"].iloc[sorted_idx].copy()
        df_out.insert(0, "Row_ID", sorted_idx + 1)
        df_out.insert(1, "Model", model_name)
        df_out.insert(2, "Score", np.round(scores[sorted_idx], 6))
        df_out.insert(3, "Threshold", threshold)

        safe_model = model_name.lower().replace(" ", "_")
        return df_out.to_csv(index=False), f"flagged_{safe_model}.csv"