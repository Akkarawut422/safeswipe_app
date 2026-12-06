import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


MODEL_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "Isolation Forest",
    "Autoencoder",
]


class BaseFraudModel:
    def __init__(self, name: str, model_type: str):
        self.name = name
        self.model_type = model_type
        self.ready = False
        self.scaler = StandardScaler()
        self.val_pr_auc = None
        self.score_min = 0.0
        self.score_max = 1.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        raise NotImplementedError

    def score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class LogisticModel(BaseFraudModel):
    def __init__(self):
        super().__init__("Logistic Regression", "Supervised")
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        print(f"[SafeSwipe] กำลังเทรนโมเดล {self.name} ({self.model_type})...", flush=True)
        t0 = time.perf_counter()
        Xs = self.scaler.fit_transform(X_train)
        self.clf.fit(Xs, y_train)
        s = self.clf.predict_proba(Xs)[:, 1]
        self.score_min = float(np.min(s))
        self.score_max = float(np.max(s))
        self.ready = True
        print(f"[SafeSwipe] เทรน {self.name} เสร็จสิ้น! (ใช้เวลา {time.perf_counter() - t0:.2f} วินาที)", flush=True)

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return self.clf.predict_proba(Xs)[:, 1]


class RandomForestModel(BaseFraudModel):
    def __init__(self):
        super().__init__("Random Forest", "Supervised")
        self.clf = RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        print(f"[SafeSwipe] กำลังเทรนโมเดล {self.name} ({self.model_type})...", flush=True)
        t0 = time.perf_counter()
        Xs = self.scaler.fit_transform(X_train)
        self.clf.fit(Xs, y_train)
        s = self.clf.predict_proba(Xs)[:, 1]
        self.score_min = float(np.min(s))
        self.score_max = float(np.max(s))
        self.ready = True
        print(f"[SafeSwipe] เทรน {self.name} เสร็จสิ้น! (ใช้เวลา {time.perf_counter() - t0:.2f} วินาที)", flush=True)

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return self.clf.predict_proba(Xs)[:, 1]


class IsolationForestModel(BaseFraudModel):
    def __init__(self):
        super().__init__("Isolation Forest", "Unsupervised")
        self.clf = IsolationForest(
            n_estimators=150,
            contamination="auto",
            n_jobs=-1,
            random_state=42,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        print(f"[SafeSwipe] กำลังเทรนโมเดล {self.name} ({self.model_type})...", flush=True)
        t0 = time.perf_counter()
        Xs = self.scaler.fit_transform(X_train)
        normal_X = Xs[y_train == 0] if np.any(y_train == 0) else Xs
        self.clf.fit(normal_X)
        # แปลงให้ค่าสูง = ผิดปกติมาก (เป็นบวกทั้งหมดเพื่อให้สไลเดอร์ใช้งานง่าย)
        raw = -self.clf.score_samples(Xs)
        self.score_min = float(np.min(raw))
        self.score_max = float(np.max(raw))
        self.ready = True
        print(f"[SafeSwipe] เทรน {self.name} เสร็จสิ้น! (ใช้เวลา {time.perf_counter() - t0:.2f} วินาที)", flush=True)

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return -self.clf.score_samples(Xs)


class AutoencoderModel(BaseFraudModel):
    def __init__(self):
        super().__init__("Autoencoder", "Unsupervised")
        self.net = MLPRegressor(
            hidden_layer_sizes=(16, 8, 16),
            activation="relu",
            max_iter=150,
            early_stopping=True,
            random_state=42,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        print(f"[SafeSwipe] กำลังเทรนโมเดล {self.name} ({self.model_type})...", flush=True)
        t0 = time.perf_counter()
        Xs = self.scaler.fit_transform(X_train)
        normal_X = Xs[y_train == 0] if np.any(y_train == 0) else Xs
        self.net.fit(normal_X, normal_X)
        recon = self.net.predict(Xs)
        mse = np.mean((Xs - recon) ** 2, axis=1)
        self.score_min = float(np.min(mse))
        self.score_max = float(np.max(mse))
        self.ready = True
        print(f"[SafeSwipe] เทรน {self.name} เสร็จสิ้น! (ใช้เวลา {time.perf_counter() - t0:.2f} วินาที)", flush=True)

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        recon = self.net.predict(Xs)
        return np.mean((Xs - recon) ** 2, axis=1)


def build_models():
    return {
        "Logistic Regression": LogisticModel(),
        "Random Forest": RandomForestModel(),
        "Isolation Forest": IsolationForestModel(),
        "Autoencoder": AutoencoderModel(),
    }