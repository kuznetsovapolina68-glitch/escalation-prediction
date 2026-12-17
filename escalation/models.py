"""Три простые модели, мультифакторная логистическая регрессия и бустинг."""
import warnings

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

# scikit-learn 1.10 переименовывает C в alpha; C нужен для совместимости со старыми версиями (например, в Colab).
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

BASELINES = {"naive": ["step"], "rule_steps": ["step"], "sentiment_only": ["sentiment_neg"]}


def _logreg(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


class Model:
    """Модель + калибровка Платта на валидации."""

    def __init__(self, estimator, features):
        self.estimator, self.features = estimator, list(features)

    def fit(self, train, valid):
        last = self.estimator.steps[-1][0] if hasattr(self.estimator, "steps") else None
        key = f"{last}__sample_weight" if last else "sample_weight"
        self.estimator.fit(train[self.features], train["y"], **{key: train["weight"]})
        self.platt = LogisticRegression(C=1e6).fit(self._logit(valid), valid["y"], sample_weight=valid["weight"])
        return self

    def _logit(self, df):
        p = np.clip(self.estimator.predict_proba(df[self.features])[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, df):
        return self.platt.predict_proba(self._logit(df))[:, 1]


def fit_logreg(train, valid, features=FEATURES, grid=(0.01, 0.1, 1.0, 10.0)):
    """Сила L2 выбирается на валидации."""
    models = [Model(_logreg(c), features).fit(train, valid) for c in grid]
    return max(models, key=lambda m: average_precision_score(valid["y"], m.predict(valid),
                                                             sample_weight=valid["weight"]))


def fit_baselines(train, valid):
    est = {"naive": DummyClassifier(strategy="prior"), "rule_steps": _logreg(), "sentiment_only": _logreg()}
    return {k: Model(est[k], BASELINES[k]).fit(train, valid) for k in BASELINES}


def fit_boosting(train, valid):
    return Model(HistGradientBoostingClassifier(max_depth=3, random_state=0), FEATURES).fit(train, valid)


def best_threshold(y, p, weight):
    """Порог τ*, максимизирующий F1 на валидации."""
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 201)))

    def f1(t):
        pred = p > t
        tp = (weight * (pred & (y == 1))).sum()
        return 2 * tp / max((weight * pred).sum() + (weight * (y == 1)).sum(), 1e-12)
    return float(max(grid, key=f1))
