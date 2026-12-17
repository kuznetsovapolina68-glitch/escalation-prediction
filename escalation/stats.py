"""Статистика: бутстрэп по клиентам, Делонг, Макнемар, Хольм, каппа, размер выборки."""
import numpy as np
from scipy.stats import binomtest, norm, rankdata
from sklearn.metrics import average_precision_score


def cluster_bootstrap(y, clusters, weight, score, n_boot=1000, seed=0):
    """Перевыборка клиентов, а не шагов: шаги одного диалога зависимы.
    score(w) -> число или массив. Возвращает массив (n_boot, ...)."""
    rng = np.random.default_rng(seed)
    _, idx = np.unique(clusters, return_inverse=True)
    k, out = idx.max() + 1, []
    y, weight = np.asarray(y), np.asarray(weight)
    while len(out) < n_boot:
        w = weight * np.bincount(rng.integers(k, size=k), minlength=k)[idx]
        if w[y == 1].sum() > 0 and w[y == 0].sum() > 0:
            out.append(score(w))
    return np.array(out)


def ap(y, p, w):
    keep = np.asarray(w) > 0
    return average_precision_score(np.asarray(y)[keep], np.asarray(p)[keep], sample_weight=np.asarray(w)[keep])


def compare_ap(y, p_a, p_b, clusters, weight, n_boot=1000, seed=0):
    """Парный бутстрэп разницы PR-AUC(a) − PR-AUC(b)."""
    diff = ap(y, p_a, weight) - ap(y, p_b, weight)
    b = cluster_bootstrap(y, clusters, weight, lambda w: ap(y, p_a, w) - ap(y, p_b, w), n_boot, seed)
    p = 2 * min((1 + (b <= 0).sum()), (1 + (b >= 0).sum())) / (n_boot + 1)
    return {"diff": diff, "low": np.quantile(b, .025), "high": np.quantile(b, .975), "p": min(p, 1.0)}


def delong(y, p_a, p_b):
    """Тест Делонг для двух ROC-AUC на одних объектах. Объекты должны быть независимы,
    поэтому вызывается на уровне диалогов, а не шагов."""
    y = np.asarray(y)
    m, n = (y == 1).sum(), (y == 0).sum()
    auc, v10, v01 = [], [], []
    for p in (np.asarray(p_a), np.asarray(p_b)):
        r, r1, r0 = rankdata(p), rankdata(p[y == 1]), rankdata(p[y == 0])
        auc.append((r[y == 1].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((r[y == 1] - r1) / n)
        v01.append(1 - (r[y == 0] - r0) / m)
    s = np.cov(v10) / m + np.cov(v01) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    p = 1.0 if var <= 1e-15 else 2 * norm.sf(abs(auc[0] - auc[1]) / np.sqrt(var))
    return {"auc_a": auc[0], "auc_b": auc[1], "p": float(p)}


def mcnemar(y, pred_a, pred_b):
    """Точный тест Макнемара для решений двух моделей на одних диалогах."""
    ok_a, ok_b = np.asarray(pred_a) == np.asarray(y), np.asarray(pred_b) == np.asarray(y)
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    return {"only_a_right": b, "only_b_right": c, "p": binomtest(b, b + c).pvalue if b + c else 1.0}


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order, m, adj, running = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in np.union1d(a, b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def riley_sample_size(params, prevalence, r2_nagelkerke, shrinkage=0.9, delta=0.05, margin=0.05):
    """Минимальный объём выборки для бинарного исхода по трём критериям Riley et al. (2019, 2020)."""
    f = prevalence
    max_r2 = 1 - np.exp(2 * (f * np.log(f) + (1 - f) * np.log(1 - f)))
    r2 = r2_nagelkerke * max_r2

    def size(s):
        return params / ((s - 1) * np.log(1 - r2 / s))
    sizes = (size(shrinkage), size(r2 / (r2 + delta * max_r2)), (1.96 / margin) ** 2 * f * (1 - f))
    return int(np.ceil(max(sizes)))
