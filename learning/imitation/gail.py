from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# Utilities to build state vectors aligned to feature_schema.json
def _load_feature_list(schema_path: str = "learning/feature_schema.json") -> List[str]:
    data = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    return [f["name"] for f in data["features"]]


def _name_hash(name: str) -> int:
    import hashlib
    h = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return int(h, 16)


def state_to_vector(state: Dict[str, Any], feature_columns: Sequence[str], dataset_id: str | None = None, column_name: str | None = None) -> np.ndarray:
    row = dict(state)
    row.setdefault("dataset_id", dataset_id or "unknown")
    row.setdefault("column_name_hash", _name_hash(column_name or ""))
    df = pd.DataFrame([row])
    # numeric candidates
    num_cols = [
    "missing_frac","n_unique","is_constant","skew","kurtosis","max_corr","mean","median","std","iqr","min","max","pct_zeros","entropy","step",
        "pct_numeric_values","length_mean","global_n_rows","global_n_cols","missing_rank","uniqueness_ratio","log_n_unique",
        "is_id","is_date","is_timestamp","is_code","is_flag","is_age","is_numeric_string","is_boolean_flag",
        "column_name_hash"
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        else:
            df[c] = 0
    if "dataset_id" not in df.columns:
        df["dataset_id"] = "unknown"
    if "semantic_type" not in df.columns:
        df["semantic_type"] = "unknown"
    if "dtype" not in df.columns:
        df["dtype"] = "unknown"
    if "source" not in df.columns:
        df["source"] = "env"
    X = pd.concat([
        df[num_cols].astype(float),
        pd.get_dummies(df[["dataset_id","semantic_type","dtype","source"]].astype(str), prefix=["dataset_id","semantic_type","dtype","source"], dummy_na=False),
    ], axis=1)
    X = X.reindex(columns=list(feature_columns), fill_value=0)
    return X.to_numpy(dtype=np.float32)[0]


def derive_feature_columns(records: Sequence[Dict[str, Any]]) -> List[str]:
    # Build union of numeric and categorical one-hot features across records
    cols: set[str] = set()
    num_cols = [
        "missing_frac","n_unique","is_constant","skew","kurtosis","max_corr","mean","median","std","iqr","min","max","pct_zeros","entropy","step",
        "pct_numeric_values","length_mean","global_n_rows","global_n_cols","missing_rank","uniqueness_ratio","log_n_unique",
        "is_id","is_date","is_timestamp","is_code","is_flag","is_age","is_numeric_string","is_boolean_flag",
        "column_name_hash",
    ]
    cols.update(num_cols)
    cat_keys = ["dataset_id","semantic_type","dtype","source"]
    for r in records:
        st = dict(r.get("state", {}))
        st.setdefault("dataset_id", r.get("dataset_id") or "unknown")
        st.setdefault("semantic_type", st.get("semantic_type", "unknown"))
        st.setdefault("dtype", st.get("dtype", "unknown"))
        st.setdefault("source", st.get("source", "trajectory"))
        tmp = pd.DataFrame([{k: st.get(k, "unknown") for k in cat_keys}])
        dummies = pd.get_dummies(tmp.astype(str), prefix=cat_keys, dummy_na=False)
        cols.update(map(str, dummies.columns))
    return sorted(cols)


def precompute_dataset(records: Sequence[Dict[str, Any]], feat_cols: Sequence[str], actions: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    Xs: List[np.ndarray] = []
    ys: List[int] = []
    for r in records:
        st = r.get("state", {})
        ds = r.get("dataset_id")
        col = r.get("column")
        Xs.append(state_to_vector(st, feat_cols, dataset_id=ds, column_name=str(col)))
        a = str(r.get("action"))
        ys.append(actions.index(a) if a in actions else (len(actions) - 1))
    return np.vstack(Xs), np.asarray(ys, dtype=np.int64)


def load_trajectories(paths: Sequence[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    out.append(rec)
                except Exception:
                    continue
    return out


def action_vocab() -> List[str]:
    try:
        from learning.rl.env import ACTIONS  # type: ignore
        return list(ACTIONS)
    except Exception:
        return [
            "drop_column","impute_missing","impute_mode","log_transform","yeo_johnson_transform","remove_outliers","encode_one_hot","scale_standard","scale_robust","add_indicator","STOP",
        ]


class PolicyNet(nn.Module):
    def __init__(self, input_dim: int, n_actions: int, hidden: int = 128, depth: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden = hidden
        self.n_actions = n_actions
        self.depth = max(1, int(depth))
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(input_dim)
        layers: List[nn.Module] = []
        in_dim = input_dim
        for i in range(self.depth):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.ReLU())
            if self.dropout and self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.net(x)


class DiscriminatorNet(nn.Module):
    def __init__(self, input_dim: int, n_actions: int, hidden: int = 128, depth: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim + n_actions)
        layers: List[nn.Module] = []
        in_dim = input_dim + n_actions
        for i in range(max(1, int(depth))):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.LeakyReLU(0.1))
            if dropout and float(dropout) > 0:
                layers.append(nn.Dropout(float(dropout)))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, state_vec: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state_vec, action_onehot], dim=1)
        x = self.norm(x)
        return self.net(x)


def _kd_loss(logits: torch.Tensor, teacher_probs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Kullback-Leibler divergence between softened student and teacher distributions.
    Returns mean loss over batch. Scales by T^2 as in Hinton et al.
    """
    T = float(max(1e-6, temperature))
    log_p = torch.log_softmax(logits / T, dim=1)
    # Ensure teacher probs are proper distribution (avoid zeros)
    q = (teacher_probs + 1e-8)
    q = q / q.sum(dim=1, keepdim=True)
    kl = torch.nn.functional.kl_div(log_p, q, reduction="batchmean")
    return kl * (T * T)


def one_hot(indices: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(indices.to(torch.int64), num_classes=n).to(torch.float32)


def batch_from_records(records: Sequence[Dict[str, Any]], feat_cols: Sequence[str], actions: Sequence[str], start: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[str, str]]]:
    info: List[Tuple[str, str]] = []
    rows: List[np.ndarray] = []
    y_idxs: List[int] = []
    for i in range(start, min(start + batch_size, len(records))):
        r = records[i]
        st = r.get("state", {})
        ds = r.get("dataset_id")
        col = r.get("column")
        vec = state_to_vector(st, feat_cols, dataset_id=ds, column_name=str(col))
        rows.append(vec)
        act = str(r.get("action"))
        try:
            y_idxs.append(actions.index(act))
        except ValueError:
            y_idxs.append(len(actions) - 1)  # map unknown to STOP
        info.append((str(ds), str(col)))
    X = torch.from_numpy(np.vstack(rows))
    y = torch.tensor(y_idxs, dtype=torch.int64)
    return X, y, info


def pretrain_policy(
    policy: PolicyNet,
    records: List[Dict[str, Any]],
    feat_cols: Sequence[str],
    actions: Sequence[str],
    epochs: int = 3,
    batch_size: int = 256,
    lr: float = 1e-3,
    precomputed: Tuple[np.ndarray, np.ndarray] | None = None,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
    kd_teacher_probs: torch.Tensor | None = None,
    kd_alpha: float = 0.0,
    kd_temperature: float = 2.0,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    opt = optim.Adam(policy.parameters(), lr=lr)
    # Use per-class weights if provided; we'll compute per-sample and add optional focal term
    reduction = 'none' if (focal_gamma and float(focal_gamma) > 0) else 'mean'
    ce = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None, reduction=reduction)
    policy.train()
    losses: List[float] = []
    if precomputed is None:
        X_all_np, y_all_np = precompute_dataset(records, feat_cols, actions)
    else:
        X_all_np, y_all_np = precomputed
    X_all = torch.from_numpy(X_all_np).to(device)
    y_all = torch.from_numpy(y_all_np).to(device)
    for ep in range(epochs):
        idx = 0
        n = X_all.shape[0]
        while idx < n:
            X = X_all[idx: idx + batch_size]
            y = y_all[idx: idx + batch_size]
            kd_slice = None
            if kd_teacher_probs is not None:
                kd_slice = kd_teacher_probs[idx: idx + batch_size]
            idx += batch_size
            logits = policy(X)
            loss = ce(logits, y)
            if reduction == 'none':
                with torch.no_grad():
                    probs = torch.softmax(logits, dim=1)
                    pt = probs.gather(1, y.view(-1, 1)).squeeze(1).clamp_min(1e-6)
                gamma = float(focal_gamma)
                focal_factor = (1 - pt) ** gamma
                loss = (loss * focal_factor).mean()
            # KD term (optional)
            if kd_slice is not None and float(kd_alpha) > 0:
                loss = loss + float(kd_alpha) * _kd_loss(logits, kd_slice.to(device), temperature=float(kd_temperature))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.item()))
    return {"loss_mean": float(np.mean(losses)) if losses else 0.0}


def _policy_accuracy(policy: PolicyNet, X: torch.Tensor, y: torch.Tensor) -> float:
    policy.eval()
    with torch.no_grad():
        logits = policy(X)
        pred = torch.argmax(logits, dim=1)
        acc = (pred == y).float().mean().item()
    return float(acc)


def _set_seed(seed: int) -> None:
    if seed is None:
        return
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_gail(
    records: List[Dict[str, Any]],
    feat_cols: Sequence[str],
    actions: Sequence[str],
    pretrain_epochs: int = 3,
    gail_steps: int = 1000,
    batch_size: int = 256,
    policy_lr: float = 1e-4,
    disc_lr: float = 1e-4,
    hidden: int = 128,
    out_dir: str = "learning/models/gail_v1",
    label_smoothing: float = 0.0,
    entropy_beta: float = 0.0,
    disc_steps: int = 1,
    eval_every: int = 500,
    lambda_bc: float = 0.0,
    drop_feature_prefixes: Sequence[str] | None = None,
    rare_action_boost: float = 0.0,
    seed: int | None = 42,
    holdout_frac: float = 0.1,
    min_val: int = 20,
    weight_decay: float = 0.0,
    scheduler: str = "none",  # none|step|cos
    scheduler_step: int = 1000,
    scheduler_gamma: float = 0.5,
    gp_lambda: float = 0.0,
    patience: int = 0,
    pretrain_class_weighted: bool = True,
    pretrain_focal_gamma: float = 0.0,
    bc_focal_gamma: float = 0.0,
    depth: int = 2,
    dropout: float = 0.0,
    kd_teacher: str = "none",  # none|hgb
    kd_alpha: float = 0.0,
    kd_temperature: float = 2.0,
    trajectories_sources: Sequence[str] | None = None,
    training_command: str | None = None,
) -> Dict[str, Any]:
    _set_seed(seed if seed is not None else 0)
    # Optionally drop a set of features by prefix to ablate dataset_id, column_name_hash, etc.
    if drop_feature_prefixes:
        filtered_cols = [
            c for c in feat_cols
            if not any(c == p or c.startswith(p) for p in drop_feature_prefixes)
        ]
    else:
        filtered_cols = list(feat_cols)

    n_actions = len(actions)
    input_dim = len(filtered_cols)
    policy = PolicyNet(input_dim, n_actions, hidden, depth=depth, dropout=dropout)
    disc = DiscriminatorNet(input_dim, n_actions, hidden, depth=depth, dropout=dropout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device); disc.to(device)

    metrics: Dict[str, Any] = {}
    t0 = time.time()
    # Pre-train policy by BC to stabilise
    # Precompute dataset once for faster GAIL loop
    X_all_np, y_all_np = precompute_dataset(records, filtered_cols, actions)
    metrics["precompute_seconds"] = round(time.time() - t0, 3)
    metrics["num_samples"] = int(X_all_np.shape[0])
    metrics["feature_dim"] = int(X_all_np.shape[1])
    # Train/val split
    n_all = X_all_np.shape[0]
    idx_all = np.arange(n_all)
    rng_np = np.random.default_rng(seed if seed is not None else 0)
    rng_np.shuffle(idx_all)
    # Enforce a minimum validation size, leaving at least one training sample if possible
    n_val_target = max(int(round(holdout_frac * n_all)), int(max(0, min_val)))
    n_val = 0
    if n_all > 1:
        n_val = max(1, min(n_all - 1, n_val_target))
    val_idx = idx_all[:n_val] if n_val > 0 else np.array([], dtype=int)
    train_idx = idx_all[n_val:] if n_val > 0 else idx_all
    X_train_np, y_train_np = X_all_np[train_idx], y_all_np[train_idx]
    X_val_np, y_val_np = (X_all_np[val_idx], y_all_np[val_idx]) if n_val > 0 else (X_all_np, y_all_np)
    metrics["split"] = {"train": int(len(train_idx)), "val": int(len(val_idx)), "min_val_enforced": bool(n_val >= int(max(0, min_val)))}

    # Optional KD teacher (HGB) on training split
    kd_train_probs: torch.Tensor | None = None
    kd_all_probs: torch.Tensor | None = None
    if isinstance(kd_teacher, str) and kd_teacher.lower() != "none" and float(kd_alpha) > 0:
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            # Use class weights to counter imbalance
            counts_tr = np.bincount(y_train_np, minlength=len(actions))
            weights = {i: float(counts_tr.max() / max(1, c)) for i, c in enumerate(counts_tr)}
            hgb = HistGradientBoostingClassifier(max_depth=8, learning_rate=0.05, max_iter=400)
            sample_weight = np.vectorize(lambda k: weights.get(int(k), 1.0))(y_train_np)
            hgb.fit(X_train_np, y_train_np, sample_weight=sample_weight)
            proba_train = hgb.predict_proba(X_train_np)
            proba_all = hgb.predict_proba(X_all_np)
            # Ensure 2D arrays
            if proba_train.ndim == 1:
                proba_train = proba_train.reshape(-1, 1)
            if proba_all.ndim == 1:
                proba_all = proba_all.reshape(-1, 1)
            # Align shapes if classes missing or indices are sparse
            try:
                present = np.asarray(hgb.classes_).astype(int)
            except Exception:
                present = np.arange(proba_all.shape[1], dtype=int)
            # If lengths mismatch, fallback to sequential mapping
            if len(present) != proba_all.shape[1]:
                present = np.arange(proba_all.shape[1], dtype=int)
            # Place into full action-dim matrices with safe indexing
            tmp_all = np.zeros((proba_all.shape[0], n_actions), dtype=np.float32)
            tmp_tr = np.zeros((proba_train.shape[0], n_actions), dtype=np.float32)
            for j in range(min(len(present), proba_all.shape[1])):
                cls_idx = int(present[j])
                if 0 <= cls_idx < n_actions:
                    tmp_all[:, cls_idx] = proba_all[:, j]
            for j in range(min(len(present), proba_train.shape[1])):
                cls_idx = int(present[j])
                if 0 <= cls_idx < n_actions:
                    tmp_tr[:, cls_idx] = proba_train[:, j]
            proba_all = tmp_all
            proba_train = tmp_tr
            kd_train_probs = torch.from_numpy(proba_train).to(device=device, dtype=torch.float32)
            kd_all_probs = torch.from_numpy(proba_all).to(device=device, dtype=torch.float32)
            metrics["kd_teacher"] = {"type": "hgb", "max_iter": 400}
        except Exception as e:
            metrics["kd_teacher_error"] = str(e)
    # Class weights for imbalance handling (computed on all data for stability)
    counts_all = torch.bincount(torch.from_numpy(y_all_np), minlength=len(actions)).to(torch.float32)
    class_weights_all = (1.0 / (counts_all + 1e-6))
    class_weights_all = class_weights_all * (counts_all.sum() / (class_weights_all.numel() * class_weights_all.sum()))
    metrics["pretrain"] = pretrain_policy(
        policy,
        records,
        feat_cols,
        actions,
        epochs=pretrain_epochs,
        precomputed=(X_train_np, y_train_np),
        class_weights=class_weights_all if pretrain_class_weighted else None,
        focal_gamma=float(pretrain_focal_gamma or 0.0),
        kd_teacher_probs=kd_train_probs,
        kd_alpha=float(kd_alpha or 0.0),
        kd_temperature=float(kd_temperature or 2.0),
    )

    disc_opt = optim.AdamW(disc.parameters(), lr=disc_lr, weight_decay=weight_decay)
    pol_opt = optim.AdamW(policy.parameters(), lr=policy_lr, weight_decay=weight_decay)
    # Optional schedulers
    if scheduler == "step":
        pol_sch = optim.lr_scheduler.StepLR(pol_opt, step_size=max(1, int(scheduler_step)), gamma=float(scheduler_gamma))
        disc_sch = optim.lr_scheduler.StepLR(disc_opt, step_size=max(1, int(scheduler_step)), gamma=float(scheduler_gamma))
    elif scheduler == "cos":
        pol_sch = optim.lr_scheduler.CosineAnnealingLR(pol_opt, T_max=max(1, int(gail_steps)))
        disc_sch = optim.lr_scheduler.CosineAnnealingLR(disc_opt, T_max=max(1, int(gail_steps)))
    else:
        pol_sch = None
        disc_sch = None
    bce = nn.BCELoss()
    ce_pol = nn.CrossEntropyLoss()

    # Simple loop: train discriminator on expert vs current-policy samples; update policy to increase D's belief it's expert.
    rng = np.random.default_rng(seed if seed is not None else 0)
    X_all = torch.from_numpy(X_all_np).to(device)
    y_all = torch.from_numpy(y_all_np).to(device)
    X_train = torch.from_numpy(X_train_np).to(device)
    y_train = torch.from_numpy(y_train_np).to(device)
    X_val = torch.from_numpy(X_val_np).to(device)
    y_val = torch.from_numpy(y_val_np).to(device)
    # Class weights for imbalance handling
    counts = torch.bincount(y_all, minlength=n_actions).to(torch.float32)
    class_weights = (1.0 / (counts + 1e-6))
    class_weights = class_weights * (counts.sum() / (class_weights.numel() * class_weights.sum()))
    sample_weights = (1.0 / (counts[y_all] + 1e-6)).cpu().numpy()
    sample_weights = sample_weights / sample_weights.sum()
    metrics["class_counts"] = {int(i): int(c.item()) for i, c in enumerate(counts)}
    metrics["majority_baseline"] = float(counts.max().item() / max(1, int(counts.sum().item())))
    metrics["accuracy_pretrain_train"] = _policy_accuracy(policy, X_train, y_train)
    metrics["accuracy_pretrain_val"] = _policy_accuracy(policy, X_val, y_val)
    best_val = metrics["accuracy_pretrain_val"]
    best_step = 0
    best_state: Dict[str, Any] = {"policy": None, "disc": None}
    t1 = time.time()
    for step in range(gail_steps):
        # Sample a minibatch of expert
        n = X_all.shape[0]
        b = min(batch_size, n)

        # Optionally train discriminator multiple steps per policy step
        loss_d = torch.tensor(0.0, device=device)
        for _ in range(max(1, int(disc_steps))):
            idxs = rng.choice(n, size=b, replace=True, p=sample_weights)
            Xe = X_all[idxs]
            ye = y_all[idxs]
            with torch.no_grad():
                logits = policy(Xe)
                yp = torch.distributions.Categorical(logits=logits).sample()
            Xp = Xe.clone()
            yp_oh = one_hot(yp, n_actions).to(device)
            ye_oh = one_hot(ye, n_actions).to(device)

            disc.train()
            disc_opt.zero_grad()
            d_expert = disc(Xe, ye_oh).clamp(1e-6, 1 - 1e-6)
            d_policy = disc(Xp, yp_oh).clamp(1e-6, 1 - 1e-6)
            if label_smoothing and label_smoothing > 0:
                pos = (1.0 - float(label_smoothing))
                neg = float(label_smoothing)
                tgt_e = torch.full_like(d_expert, fill_value=pos)
                tgt_p = torch.full_like(d_policy, fill_value=neg)
            else:
                tgt_e = torch.ones_like(d_expert)
                tgt_p = torch.zeros_like(d_policy)
            loss_d = bce(d_expert, tgt_e) + bce(d_policy, tgt_p)
            # Optional gradient penalty (WGAN-GP style on interpolates)
            if gp_lambda and float(gp_lambda) > 0:
                eps = torch.rand(b, 1, device=device)
                # Interpolate in action space while keeping state fixed
                interp_oh = eps * ye_oh + (1 - eps) * yp_oh
                interp_oh.requires_grad_(True)
                d_interp = disc(Xe, interp_oh)
                grads = torch.autograd.grad(
                    outputs=d_interp,
                    inputs=interp_oh,
                    grad_outputs=torch.ones_like(d_interp),
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True,
                )[0]
                gp = ((grads.view(grads.size(0), -1).norm(2, dim=1) - 1) ** 2).mean()
                loss_d = loss_d + float(gp_lambda) * gp
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
            disc_opt.step()
        if disc_sch is not None:
            disc_sch.step()

        # Policy update: ascend on E[log(D(s,a))] using REINFORCE surrogate
        policy.train(); pol_opt.zero_grad()
        # use a fresh minibatch for policy update to avoid scope warnings
        idxs_pol = rng.choice(n, size=b, replace=True, p=sample_weights)
        Xe_pol = X_all[idxs_pol]
        ye_pol = y_all[idxs_pol]
        logits = policy(Xe_pol)
        dist = torch.distributions.Categorical(logits=logits)
        ysample = dist.sample()
        ysample_oh = one_hot(ysample, n_actions).to(device)
        with torch.no_grad():
            reward = torch.log(disc(Xe_pol, ysample_oh) + 1e-6)
            # Encourage rare actions by scaling rewards for minority classes
            if rare_action_boost and float(rare_action_boost) > 0:
                cls_w = class_weights.to(device)
                scale = (cls_w[ysample] / (cls_w.mean() + 1e-9))
                reward = reward * (1.0 + float(rare_action_boost) * scale)
            # Reward normalization (zero-mean, unit-std)
            r_mu = reward.mean()
            r_sigma = reward.std().clamp_min(1e-6)
            reward = (reward - r_mu) / r_sigma
        logprob = dist.log_prob(ysample)
        entropy = dist.entropy().mean()
        # Maximize expected reward via REINFORCE; encourage exploration via entropy
        loss_p = -(logprob * reward).mean() - float(entropy_beta) * entropy
        # Optional KD on policy minibatch
        if kd_all_probs is not None and float(kd_alpha) > 0:
            kd_slice = kd_all_probs[idxs_pol]
            loss_p = loss_p + float(kd_alpha) * _kd_loss(logits, kd_slice, temperature=float(kd_temperature))
        if lambda_bc and float(lambda_bc) > 0:
            gamma_bc = float(bc_focal_gamma or 0.0)
            if gamma_bc > 0:
                ce_pol = nn.CrossEntropyLoss(weight=class_weights.to(device), reduction='none')
                ce_loss = ce_pol(logits, ye_pol)
                with torch.no_grad():
                    probs_pol = torch.softmax(logits, dim=1)
                    pt_pol = probs_pol.gather(1, ye_pol.view(-1, 1)).squeeze(1).clamp_min(1e-6)
                focal_factor_pol = (1 - pt_pol) ** gamma_bc
                ce_loss = (ce_loss * focal_factor_pol).mean()
            else:
                ce_pol = nn.CrossEntropyLoss(weight=class_weights.to(device))
                ce_loss = ce_pol(logits, ye_pol)
            loss_p = loss_p + float(lambda_bc) * ce_loss
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        pol_opt.step()
        if pol_sch is not None:
            pol_sch.step()

        if (step + 1) % 100 == 0:
            elapsed = time.time() - t1
            steps_done = step + 1
            steps_left = gail_steps - steps_done
            step_time = elapsed / steps_done if steps_done else 0.0
            eta = steps_left * step_time
            print(f"[GAIL] step {steps_done}/{gail_steps} | d_loss={loss_d.item():.4f} p_loss={loss_p.item():.4f} | elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
            metrics["last_progress"] = {"step": steps_done, "elapsed": round(elapsed,1), "eta": round(eta,1)}
            # Track latest losses for history annotations
            metrics["last_losses"] = {"step": steps_done, "d_loss": float(loss_d.item()), "p_loss": float(loss_p.item())}
        if (step + 1) % max(1, int(eval_every)) == 0:
            acc_tr = _policy_accuracy(policy, X_train, y_train)
            acc_va = _policy_accuracy(policy, X_val, y_val)
            print(f"[GAIL] eval@{step+1}: train_acc={acc_tr:.3f} val_acc={acc_va:.3f}")
            # Save rolling progress (last) and append to history series
            metrics["accuracy_progress"] = {"step": step + 1, "train": float(acc_tr), "val": float(acc_va)}
            # Initialize history store lazily to avoid bloating metrics
            if "history" not in metrics:
                metrics["history"] = []
            # Grab latest losses if available
            last_d = metrics.get("last_losses", {}).get("d_loss")
            last_p = metrics.get("last_losses", {}).get("p_loss")
            metrics["history"].append({
                "step": int(step + 1),
                "train_acc": float(acc_tr),
                "val_acc": float(acc_va),
                "d_loss": float(last_d) if last_d is not None else None,
                "p_loss": float(last_p) if last_p is not None else None,
            })
            # Track best
            if acc_va >= best_val:
                best_val = float(acc_va)
                best_step = step + 1
                best_state["policy"] = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                best_state["disc"] = {k: v.detach().cpu().clone() for k, v in disc.state_dict().items()}
                metrics["best"] = {"step": best_step, "val_acc": best_val}
            # Early stopping
            if patience and int(patience) > 0 and (step + 1) - best_step >= int(patience):
                print(f"[GAIL] early stopping at step {step+1} (no val improv for {patience} steps)")
                metrics["early_stopped"] = True
                break

    # Save artifacts
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out / "policy.pt")
    torch.save(disc.state_dict(), out / "discriminator.pt")
    # Save best if tracked
    if best_state.get("policy") is not None:
        torch.save(best_state["policy"], out / "policy_best.pt")
    if best_state.get("disc") is not None:
        torch.save(best_state["disc"], out / "discriminator_best.pt")
    # Persist the filtered feature list actually used for training
    (out / "features.json").write_text(json.dumps(list(filtered_cols), indent=2), encoding="utf-8")
    (out / "actions.json").write_text(json.dumps(list(actions), indent=2), encoding="utf-8")
    metrics["accuracy_final_train"] = _policy_accuracy(policy, X_train, y_train)
    metrics["accuracy_final_val"] = _policy_accuracy(policy, X_val, y_val)
    metrics["total_seconds"] = round(time.time() - t0, 1)
    metrics["rare_action_boost"] = float(rare_action_boost)
    # Emit a sidecar for governance/traceability
    try:
        import hashlib as _hashlib
        def _sha(fp: Path) -> str:
            h = _hashlib.sha256()
            with open(fp, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    h.update(chunk)
            return h.hexdigest()[:16]
        sidecar = {
            "algo": "gail",
            "policy_file": "policy.pt",
            "disc_file": "discriminator.pt",
            "policy_hash": _sha(out / ("policy_best.pt" if (out / "policy_best.pt").exists() else "policy.pt")),
            "discriminator_hash": _sha(out / ("discriminator_best.pt" if (out / "discriminator_best.pt").exists() else "discriminator.pt")),
            "features_file": "features.json",
            "actions_file": "actions.json",
            "features_hash": _sha(out / "features.json"),
            "actions_hash": _sha(out / "actions.json"),
            "trajectories": [str(Path(t)) for t in (trajectories_sources or [])],
            "trajectories_hash": None,
            "n_samples": int(X_all_np.shape[0]),
            "feature_dim": int(X_all_np.shape[1]),
            "hidden": int(hidden),
            "depth": int(depth),
            "dropout": float(dropout),
            "seed": int(seed if seed is not None else 0),
            "training_command": str(training_command) if training_command else None,
        }
        # compute trajectories hash if provided
        if trajectories_sources:
            try:
                th = _hashlib.sha256()
                for tp in trajectories_sources:
                    p = Path(tp)
                    with open(p, 'rb') as f:
                        for chunk in iter(lambda: f.read(8192), b''):
                            th.update(chunk)
                sidecar["trajectories_hash"] = th.hexdigest()[:16]
            except Exception:
                pass
        (out / "sidecar.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        metrics["sidecar"] = sidecar
    except Exception:
        pass
    # Persist metrics and full training history
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Write a separate history file if present for easier plotting without loading full metrics
    if isinstance(metrics.get("history"), list):
        (out / "history.json").write_text(json.dumps(metrics["history"], indent=2), encoding="utf-8")
    return metrics


def load_policy(out_dir: str) -> Tuple[PolicyNet, List[str]]:
    p = Path(out_dir)
    feat_cols = json.loads((p / "features.json").read_text(encoding="utf-8"))
    actions = json.loads((p / "actions.json").read_text(encoding="utf-8"))
    # Prefer best checkpoint if present
    ckpt_path = p / "policy_best.pt"
    if not ckpt_path.exists():
        ckpt_path = p / "policy.pt"
    import torch as _torch
    state = _torch.load(ckpt_path, map_location="cpu")
    # Infer architecture from state dict: hidden size, number of Linear layers, and whether Dropout layers were present
    hidden = 128
    depth = 2
    dropout = 0.0
    try:
        hidden = int(state["net.0.weight"].shape[0])
    except Exception:
        pass
    try:
        # Collect indices of Linear layers by looking for parameter tensors under net.*.weight
        import re as _re
        linear_idxs = sorted(int(m.group(1)) for k in state.keys() for m in [_re.match(r"^net\.(\d+)\.weight$", k)] if m)
        # If we have at least 2 Linear layers, we can infer spacing and thus dropout presence
        if len(linear_idxs) >= 2:
            step = linear_idxs[1] - linear_idxs[0]
            # Each hidden block contributes one Linear; final layer is the last Linear
            depth = max(1, len(linear_idxs) - 1)
            # If step >= 3, there were Dropout modules interleaved (Linear, ReLU, Dropout)
            dropout = 0.1 if step >= 3 else 0.0
    except Exception:
        pass
    # Construct a matching PolicyNet
    policy = PolicyNet(len(feat_cols), len(actions), hidden=hidden, depth=depth, dropout=dropout)
    policy.load_state_dict(state)
    policy.eval()
    return policy, actions


def policy_predict(policy: PolicyNet, feat_cols: Sequence[str], actions: Sequence[str], state: Dict[str, Any], dataset_id: str | None = None, column_name: str | None = None) -> Tuple[str, float]:
    vec = state_to_vector(state, feat_cols, dataset_id, column_name)
    device = next(policy.parameters()).device
    x = torch.from_numpy(vec[None, :]).to(device)
    with torch.no_grad():
        logits = policy(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return actions[idx], float(probs[idx])

def policy_proba(policy: PolicyNet, feat_cols: Sequence[str], actions: Sequence[str], state: Dict[str, Any], dataset_id: str | None = None, column_name: str | None = None) -> "np.ndarray":
    """Return full softmax probabilities over actions for a given state."""
    vec = state_to_vector(state, feat_cols, dataset_id, column_name)
    device = next(policy.parameters()).device
    import numpy as _np
    x = torch.from_numpy(vec[None, :]).to(device)
    with torch.no_grad():
        logits = policy(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return probs
