"""
fer_lib.py — supporting code for the FER-2013 fear/sadness confusion study.

Kept out of the notebook so the narrative stays readable: the notebook does the
reasoning and the plotting, this file holds the plumbing (data, model, training
loop, metrics, interpretability).

Everything here is deterministic given a seed, and every random draw in the
augmentation pipeline goes through an explicit generator so that two runs with
the same seed produce identical batches.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NCLS = len(CLASSES)
IDX = {c: i for i, c in enumerate(CLASSES)}

# FER-2013 ships three splits, distinguishable by filename prefix. Keeping the
# two test halves apart is the point: PublicTest is the leaderboard's validation
# set and PrivateTest is the held-out set the 2013 competition scored on.
SPLIT_OF_PREFIX = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}

# Face regions, in pixel coordinates of the 48x48 crop. FER-2013 images are
# loosely registered, so these are population-level approximations rather than
# per-image landmarks -- adequate for an aggregate occlusion study, and we say so
# in the notebook rather than implying landmark precision.
REGIONS = {
    "brow": (slice(4, 16), slice(6, 42)),
    "eyes": (slice(14, 26), slice(4, 44)),
    "nose": (slice(22, 34), slice(14, 34)),
    "mouth": (slice(30, 44), slice(10, 38)),
}


# --------------------------------------------------------------------------
# reproducibility
# --------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def build_cache(root: str, out_path: str, verbose: bool = True) -> dict:
    """Read the JPEG tree once into uint8 arrays, recording split provenance.

    Returns an audit dict instead of printing -- the notebook decides what to
    show. Images that fail to decode or are not 48x48 are rejected, not silently
    reshaped, and the rejects are reported.
    """
    from PIL import Image

    recs, rejected = [], []
    for folder in ("train", "test"):
        for ci, cls in enumerate(CLASSES):
            d = os.path.join(root, folder, cls)
            for fn in sorted(os.listdir(d)):
                if not fn.lower().endswith(".jpg"):
                    continue
                prefix = fn.split("_")[0]
                if prefix not in SPLIT_OF_PREFIX:
                    rejected.append((fn, f"unknown split prefix {prefix!r}"))
                    continue
                try:
                    with Image.open(os.path.join(d, fn)) as im:
                        arr = np.asarray(im.convert("L"), dtype=np.uint8)
                except Exception as exc:                     # pragma: no cover
                    rejected.append((fn, repr(exc)))
                    continue
                if arr.shape != (48, 48):
                    rejected.append((fn, f"shape {arr.shape}"))
                    continue
                recs.append((arr, ci, SPLIT_OF_PREFIX[prefix], fn))

    X = np.stack([r[0] for r in recs])
    y = np.asarray([r[1] for r in recs], dtype=np.int64)
    split = np.asarray([r[2] for r in recs])
    names = np.asarray([r[3] for r in recs])
    np.savez_compressed(out_path, X=X, y=y, split=split, names=names,
                        classes=np.asarray(CLASSES))
    return {"n": len(recs), "rejected": rejected, "path": out_path}


def load_cache(path: str):
    d = np.load(path, allow_pickle=True)
    return d["X"], d["y"], d["split"], d["names"]


def pixel_hashes(X: np.ndarray) -> list[str]:
    return [hashlib.md5(x.tobytes()).hexdigest() for x in X]


def duplicate_audit(X: np.ndarray, y: np.ndarray, split: np.ndarray, names: np.ndarray):
    """Group pixel-identical images and surface label/split conflicts.

    Two images with identical pixels but different labels is the cleanest
    evidence of annotator disagreement available in FER-2013, which ships no
    per-image annotator votes.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, h in enumerate(pixel_hashes(X)):
        groups[h].append(i)

    multi = {h: ix for h, ix in groups.items() if len(ix) > 1}
    conflicting = {h: ix for h, ix in multi.items() if len({int(y[i]) for i in ix}) > 1}
    cross_split = {h: ix for h, ix in multi.items() if len({str(split[i]) for i in ix}) > 1}

    pair_counts: Counter = Counter()
    for ix in conflicting.values():
        labs = sorted({int(y[i]) for i in ix})
        for a in range(len(labs)):
            for b in range(a + 1, len(labs)):
                pair_counts[(CLASSES[labs[a]], CLASSES[labs[b]])] += 1

    return {
        "groups": groups,
        "n_dup_groups": len(multi),
        "n_extra_copies": sum(len(v) for v in multi.values()) - len(multi),
        "conflicting": conflicting,
        "cross_split": cross_split,
        "pair_counts": pair_counts,
    }


def leakage_free_mask(X: np.ndarray, split: np.ndarray, protect=("val", "test")):
    """Mask selecting training rows whose pixels do not appear in val/test.

    De-duplicating the *training* side keeps the evaluation sets untouched, so
    numbers stay comparable with published FER-2013 results while removing the
    train->test shortcut.
    """
    hashes = np.asarray(pixel_hashes(X))
    protected = set(hashes[np.isin(split, protect)])
    keep = ~(np.isin(split, protect)) & ~np.isin(hashes, list(protected))
    return keep, hashes


# --------------------------------------------------------------------------
# GPU-resident pipeline
# --------------------------------------------------------------------------
class GPUTensors:
    """Hold the whole dataset on-device.

    FER-2013 is 35,887 48x48 greyscale images: ~265 MB as float32 on device.
    Keeping it resident and augmenting in batch removes the host->device copy
    that otherwise dominates epoch time for images this small.
    """

    def __init__(self, X, y, split, device, train_mask=None):
        self.device = device
        tr = np.ones(len(X), bool) & (split == "train") if train_mask is None else train_mask
        self.Xtr = self._to(X[tr], device)
        self.ytr = torch.from_numpy(y[tr]).to(device)
        # Normalisation statistics come from the training split only.
        self.mean = float(self.Xtr.mean())
        self.std = float(self.Xtr.std())
        self.sets = {}
        for name in ("val", "test"):
            m = split == name
            self.sets[name] = (self._norm(self._to(X[m], device)),
                               torch.from_numpy(y[m]).to(device))
        self.train_counts = np.bincount(y[tr], minlength=NCLS)

    @staticmethod
    def _to(arr, device):
        return torch.from_numpy(arr).to(device).float().div_(255.).unsqueeze(1)

    def _norm(self, t):
        return (t - self.mean) / self.std

    def augment(self, xb, gen, rot_deg=12., scale=0.10, shift=0.08,
                erase_p=0.25, erase_frac=0.25):
        """Flip + small affine jitter + per-sample random erasing, all batched.

        One affine warp carries rotation, scale and translation together, so the
        image is resampled once rather than three times.
        """
        n = xb.shape[0]
        dev = xb.device
        flip = torch.rand(n, device=dev, generator=gen) < 0.5
        xb = torch.where(flip[:, None, None, None], torch.flip(xb, [3]), xb)

        ang = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * (rot_deg * math.pi / 180)
        sc = 1.0 + (torch.rand(n, device=dev, generator=gen) * 2 - 1) * scale
        tx = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * shift
        ty = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * shift
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos, -sin, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin, cos, ty
        grid = F.affine_grid(theta, (n, 1, 48, 48), align_corners=False)
        xb = F.grid_sample(xb, grid, align_corners=False, padding_mode="reflection")
        xb = self._norm(xb)

        # Random erasing with an independent rectangle per sample. Sharing one
        # rectangle across the batch is a subtle and common bug: it correlates
        # the occlusion with the batch rather than the image.
        H = W = 48
        h = max(1, int(H * erase_frac)); w = max(1, int(W * erase_frac))
        hit = torch.rand(n, device=dev, generator=gen) < erase_p
        top = torch.randint(0, H - h + 1, (n,), device=dev, generator=gen)
        left = torch.randint(0, W - w + 1, (n,), device=dev, generator=gen)
        rows = torch.arange(H, device=dev)[None, :]
        cols = torch.arange(W, device=dev)[None, :]
        rmask = (rows >= top[:, None]) & (rows < (top + h)[:, None])
        cmask = (cols >= left[:, None]) & (cols < (left + w)[:, None])
        box = (rmask[:, :, None] & cmask[:, None, :]) & hit[:, None, None]
        return xb.masked_fill(box.unsqueeze(1), 0.0)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def _block(cin, cout, nconv=2, pool=True):
    layers = []
    for k in range(nconv):
        layers += [nn.Conv2d(cin if k == 0 else cout, cout, 3, padding=1, bias=False),
                   nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class FERNet(nn.Module):
    """Compact VGG-style CNN sized for 48x48 greyscale input.

    Two deliberate choices, both for the analysis rather than the leaderboard:

    * global average pooling into a single linear layer, so the classifier is
      linear in a 384-d embedding -- that makes Grad-CAM exact for this head and
      lets us inspect class weight vectors directly;
    * no pooling after the last conv block, leaving 6x6 feature maps instead of
      3x3. At 48x48 input a 3x3 map cannot distinguish brow from mouth, which is
      precisely the distinction this study needs.
    """

    def __init__(self, widths=(48, 96, 192, 384), p_feat=0.25, p_head=0.4, ncls=NCLS):
        super().__init__()
        w1, w2, w3, w4 = widths
        self.features = nn.Sequential(
            _block(1, w1, nconv=1),      # 48 -> 24
            _block(w1, w2),              # 24 -> 12
            _block(w2, w3),              # 12 -> 6
            nn.Dropout(p_feat),
            _block(w3, w4, pool=False),  # stays 6x6
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p_head)
        self.fc = nn.Linear(w4, ncls)

    def forward(self, x, return_parts=False):
        fmap = self.features(x)
        emb = self.pool(fmap).flatten(1)
        logits = self.fc(self.drop(emb))
        if return_parts:
            return logits, emb, fmap
        return logits


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
@dataclass
class TrainCfg:
    epochs: int = 40
    batch_size: int = 256
    lr: float = 0.08
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    pct_start: float = 0.25
    seed: int = 0
    logit_adjust_tau: float = 0.0   # 0 = plain ERM; >0 = prior-corrected loss
    class_weighted: bool = False
    ema_decay: float = 0.0


class LogitAdjustedCE(nn.Module):
    """Cross-entropy with Menon et al. (2021) logit adjustment.

    Adding tau*log(prior) to the logits *inside* the loss trains the network
    toward the balanced-error optimum, instead of reweighting gradients the way
    class weights do. We use it as an intervention on the class prior: if the
    fear->sad asymmetry is driven by the prior, correcting the prior should move
    it, and if it is driven by appearance, it should not.
    """

    def __init__(self, counts, tau=1.0, label_smoothing=0.0, device="cpu"):
        super().__init__()
        prior = np.asarray(counts, dtype=np.float64) / float(np.sum(counts))
        adj = tau * np.log(np.clip(prior, 1e-12, None))
        self.register_buffer("adj", torch.tensor(adj, dtype=torch.float32, device=device))
        self.ls = label_smoothing

    def forward(self, logits, target):
        return F.cross_entropy(logits + self.adj, target, label_smoothing=self.ls)


@torch.no_grad()
def evaluate(model, Xn, y, batch=512, tta=False):
    model.eval()
    logits = []
    for i in range(0, len(Xn), batch):
        xb = Xn[i:i + batch]
        out = model(xb).float()
        if tta:                      # horizontal flip averaging, in logit space
            out = 0.5 * (out + model(torch.flip(xb, [3])).float())
        logits.append(out)
    logits = torch.cat(logits)
    pred = logits.argmax(1)
    return {
        "acc": float((pred == y).float().mean()),
        "logits": logits.cpu().numpy(),
        "pred": pred.cpu().numpy(),
        "true": y.cpu().numpy(),
    }


def train_model(data: GPUTensors, cfg: TrainCfg, device, log_every=5, verbose=True):
    set_seed(cfg.seed)
    gen = torch.Generator(device=device); gen.manual_seed(cfg.seed)
    model = FERNet().to(device)

    if cfg.logit_adjust_tau > 0:
        crit = LogitAdjustedCE(data.train_counts, cfg.logit_adjust_tau,
                               cfg.label_smoothing, device).to(device)
    elif cfg.class_weighted:
        w = torch.tensor(data.train_counts.sum() / (NCLS * data.train_counts),
                         dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9,
                          nesterov=True, weight_decay=cfg.weight_decay)
    N = len(data.Xtr)
    steps = N // cfg.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, cfg.lr, epochs=cfg.epochs, steps_per_epoch=steps, pct_start=cfg.pct_start)

    Xva, yva = data.sets["val"]
    history = []
    best = {"acc": -1.0, "epoch": -1, "state": None}
    for ep in range(cfg.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(N, device=device, generator=gen)
        running = 0.0
        for s in range(steps):
            idx = perm[s * cfg.batch_size:(s + 1) * cfg.batch_size]
            xb = data.augment(data.Xtr[idx], gen)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), data.ytr[idx])
            loss.backward()
            opt.step(); sched.step()
            running += float(loss.detach())
        va = evaluate(model, Xva, yva)
        history.append({"epoch": ep, "loss": running / steps, "val_acc": va["acc"],
                        "lr": sched.get_last_lr()[0], "secs": time.time() - t0})
        # Model selection on PublicTest only; PrivateTest stays sealed.
        if va["acc"] > best["acc"]:
            best = {"acc": va["acc"], "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if verbose and (ep % log_every == 0 or ep == cfg.epochs - 1):
            h = history[-1]
            print(f"  epoch {ep:3d}  loss {h['loss']:.4f}  val {h['val_acc']:.4f}  "
                  f"lr {h['lr']:.4f}  {h['secs']:.0f}s")
    model.load_state_dict(best["state"])
    return model, history, best


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def confusion(true, pred, ncls=NCLS):
    cm = np.zeros((ncls, ncls), dtype=np.int64)
    for a, b in zip(true, pred):
        cm[a, b] += 1
    return cm


def row_normalise(cm):
    return cm / np.clip(cm.sum(1, keepdims=True), 1, None)


def asymmetry(cm, a: str, b: str):
    """Two distinct asymmetry measures for one off-diagonal pair, plus an exact test.

    These answer different questions and can disagree, so both are reported:

    * ``count_ratio`` = cm[a,b] / cm[b,a] -- raw misclassification counts. This is
      the quantity McNemar's test is about. Conditional on n = cm[a,b] + cm[b,a],
      symmetric confusion implies cm[a,b] ~ Binomial(n, 1/2), so the exact
      binomial test is an exact test of H0 with no asymptotic approximation.
      But it is sensitive to how many images of each class the split contains.
    * ``rate_ratio`` = P(b|a) / P(a|b) -- conditional error *rates*, normalised by
      the support of each class. This is the quantity to quote when the two
      classes have different support, which is the case here (FER-2013's
      PublicTest holds 496 fear images but 653 sad ones), because it answers
      "given a fear face, how likely is a sad prediction?" rather than "how many
      fear->sad errors happened?".

    The exact p-value tests the counts, and is reported alongside both. The
    confidence interval accompanies the measure it belongs to.
    """
    from scipy.stats import binomtest
    i, j = IDX[a], IDX[b]
    ab, ba = int(cm[i, j]), int(cm[j, i])
    n_a, n_b = int(cm[i].sum()), int(cm[j].sum())
    n = ab + ba
    rate_ab = ab / n_a if n_a else float("nan")
    rate_ba = ba / n_b if n_b else float("nan")
    out = {"a": a, "b": b, "a_to_b": ab, "b_to_a": ba, "n": n,
           "support_a": n_a, "support_b": n_b,
           "rate_a_to_b": rate_ab, "rate_b_to_a": rate_ba}
    if n == 0 or ab == 0 or ba == 0:
        out.update(count_ratio=float("nan"), rate_ratio=float("nan"),
                   ci=(float("nan"),) * 2,
                   p=binomtest(ab, max(n, 1), 0.5).pvalue if n else float("nan"))
        return out
    lo = math.log(ab / ba)
    se = math.sqrt(1 / ab + 1 / ba)
    out.update(count_ratio=ab / ba,
               rate_ratio=rate_ab / rate_ba if rate_ba else float("nan"),
               ci=(math.exp(lo - 1.96 * se), math.exp(lo + 1.96 * se)),
               p=binomtest(ab, n, 0.5).pvalue)
    return out


def bowker_symmetry(cm):
    """Bowker's omnibus test that the whole confusion matrix is symmetric."""
    from scipy.stats import chi2
    K = cm.shape[0]
    stat, df = 0.0, 0
    for i in range(K):
        for j in range(i + 1, K):
            s = cm[i, j] + cm[j, i]
            if s > 0:
                stat += (cm[i, j] - cm[j, i]) ** 2 / s
                df += 1
    return {"stat": float(stat), "df": df, "p": float(chi2.sf(stat, df))}


def bootstrap_ci(true, pred, fn, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap over test examples for any scalar metric."""
    rng = np.random.default_rng(seed)
    n = len(true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        vals[b] = fn(true[ix], pred[ix])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# --------------------------------------------------------------------------
# interpretability
# --------------------------------------------------------------------------
def grad_cam(model, x, target_idx, layer=None):
    """Grad-CAM for a batch, at the 6x6 resolution of the last conv block.

    For this architecture (GAP -> single linear layer) the Grad-CAM channel
    weights reduce exactly to the classifier weights for the target class, so
    the map is not an approximation of the head's behaviour -- it is the head's
    behaviour, spatially resolved.
    """
    model.eval()
    layer = layer or model.features[-1]
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0].detach()))
    try:
        model.zero_grad(set_to_none=True)
        out = model(x)
        if np.isscalar(target_idx):
            sel = out[:, int(target_idx)].sum()
        else:
            t = torch.as_tensor(target_idx, device=out.device, dtype=torch.long)
            sel = out.gather(1, t[:, None]).sum()
        sel.backward()
        acts, grads = store["a"].detach(), store["g"]
    finally:
        h1.remove(); h2.remove()
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts).sum(1, keepdim=True))
    cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
    up = F.interpolate(cam, size=(48, 48), mode="bilinear", align_corners=False)
    return up.squeeze(1).detach().cpu().numpy(), out.detach()


@torch.no_grad()
def occlusion_sensitivity(model, Xn, y, regions=REGIONS, fill=0.0, batch=512):
    """Mean drop in the true-class probability when each face region is masked.

    Reported per class, which is what makes it diagnostic: it answers "which
    part of the face is this class's evidence?" rather than "is the model
    looking at the face?".
    """
    model.eval()
    base = []
    for i in range(0, len(Xn), batch):
        p = model(Xn[i:i + batch]).softmax(1)
        base.append(p.gather(1, y[i:i + batch, None]).squeeze(1))
    base = torch.cat(base)

    out = {}
    for name, (rs, cs) in regions.items():
        drops = []
        for i in range(0, len(Xn), batch):
            xb = Xn[i:i + batch].clone()
            xb[:, :, rs, cs] = fill
            p = model(xb).softmax(1)
            drops.append(p.gather(1, y[i:i + batch, None]).squeeze(1))
        drops = base - torch.cat(drops)
        per_class = [float(drops[y == c].mean()) if int((y == c).sum()) else float("nan")
                     for c in range(NCLS)]
        out[name] = {"overall": float(drops.mean()), "per_class": per_class}
    return out


@torch.no_grad()
def embeddings(model, Xn, batch=512):
    model.eval()
    chunks = []
    for i in range(0, len(Xn), batch):
        _, emb, _ = model(Xn[i:i + batch], return_parts=True)
        chunks.append(emb.float().cpu())
    return torch.cat(chunks).numpy()


def save_json(obj, path):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, slice):
            return [o.start, o.stop]
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)
