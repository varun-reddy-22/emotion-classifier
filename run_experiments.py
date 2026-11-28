"""
run_experiments.py — produce the model artifacts the notebook analyses.

Training is the slow part of this study (~25 min per run on an M4 GPU), so the
runs happen here once and are cached under artifacts/. The notebook calls the
same fer_lib.train_model with the same TrainCfg and loads the cache when it is
present, so its numbers are exactly these numbers.

Runs:
  erm_seed{0,1,2}  plain cross-entropy, three seeds -- is the asymmetry stable?
  la_seed0         logit-adjusted loss, tau=1 -- does correcting the class prior
                   remove the asymmetry?
  hog_baseline     HOG + linear SVM -- is the asymmetry CNN-specific?
"""
import json
import os
import sys
import time

import numpy as np
import torch

import fer_lib as L

ART = "artifacts"
os.makedirs(ART, exist_ok=True)


def main():
    dev = L.pick_device()
    print(f"device: {dev} | torch {torch.__version__}", flush=True)

    X, y, split, names = L.load_cache("fer2013_cache.npz")
    keep, _ = L.leakage_free_mask(X, split)
    print(f"train rows after de-leaking: {keep.sum()} (dropped {(split=='train').sum()-keep.sum()})",
          flush=True)
    data = L.GPUTensors(X, y, split, dev, train_mask=keep)

    jobs = []
    for s in (0, 1, 2):
        jobs.append((f"erm_seed{s}", L.TrainCfg(epochs=40, seed=s)))
    jobs.append(("la_seed0", L.TrainCfg(epochs=40, seed=0, logit_adjust_tau=1.0)))

    for tag, cfg in jobs:
        ckpt = os.path.join(ART, f"{tag}.pt")
        if os.path.exists(ckpt):
            print(f"[skip] {tag} already cached", flush=True)
            continue
        print(f"\n=== {tag}  {cfg}", flush=True)
        t0 = time.time()
        model, history, best = L.train_model(data, cfg, dev, log_every=5)
        torch.save({"state": model.state_dict(), "cfg": vars(cfg),
                    "history": history, "best_epoch": best["epoch"],
                    "best_val": best["acc"]}, ckpt)
        va = L.evaluate(model, *data.sets["val"])
        cm = L.confusion(va["true"], va["pred"])
        asym = L.asymmetry(cm, "fear", "sad")
        print(f"[{tag}] best val {best['acc']:.4f} @ep{best['epoch']} "
              f"| fear->sad {asym['a_to_b']} vs sad->fear {asym['b_to_a']} "
              f"rate ratio {asym['rate_ratio']:.2f} p={asym['p']:.2e} "
              f"| {(time.time()-t0)/60:.1f} min", flush=True)

    # ---- classical baseline -------------------------------------------------
    hog_path = os.path.join(ART, "hog_baseline.json")
    if not os.path.exists(hog_path):
        print("\n=== HOG + linear SVM baseline", flush=True)
        from skimage.feature import hog
        from sklearn.svm import LinearSVC
        from sklearn.preprocessing import StandardScaler
        t0 = time.time()

        def feats(A):
            return np.stack([hog(a, orientations=8, pixels_per_cell=(6, 6),
                                 cells_per_block=(2, 2), block_norm="L2-Hys") for a in A])

        Ftr = feats(X[keep]); ytr = y[keep]
        out = {"dim": int(Ftr.shape[1])}
        sc = StandardScaler().fit(Ftr)
        clf = LinearSVC(C=0.01, max_iter=3000).fit(sc.transform(Ftr), ytr)
        for s in ("val", "test"):
            m = split == s
            P = clf.predict(sc.transform(feats(X[m])))
            cm = L.confusion(y[m], P)
            out[s] = {"acc": float((P == y[m]).mean()), "cm": cm.tolist(),
                      "asym_fear_sad": L.asymmetry(cm, "fear", "sad")}
            print(f"  {s}: acc {out[s]['acc']:.4f} "
                  f"fear->sad {out[s]['asym_fear_sad']['a_to_b']} "
                  f"sad->fear {out[s]['asym_fear_sad']['b_to_a']}", flush=True)
        out["secs"] = time.time() - t0
        L.save_json(out, hog_path)
        print(f"  saved in {out['secs']/60:.1f} min", flush=True)
    else:
        print("[skip] hog baseline cached", flush=True)

    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
