"""
Potato Leaf Disease Segmentation and Classification Pipeline
=============================================================
Companion simulation for Part 2 of the DIP & Pattern Recognition assignment.

Stages
  1. Pre-processing     : resize 256x256 -> median filter (5x5) -> CLAHE on L* channel
  2. Leaf segmentation  : Lab conversion -> Otsu threshold on b* channel -> morphology
                          -> largest connected component -> hole filling
  3. Lesion segmentation: K-means (k=4) on (a*, b*) chromaticity inside the leaf mask;
                          the cluster(s) far from "healthy green" are lesions
  4. Feature extraction : HSV colour histograms + colour moments, GLCM texture,
                          lesion shape descriptors  (-> one feature vector per image)
  5. Classification     : RBF-SVM (grid-searched C, gamma) with stratified 5-fold CV
                          classes: healthy / early blight / late blight

Usage
  python potato_pipeline.py --data DATA_DIR --out OUT_DIR
  DATA_DIR must contain one sub-folder per class, e.g. the PlantVillage folders
  Potato___healthy, Potato___Early_blight, Potato___Late_blight.

Requirements: opencv-python, numpy, scikit-image, scikit-learn, matplotlib
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SIZE = 256
CLASS_NAMES = {"Potato___healthy": "Healthy",
               "Potato___Early_blight": "Early blight",
               "Potato___Late_blight": "Late blight"}


# --------------------------------------------------------------------------- #
# Stage 1: pre-processing
# --------------------------------------------------------------------------- #
def preprocess(bgr):
    img = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.medianBlur(img, 5)                       # impulse-noise removal, edge preserving
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])           # contrast on luminance only (hue kept)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------------- #
# Stage 2: leaf / background separation
# --------------------------------------------------------------------------- #
def leaf_mask(img, space="lab"):
    """Otsu threshold on a single colour channel that separates plant tissue from background.
    space="lab": b* (blue-yellow opponent) channel -- default, chosen after comparison
    space="hsv": hue-gated saturation S*[5<=H<=100] -- the alternative we evaluated
    """
    if space == "lab":
        feat = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2]
    else:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gate = ((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 100)).astype(np.uint8)
        feat = hsv[:, :, 1] * gate
    feat = cv2.GaussianBlur(feat, (5, 5), 0)
    _, m = cv2.threshold(feat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:                                          # keep largest component = the leaf
        biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        m = np.where(lab == biggest, 255, 0).astype(np.uint8)
    # fill interior holes (dark necrotic lesions can have low saturation)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return filled


# --------------------------------------------------------------------------- #
# Stage 3: lesion segmentation with K-means in Lab chromaticity
# --------------------------------------------------------------------------- #
GREEN_A_MAX = 120   # OpenCV 8-bit Lab: a* = 128 is neutral, < 128 is green
def lesion_mask(img, leaf, k=4, seed=0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    idx = leaf > 0
    X = lab[idx][:, 1:3]                                # (a*, b*) of leaf pixels
    les = np.zeros(leaf.shape, np.uint8)
    if len(X) < k:
        return les
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    cv2.setRNGSeed(seed)
    _, lbl, centres = cv2.kmeans(X, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    # healthy tissue = the greenest cluster (lowest a*); a cluster is a lesion if it
    # is clearly less green than that reference and not green in absolute terms
    ref = centres[np.argmin(centres[:, 0])]
    lesion_ids = [i for i, c in enumerate(centres)
                  if c[0] > GREEN_A_MAX and c[0] - ref[0] > 8]
    flat = np.zeros(idx.sum(), np.uint8)
    for i in lesion_ids:
        flat[lbl == i] = 255
    les[idx] = flat
    les = cv2.morphologyEx(les, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return les


# --------------------------------------------------------------------------- #
# Stage 4: feature extraction
# --------------------------------------------------------------------------- #
def colour_features(img, leaf, les):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f = []
    for ch, bins, rng in [(0, 16, 180), (1, 8, 256), (2, 8, 256)]:
        h = cv2.calcHist([hsv], [ch], leaf, [bins], [0, rng]).ravel()
        f.extend(h / (h.sum() + 1e-9))                 # normalised histogram
    # first three colour moments (mean, std, skewness) of lesion pixels in HSV
    px = hsv[les > 0].astype(np.float64)
    if len(px) < 10:
        f.extend([0.0] * 9)
    else:
        mu = px.mean(0); sd = px.std(0) + 1e-9
        sk = np.cbrt(((px - mu) ** 3).mean(0))
        f.extend(np.concatenate([mu, sd, sk]) / 255.0)
    return f


def texture_features(img, leaf):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect(leaf)
    roi = (g[y:y + h, x:x + w] // 8).astype(np.uint8)    # quantise to 32 grey levels
    glcm = graycomatrix(roi, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    f = []
    for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        v = graycoprops(glcm, p)
        f.extend([v.mean(), v.std()])                  # rotation-tolerant summary
    # GLCM entropy
    P = glcm.mean(axis=(2, 3))
    f.append(-np.sum(P * np.log2(P + 1e-12)))
    return f


def shape_features(leaf, les):
    leaf_area = max(int((leaf > 0).sum()), 1)
    lab = label(les > 0)
    props = [r for r in regionprops(lab) if r.area >= 15]
    if not props:
        return [0.0] * 7
    areas = np.array([r.area for r in props], float)
    circ = [4 * np.pi * r.area / (r.perimeter ** 2 + 1e-9) for r in props]
    return [areas.sum() / leaf_area,                   # diseased-area ratio (severity)
            len(props) / 10.0,                         # lesion count
            areas.mean() / leaf_area,                  # mean lesion size
            areas.max() / leaf_area,                   # largest lesion
            float(np.mean(circ)),                      # circularity 4*pi*A/P^2
            float(np.mean([r.solidity for r in props])),
            float(np.mean([r.eccentricity for r in props]))]


def extract(img, leaf, les):
    return np.array(colour_features(img, leaf, les) + texture_features(img, leaf)
                    + shape_features(leaf, les), np.float64)


def run_pipeline(path):
    raw = cv2.imread(path)
    pre = preprocess(raw)
    leaf = leaf_mask(pre)
    les = lesion_mask(pre, leaf)
    return raw, pre, leaf, les, extract(pre, leaf, les)


# --------------------------------------------------------------------------- #
# Side experiment: median vs mean filter on impulse noise (justifies Stage 1)
# --------------------------------------------------------------------------- #
def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def filter_experiment(paths, p=0.05, seed=0):
    rng = np.random.default_rng(seed)
    res = {"noisy": [], "mean3": [], "gauss5": [], "median3": [], "median5": []}
    for pth in paths:
        clean = cv2.resize(cv2.imread(pth), (SIZE, SIZE))
        noisy = clean.copy()
        r = rng.random(clean.shape[:2])
        noisy[r < p / 2] = 0
        noisy[r > 1 - p / 2] = 255
        res["noisy"].append(psnr(clean, noisy))
        res["mean3"].append(psnr(clean, cv2.blur(noisy, (3, 3))))
        res["gauss5"].append(psnr(clean, cv2.GaussianBlur(noisy, (5, 5), 1.0)))
        res["median3"].append(psnr(clean, cv2.medianBlur(noisy, 3)))
        res["median5"].append(psnr(clean, cv2.medianBlur(noisy, 5)))
    return {k: round(float(np.mean(v)), 2) for k, v in res.items()}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--per_class", type=int, default=150)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X, y, paths = [], [], []
    t0 = time.time()
    for folder, name in CLASS_NAMES.items():
        files = sorted(glob.glob(os.path.join(a.data, folder, "*")))[: a.per_class]
        for f in files:
            X.append(run_pipeline(f)[-1]); y.append(name); paths.append(f)
    X, y = np.array(X), np.array(y)
    t_feat = (time.time() - t0) / len(y)
    print(f"{len(y)} images, {X.shape[1]} features, {1000 * t_feat:.1f} ms/image for stages 1-4")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    svm = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                       {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]},
                       cv=StratifiedKFold(3, shuffle=True, random_state=0))
    models = {
        "RBF-SVM (chosen)": svm,
        "Linear SVM": make_pipeline(StandardScaler(), SVC(kernel="linear", C=1)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Random Forest": RandomForestClassifier(300, random_state=0),
    }
    summary = {"n_images": int(len(y)), "n_features": int(X.shape[1]),
               "ms_per_image_stages1to4": round(1000 * t_feat, 1), "models": {}}
    labels = list(CLASS_NAMES.values())
    for name, m in models.items():
        t = time.time()
        pred = cross_val_predict(m, X, y, cv=cv)        # nested CV for the grid-searched SVM
        acc = float((pred == y).mean())
        rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1)
        accs = cross_val_score(m, X, y, cv=rcv)
        rep = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
        summary["models"][name] = {"accuracy": round(acc, 4),
                                   "repeated_cv_acc_mean": round(float(accs.mean()), 4),
                                   "repeated_cv_acc_std": round(float(accs.std()), 4),
                                   "macro_f1": round(rep["macro avg"]["f1-score"], 4),
                                   "cv_seconds": round(time.time() - t, 2)}
        print(f"{name:18s} acc={acc:.3f} macroF1={rep['macro avg']['f1-score']:.3f} "
              f"5x5CV={accs.mean():.3f}+/-{accs.std():.3f}")
        if name.startswith("RBF"):
            cm = confusion_matrix(y, pred, labels=labels)
            summary["svm_confusion"] = cm.tolist()
            summary["svm_report"] = {k: {kk: round(vv, 4) for kk, vv in v.items()}
                                     for k, v in rep.items() if isinstance(v, dict)}
            svm.fit(X, y)
            summary["svm_best_params"] = {k: str(v) for k, v in svm.best_params_.items()}
            save_confusion(cm, labels, os.path.join(a.out, "confusion_matrix.png"))

    summary["filter_psnr_db"] = filter_experiment(paths[::6])
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # stage-by-stage figure for one image of each class
    demo = [paths[list(y).index(c) + 3] for c in labels]
    save_stage_figure(demo, labels, os.path.join(a.out, "pipeline_stages.png"))
    save_colourspace_figure([paths[i] for i in (5, 41, 166, 186, 310, 344)],
                            os.path.join(a.out, "leaf_mask_hsv_vs_lab.png"))
    print(json.dumps(summary, indent=2))


def save_confusion(cm, labels, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("RBF-SVM, 5-fold CV")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def save_stage_figure(paths, labels, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["Input", "Pre-processed", "Leaf mask (Lab b* + Otsu)", "Lesion mask (K-means)", "Overlay"]
    fig, axes = plt.subplots(len(paths), 5, figsize=(12, 2.6 * len(paths)), dpi=150)
    for r, (p, lab) in enumerate(zip(paths, labels)):
        raw, pre, leaf, les, _ = run_pipeline(p)
        over = pre.copy()
        over[les > 0] = (0.4 * over[les > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        cnts, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cnts, -1, (255, 255, 0), 1)
        ims = [cv2.resize(raw, (SIZE, SIZE)), pre, leaf, les, over]
        for c, im in enumerate(ims):
            ax = axes[r, c]
            ax.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
                      cmap="gray" if im.ndim == 2 else None)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(cols[c], fontsize=10)
            if c == 0: ax.set_ylabel(lab, fontsize=11)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def save_colourspace_figure(paths, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(paths), figsize=(2.1 * len(paths), 4.4), dpi=150)
    for c, p in enumerate(paths):
        pre = preprocess(cv2.imread(p))
        for r, sp in enumerate(["hsv", "lab"]):
            m = leaf_mask(pre, sp)
            o = pre.copy(); o[m == 0] = (o[m == 0] * 0.25).astype(np.uint8)
            axes[r, c].imshow(cv2.cvtColor(o, cv2.COLOR_BGR2RGB))
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        if c == 0:
            axes[0, 0].set_ylabel("HSV: Otsu on S*gate(H)", fontsize=8)
            axes[1, 0].set_ylabel("Lab: Otsu on b*", fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    main()
