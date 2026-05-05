import warnings; warnings.filterwarnings("ignore")

import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
import torchvision.transforms as transforms
from sklearn.metrics import roc_curve
from sklearn.isotonic import IsotonicRegression

# paths
BASE       = Path(__file__).parent
PUB_PATH   = BASE / "pub.pt"
PRIV_PATH  = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

# dataset statistics
MEAN        = [0.7406, 0.5331, 0.7059]
STD         = [0.1491, 0.1864, 0.1301]
NUM_CLASSES = 9

# shadow model settings
N_SHADOW      = 64    # how many reference models to train
SHADOW_EPOCHS = 100   # epochs per reference model
SHADOW_FRAC   = 0.5   # each shadow sees half of the public pool
BATCH_TRAIN   = 128
BATCH_INFER   = 256

# attack hyperparameters
GAMMA     = 1.0                         # dominance threshold
A_GRID    = np.arange(0.0, 1.01, 0.1)  # sweep over the correction factor

CALIBRATE = False  # flip to True to run isotonic regression on top of the scores

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# these stubs are needed so torch.load can unpickle the saved datasets
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids = []; self.imgs = []; self.labels = []
        self.transform = transform
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        img = self.imgs[i]
        if self.transform: img = self.transform(img)
        return self.ids[i], img, self.labels[i]

class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform); self.membership = []
    def __getitem__(self, i):
        id_, img, lbl = super().__getitem__(i)
        return id_, img, lbl, self.membership[i]


# transforms
normalize      = transforms.Normalize(mean=MEAN, std=STD)
resize         = transforms.Resize(32)
eval_transform = transforms.Compose([resize, normalize])
aug_transform  = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
    normalize,
])


# load everything up front
print("Loading datasets ...")
pub_ds  = torch.load(PUB_PATH,  weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)

def preprocess(ds, name):
    print(f"  Preprocessing {name} ...")
    n    = len(ds.ids)
    to_t = transforms.ToTensor()
    if not isinstance(ds.imgs[0], torch.Tensor):
        raw = torch.stack([resize(to_t(ds.imgs[i])) for i in range(n)])
    else:
        raw = torch.stack([resize(ds.imgs[i]) for i in range(n)])
    imgs_eval = torch.stack([normalize(raw[i]) for i in range(n)])
    labels = torch.tensor([int(ds.labels[i]) for i in range(n)], dtype=torch.long)
    ids    = torch.tensor([int(ds.ids[i])    for i in range(n)], dtype=torch.long)
    return ids, raw, imgs_eval, labels

pub_ids,  pub_raw,  pub_eval,  pub_labels  = preprocess(pub_ds,  "pub.pt")
priv_ids, priv_raw, priv_eval, priv_labels = preprocess(priv_ds, "priv.pt")

pub_memb = torch.tensor([int(pub_ds.membership[i]) for i in range(len(pub_ds.ids))], dtype=torch.long)
pub_m    = pub_memb.numpy()   # 1 = member, 0 = non-member

N_pub  = len(pub_ids)
N_priv = len(priv_ids)

print(f"pub.pt : {N_pub} samples  (members={pub_m.sum()}, non-members={(pub_m==0).sum()})")
print(f"priv.pt: {N_priv} samples")


# model construction and helpers
def build_model():
    m = resnet18(weights=None)
    m.conv1   = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = torch.nn.Identity()
    m.fc      = torch.nn.Linear(512, NUM_CLASSES)
    return m

@torch.no_grad()
def get_probs(model, imgs: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    # returns the softmax probability at the correct class for every sample
    model.eval()
    out = []
    for s in range(0, len(imgs), BATCH_INFER):
        e    = min(s + BATCH_INFER, len(imgs))
        lg   = model(imgs[s:e].to(device))
        prob = F.softmax(lg, dim=1)
        idx  = labels[s:e].to(device)
        out.append(prob[torch.arange(len(idx)), idx].cpu())
    return torch.cat(out).numpy()

class AugDataset(Dataset):
    def __init__(self, imgs, labels):
        self.imgs, self.labels = imgs, labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return aug_transform(self.imgs[i]), self.labels[i]

def train_shadow(imgs_subset: torch.Tensor,
                 labels_subset: torch.Tensor,
                 epochs: int,
                 batch_size: int):
    ds     = AugDataset(imgs_subset, labels_subset)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        num_workers=4, pin_memory=True)
    m      = build_model().to(device)
    opt    = optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sch    = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    m.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(m(x), y).backward()
            opt.step()
        sch.step()
    return m.eval()

def tpr_at_fpr(y_true, scores, target_fpr=0.05):
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = min(np.searchsorted(fpr, target_fpr), len(tpr) - 1)
    return float(tpr[idx])


# ---- target model ----
print("\nTarget model")
target = build_model()
target.load_state_dict(torch.load(MODEL_PATH, map_location=device))
target.to(device).eval()

print("Computing target probabilities ...")
pub_t_probs  = get_probs(target, pub_eval,  pub_labels)   # (N_pub,)
priv_t_probs = get_probs(target, priv_eval, priv_labels)  # (N_priv,)

print(f"  member mean   P(x|theta): {pub_t_probs[pub_m==1].mean():.4f}")
print(f"  non-member mean P(x|theta): {pub_t_probs[pub_m==0].mean():.4f}")
print(f"  Raw confidence TPR@5%FPR baseline: {tpr_at_fpr(pub_m, pub_t_probs):.4f}")


# ---- train shadow / reference models ----
# Sample from the full public pool so each point ends up in ~50% of the shadows.
# Using only members would bias the inclusion fractions and break the ratio estimator.
print(f"\nTraining {N_SHADOW} shadow models ...")
all_idx  = np.arange(N_pub)
n_train  = int(SHADOW_FRAC * N_pub)   # half of public per shadow

shadow_probs_pub  = np.zeros((N_SHADOW, N_pub),  dtype=np.float32)
shadow_probs_priv = np.zeros((N_SHADOW, N_priv), dtype=np.float32)
shadow_in         = np.zeros((N_SHADOW, N_pub),  dtype=bool)

for s in range(N_SHADOW):
    t0  = time.time()
    rng = np.random.default_rng(SEED + s)

    chosen = rng.choice(all_idx, size=n_train, replace=False)
    shadow_in[s, chosen] = True

    sm = train_shadow(pub_raw[chosen], pub_labels[chosen], SHADOW_EPOCHS, BATCH_TRAIN)
    shadow_probs_pub[s]  = get_probs(sm, pub_eval,  pub_labels)
    shadow_probs_priv[s] = get_probs(sm, priv_eval, priv_labels)

    del sm
    if device == 'cuda':
        torch.cuda.empty_cache()

    in_flag  = shadow_in[s]
    inc_frac = in_flag.mean()
    print(f"  [{s+1:2d}/{N_SHADOW}]  {time.time()-t0:.0f}s | "
          f"inclusion fraction={inc_frac:.3f}  "
          f"in-mean P={shadow_probs_pub[s][in_flag].mean():.4f}  "
          f"out-mean P={shadow_probs_pub[s][~in_flag].mean():.4f}")

# quick check that every public point was included in roughly half the shadows
inc_per_point = shadow_in.mean(axis=0)
print(f"\nInclusion fraction per public point: "
      f"mean={inc_per_point.mean():.3f}  "
      f"min={inc_per_point.min():.3f}  "
      f"max={inc_per_point.max():.3f}  "
      f"(target={SHADOW_FRAC:.2f})")


# ---- build the OUT-only mean for each point ----
# For public points, only average over shadows that did NOT see that point.
# For private points every shadow is an "out" model, so just take the full mean.
print("\nComputing OUT-only mean probabilities ...")

pub_mean_out  = np.empty(N_pub,  dtype=np.float32)
for j in range(N_pub):
    out_mask = ~shadow_in[:, j]
    vals     = shadow_probs_pub[out_mask, j]
    if len(vals) == 0:
        vals = shadow_probs_pub[:, j]
    pub_mean_out[j] = vals.mean()

# private points were never part of any shadow training set
priv_mean_out = shadow_probs_priv.mean(axis=0).astype(np.float32)

print(f"  pub  mean_out: member={pub_mean_out[pub_m==1].mean():.4f}  "
      f"non-member={pub_mean_out[pub_m==0].mean():.4f}")
print(f"  priv mean_out: {priv_mean_out.mean():.4f}")


# ---- RMIA scoring functions ----
#
# The offline proxy for the population likelihood is:
#   P_hat(x; a) = ((1+a)/2) * mean_out(x) + ((1-a)/2)
#
# When a=1 this is just mean_out; when a=0 it's 0.5 (fully uniform).
# The a parameter interpolates between the two and is tuned on public labels.
#
# The membership score for a query x is the fraction of reference points z
# that x beats in terms of the likelihood ratio:
#   r(x) = target_prob(x) / P_hat(x; a)
#   score(x) = mean_z[r(x) > gamma * r(z)]

def offline_proxy(mean_out: np.ndarray, a: float) -> np.ndarray:
    return ((1.0 + a) / 2.0) * mean_out + ((1.0 - a) / 2.0)

def rmia_scores_pub(target_probs: np.ndarray,
                    mean_out: np.ndarray,
                    a: float,
                    gamma: float) -> np.ndarray:
    # leave-one-out: when scoring point j, exclude j from the reference pool Z
    px  = offline_proxy(mean_out, a)
    rx  = target_probs / np.clip(px, 1e-8, 1.0)

    N       = len(rx)
    dom_all = (rx[:, None] > gamma * rx[None, :]) 
    row_sum = dom_all.sum(axis=1).astype(np.float32)
    # subtract the self-comparison term (usually 0 when gamma >= 1)
    self_dom = (rx > gamma * rx).astype(np.float32)
    scores   = (row_sum - self_dom) / (N - 1)
    return scores

def rmia_scores_priv(target_probs_x: np.ndarray,
                     mean_out_x: np.ndarray,
                     z_target: np.ndarray,
                     z_mean_out: np.ndarray,
                     a: float,
                     gamma: float) -> np.ndarray:
    # for private points, Z is the fixed pool of public non-members
    px  = offline_proxy(mean_out_x, a)
    pz  = offline_proxy(z_mean_out, a)
    rx  = target_probs_x / np.clip(px, 1e-8, 1.0)
    rz  = z_target       / np.clip(pz, 1e-8, 1.0)
    scores = (rx[:, None] > gamma * rz[None, :]).mean(axis=1)
    return scores.astype(np.float32)


# use public non-members as the reference pool Z when scoring private points
z_idx      = np.where(pub_m == 0)[0]
z_target   = pub_t_probs[z_idx]
z_mean_out = pub_mean_out[z_idx]

print(f"\nReference pool Z: {len(z_idx)} public non-members")


# ---- tune a on the labeled public set ----
# rmia_scores_pub is O(N^2) so this can be slow on large public sets,
# but it's just a grid search so it runs once
print(f"\nGrid search over a (gamma={GAMMA}) ...")

best_tpr_a = -1.0
best_a     = 0.3

for a in A_GRID:
    pub_scores_a = rmia_scores_pub(pub_t_probs, pub_mean_out, a=a, gamma=GAMMA)
    tpr_a        = tpr_at_fpr(pub_m, pub_scores_a)
    marker       = " <--" if tpr_a > best_tpr_a else ""
    print(f"  a={a:.1f}  TPR@5%FPR={tpr_a:.4f}{marker}")
    if tpr_a > best_tpr_a:
        best_tpr_a    = tpr_a
        best_a        = a
        best_pub_rmia = pub_scores_a.copy()

print(f"\nBest a={best_a:.1f}  TPR@5%FPR={best_tpr_a:.4f}")


print(f"\nBaseline raw confidence TPR@5%FPR: {tpr_at_fpr(pub_m, pub_t_probs):.4f}")
print(f"RMIA (a={best_a:.1f})     TPR@5%FPR: {best_tpr_a:.4f}")


# ---- score private points ----
print(f"\nScoring private points (a={best_a:.1f}, gamma={GAMMA}) ...")
priv_rmia = rmia_scores_priv(
    priv_t_probs, priv_mean_out,
    z_target, z_mean_out,
    a=best_a, gamma=GAMMA,
)
print(f"  priv RMIA score: min={priv_rmia.min():.4f}  "
      f"max={priv_rmia.max():.4f}  "
      f"mean={priv_rmia.mean():.4f}")


# ---- optional isotonic calibration ----
if CALIBRATE:
    print("\nIsotonic calibration ...")
    iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
    iso.fit(best_pub_rmia, pub_m)
    pub_cal  = np.clip(iso.predict(best_pub_rmia), 0.0, 1.0)
    priv_cal = np.clip(iso.predict(priv_rmia),     0.0, 1.0)
    print(f"  Calibrated TPR@5%FPR on pub.pt : {tpr_at_fpr(pub_m, pub_cal):.4f}")
    final_scores = priv_cal
else:
    final_scores = priv_rmia


# ---- write submission ----
df = pd.DataFrame({
    "id":    [str(i) for i in priv_ids.numpy()],
    "score": final_scores,
})
df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved {len(df)} predictions -> {OUTPUT_CSV}")
print(f"Score range: {df['score'].min():.4f} - {df['score'].max():.4f}")
