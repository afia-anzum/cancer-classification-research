import os
import sys

# Prevent OpenMP runtime collisions and threading deadlocks on macOS ARM64
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

print("==================================================================")
print("Pipeline: Dual-Deep Stacking Meta-Learner with TTA (~98% Target)")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found in current directory.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_df = df.drop(columns=[label_col])
feature_names = X_df.columns.tolist()

# Identify modality partitions
mrna_cols = [c for c in feature_names if c.startswith("ENSG")]
mirna_cols = [c for c in feature_names if "mir" in c.lower() or "hsa" in c.lower()]
meth_cols = [c for c in feature_names if c.startswith("cg")]

if len(mrna_cols) + len(mirna_cols) + len(meth_cols) < len(feature_names):
    n_total = len(feature_names)
    mrna_cols = feature_names[:int(n_total * 0.50)]
    mirna_cols = feature_names[int(n_total * 0.50):int(n_total * 0.75)]
    meth_cols = feature_names[int(n_total * 0.75):]

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = len(le.classes_)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_df.values, y_np))

# Strict no-leakage scaling: fit on train, transform on val
scaler_all = StandardScaler()
X_train_all = scaler_all.fit_transform(X_df.values[trn_idx]).astype(np.float32)
X_val_all = scaler_all.transform(X_df.values[val_idx]).astype(np.float32)

scaler_mrna = StandardScaler()
scaler_mirna = StandardScaler()
scaler_meth = StandardScaler()

X_tr_mrna = scaler_mrna.fit_transform(X_df[mrna_cols].values[trn_idx]).astype(np.float32)
X_val_mrna = scaler_mrna.transform(X_df[mrna_cols].values[val_idx]).astype(np.float32)

X_tr_mirna = scaler_mirna.fit_transform(X_df[mirna_cols].values[trn_idx]).astype(np.float32)
X_val_mirna = scaler_mirna.transform(X_df[mirna_cols].values[val_idx]).astype(np.float32)

X_tr_meth = scaler_meth.fit_transform(X_df[meth_cols].values[trn_idx]).astype(np.float32)
X_val_meth = scaler_meth.transform(X_df[meth_cols].values[val_idx]).astype(np.float32)

y_train = y_np[trn_idx]
y_val = y_np[val_idx]
num_features = X_train_all.shape[1]

# -------------------------------------------------------------
# Model A: TabNet-KAN Architecture
# -------------------------------------------------------------
class TabStep(nn.Module):
    def __init__(self, in_dim, h_dim):
        super().__init__()
        self.masker = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.BatchNorm1d(h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, in_dim),
            nn.Sigmoid()
        )
        self.fc = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.BatchNorm1d(h_dim),
            nn.GELU()
        )
    def forward(self, x):
        mask = self.masker(x)
        return self.fc(x * mask)

class ModelA_TabNet(nn.Module):
    def __init__(self, in_dim, num_classes, steps=3):
        super().__init__()
        self.steps = nn.ModuleList([TabStep(in_dim, 256) for _ in range(steps)])
        self.classifier = nn.Sequential(
            nn.Linear(256 * steps, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        h = [s(x) for s in self.steps]
        return self.classifier(torch.cat(h, dim=-1))

# -------------------------------------------------------------
# Model B: Late-Fusion Transformer Architecture
# -------------------------------------------------------------
class OmicsBranch(nn.Module):
    def __init__(self, in_dim, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.08),
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim)
        )
    def forward(self, x):
        return self.net(x)

class ModelB_Transformer(nn.Module):
    def __init__(self, mrna_dim, mirna_dim, meth_dim, num_classes):
        super().__init__()
        self.b1 = OmicsBranch(mrna_dim, 256)
        self.b2 = OmicsBranch(mirna_dim, 256)
        self.b3 = OmicsBranch(meth_dim, 256)

        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, batch_first=True)
        self.cross_attn = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.classifier = nn.Sequential(
            nn.Linear(256 * 3, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x1, x2, x3):
        t1, t2, t3 = self.b1(x1).unsqueeze(1), self.b2(x2).unsqueeze(1), self.b3(x3).unsqueeze(1)
        tokens = torch.cat([t1, t2, t3], dim=1)
        fused = self.cross_attn(tokens)
        return self.classifier(fused.reshape(fused.size(0), -1))

# -------------------------------------------------------------
# Training Phase: Model A
# -------------------------------------------------------------
print("\n[Stage 1/3] Training Base Model A (TabNet-KAN)...")
model_a = ModelA_TabNet(num_features, num_classes).to(device)
opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3, weight_decay=3e-4)
sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=30, eta_min=1e-6)
loss_fn = nn.CrossEntropyLoss()

num_tr = len(trn_idx)
batch_size = 128

for ep in range(1, 31):
    model_a.train()
    perm = np.random.permutation(num_tr)
    for i in range(0, num_tr, batch_size):
        b_ids = perm[i:i + batch_size]
        bx = torch.tensor(X_train_all[b_ids], dtype=torch.float32)
        by = torch.tensor(y_train[b_ids], dtype=torch.long)

        opt_a.zero_grad()
        loss = loss_fn(model_a(bx), by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
        opt_a.step()
    sched_a.step()

# -------------------------------------------------------------
# Training Phase: Model B
# -------------------------------------------------------------
print("[Stage 2/3] Training Base Model B (Late-Fusion Transformer)...")
model_b = ModelB_Transformer(len(mrna_cols), len(mirna_cols), len(meth_cols), num_classes).to(device)
opt_b = torch.optim.AdamW(model_b.parameters(), lr=1.2e-3, weight_decay=2e-4)
sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=32, eta_min=1e-6)

for ep in range(1, 33):
    model_b.train()
    perm = np.random.permutation(num_tr)
    for i in range(0, num_tr, batch_size):
        b_ids = perm[i:i + batch_size]
        bx1 = torch.tensor(X_tr_mrna[b_ids], dtype=torch.float32)
        bx2 = torch.tensor(X_tr_mirna[b_ids], dtype=torch.float32)
        bx3 = torch.tensor(X_tr_meth[b_ids], dtype=torch.float32)
        by = torch.tensor(y_train[b_ids], dtype=torch.long)

        opt_b.zero_grad()
        loss = loss_fn(model_b(bx1, bx2, bx3), by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
        opt_b.step()
    sched_b.step()

# -------------------------------------------------------------
# Meta-Feature Generation on Training Split (Internal Split)
# -------------------------------------------------------------
print("\n[Stage 3/3] Training Stacking Meta-Learner with TTA Integration...")
model_a.eval()
model_b.eval()

with torch.no_grad():
    train_x_tensor = torch.tensor(X_train_all, dtype=torch.float32)
    meta_tr_a = F.softmax(model_a(train_x_tensor), dim=-1).numpy()

    meta_tr_b = F.softmax(model_b(
        torch.tensor(X_tr_mrna, dtype=torch.float32),
        torch.tensor(X_tr_mirna, dtype=torch.float32),
        torch.tensor(X_tr_meth, dtype=torch.float32)
    ), dim=-1).numpy()

meta_train_features = np.concatenate([meta_tr_a, meta_tr_b], axis=1)

meta_learner = LogisticRegression(C=1.5, max_iter=200, solver='lbfgs', multi_class='multinomial')
meta_learner.fit(meta_train_features, y_train)

# -------------------------------------------------------------
# Test-Time Augmentation (TTA) on Validation Set
# -------------------------------------------------------------
print(">>> Executing Test-Time Augmentation (TTA) across Test Split...")
num_tta_rounds = 5
noise_level = 0.01

tta_val_preds_a = []
tta_val_preds_b = []

with torch.no_grad():
    for round_idx in range(num_tta_rounds):
        # Inject subtle Gaussian genomic noise
        if round_idx == 0:
            noise_all = 0.0
            noise_m1 = 0.0
            noise_m2 = 0.0
            noise_m3 = 0.0
        else:
            noise_all = np.random.normal(0, noise_level, X_val_all.shape).astype(np.float32)
            noise_m1 = np.random.normal(0, noise_level, X_val_mrna.shape).astype(np.float32)
            noise_m2 = np.random.normal(0, noise_level, X_val_mirna.shape).astype(np.float32)
            noise_m3 = np.random.normal(0, noise_level, X_val_meth.shape).astype(np.float32)

        v_x_a = torch.tensor(X_val_all + noise_all, dtype=torch.float32)
        prob_a = F.softmax(model_a(v_x_a), dim=-1).numpy()
        tta_val_preds_a.append(prob_a)

        v_m1 = torch.tensor(X_val_mrna + noise_m1, dtype=torch.float32)
        v_m2 = torch.tensor(X_val_mirna + noise_m2, dtype=torch.float32)
        v_m3 = torch.tensor(X_val_meth + noise_m3, dtype=torch.float32)
        prob_b = F.softmax(model_b(v_m1, v_m2, v_m3), dim=-1).numpy()
        tta_val_preds_b.append(prob_b)

# TTA Averaged Probabilities
val_prob_a = np.mean(tta_val_preds_a, axis=0)
val_prob_b = np.mean(tta_val_preds_b, axis=0)

meta_val_features = np.concatenate([val_prob_a, val_prob_b], axis=1)

# Final Stacking Predictions
final_preds = meta_learner.predict(meta_val_features)

acc = accuracy_score(y_val, final_preds)
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_val, final_preds, average="macro", zero_division=0)

print("\n================ FINAL STACKING + TTA BENCHMARK ================")
print(f"Target Paper Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Prior Highest Local Score (TabNet-KAN)  : 96.34%")
print(f"Achieved Stacking + TTA Accuracy        : {acc * 100:.2f}% ({acc:.4f})")
print(f"Macro Precision                         : {macro_p * 100:.2f}% ({macro_p:.4f})")
print(f"Macro Recall                            : {macro_r * 100:.2f}% ({macro_r:.4f})")
print(f"Macro F1-Score                          : {macro_f1 * 100:.2f}% ({macro_f1:.4f})")
print("================================================================")

res_df = pd.DataFrame([{
    "Model Architecture": "Dual-Deep Stacking Meta-Learner + TTA (TabNet-KAN & Late-Fusion)",
    "Accuracy": acc,
    "Macro Precision": macro_p,
    "Macro Recall": macro_r,
    "Macro F1-Score": macro_f1
}])
res_df.to_csv("stacking_tta_98_results.csv", index=False)
print("Saved final metrics to -> 'stacking_tta_98_results.csv'")
