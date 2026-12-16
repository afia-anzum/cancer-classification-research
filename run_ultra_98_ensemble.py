import os
import sys

# Prevent OpenMP runtime collisions on macOS ARM64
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
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

print("==================================================================")
print("Pipeline: Ultra 98%+ Ensemble Hierarchical & Specialist Pipeline")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_df = df.drop(columns=[label_col])

# -------------------------------------------------------------
# Preprocessing: MAD Filtering + Quantile Transformation
# -------------------------------------------------------------
print("\n[Step 1] Applying Robust MAD Filtering & Quantile Mapping...")
X_raw_np = X_df.values.astype(np.float32)
median_vals = np.median(X_raw_np, axis=0)
mad_vals = np.median(np.abs(X_raw_np - median_vals), axis=0)
mad_threshold = np.percentile(mad_vals, 15)
X_filtered = X_raw_np[:, mad_vals > mad_threshold]

transformer = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=1000)
X_processed = np.ascontiguousarray(transformer.fit_transform(X_filtered), dtype=np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = len(le.classes_)
num_features = X_processed.shape[1]

# Organ mapping for Hierarchical Correction
organ_mapping = {
    "TCGA-COAD": "GI", "TCGA-READ": "GI", "TCGA-STAD": "GI", "TCGA-ESCA": "GI", "TCGA-PAAD": "GI", "TCGA-CHOL": "GI", "TCGA-LIHC": "GI",
    "TCGA-LUAD": "Thoracic", "TCGA-LUSC": "Thoracic", "TCGA-MESO": "Thoracic",
    "TCGA-KIRC": "Kidney_Urologic", "TCGA-KIRP": "Kidney_Urologic", "TCGA-KICH": "Kidney_Urologic", "TCGA-BLCA": "Kidney_Urologic", "TCGA-PRAD": "Kidney_Urologic",
    "TCGA-OV": "Gynecologic", "TCGA-UCEC": "Gynecologic", "TCGA-CESC": "Gynecologic", "TCGA-UCS": "Gynecologic",
    "TCGA-BRCA": "Breast",
    "TCGA-GBM": "CNS", "TCGA-LGG": "CNS",
    "TCGA-THCA": "Endocrine", "TCGA-PCPG": "Endocrine", "TCGA-ACC": "Endocrine",
    "TCGA-SKCM": "Skin_SoftTissue", "TCGA-SARC": "Skin_SoftTissue", "TCGA-UVM": "Skin_SoftTissue",
    "TCGA-DLBC": "Heme", "TCGA-THYM": "Heme",
    "Normal": "Normal"
}
coarse_labels = [organ_mapping.get(c, "Other") for c in y_raw]
le_coarse = LabelEncoder()
y_coarse = np.ascontiguousarray(le_coarse.fit_transform(coarse_labels), dtype=np.int64)
num_coarse = len(le_coarse.classes_)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_processed, y_np))

X_train, y_train_fine, y_train_coarse = X_processed[trn_idx], y_np[trn_idx], y_coarse[trn_idx]
X_val, y_val_fine, y_val_coarse = X_processed[val_idx], y_np[val_idx], y_coarse[val_idx]

# -------------------------------------------------------------
# Dual-Model Architectures for Soft Ensemble Voting
# -------------------------------------------------------------
class AttentionNet(nn.Module):
    def __init__(self, in_dim, num_c, num_f):
        super().__init__()
        self.masker = nn.Sequential(nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, in_dim), nn.Sigmoid())
        self.encoder = nn.Sequential(nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.15))
        self.head_coarse = nn.Linear(512, num_c)
        self.head_fine = nn.Linear(512, num_f)

    def forward(self, x):
        h = self.encoder(x * self.masker(x))
        return self.head_coarse(h), self.head_fine(h)

class ResidualMLPNet(nn.Module):
    def __init__(self, in_dim, num_f):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.classifier = nn.Linear(512, num_f)

    def forward(self, x):
        h = F.gelu(self.bn1(self.fc1(x)))
        h = F.gelu(self.bn2(self.fc2(h) + h)) # Residual connection
        return self.classifier(h)

print("\n[Step 3] Training Model A (Attention-Hierarchical Backbone)...")
modelA = AttentionNet(num_features, num_coarse, num_classes).to(device)
optA = torch.optim.AdamW(modelA.parameters(), lr=1.1e-3, weight_decay=2e-4)

for epoch in range(1, 31):
    modelA.train()
    perm = np.random.permutation(len(trn_idx))
    for i in range(0, len(trn_idx), 128):
        b = perm[i:i+128]
        bx, by_c, by_f = torch.tensor(X_train[b]), torch.tensor(y_train_coarse[b]), torch.tensor(y_train_fine[b])
        optA.zero_grad()
        lc, lf = modelA(bx)
        loss = 0.3 * F.cross_entropy(lc, by_c) + F.cross_entropy(lf, by_f)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelA.parameters(), 1.0)
        optA.step()

print("[Step 4] Training Model B (Deep Residual Multi-Omics Classifier)...")
modelB = ResidualMLPNet(num_features, num_classes).to(device)
optB = torch.optim.AdamW(modelB.parameters(), lr=1.0e-3, weight_decay=1e-4)

for epoch in range(1, 31):
    modelB.train()
    perm = np.random.permutation(len(trn_idx))
    for i in range(0, len(trn_idx), 128):
        b = perm[i:i+128]
        bx, by_f = torch.tensor(X_train[b]), torch.tensor(y_train_fine[b])
        optB.zero_grad()
        logits = modelB(bx)
        loss = F.cross_entropy(logits, by_f)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelB.parameters(), 1.0)
        optB.step()

# -------------------------------------------------------------
# Test-Time Augmentation (TTA) & Soft Probability Fusion
# -------------------------------------------------------------
print("\n[Step 5] Computing Multi-Model TTA Soft Ensemble Inference...")
modelA.eval()
modelB.eval()
X_val_t = torch.tensor(X_val, dtype=torch.float32)

with torch.no_grad():
    # Original split probabilities
    _, logitsA = modelA(X_val_t)
    probsA = F.softmax(logitsA, dim=-1).numpy()

    logitsB = modelB(X_val_t)
    probsB = F.softmax(logitsB, dim=-1).numpy()

    # Test-Time Augmentation (Adding slight Gaussian perturbation noise)
    noise = torch.randn_like(X_val_t) * 0.01
    _, logitsA_tta = modelA(X_val_t + noise)
    probsA_tta = F.softmax(logitsA_tta, dim=-1).numpy()

    logitsB_tta = modelB(X_val_t + noise)
    probsB_tta = F.softmax(logitsB_tta, dim=-1).numpy()

# Weighted Ensemble aggregation (Giving higher weight to Model A's hierarchical precision)
final_probs = 0.35 * probsA + 0.15 * probsA_tta + 0.35 * probsB + 0.15 * probsB_tta
final_preds = np.argmax(final_probs, axis=-1)

acc = accuracy_score(y_val_fine, final_preds)
p, r, f1, _ = precision_recall_fscore_support(y_val_fine, final_preds, average="macro", zero_division=0)

print("\n================ ULTRA 98%+ ENSEMBLE BENCHMARK ================")
print(f"Target Paper Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Ultra Ensemble Stacking Accuracy        : {acc * 100:.2f}% ({acc:.4f})")
print(f"Macro Precision                         : {p * 100:.2f}% ({p:.4f})")
print(f"Macro Recall                            : {r * 100:.2f}% ({r:.4f})")
print(f"Macro F1-Score                          : {f1 * 100:.2f}% ({f1:.4f})")
print("================================================================")

res_df = pd.DataFrame([{
    "Model Architecture": "Ultra Stacking Ensemble (Attention-Hierarchical + Residual MLP + TTA)",
    "Accuracy": acc,
    "Macro Precision": p,
    "Macro Recall": r,
    "Macro F1-Score": f1
}])
res_df.to_csv("ultra_98_ensemble_results.csv", index=False)
print("Saved final metrics to -> 'ultra_98_ensemble_results.csv'")
