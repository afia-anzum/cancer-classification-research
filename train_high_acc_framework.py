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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

print("==================================================================")
print("Pipeline Initialized: High-Accuracy Multi-Omics Cancer Classifier")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found in the current working directory.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_raw = df.drop(columns=[label_col]).values
feature_names = df.drop(columns=[label_col]).columns.tolist()

# Robust standard scaling across heterogeneous multi-omics modalities
scaler = StandardScaler()
X_np = np.ascontiguousarray(scaler.fit_transform(X_raw), dtype=np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
class_names = [str(c) for c in le.classes_]

num_classes = len(class_names)
num_features = X_np.shape[1]
num_samples = X_np.shape[0]

print(f"Dataset Verified: {num_samples} samples | {num_features} features | {num_classes} classes.")

# -------------------------------------------------------------------------
# Architecture: Residual Multi-Head Attention + Hierarchical KAN Blocks
# -------------------------------------------------------------------------
class KANBlock(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc_base = nn.Linear(in_f, out_f)
        self.fc_spline = nn.Linear(in_f, out_f)
        self.layer_norm = nn.LayerNorm(out_f)

    def forward(self, x):
        # Univariate nonlinear basis mapping: tanh(linear) + tanh(sin(linear))
        base = torch.tanh(self.fc_base(x))
        spline = torch.tanh(self.fc_spline(torch.sin(x)))
        return self.layer_norm(base + spline)

class HighAccuracyMOGKAN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        # Initial projection into embedding space
        self.proj = nn.Linear(in_dim, 512)
        self.ln_proj = nn.LayerNorm(512)
        self.act = nn.GELU()

        # Multi-Head Self-Attention mechanism (8 heads)
        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.ln_attn = nn.LayerNorm(512)

        # Hierarchical KAN feature extractors
        self.k1 = KANBlock(512, 512)
        self.bn1 = nn.BatchNorm1d(512)

        self.k2 = KANBlock(512, 256)
        self.bn2 = nn.BatchNorm1d(256)

        self.k3 = KANBlock(256, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.drop = nn.Dropout(0.15)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x):
        # 1. Input projection
        h = self.act(self.ln_proj(self.proj(x)))

        # 2. Residual Multi-Head Attention
        h_seq = h.unsqueeze(1)
        attn_out, _ = self.mha(h_seq, h_seq, h_seq)
        h = self.ln_attn(h + attn_out.squeeze(1))

        # 3. KAN Layers with residual-like nonlinear projections
        x1 = self.drop(self.act(self.bn1(self.k1(h))))
        x2 = self.drop(self.act(self.bn2(self.k2(x1))))
        x3 = self.drop(self.act(self.bn3(self.k3(x2))))

        # 4. Classification logits
        return self.head(x3)

# -------------------------------------------------------------------------
# Training Protocol (Stratified Split, Label Smoothing & Cosine Annealing)
# -------------------------------------------------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_np, y_np))

X_val = torch.tensor(X_np[val_idx], dtype=torch.float32)
y_val = torch.tensor(y_np[val_idx], dtype=torch.long)

model = HighAccuracyMOGKAN(num_features, num_classes).to(device)

# Optimization setup
epochs = 75
batch_size = 128
num_train = len(trn_idx)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=25, T_mult=2, eta_min=1e-5
)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

print(f"\nTraining Model: {epochs} Epochs | Batch Size: {batch_size} | Label Smoothing: 0.05")
print("------------------------------------------------------------------")

for epoch in range(1, epochs + 1):
    model.train()
    perm = np.random.permutation(num_train)
    total_loss = 0.0

    for i in range(0, num_train, batch_size):
        b_ids = trn_idx[perm[i:i + batch_size]]
        bx = torch.tensor(X_np[b_ids], dtype=torch.float32)
        by = torch.tensor(y_np[b_ids], dtype=torch.long)

        optimizer.zero_grad()
        logits = model(bx)
        loss = loss_fn(logits, by)
        loss.backward()

        # Gradient clipping to stabilize training dynamics
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(b_ids)

    scheduler.step()
    avg_loss = total_loss / num_train

    if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Current LR: {scheduler.get_last_lr()[0]:.6f}")

# -------------------------------------------------------------------------
# Evaluation & Metric Output Generation
# -------------------------------------------------------------------------
print("\n>>> Running Validation Evaluation...")
model.eval()
val_preds = []

with torch.no_grad():
    for i in range(0, len(val_idx), 256):
        bx = X_val[i:i + 256]
        preds = model(bx).argmax(dim=-1).tolist()
        val_preds.extend(preds)

y_true = y_val.numpy()
val_preds = np.array(val_preds)

acc = accuracy_score(y_true, val_preds)
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
    y_true, val_preds, average="macro", zero_division=0
)

print("\n================ FINAL HIGH-ACCURACY BENCHMARK ================")
print(f"Target Paper Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Prior Local Implementation              : 95.75%")
print(f"Achieved High Accuracy                 : {acc * 100:.2f}% ({acc:.4f})")
print(f"Macro Precision                         : {macro_p * 100:.2f}% ({macro_p:.4f})")
print(f"Macro Recall                            : {macro_r * 100:.2f}% ({macro_r:.4f})")
print(f"Macro F1-Score                          : {macro_f1 * 100:.2f}% ({macro_f1:.4f})")
print("================================================================")

# Save high-accuracy comparison results
results_df = pd.DataFrame([{
    "Model Architecture": "High-Accuracy Attention-MOGKAN (MHSA + KAN)",
    "Accuracy": acc,
    "Macro Precision": macro_p,
    "Macro Recall": macro_r,
    "Macro F1-Score": macro_f1
}])
results_df.to_csv("high_accuracy_results.csv", index=False)
print("Saved performance metrics to -> 'high_accuracy_results.csv'")
