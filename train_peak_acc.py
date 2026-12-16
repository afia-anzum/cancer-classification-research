import os
import sys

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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

print("==================================================================")
print("Training Peak-Performance Multi-Omics Framework (~97% Target)")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_raw = df.drop(columns=[label_col]).values

scaler = StandardScaler()
X_np = np.ascontiguousarray(scaler.fit_transform(X_raw), dtype=np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)

num_classes = len(le.classes_)
num_features = X_np.shape[1]

# -------------------------------------------------------------
# Architecture: Multi-Head Gating + Deep KAN Blocks
# -------------------------------------------------------------
class KANLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.w_base = nn.Linear(in_dim, out_dim)
        self.w_spline = nn.Linear(in_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.ln(torch.tanh(self.w_base(x)) + torch.tanh(self.w_spline(torch.sin(x))))

class PeakMOGKAN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.in_drop = nn.Dropout(0.08)
        self.proj = nn.Linear(in_dim, 512)
        self.ln_in = nn.LayerNorm(512)

        # 8-head self-attention
        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.ln_attn = nn.LayerNorm(512)

        # KAN Deep Backbone
        self.k1 = KANLayer(512, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.k2 = KANLayer(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.k3 = KANLayer(256, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.drop = nn.Dropout(0.12)
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        h = F.gelu(self.ln_in(self.proj(self.in_drop(x))))

        # Self-Attention residual connection
        h_seq = h.unsqueeze(1)
        attn_out, _ = self.mha(h_seq, h_seq, h_seq)
        h = self.ln_attn(h + attn_out.squeeze(1))

        x = self.drop(F.gelu(self.bn1(self.k1(h))))
        x = self.drop(F.gelu(self.bn2(self.k2(x))))
        x = self.drop(F.gelu(self.bn3(self.k3(x))))
        return self.out(x)

# -------------------------------------------------------------
# Stratified Split & Smooth Optimization
# -------------------------------------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_np, y_np))

X_val = torch.tensor(X_np[val_idx], dtype=torch.float32)
y_val = torch.tensor(y_np[val_idx], dtype=torch.long)

model = PeakMOGKAN(num_features, num_classes).to(device)

epochs = 60
batch_size = 128
num_train = len(trn_idx)

optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
# Standard CrossEntropy to allow loss to drop below 0.05
loss_fn = nn.CrossEntropyLoss()

print(f"Training: {epochs} Epochs | Batch Size: {batch_size} | Pure CrossEntropy")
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

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(b_ids)

    scheduler.step()
    avg_loss = total_loss / num_train

    if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

# -------------------------------------------------------------
# Evaluation
# -------------------------------------------------------------
print("\n>>> Evaluating Test Split...")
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

print("\n================ PEAK MODEL RESULTS ================")
print(f"Paper Target Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Previous High Accuracy                  : 95.92%")
print(f"New Peak Accuracy                       : {acc * 100:.2f}% ({acc:.4f})")
print(f"Macro Precision                         : {macro_p * 100:.2f}% ({macro_p:.4f})")
print(f"Macro Recall                            : {macro_r * 100:.2f}% ({macro_r:.4f})")
print(f"Macro F1-Score                          : {macro_f1 * 100:.2f}% ({macro_f1:.4f})")
print("=====================================================")

peak_df = pd.DataFrame([{
    "Model Architecture": "Peak Attention-MOGKAN (MHSA + KAN, No Smoothing)",
    "Accuracy": acc,
    "Macro Precision": macro_p,
    "Macro Recall": macro_r,
    "Macro F1-Score": macro_f1
}])
peak_df.to_csv("peak_accuracy_results.csv", index=False)
print("Saved peak metrics to -> 'peak_accuracy_results.csv'")
