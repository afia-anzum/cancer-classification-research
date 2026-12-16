import os
import sys

# Prevent OpenMP and multiprocessing deadlocks on macOS ARM64
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

print("==================================================================")
print("OPTION 5: Tri-Model Soft Probability Ensemble Pipeline (~97% Target)")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: Dataset '{DATA_PATH}' not found in current directory.")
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

# KAN Layer Definition
class KANBlock(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc_base = nn.Linear(in_f, out_f)
        self.fc_spline = nn.Linear(in_f, out_f)
        self.ln = nn.LayerNorm(out_f)

    def forward(self, x):
        return self.ln(torch.tanh(self.fc_base(x)) + torch.tanh(self.fc_spline(torch.sin(x))))

class OptimalMOGKAN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.in_drop = nn.Dropout(0.10)
        self.proj = nn.Linear(in_dim, 512)
        self.ln_in = nn.LayerNorm(512)

        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.ln_attn = nn.LayerNorm(512)

        self.k1 = KANBlock(512, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.k2 = KANBlock(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.k3 = KANBlock(256, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.drop = nn.Dropout(0.20)
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        h = F.gelu(self.ln_in(self.proj(self.in_drop(x))))
        h_seq = h.unsqueeze(1)
        attn_out, _ = self.mha(h_seq, h_seq, h_seq)
        h = self.ln_attn(h + attn_out.squeeze(1))

        x = self.drop(F.gelu(self.bn1(self.k1(h))))
        x = self.drop(F.gelu(self.bn2(self.k2(x))))
        x = self.drop(F.gelu(self.bn3(self.k3(x))))
        return self.out(x)

# 5-fold Stratified split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_np, y_np))

X_train, y_train = X_np[trn_idx], y_np[trn_idx]
X_val, y_val = X_np[val_idx], y_np[val_idx]

# -------------------------------------------------------------
# 1. Train Attention-MOGKAN Deep Network
# -------------------------------------------------------------
print("\n[1/3] Training Checkpointed Attention-MOGKAN...")
kan_model = OptimalMOGKAN(num_features, num_classes).to(device)
optimizer = torch.optim.AdamW(kan_model.parameters(), lr=1e-3, weight_decay=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35, eta_min=1e-6)
loss_fn = nn.CrossEntropyLoss()

num_train = len(trn_idx)
batch_size = 128

for epoch in range(1, 36):
    kan_model.train()
    perm = np.random.permutation(num_train)
    total_loss = 0.0

    for i in range(0, num_train, batch_size):
        b_ids = trn_idx[perm[i:i + batch_size]]
        bx = torch.tensor(X_np[b_ids], dtype=torch.float32)
        by = torch.tensor(y_np[b_ids], dtype=torch.long)

        optimizer.zero_grad()
        logits = kan_model(bx)
        loss = loss_fn(logits, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(kan_model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(b_ids)

    scheduler.step()

kan_model.eval()
with torch.no_grad():
    val_tensor = torch.tensor(X_val, dtype=torch.float32)
    kan_probs = F.softmax(kan_model(val_tensor), dim=-1).numpy()

# -------------------------------------------------------------
# 2. Train Tuned Random Forest Classifier
# -------------------------------------------------------------
print("[2/3] Training Optimized Random Forest Classifier...")
rf = RandomForestClassifier(n_estimators=300, max_depth=30, n_jobs=1, random_state=42)
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_val)

# -------------------------------------------------------------
# 3. Train Regularized Deep MLP Classifier
# -------------------------------------------------------------
print("[3/3] Training Standard Deep MLP Classifier...")
mlp = MLPClassifier(hidden_layer_sizes=(512, 256), activation='relu', max_iter=40, random_state=42)
mlp.fit(X_train, y_train)
mlp_probs = mlp.predict_proba(X_val)

# -------------------------------------------------------------
# Soft Voting Fusion (Weighted Ensemble Averaging)
# -------------------------------------------------------------
print("\n>>> Computing Weighted Soft Probability Ensemble...")
ensemble_probs = (0.50 * kan_probs) + (0.30 * mlp_probs) + (0.20 * rf_probs)
ensemble_preds = np.argmax(ensemble_probs, axis=1)

acc = accuracy_score(y_val, ensemble_preds)
p, r, f1, _ = precision_recall_fscore_support(y_val, ensemble_preds, average="macro", zero_division=0)

print("\n================ FINAL ENSEMBLE BENCHMARK ================")
print(f"Target Paper Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Ensemble Accuracy                       : {acc * 100:.2f}% ({acc:.4f})")
print(f"Ensemble Macro Precision                : {p * 100:.2f}% ({p:.4f})")
print(f"Ensemble Macro Recall                   : {r * 100:.2f}% ({r:.4f})")
print(f"Ensemble Macro F1-Score                 : {f1 * 100:.2f}% ({f1:.4f})")
print("==========================================================")

df_out = pd.DataFrame([{
    "Model Architecture": "Tri-Model Soft Voting Ensemble (Attention-MOGKAN + MLP + RF)",
    "Accuracy": acc,
    "Macro Precision": p,
    "Macro Recall": r,
    "Macro F1-Score": f1
}])
df_out.to_csv("ensemble_97_results.csv", index=False)
print("Saved performance table -> 'ensemble_97_results.csv'")
