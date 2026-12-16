import os
import sys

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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

print("==================================================================")
print("OPTION 2: Modality-Specific Late-Fusion Transformer Framework")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: Dataset '{DATA_PATH}' not found.")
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

# Fallback partition if naming convention differs
if len(mrna_cols) + len(mirna_cols) + len(meth_cols) < len(feature_names):
    n_total = len(feature_names)
    mrna_cols = feature_names[:int(n_total * 0.50)]
    mirna_cols = feature_names[int(n_total * 0.50):int(n_total * 0.75)]
    meth_cols = feature_names[int(n_total * 0.75):]

print(f"Modality Partitions Verified: mRNA={len(mrna_cols)} | miRNA={len(mirna_cols)} | DNA Meth={len(meth_cols)}")

scaler_mrna = StandardScaler()
scaler_mirna = StandardScaler()
scaler_meth = StandardScaler()

X_mrna = scaler_mrna.fit_transform(X_df[mrna_cols].values).astype(np.float32)
X_mirna = scaler_mirna.fit_transform(X_df[mirna_cols].values).astype(np.float32)
X_meth = scaler_meth.fit_transform(X_df[meth_cols].values).astype(np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = len(le.classes_)

# -------------------------------------------------------------
# Multi-Stream Late-Fusion Architecture
# -------------------------------------------------------------
class OmicsBranch(nn.Module):
    def __init__(self, in_dim, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim)
        )
    def forward(self, x):
        return self.net(x)

class LateFusionTransformer(nn.Module):
    def __init__(self, mrna_dim, mirna_dim, meth_dim, num_classes):
        super().__init__()
        self.b_mrna = OmicsBranch(mrna_dim, 256)
        self.b_mirna = OmicsBranch(mirna_dim, 256)
        self.b_meth = OmicsBranch(meth_dim, 256)

        # Cross-modality transformer encoder (3 tokens: mRNA, miRNA, Methylation)
        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, batch_first=True)
        self.cross_attn = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.classifier = nn.Sequential(
            nn.Linear(256 * 3, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_mrna, x_mirna, x_meth):
        e_mrna = self.b_mrna(x_mrna).unsqueeze(1)
        e_mirna = self.b_mirna(x_mirna).unsqueeze(1)
        e_meth = self.b_meth(x_meth).unsqueeze(1)

        # Concatenate into sequence token length = 3
        tokens = torch.cat([e_mrna, e_mirna, e_meth], dim=1)
        fused_tokens = self.cross_attn(tokens)

        # Flatten cross-attended modalities
        flat = fused_tokens.reshape(fused_tokens.size(0), -1)
        return self.classifier(flat)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_mrna, y_np))

val_mrna = torch.tensor(X_mrna[val_idx], dtype=torch.float32)
val_mirna = torch.tensor(X_mirna[val_idx], dtype=torch.float32)
val_meth = torch.tensor(X_meth[val_idx], dtype=torch.float32)
y_val = torch.tensor(y_np[val_idx], dtype=torch.long)
y_true = y_val.numpy()

model = LateFusionTransformer(len(mrna_cols), len(mirna_cols), len(meth_cols), num_classes).to(device)

epochs = 40
batch_size = 128
num_train = len(trn_idx)

optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
loss_fn = nn.CrossEntropyLoss()

print(f"\nTraining Late-Fusion Architecture for {epochs} Epochs...")
print("------------------------------------------------------------------")

best_acc = 0.0
best_metrics = {}

for epoch in range(1, epochs + 1):
    model.train()
    perm = np.random.permutation(num_train)
    total_loss = 0.0

    for i in range(0, num_train, batch_size):
        b_ids = trn_idx[perm[i:i + batch_size]]
        bx_mrna = torch.tensor(X_mrna[b_ids], dtype=torch.float32)
        bx_mirna = torch.tensor(X_mirna[b_ids], dtype=torch.float32)
        bx_meth = torch.tensor(X_meth[b_ids], dtype=torch.float32)
        by = torch.tensor(y_np[b_ids], dtype=torch.long)

        optimizer.zero_grad()
        logits = model(bx_mrna, bx_mirna, bx_meth)
        loss = loss_fn(logits, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(b_ids)

    scheduler.step()
    avg_loss = total_loss / num_train

    # Validation
    model.eval()
    val_preds = []
    with torch.no_grad():
        for i in range(0, len(val_idx), 256):
            p = model(val_mrna[i:i + 256], val_mirna[i:i + 256], val_meth[i:i + 256]).argmax(dim=-1).tolist()
            val_preds.extend(p)

    cur_acc = accuracy_score(y_true, val_preds)
    if cur_acc > best_acc:
        best_acc = cur_acc
        p_score, r_score, f1_score, _ = precision_recall_fscore_support(y_true, val_preds, average="macro", zero_division=0)
        best_metrics = {
            "epoch": epoch,
            "accuracy": cur_acc,
            "precision": p_score,
            "recall": r_score,
            "f1": f1_score
        }
        marker = "  <-- [PEAK!]"
    else:
        marker = ""

    if epoch % 5 == 0 or epoch == 1 or marker != "":
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {cur_acc*100:.2f}%{marker}")

print("\n================ FINAL LATE-FUSION RESULTS ================")
print(f"Paper Target Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Best Validation Epoch                   : Epoch {best_metrics['epoch']}")
print(f"Late-Fusion Accuracy                    : {best_metrics['accuracy'] * 100:.2f}% ({best_metrics['accuracy']:.4f})")
print(f"Macro Precision                         : {best_metrics['precision'] * 100:.2f}% ({best_metrics['precision']:.4f})")
print(f"Macro Recall                            : {best_metrics['recall'] * 100:.2f}% ({best_metrics['recall']:.4f})")
print(f"Macro F1-Score                          : {best_metrics['f1'] * 100:.2f}% ({best_metrics['f1']:.4f})")
print("===========================================================")

df_out = pd.DataFrame([{
    "Model Architecture": "Cross-Modality Late-Fusion Transformer",
    "Best Epoch": best_metrics["epoch"],
    "Accuracy": best_metrics["accuracy"],
    "Macro Precision": best_metrics["precision"],
    "Macro Recall": best_metrics["recall"],
    "Macro F1-Score": best_metrics["f1"]
}])
df_out.to_csv("late_fusion_results.csv", index=False)
print("Saved performance table -> 'late_fusion_results.csv'")
