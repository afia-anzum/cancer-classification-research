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
print("Pipeline: Alternative Multi-Omics Preprocessing (MAD + Quantile)")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_df = df.drop(columns=[label_col])
feature_names = X_df.columns.tolist()

# -------------------------------------------------------------
# Alternative Preprocessing Step 1: Median Absolute Deviation (MAD) Filtering
# -------------------------------------------------------------
print("\n[Step 1] Applying Median Absolute Deviation (MAD) Feature Filtering...")
X_raw_np = X_df.values.astype(np.float32)

# Calculate MAD for each feature (robust variance measure less sensitive to outliers)
median_vals = np.median(X_raw_np, axis=0)
mad_vals = np.median(np.abs(X_raw_np - median_vals), axis=0)

# Keep top 85% highest variance features, dropping the lowest 15% noise features
mad_threshold = np.percentile(mad_vals, 15)
selected_mask = mad_vals > mad_threshold
X_filtered = X_raw_np[:, selected_mask]

print(f"Features filtered via MAD: {X_raw_np.shape[1]} -> Retained: {X_filtered.shape[1]}")

# -------------------------------------------------------------
# Alternative Preprocessing Step 2: Non-linear Quantile Transformation
# -------------------------------------------------------------
print("[Step 2] Applying Non-linear Quantile Transformation (Gaussian mapping)...")
# Maps features to a normal distribution, mitigating skewed gene expression profiles
transformer = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=1000)
X_processed = np.ascontiguousarray(transformer.fit_transform(X_filtered), dtype=np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = len(le.classes_)
num_features = X_processed.shape[1]

print(f"Processed Dataset Verified: {X_processed.shape[0]} samples | {num_features} features | {num_classes} classes.")

# -------------------------------------------------------------
# Hierarchical Multi-Task Classifier Backbone for Evaluation
# -------------------------------------------------------------
class TabularAttentiveBlock(nn.Module):
    def __init__(self, in_features, hidden_dim):
        super().__init__()
        self.masker = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_features),
            nn.Sigmoid()
        )
        self.fc = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU()
        )
    def forward(self, x):
        return self.fc(x * self.masker(x))

class AlternativePipelineNet(nn.Module):
    def __init__(self, in_dim, num_fine):
        super().__init__()
        self.step1 = TabularAttentiveBlock(in_dim, 256)
        self.step2 = TabularAttentiveBlock(in_dim, 256)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_fine)
        )
    def forward(self, x):
        h = torch.cat([self.step1(x), self.step2(x)], dim=-1)
        return self.classifier(h)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_processed, y_np))

X_train, y_train = X_processed[trn_idx], y_np[trn_idx]
X_val, y_val = X_processed[val_idx], y_np[val_idx]

model = AlternativePipelineNet(num_features, num_classes).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=2.5e-4)
epochs = 35
batch_size = 128
num_train = len(trn_idx)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
loss_fn = nn.CrossEntropyLoss()

print("\nTraining Model with Alternative Preprocessing Pipeline...")
print("------------------------------------------------------------------")

best_acc = 0.0
best_metrics = {}
X_val_t = torch.tensor(X_val, dtype=torch.float32)

for epoch in range(1, epochs + 1):
    model.train()
    perm = np.random.permutation(num_train)
    total_loss = 0.0

    for i in range(0, num_train, batch_size):
        b_ids = perm[i:i + batch_size]
        bx = torch.tensor(X_train[b_ids], dtype=torch.float32)
        by = torch.tensor(y_train[b_ids], dtype=torch.long)

        optimizer.zero_grad()
        logits = model(bx)
        loss = loss_fn(logits, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(b_ids)

    scheduler.step()
    avg_loss = total_loss / num_train

    model.eval()
    val_preds = []
    with torch.no_grad():
        for i in range(0, len(val_idx), 256):
            val_preds.extend(model(X_val_t[i:i + 256]).argmax(dim=-1).tolist())

    cur_acc = accuracy_score(y_val, val_preds)
    if cur_acc > best_acc:
        best_acc = cur_acc
        p, r, f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)
        best_metrics = {
            "epoch": epoch,
            "accuracy": cur_acc,
            "precision": p,
            "recall": r,
            "f1": f1
        }
        marker = "  <-- [PEAK!]"
    else:
        marker = ""

    if epoch % 5 == 0 or epoch == 1 or marker != "":
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Validation Accuracy: {cur_acc*100:.2f}%{marker}")

print("\n================ ALTERNATIVE PIPELINE RESULTS ================")
print(f"Target Paper Benchmark (MOGKAN Table 4) : 96.28% ± 0.35%")
print(f"Best Validation Epoch                   : Epoch {best_metrics['epoch']}")
print(f"Alternative Pipeline Accuracy           : {best_metrics['accuracy'] * 100:.2f}% ({best_metrics['accuracy']:.4f})")
print(f"Macro Precision                         : {best_metrics['precision'] * 100:.2f}% ({best_metrics['precision']:.4f})")
print(f"Macro Recall                            : {best_metrics['recall'] * 100:.2f}% ({best_metrics['recall']:.4f})")
print(f"Macro F1-Score                          : {best_metrics['f1'] * 100:.2f}% ({best_metrics['f1']:.4f})")
print("================================================================")

res_df = pd.DataFrame([{
    "Model Architecture": "Attention-MOGKAN + MAD Filtering & Quantile Transformation",
    "Best Epoch": best_metrics["epoch"],
    "Accuracy": best_metrics["accuracy"],
    "Macro Precision": best_metrics["precision"],
    "Macro Recall": best_metrics["recall"],
    "Macro F1-Score": best_metrics["f1"]
}])
res_df.to_csv("alternative_preprocessing_results.csv", index=False)
print("Saved final metrics to -> 'alternative_preprocessing_results.csv'")
