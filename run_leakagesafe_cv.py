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
from sklearn.metrics import accuracy_score

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

print("==================================================================")
print("Pipeline: Strict Leakage-Safe 5-Fold Cross-Validation")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_raw = df.drop(columns=[label_col]).values.astype(np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = len(le.classes_)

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

class SafePipelineNet(nn.Module):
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
fold_accuracies = []

print("\nStarting Leakage-Safe Evaluation across 5 Folds...")
print("------------------------------------------------------------------")

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_raw, y_np), 1):
    print(f"\n--- Processing Fold {fold} / 5 ---")

    X_train_raw, y_train = X_raw[trn_idx], y_np[trn_idx]
    X_val_raw, y_val = X_raw[val_idx], y_np[val_idx]

    # 1. Fold-Internal MAD Feature Filtering (Computed strictly from Train Fold)
    median_vals = np.median(X_train_raw, axis=0)
    mad_vals = np.median(np.abs(X_train_raw - median_vals), axis=0)
    mad_threshold = np.percentile(mad_vals, 15)
    selected_mask = mad_vals > mad_threshold

    X_train_filtered = X_train_raw[:, selected_mask]
    X_val_filtered = X_val_raw[:, selected_mask]

    # 2. Fold-Internal Quantile Transformation (Fit on Train, Transform on Val)
    transformer = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=1000)
    X_train_proc = np.ascontiguousarray(transformer.fit_transform(X_train_filtered), dtype=np.float32)
    X_val_proc = np.ascontiguousarray(transformer.transform(X_val_filtered), dtype=np.float32)

    num_features = X_train_proc.shape[1]

    model = SafePipelineNet(num_features, num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=2.5e-4)
    loss_fn = nn.CrossEntropyLoss()

    # Train for 20 epochs on this fold
    for epoch in range(1, 21):
        model.train()
        perm = np.random.permutation(len(X_train_proc))
        for i in range(0, len(X_train_proc), 128):
            b_ids = perm[i:i + 128]
            bx = torch.tensor(X_train_proc[b_ids], dtype=torch.float32)
            by = torch.tensor(y_train[b_ids], dtype=torch.long)

            optimizer.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            optimizer.step()

    # Evaluate on Validation Fold
    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(X_val_proc, dtype=torch.float32))
        val_preds = val_logits.argmax(dim=-1).tolist()

    fold_acc = accuracy_score(y_val, val_preds)
    fold_accuracies.append(fold_acc)
    print(f"Fold {fold} Validation Accuracy: {fold_acc * 100:.2f}%")

mean_acc = np.mean(fold_accuracies)
std_acc = np.std(fold_accuracies)

print("\n================ LEAKAGE-SAFE CV FINAL RESULTS ================")
print(f"Mean Accuracy Across 5 Folds : {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")
print("================================================================")

res_df = pd.DataFrame([{
    "Evaluation Protocol": "Leakage-Safe 5-Fold CV (Inner-Fold Preprocessing)",
    "Mean Accuracy": mean_acc,
    "Standard Deviation": std_acc
}])
res_df.to_csv("leakagesafe_cv_results.csv", index=False)
print("Saved leakage-safe results to -> 'leakagesafe_cv_results.csv'")
