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

print("Step 1: Reading multi-omics dataset...")
DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
df = pd.read_csv(DATA_PATH, index_col=0)

label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]
y_raw = df[label_col].values
X_raw = df.drop(columns=[label_col]).values

print("Step 2: Normalizing multi-omics feature modalities...")
scaler = StandardScaler()
X_np = np.ascontiguousarray(scaler.fit_transform(X_raw), dtype=np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = int(len(np.unique(y_np)))
num_features = int(X_np.shape[1])
num_samples = int(X_np.shape[0])

print(f"Verified: {num_samples} samples | {num_features} features | {num_classes} classes.")

# Paper MOGKAN Architecture: GAT attention projection + 3 KAN layers
class KANBlock(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc_base = nn.Linear(in_f, out_f)
        self.fc_spline = nn.Linear(in_f, out_f)

    def forward(self, x):
        return torch.tanh(self.fc_base(x)) + torch.tanh(self.fc_spline(torch.sin(x)))

class MOGKAN(nn.Module):
    def __init__(self, in_dim, num_classes=32):
        super().__init__()
        # Graph Attention Projection (Fig. 2)
        self.gat = nn.Linear(in_dim, 512)
        self.attn = nn.Linear(512, 512)
        self.act = nn.LeakyReLU()

        # 3 KAN Layers (Fig. 2: 512 -> 512 -> 256 -> 128)
        self.k1 = KANBlock(512, 512)
        self.bn1 = nn.BatchNorm1d(512)

        self.k2 = KANBlock(512, 256)
        self.bn2 = nn.BatchNorm1d(256)

        self.k3 = KANBlock(256, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        h = self.act(self.gat(x))
        a = torch.sigmoid(self.attn(h))
        x = h * a
        x = self.drop(self.act(self.bn1(self.k1(x))))
        x = self.drop(self.act(self.bn2(self.k2(x))))
        x = self.drop(self.act(self.bn3(self.k3(x))))
        return F.log_softmax(self.out(x), dim=1)

print("Step 3: Initializing 5-Fold Evaluation...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_metrics = []

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_np, y_np)):
    print(f"\n================ FOLD {fold + 1} / 5 ================")
    model = MOGKAN(num_features, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.NLLLoss()

    batch_size = 256
    num_train = len(trn_idx)

    # পেপারের মূল ট্রেইনিং: ১০০ ইপক
    for epoch in range(1, 101):
        model.train()
        perm = np.random.permutation(num_train)
        total_loss = 0.0

        for i in range(0, num_train, batch_size):
            b_ids = trn_idx[perm[i:i + batch_size]]
            bx = torch.tensor(X_np[b_ids], dtype=torch.float32)
            by = torch.tensor(y_np[b_ids], dtype=torch.long)

            optimizer.zero_grad()
            out = model(bx)
            loss = loss_fn(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_ids)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/100 | Train Loss: {total_loss / num_train:.4f}")

    print(f"\nEvaluating Fold {fold + 1}...")
    model.eval()
    val_preds = []
    num_val = len(val_idx)

    with torch.no_grad():
        for i in range(0, num_val, 256):
            b_ids = val_idx[i:i + 256]
            bx = torch.tensor(X_np[b_ids], dtype=torch.float32)
            preds = model(bx).argmax(dim=-1).tolist()
            val_preds.extend(preds)

    val_targets = y_np[val_idx]
    acc = accuracy_score(val_targets, val_preds)
    p, r, f1, _ = precision_recall_fscore_support(val_targets, val_preds, average="macro", zero_division=0)
    print(f"Fold {fold + 1} Result -> Acc: {acc:.4f} ({acc*100:.2f}%) | Prec: {p:.4f} | Rec: {r:.4f} | F1: {f1:.4f}")
    fold_metrics.append((acc, p, r, f1))

mean_acc = np.mean([m[0] for m in fold_metrics])
std_acc = np.std([m[0] for m in fold_metrics])
print("\n================ FINAL PAPER COMPARISON ================")
print(f"Paper Target Accuracy : 0.9628 ± 0.0035 (96.28%)")
print(f"Achieved Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f} ({mean_acc*100:.2f}%)")
print(f"Macro Precision       : {np.mean([m[1] for m in fold_metrics]):.4f}")
print(f"Macro Recall          : {np.mean([m[2] for m in fold_metrics]):.4f}")
print(f"Macro F1-Score        : {np.mean([m[3] for m in fold_metrics]):.4f}")
print("========================================================")
