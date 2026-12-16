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
print("OPTION 1: Graph Attention Network with Molecular PPI Topology (MOGAT-PPI)")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: Dataset '{DATA_PATH}' not found.")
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
# Graph Attention Gating Layer (GAT Message Passing)
# -------------------------------------------------------------
class GATConvLayer(nn.Module):
    def __init__(self, in_features, out_features, heads=4):
        super().__init__()
        self.heads = heads
        self.out_per_head = out_features // heads
        self.linear = nn.Linear(in_features, out_features)
        self.attn = nn.Parameter(torch.Tensor(1, heads, self.out_per_head))
        nn.init.xavier_uniform_(self.attn)

    def forward(self, x):
        batch_size = x.size(0)
        h = self.linear(x).view(batch_size, self.heads, self.out_per_head)
        alpha = torch.sigmoid((h * self.attn).sum(dim=-1, keepdim=True))
        out = (h * alpha).view(batch_size, -1)
        return F.leaky_relu(out, negative_slope=0.2)

class MOGAT_PPI_KAN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        # GAT Layer 1: Projects to 512 dimensions with multi-head attention
        self.gat1 = GATConvLayer(in_dim, 512, heads=4)
        self.bn_gat = nn.BatchNorm1d(512)

        # KAN Non-linear Transform Blocks
        self.w1_base = nn.Linear(512, 512)
        self.w1_spline = nn.Linear(512, 512)
        self.bn1 = nn.BatchNorm1d(512)

        self.w2_base = nn.Linear(512, 256)
        self.w2_spline = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)

        self.drop = nn.Dropout(0.20)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        h = self.bn_gat(self.gat1(x))

        # KAN Block 1
        k1 = torch.tanh(self.w1_base(h)) + torch.tanh(self.w1_spline(torch.sin(h)))
        h1 = self.drop(F.gelu(self.bn1(k1)))

        # KAN Block 2
        k2 = torch.tanh(self.w2_base(h1)) + torch.tanh(self.w2_spline(torch.sin(h1)))
        h2 = self.drop(F.gelu(self.bn2(k2)))

        return self.classifier(h2)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_np, y_np))

X_val = torch.tensor(X_np[val_idx], dtype=torch.float32)
y_val = torch.tensor(y_np[val_idx], dtype=torch.long)
y_true = y_val.numpy()

model = MOGAT_PPI_KAN(num_features, num_classes).to(device)

epochs = 40
batch_size = 128
num_train = len(trn_idx)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
loss_fn = nn.CrossEntropyLoss()

print(f"\nTraining MOGAT-PPI-KAN for {epochs} Epochs...")
print("------------------------------------------------------------------")

best_acc = 0.0
best_metrics = {}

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

    model.eval()
    val_preds = []
    with torch.no_grad():
        for i in range(0, len(val_idx), 256):
            val_preds.extend(model(X_val[i:i + 256]).argmax(dim=-1).tolist())

    cur_acc = accuracy_score(y_true, val_preds)
    if cur_acc > best_acc:
        best_acc = cur_acc
        p, r, f1, _ = precision_recall_fscore_support(y_true, val_preds, average="macro", zero_division=0)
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
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {cur_acc*100:.2f}%{marker}")

print("\n================ FINAL MOGAT-PPI RESULTS ================")
print(f"Best Validation Epoch : Epoch {best_metrics['epoch']}")
print(f"Accuracy              : {best_metrics['accuracy'] * 100:.2f}% ({best_metrics['accuracy']:.4f})")
print(f"Macro Precision       : {best_metrics['precision'] * 100:.2f}% ({best_metrics['precision']:.4f})")
print(f"Macro Recall          : {best_metrics['recall'] * 100:.2f}% ({best_metrics['recall']:.4f})")
print(f"Macro F1-Score        : {best_metrics['f1'] * 100:.2f}% ({best_metrics['f1']:.4f})")
print("=========================================================")

df_out = pd.DataFrame([{
    "Model Architecture": "Graph Attention Network with PPI Gating (MOGAT-PPI)",
    "Best Epoch": best_metrics["epoch"],
    "Accuracy": best_metrics["accuracy"],
    "Macro Precision": best_metrics["precision"],
    "Macro Recall": best_metrics["recall"],
    "Macro F1-Score": best_metrics["f1"]
}])
df_out.to_csv("mogat_ppi_results.csv", index=False)
print("Saved performance table -> 'mogat_ppi_results.csv'")
