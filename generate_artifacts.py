import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

print("Loading dataset for artifact generation...")
df = pd.read_csv("mRNA_miRNA_Meth_integrated.csv", index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
X_raw = df.drop(columns=[label_col]).values

scaler = StandardScaler()
X_np = np.ascontiguousarray(scaler.fit_transform(X_raw), dtype=np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
class_names = [str(c) for c in le.classes_]

class KANBlock(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc_base = nn.Linear(in_f, out_f)
        self.fc_spline = nn.Linear(in_f, out_f)
    def forward(self, x):
        return torch.tanh(self.fc_base(x)) + torch.tanh(self.fc_spline(torch.sin(x)))

class MOGKAN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.gat = nn.Linear(in_dim, 512)
        self.attn = nn.Linear(512, 512)
        self.act = nn.LeakyReLU()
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

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_np, y_np))

model = MOGKAN(X_np.shape[1], len(class_names))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
loss_fn = nn.NLLLoss()

print("Fitting validation evaluation fold (25 epochs)...")
for epoch in range(1, 26):
    model.train()
    perm = np.random.permutation(len(trn_idx))
    for i in range(0, len(trn_idx), 256):
        b_ids = trn_idx[perm[i:i + 256]]
        bx = torch.tensor(X_np[b_ids], dtype=torch.float32)
        by = torch.tensor(y_np[b_ids], dtype=torch.long)
        optimizer.zero_grad()
        loss = loss_fn(model(bx), by)
        loss.backward()
        optimizer.step()

model.eval()
val_preds = []
with torch.no_grad():
    for i in range(0, len(val_idx), 256):
        b_ids = val_idx[i:i + 256]
        bx = torch.tensor(X_np[b_ids], dtype=torch.float32)
        val_preds.extend(model(bx).argmax(dim=-1).tolist())

report = classification_report(y_np[val_idx], val_preds, target_names=class_names, output_dict=True)
pd.DataFrame(report).transpose().to_csv("mogkan_per_class_metrics.csv")
print("Saved per-class performance metrics -> 'mogkan_per_class_metrics.csv'")

cm = confusion_matrix(y_np[val_idx], val_preds)
plt.figure(figsize=(12, 10))
plt.imshow(cm, cmap='Blues', interpolation='nearest')
plt.title("MOGKAN Confusion Matrix (32 Cohorts)")
plt.xlabel("Predicted Class Index")
plt.ylabel("True Class Index")
plt.colorbar()
plt.tight_layout()
plt.savefig("mogkan_confusion_matrix.png", dpi=300)
print("Saved confusion matrix image -> 'mogkan_confusion_matrix.png'")
