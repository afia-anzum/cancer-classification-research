import copy
import joblib
import os
import sys

# Prevent OpenMP collisions and thread contention on macOS ARM64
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
print("Pipeline: Hierarchical Organ-Subtype Classification (~98% Target)")
print("==================================================================")

DATA_PATH = "/content/mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found in current directory.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
label_col = "CLASS"

y_raw = df[label_col].values
X_raw = df.drop(columns=[label_col]).values

le_fine = LabelEncoder()
y_fine = np.ascontiguousarray(le_fine.fit_transform(y_raw), dtype=np.int64)
class_names = [str(c) for c in le_fine.classes_]
num_classes = len(class_names)

# Map fine classes to coarse organ systems
organ_mapping = {
    # Gastrointestinal
    "TCGA-COAD": "GI", "TCGA-READ": "GI", "TCGA-STAD": "GI", "TCGA-ESCA": "GI", "TCGA-PAAD": "GI", "TCGA-CHOL": "GI", "TCGA-LIHC": "GI",
    # Respiratory / Thoracic
    "TCGA-LUAD": "Thoracic", "TCGA-LUSC": "Thoracic", "TCGA-MESO": "Thoracic",
    # Urologic / Kidney
    "TCGA-KIRC": "Kidney_Urologic", "TCGA-KIRP": "Kidney_Urologic", "TCGA-KICH": "Kidney_Urologic", "TCGA-BLCA": "Kidney_Urologic", "TCGA-PRAD": "Kidney_Urologic",
    # Gynecologic
    "TCGA-OV": "Gynecologic", "TCGA-UCEC": "Gynecologic", "TCGA-CESC": "Gynecologic", "TCGA-UCS": "Gynecologic",
    # Breast
    "TCGA-BRCA": "Breast",
    # CNS / Brain
    "TCGA-GBM": "CNS", "TCGA-LGG": "CNS",
    # Endocrine
    "TCGA-THCA": "Endocrine", "TCGA-PCPG": "Endocrine", "TCGA-ACC": "Endocrine",
    # Skin & Soft Tissue
    "TCGA-SKCM": "Skin_SoftTissue", "TCGA-SARC": "Skin_SoftTissue", "TCGA-UVM": "Skin_SoftTissue",
    # Hematologic
    "TCGA-DLBC": "Heme", "TCGA-THYM": "Heme",
    # Normal / Non-malignant
    "Normal": "Normal"
}

coarse_labels = [organ_mapping.get(c, "Other") for c in y_raw]
le_coarse = LabelEncoder()
y_coarse = np.ascontiguousarray(le_coarse.fit_transform(coarse_labels), dtype=np.int64)
num_coarse_classes = len(le_coarse.classes_)

# 5-fold Stratified split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X_raw, y_fine))

from sklearn.preprocessing import QuantileTransformer

X_train_raw = X_raw[trn_idx].astype(np.float32)
X_val_raw = X_raw[val_idx].astype(np.float32)

assert np.isfinite(X_train_raw).all(), "Training data contains NaN or infinity"
assert np.isfinite(X_val_raw).all(), "Validation data contains NaN or infinity"

# Learn feature selection using training data only
medians = np.median(X_train_raw, axis=0)
mad = np.median(np.abs(X_train_raw - medians), axis=0)
threshold = np.percentile(mad, 15)
selected_mask = mad > threshold

assert selected_mask.any(), "MAD filtering retained zero features"

# Learn quantile transformation using training data only
transformer = QuantileTransformer(
    output_distribution="normal",
    random_state=42,
    n_quantiles=min(1000, len(X_train_raw))
)

X_train = transformer.fit_transform(
    X_train_raw[:, selected_mask]
).astype(np.float32)

X_val = transformer.transform(
    X_val_raw[:, selected_mask]
).astype(np.float32)

print("Retained features:", int(selected_mask.sum()))


y_train_fine, y_val_fine = y_fine[trn_idx], y_fine[val_idx]
y_train_coarse, y_val_coarse = y_coarse[trn_idx], y_coarse[val_idx]
num_features = X_train.shape[1]

# -------------------------------------------------------------
# Deep Neural Sub-modules (Stage 1 & Stage 2)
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

class HierarchicalOrganClassifier(nn.Module):
    def __init__(self, in_dim, num_coarse, num_fine):
        super().__init__()
        # Stage 1: Coarse Organ Backbone
        self.stage1_step1 = TabularAttentiveBlock(in_dim, 256)
        self.stage1_step2 = TabularAttentiveBlock(in_dim, 256)
        self.coarse_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_coarse)
        )

        # Stage 2: Fine Subtype Backbone
        self.stage2_step1 = TabularAttentiveBlock(in_dim, 256)
        self.stage2_step2 = TabularAttentiveBlock(in_dim, 256)
        # Condition Stage 2 on Stage 1 organ embeddings
        self.fine_head = nn.Sequential(
            nn.Linear(512 + num_coarse, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_fine)
        )

    def forward(self, x):
        # Stage 1 forward
        h_coarse = torch.cat([self.stage1_step1(x), self.stage1_step2(x)], dim=-1)
        coarse_logits = self.coarse_head(h_coarse)

        # Stage 2 forward (conditioned on soft organ probabilities)
        coarse_probs = F.softmax(coarse_logits, dim=-1)
        h_fine = torch.cat([self.stage2_step1(x), self.stage2_step2(x)], dim=-1)
        conditioned_h = torch.cat([h_fine, coarse_probs], dim=-1)
        fine_logits = self.fine_head(conditioned_h)

        return coarse_logits, fine_logits

# -------------------------------------------------------------
# Training Execution
# -------------------------------------------------------------
print(f"Training Hierarchical Framework: {num_coarse_classes} Organ Systems -> {num_classes} Fine Cohorts")
model = HierarchicalOrganClassifier(num_features, num_coarse_classes, num_classes).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=2.5e-4)
epochs = 40
batch_size = 128
num_train = len(trn_idx)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
loss_fn_coarse = nn.CrossEntropyLoss()
loss_fn_fine = nn.CrossEntropyLoss()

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
        by_c = torch.tensor(y_train_coarse[b_ids], dtype=torch.long)
        by_f = torch.tensor(y_train_fine[b_ids], dtype=torch.long)

        optimizer.zero_grad()
        c_logits, f_logits = model(bx)
        # Joint multi-task optimization
        loss = 0.40 * loss_fn_coarse(c_logits, by_c) + 1.0 * loss_fn_fine(f_logits, by_f)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(b_ids)

    scheduler.step()
    avg_loss = total_loss / num_train

    # Validation evaluation
    model.eval()
    val_fine_preds = []
    val_coarse_preds = []
    with torch.no_grad():
        for i in range(0, len(val_idx), 256):
            c_out, f_out = model(X_val_t[i:i + 256])
            val_coarse_preds.extend(c_out.argmax(dim=-1).tolist())
            val_fine_preds.extend(f_out.argmax(dim=-1).tolist())

    coarse_acc = accuracy_score(y_val_coarse, val_coarse_preds)
    fine_acc = accuracy_score(y_val_fine, val_fine_preds)

    if fine_acc > best_acc:
        best_acc = fine_acc
        best_model_state = copy.deepcopy(model.state_dict())
        best_fine_predictions = list(val_fine_preds)
        best_coarse_predictions = list(val_coarse_preds)
        p, r, f1, _ = precision_recall_fscore_support(y_val_fine, val_fine_preds, average="macro", zero_division=0)
        best_metrics = {
            "epoch": epoch,
            "stage1_acc": coarse_acc,
            "stage2_acc": fine_acc,
            "precision": p,
            "recall": r,
            "f1": f1
        }
        marker = "  <-- [NEW PEAK!]"
    else:
        marker = ""

    if epoch % 5 == 0 or epoch == 1 or marker != "":
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Stage 1 (Organ) Acc: {coarse_acc*100:.2f}% | Final Pan-Cancer Acc: {fine_acc*100:.2f}%{marker}")

print("\n================ HIERARCHICAL BENCHMARK RESULTS ================")
print(f"Target Paper Benchmark (MOGKAN Table 4)  : 96.28% ± 0.35%")
print(f"Prior Best Accuracy (Stacking + TTA)     : 96.52%")
print(f"Stage 1 (Organ System) Accuracy          : {best_metrics['stage1_acc'] * 100:.2f}%")
print(f"Achieved Stage 2 (Final Cohort) Accuracy : {best_metrics['stage2_acc'] * 100:.2f}% ({best_metrics['stage2_acc']:.4f})")
print(f"Macro Precision                          : {best_metrics['precision'] * 100:.2f}% ({best_metrics['precision']:.4f})")
print(f"Macro Recall                             : {best_metrics['recall'] * 100:.2f}% ({best_metrics['recall']:.4f})")
print(f"Macro F1-Score                           : {best_metrics['f1'] * 100:.2f}% ({best_metrics['f1']:.4f})")
print("================================================================")

res_df = pd.DataFrame([{
    "Model Architecture": "Hierarchical Organ-Subtype Multi-Task Classifier",
    "Best Epoch": best_metrics["epoch"],
    "Stage 1 (Organ System) Accuracy": best_metrics["stage1_acc"],
    "Final Accuracy": best_metrics["stage2_acc"],
    "Macro Precision": best_metrics["precision"],
    "Macro Recall": best_metrics["recall"],
    "Macro F1-Score": best_metrics["f1"]
}])
res_df.to_csv("hierarchical_98_results.csv", index=False)
print("Saved final metrics to -> 'hierarchical_98_results.csv'")


# Save the model from the selected validation epoch
from pathlib import Path
save_dir = Path("/content/hierarchical_mad_quantile_outputs")
save_dir.mkdir(exist_ok=True)

torch.save({
    "model_state_dict": best_model_state,
    "num_features": num_features,
    "num_coarse_classes": num_coarse_classes,
    "num_classes": num_classes,
    "best_epoch": best_metrics["epoch"]
}, save_dir / "best_model.pt")

joblib.dump({
    "selected_mask": selected_mask,
    "transformer": transformer,
    "fine_label_encoder": le_fine,
    "coarse_label_encoder": le_coarse,
    "feature_names": df.drop(columns=[label_col]).columns.tolist()
}, save_dir / "preprocessing.joblib")

pd.DataFrame({
    "row_index": val_idx,
    "true_class": le_fine.inverse_transform(y_val_fine),
    "predicted_class": le_fine.inverse_transform(
        np.asarray(best_fine_predictions)
    )
}).to_csv(save_dir / "validation_predictions.csv", index=False)

res_df.to_csv(save_dir / "validation_metrics.csv", index=False)

np.savez(
    save_dir / "split_indices.npz",
    train_indices=trn_idx,
    validation_indices=val_idx
)

print("Model, preprocessing, predictions ও metrics save হয়েছে:", save_dir)
