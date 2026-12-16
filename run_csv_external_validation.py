import os
import copy
import warnings
warnings.filterwarnings("ignore")

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import mygene
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

ORGAN_MAPPING = {
    "TCGA-LUAD": "Thoracic",
    "TCGA-LUSC": "Thoracic",
    "TCGA-KIRC": "Kidney_Urologic",
    "TCGA-UCEC": "Gynecologic",
    "TCGA-BRCA": "Breast"
}

TARGET_COHORTS = ["TCGA-BRCA", "TCGA-KIRC", "TCGA-LUAD", "TCGA-LUSC", "TCGA-UCEC"]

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
        self.stage1_step1 = TabularAttentiveBlock(in_dim, 128)
        self.stage1_step2 = TabularAttentiveBlock(in_dim, 128)
        self.coarse_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_coarse)
        )

        self.stage2_step1 = TabularAttentiveBlock(in_dim, 128)
        self.stage2_step2 = TabularAttentiveBlock(in_dim, 128)
        self.fine_head = nn.Sequential(
            nn.Linear(256 + num_coarse, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, num_fine)
        )

    def forward(self, x):
        h_coarse = torch.cat([self.stage1_step1(x), self.stage1_step2(x)], dim=-1)
        coarse_logits = self.coarse_head(h_coarse)

        coarse_probs = F.softmax(coarse_logits, dim=-1)
        h_fine = torch.cat([self.stage2_step1(x), self.stage2_step2(x)], dim=-1)
        conditioned_h = torch.cat([h_fine, coarse_probs], dim=-1)
        fine_logits = self.fine_head(conditioned_h)
        return coarse_logits, fine_logits


TRAIN_CSV = "mRNA_miRNA_Meth_integrated.csv"
EXT_CSV = "cancer_types_external.csv"

print("Loading primary TCGA dataset...")
train_df = pd.read_csv(TRAIN_CSV, index_col=0)
label_col = "cancer_type" if "cancer_type" in train_df.columns else train_df.columns[-1]
train_df[label_col] = train_df[label_col].astype(str).str.strip()

sub_df = train_df[train_df[label_col].isin(TARGET_COHORTS)].copy()
feature_cols = sub_df.drop(columns=[label_col]).columns.tolist()

print(f"Loading external CSV dataset: '{EXT_CSV}'...")
ext_raw_df = pd.read_csv(EXT_CSV, index_col=0)
ext_label_col = "cancer_type" if "cancer_type" in ext_raw_df.columns else ext_raw_df.columns[-1]

# অপ্রয়োজনীয় কোড কলাম থাকলে বাদ দিয়ে শুধু জিন কলাম রাখা
drop_cols = [c for c in [ext_label_col, "cancer_type_code"] if c in ext_raw_df.columns]
ext_gene_df = ext_raw_df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce").fillna(0.0)
ext_gene_df = np.log1p(np.clip(ext_gene_df, 0.0, None))
ext_gene_df = ext_gene_df.groupby(level=0, axis=1).mean()

ext_labels_str = [
    f"TCGA-{str(c).strip()}" if not str(c).strip().startswith("TCGA-") else str(c).strip()
    for c in ext_raw_df[ext_label_col]
]

# Ensembl ID -> Gene Symbol ম্যাপিং দিয়ে কমন ফিচার নির্বাচন
ensg_cols = [c for c in feature_cols if c.startswith("ENSG")]
clean_ensg = [c.split(".")[0] for c in ensg_cols]
mg = mygene.MyGeneInfo()
q_res = mg.querymany(clean_ensg, scopes="ensembl.gene", fields="symbol", species="human", verbose=False)
ensg_to_sym = {item["query"]: item["symbol"] for item in q_res if "symbol" in item}

aligned_train_cols = []
aligned_ext_cols = []
for col in ensg_cols:
    sym = ensg_to_sym.get(col.split(".")[0], None)
    if sym and sym in ext_gene_df.columns:
        aligned_train_cols.append(col)
        aligned_ext_cols.append(sym)

print(f"Aligned overlapping features between TCGA and '{EXT_CSV}': {len(aligned_train_cols)}")

X_tr_all = sub_df[aligned_train_cols].values.astype(np.float32)
y_tr_str = sub_df[label_col].values

le_fine = LabelEncoder()
y_tr_fine = le_fine.fit_transform(y_tr_str)
class_names = list(le_fine.classes_)

le_coarse = LabelEncoder()
y_tr_coarse = le_coarse.fit_transform([ORGAN_MAPPING[c] for c in y_tr_str])

X_ext_all = ext_gene_df[aligned_ext_cols].values.astype(np.float32)
y_ext_true = le_fine.transform(ext_labels_str)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ext_fold_probs = []
cv_accs = []

for fold, (tr_val_idx, tst_idx) in enumerate(skf.split(X_tr_all, y_tr_fine), 1):
    trn_idx, val_idx = train_test_split(
        tr_val_idx, test_size=0.15, stratify=y_tr_fine[tr_val_idx], random_state=42 + fold
    )

    X_trn_raw, y_trn_f, y_trn_c = X_tr_all[trn_idx], y_tr_fine[trn_idx], y_tr_coarse[trn_idx]
    X_val_raw, y_val_f = X_tr_all[val_idx], y_tr_fine[val_idx]
    X_tst_raw, y_tst_f = X_tr_all[tst_idx], y_tr_fine[tst_idx]

    med = np.median(X_trn_raw, axis=0)
    mad = np.median(np.abs(X_trn_raw - med), axis=0)
    mask = mad > np.percentile(mad, 15) if np.sum(mad > np.percentile(mad, 15)) > 0 else np.ones(len(mad), dtype=bool)

    qt = QuantileTransformer(output_distribution="normal", random_state=42, n_quantiles=min(1000, len(X_trn_raw)))
    X_trn = qt.fit_transform(X_trn_raw[:, mask]).astype(np.float32)
    X_val = qt.transform(X_val_raw[:, mask]).astype(np.float32)
    X_tst = qt.transform(X_tst_raw[:, mask]).astype(np.float32)
    X_ext = qt.transform(X_ext_all[:, mask]).astype(np.float32)

    model = HierarchicalOrganClassifier(X_trn.shape[1], len(le_coarse.classes_), len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=2.5e-4)
    epochs = 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_weights = None
    X_val_t = torch.tensor(X_val, dtype=torch.float32)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(X_trn))
        for i in range(0, len(X_trn), 128):
            b = perm[i:i + 128]
            bx = torch.tensor(X_trn[b], dtype=torch.float32)
            by_c = torch.tensor(y_trn_c[b], dtype=torch.long)
            by_f = torch.tensor(y_trn_f[b], dtype=torch.long)

            optimizer.zero_grad()
            c_out, f_out = model(bx)
            loss = 0.40 * loss_fn(c_out, by_c) + 1.0 * loss_fn(f_out, by_f)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            _, val_f_logits = model(X_val_t)
            val_acc = accuracy_score(y_val_f, val_f_logits.argmax(dim=-1).numpy())
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        _, tst_logits = model(torch.tensor(X_tst, dtype=torch.float32))
        tst_acc = accuracy_score(y_tst_f, tst_logits.argmax(dim=-1).numpy())
        cv_accs.append(tst_acc)

        _, ext_logits = model(torch.tensor(X_ext, dtype=torch.float32))
        ext_fold_probs.append(F.softmax(ext_logits, dim=-1).numpy())

    print(f"[Fold {fold}] Internal Test Acc: {tst_acc*100:.2f}%")

avg_ext_probs = np.mean(ext_fold_probs, axis=0)
ext_preds = np.argmax(avg_ext_probs, axis=-1)

acc = accuracy_score(y_ext_true, ext_preds)
prec, rec, f1, _ = precision_recall_fscore_support(y_ext_true, ext_preds, average="macro", zero_division=0)

print("\n================ CSV EXTERNAL VALIDATION RESULTS ================")
print(f"Internal 5-Fold Mean Acc : {np.mean(cv_accs)*100:.2f}% ± {np.std(cv_accs)*100:.2f}%")
print(f"External CSV Samples     : {len(y_ext_true)}")
print(f"External Accuracy        : {acc*100:.2f}% ({acc:.4f})")
print(f"Macro Precision          : {prec*100:.2f}% ({prec:.4f})")
print(f"Macro Recall             : {rec*100:.2f}% ({rec:.4f})")
print(f"Macro F1-Score           : {f1*100:.2f}% ({f1:.4f})")
print("=================================================================")
print(classification_report(y_ext_true, ext_preds, target_names=class_names, zero_division=0))

out_pred_df = pd.DataFrame({
    "True_Class": [class_names[i] for i in y_ext_true],
    "Predicted_Class": [class_names[i] for i in ext_preds]
})
out_pred_df.to_csv("csv_external_validation_predictions.csv", index=True)
print("Saved predictions -> 'csv_external_validation_predictions.csv'")
