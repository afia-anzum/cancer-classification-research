import os
import copy
import warnings
warnings.filterwarnings("ignore")

# macOS ARM64 OpenMP সংঘাত এড়ানোর জন্য
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import scipy.io as sio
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

# ==============================================================================
# ১. অর্গান-সিস্টেম ম্যাপিং (Stage 1 Organ-Group -> Stage 2 Cohort)
# ==============================================================================
ORGAN_MAPPING = {
    "TCGA-COAD": "GI", "TCGA-READ": "GI", "TCGA-STAD": "GI", "TCGA-ESCA": "GI",
    "TCGA-PAAD": "GI", "TCGA-CHOL": "GI", "TCGA-LIHC": "GI",
    "TCGA-LUAD": "Thoracic", "TCGA-LUSC": "Thoracic", "TCGA-MESO": "Thoracic",
    "TCGA-KIRC": "Kidney_Urologic", "TCGA-KIRP": "Kidney_Urologic", "TCGA-KICH": "Kidney_Urologic",
    "TCGA-BLCA": "Kidney_Urologic", "TCGA-PRAD": "Kidney_Urologic",
    "TCGA-OV": "Gynecologic", "TCGA-UCEC": "Gynecologic", "TCGA-CESC": "Gynecologic", "TCGA-UCS": "Gynecologic",
    "TCGA-BRCA": "Breast",
    "TCGA-GBM": "CNS", "TCGA-LGG": "CNS",
    "TCGA-THCA": "Endocrine", "TCGA-PCPG": "Endocrine", "TCGA-ACC": "Endocrine",
    "TCGA-SKCM": "Skin_SoftTissue", "TCGA-SARC": "Skin_SoftTissue", "TCGA-UVM": "Skin_SoftTissue",
    "TCGA-DLBC": "Heme", "TCGA-THYM": "Heme",
    "Normal": "Normal"
}

# ==============================================================================
# ২. Attention-Based Hierarchical Model আর্কিটেকচার (ছবির ডায়াগ্রাম অনুযায়ী)
# ==============================================================================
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
        attn_weights = self.masker(x)
        return self.fc(x * attn_weights)


class HierarchicalOrganClassifier(nn.Module):
    def __init__(self, in_dim, num_coarse, num_fine):
        super().__init__()
        # Stage 1: Coarse Organ Prediction
        self.stage1_step1 = TabularAttentiveBlock(in_dim, 256)
        self.stage1_step2 = TabularAttentiveBlock(in_dim, 256)
        self.coarse_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_coarse)
        )

        # Stage 2: Organ-guided Final Cohort Prediction
        self.stage2_step1 = TabularAttentiveBlock(in_dim, 256)
        self.stage2_step2 = TabularAttentiveBlock(in_dim, 256)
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
        h_coarse = torch.cat([self.stage1_step1(x), self.stage1_step2(x)], dim=-1)
        coarse_logits = self.coarse_head(h_coarse)

        coarse_probs = F.softmax(coarse_logits, dim=-1)
        h_fine = torch.cat([self.stage2_step1(x), self.stage2_step2(x)], dim=-1)
        conditioned_h = torch.cat([h_fine, coarse_probs], dim=-1)
        fine_logits = self.fine_head(conditioned_h)
        return coarse_logits, fine_logits


# ==============================================================================
# ৩. মূল ট্রেনিং ডেটা লোড ও External Dataset (cancer types.mat) ফিচার অ্যালাইনমেন্ট
# ==============================================================================
TRAIN_CSV = "mRNA_miRNA_Meth_integrated.csv"
EXT_MAT = "cancer types.mat"

print("Loading primary TCGA multi-omics dataset...")
train_df = pd.read_csv(TRAIN_CSV, index_col=0)
label_col = "cancer_type" if "cancer_type" in train_df.columns else train_df.columns[-1]

feature_cols = train_df.drop(columns=[label_col]).columns.tolist()
X_raw = train_df[feature_cols].values.astype(np.float32)
y_raw = train_df[label_col].astype(str).values

le_fine = LabelEncoder()
y_fine = le_fine.fit_transform(y_raw)
class_names = list(le_fine.classes_)

coarse_raw = np.array([ORGAN_MAPPING.get(c, "Other") for c in y_raw])
le_coarse = LabelEncoder()
y_coarse = le_coarse.fit_transform(coarse_raw)

# External Dataset (cancer types.mat) লোড ও এনসেম্বল আইডি -> জিন সিম্বল ম্যাপ করা
has_external = os.path.exists(EXT_MAT)
if has_external:
    print(f"Loading external validation dataset: '{EXT_MAT}'...")
    mat = sio.loadmat(EXT_MAT, squeeze_me=True, struct_as_record=False)
    X_ext_genes = np.log1p(np.clip(mat["data"][:, :-1].astype(np.float32), 0, None))
    ext_gene_symbols = [str(g).strip() for g in mat["geneIds"]]
    # TCGA ফরম্যাটের সাথে মিলিয়ে লেবেল রূপান্তর (যেমন BRCA -> TCGA-BRCA)
    ext_labels_raw = [
        f"TCGA-{str(c).strip()}" if f"TCGA-{str(c).strip()}" in le_fine.classes_ else str(c).strip()
        for c in mat["cancerTypes"]
    ]
    y_ext_true = le_fine.transform(ext_labels_raw)

    # ট্রেনিংয়ের Ensembl ID গুলোকে Gene Symbol-এ ম্যাপ করে External ডেটার সাথে অ্যালাইন করা
    ensg_cols = [c for c in feature_cols if c.startswith("ENSG")]
    clean_ensg = [c.split(".")[0] for c in ensg_cols]
    mg = mygene.MyGeneInfo()
    q_res = mg.querymany(clean_ensg, scopes="ensembl.gene", fields="symbol", species="human", verbose=False)
    ensg_to_sym = {item["query"]: item["symbol"] for item in q_res if "symbol" in item}

    ext_df_sym = pd.DataFrame(X_ext_genes, columns=ext_gene_symbols)
    # ডুপ্লিকেট জিন কলাম থাকলে গড় নেওয়া
    ext_df_sym = ext_df_sym.groupby(level=0, axis=1).mean()

    X_ext_full = np.zeros((len(ext_df_sym), len(feature_cols)), dtype=np.float32)
    matched_count = 0
    for idx, col in enumerate(feature_cols):
        if col.startswith("ENSG"):
            sym = ensg_to_sym.get(col.split(".")[0], None)
            if sym and sym in ext_df_sym.columns:
                X_ext_full[:, idx] = ext_df_sym[sym].values
                matched_count += 1
    print(f"Mapped {matched_count} overlapping mRNA genes between TCGA and External Cohort.")

# ==============================================================================
# ৪. 5-Fold CV (Train / Val / Test Split + Fold-wise Preprocessing + Training)
# ==============================================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_test_metrics = []
baseline_results = {"Logistic Regression": [], "SVM (RBF)": [], "Random Forest": []}
external_fold_preds = []
oof_records = []

fold1_artifacts = {}

for fold, (train_val_idx, test_idx) in enumerate(skf.split(X_raw, y_fine), 1):
    # প্রতিটি ফোল্ডে Train ও Validation আলাদা করা (ছবির ধাপ ২ অনুযায়ী)
    trn_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15, stratify=y_fine[train_val_idx], random_state=42 + fold
    )

    X_trn_raw, y_trn_f, y_trn_c = X_raw[trn_idx], y_fine[trn_idx], y_coarse[trn_idx]
    X_val_raw, y_val_f, y_val_c = X_raw[val_idx], y_fine[val_idx], y_coarse[val_idx]
    X_tst_raw, y_tst_f = X_raw[test_idx], y_fine[test_idx]

    # Fold-wise Preprocessing (শুধু Train-এ fit, বাকি সব সেটে transform)
    med = np.median(X_trn_raw, axis=0)
    mad = np.median(np.abs(X_trn_raw - med), axis=0)
    mad_mask = mad > np.percentile(mad, 15)

    qt = QuantileTransformer(output_distribution="normal", random_state=42, n_quantiles=1000)
    X_trn = qt.fit_transform(X_trn_raw[:, mad_mask]).astype(np.float32)
    X_val = qt.transform(X_val_raw[:, mad_mask]).astype(np.float32)
    X_tst = qt.transform(X_tst_raw[:, mad_mask]).astype(np.float32)

    if has_external:
        X_ext = qt.transform(X_ext_full[:, mad_mask]).astype(np.float32)

    # Hierarchical Attention Model ট্রেনিং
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

        # Best epoch নির্বাচন (Validation Accuracy অনুযায়ী)
        model.eval()
        with torch.no_grad():
            _, val_f_logits = model(X_val_t)
            val_acc = accuracy_score(y_val_f, val_f_logits.argmax(dim=-1).numpy())
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    # সেরা মডেল লোড করে Held-out Test Fold মূল্যায়ন
    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        _, tst_logits = model(torch.tensor(X_tst, dtype=torch.float32))
        tst_preds = tst_logits.argmax(dim=-1).numpy()

    acc = accuracy_score(y_tst_f, tst_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_tst_f, tst_preds, average="macro", zero_division=0)
    cv_test_metrics.append([fold, acc, prec, rec, f1])
    print(f"[Fold {fold}] Best Val Acc: {best_val_acc*100:.2f}% | Held-Out Test Acc: {acc*100:.2f}% | Macro F1: {f1*100:.2f}%")

    # Out-of-fold error analysis সংরক্ষণ
    for r_idx, t_cls, p_cls in zip(test_idx, y_tst_f, tst_preds):
        oof_records.append({
            "Fold": fold,
            "Sample_Index": r_idx,
            "True_Class": class_names[t_cls],
            "Predicted_Class": class_names[p_cls],
            "Is_Correct": int(t_cls == p_cls)
        })

    # External Validation প্রেডিকশন (প্রতি ফোল্ডের মডেল থেকে)
    if has_external:
        with torch.no_grad():
            _, ext_logits = model(torch.tensor(X_ext, dtype=torch.float32))
            ext_probs = F.softmax(ext_logits, dim=-1).numpy()
            external_fold_preds.append(ext_probs)

    # Baselines তুলনা
    for b_name, b_clf in [
        ("Logistic Regression", LogisticRegression(max_iter=1000, C=0.1, random_state=42)),
        ("SVM (RBF)", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ]:
        b_clf.fit(X_trn, y_trn_f)
        b_pred = b_clf.predict(X_tst)
        b_acc = accuracy_score(y_tst_f, b_pred)
        _, _, b_f1, _ = precision_recall_fscore_support(y_tst_f, b_pred, average="macro", zero_division=0)
        baseline_results[b_name].append((b_acc, b_f1))

    # Fold 1 SHAP বিশ্লেষণের জন্য ৬৩টি স্যাম্পল সংরক্ষণ
    if fold == 1:
        fold1_artifacts = {
            "model": copy.deepcopy(model),
            "X_trn": X_trn[:100],
            "X_tst_63": X_tst[:63],
            "feat_names": [f for f, keep in zip(feature_cols, mad_mask) if keep]
        }

# ==============================================================================
# ৫. ৫-ফোল্ড সামারি ও Out-of-Fold Error Analysis সেভ করা
# ==============================================================================
cv_df = pd.DataFrame(cv_test_metrics, columns=["Fold", "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1"])
print("\n================ 5-FOLD HELD-OUT TEST SUMMARY ================")
print(cv_df.describe().loc[["mean", "std"]].to_string())

oof_df = pd.DataFrame(oof_records)
oof_df.to_csv("oof_predictions_error_analysis.csv", index=False)

print("\n================ BASELINE COMPARISON (5-FOLD MEAN) ================")
for b_name, vals in baseline_results.items():
    accs, f1s = zip(*vals)
    print(f"{b_name:<22} -> Mean Acc: {np.mean(accs)*100:.2f}% | Mean Macro F1: {np.mean(f1s)*100:.2f}%")

# ==============================================================================
# ৬. External Validation ফলাফল (Ensemble of 5 Folds on External Dataset)
# ==============================================================================
if has_external and len(external_fold_preds) > 0:
    avg_ext_probs = np.mean(external_fold_preds, axis=0)
    ext_final_preds = np.argmax(avg_ext_probs, axis=-1)

    ext_acc = accuracy_score(y_ext_true, ext_final_preds)
    ext_prec, ext_rec, ext_f1, _ = precision_recall_fscore_support(
        y_ext_true, ext_final_preds, average="macro", zero_division=0
    )
    print("\n================ EXTERNAL VALIDATION RESULTS ================")
    print(f"External Samples   : {len(y_ext_true)}")
    print(f"External Accuracy  : {ext_acc*100:.2f}% ({ext_acc:.4f})")
    print(f"Macro Precision    : {ext_prec*100:.2f}% ({ext_prec:.4f})")
    print(f"Macro Recall       : {ext_rec*100:.2f}% ({ext_rec:.4f})")
    print(f"Macro F1-Score     : {ext_f1*100:.2f}% ({ext_f1:.4f})")

    ext_labels_present = sorted(np.unique(y_ext_true))
    print("\nPer-Class External Validation Report (Present Cohorts):")
    print(classification_report(
        y_ext_true, ext_final_preds,
        labels=ext_labels_present,
        target_names=[class_names[i] for i in ext_labels_present],
        zero_division=0
    ))

# ==============================================================================
# ৭. Fold 1 SHAP Explainability (63 Held-out Test Samples)
# ==============================================================================
try:
    import shap
    print("\nRunning SHAP attribution on 63 held-out test samples from Fold 1...")
    f1_model = fold1_artifacts["model"]
    f1_model.eval()

    def predict_fn(x_numpy):
        with torch.no_grad():
            _, f_logits = f1_model(torch.tensor(x_numpy, dtype=torch.float32))
            return F.softmax(f_logits, dim=-1).numpy()

    explainer = shap.KernelExplainer(predict_fn, fold1_artifacts["X_trn"])
    shap_values = explainer.shap_values(fold1_artifacts["X_tst_63"], nsamples=100)

    # সব ক্লাস ও স্যাম্পলের গড় SHAP গুরুত্ব বের করা
    mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    shap_df = pd.DataFrame({
        "Feature": fold1_artifacts["feat_names"],
        "Mean_Abs_SHAP": mean_abs_shap
    }).sort_values(by="Mean_Abs_SHAP", ascending=False)
    shap_df.to_csv("fold1_63samples_shap_importance.csv", index=False)
    print("Top 10 SHAP Features (Fold 1 - 63 Held-out Samples):")
    print(shap_df.head(10).to_string(index=False))
except ImportError:
    print("\n[Note] 'shap' লাইব্রেরি ইনস্টল না থাকলে 'pip install shap' দিয়ে ইনস্টল করে নিন।")
