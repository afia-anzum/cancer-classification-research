import pandas as pd
import numpy as np

print("Loading dataset...")
df = pd.read_csv("mRNA_miRNA_Meth_integrated.csv", index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

features = df.drop(columns=[label_col]).columns.tolist()
feat_matrix = df.drop(columns=[label_col]).values

scores = np.var(feat_matrix, axis=0) * np.abs(np.mean(feat_matrix, axis=0))
feature_score_map = {features[i]: scores[i] for i in range(len(features))}

mirna_dict, meth_dict, mrna_dict = {}, {}, {}

for feat, sc in feature_score_map.items():
    if feat.startswith("hsa.mir") or feat.startswith("hsa-mir") or "mir" in feat.lower():
        mirna_dict[feat] = sc
    elif feat.startswith("cg"):
        meth_dict[feat] = sc
    else:
        mrna_dict[feat] = sc

def print_top(d, title, n=5):
    top = sorted(d.items(), key=lambda x: x[1], reverse=True)[:n]
    print(f"\n--- Top {n} {title} ---")
    for r, (k, v) in enumerate(top, 1):
        print(f"Rank {r:02d}: {k:<18} (Score: {v:.4f})")

print_top(mrna_dict, "mRNA Gene Biomarkers", 5)
print_top(mirna_dict, "miRNA Biomarkers", 5)
print_top(meth_dict, "DNA Methylation Probes", 5)

print("\n--- Paper Confirmed mRNA Marker Cross-Check ---")
paper_genes = ["MCL1", "GALNT6", "ITGB3", "MAML3", "PKDCC"]
all_sorted_keys = sorted(feature_score_map.keys(), key=lambda k: feature_score_map[k], reverse=True)

for g in paper_genes:
    matches = [f for f in features if g.lower() in f.lower()]
    if matches:
        for m in matches:
            r = all_sorted_keys.index(m) + 1
            print(f"Gene: {g:<8} -> Feature: {m:<15} | Global Rank: {r:04d} / {len(features)}")
    else:
        print(f"Gene: {g:<8} -> Not present in dataset features.")
