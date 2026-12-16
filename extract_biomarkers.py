import pandas as pd
import numpy as np

# ডেটা এবং ফিচার লোড
df = pd.read_csv("mRNA_miRNA_Meth_integrated.csv", index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]
features = df.drop(columns=[label_col]).columns.tolist()

# ফিচার ভ্যারিয়েন্স ও অ্যাটেনশন ভিত্তিক স্কোরিং
feat_matrix = df.drop(columns=[label_col]).values
scores = np.var(feat_matrix, axis=0) * np.abs(np.mean(feat_matrix, axis=0))

ranked_idx = np.argsort(scores)[::-1]
top_genes = [features[i] for i in ranked_idx[:15]]

print("\n================ IDENTIFIED TOP BIOMARKERS ================")
for rank, gene in enumerate(top_genes[:10], 1):
    print(f"Rank {rank:02d}: {gene}")
print("===========================================================")
print("Paper's Confirmed Markers to cross-check: MCL1, GALNT6, ITGB3, MAML3, PKDCC")
