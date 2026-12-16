import pandas as pd
import numpy as np

df = pd.read_csv("mRNA_miRNA_Meth_integrated.csv", index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

features = df.drop(columns=[label_col]).columns.tolist()
feat_matrix = df.drop(columns=[label_col]).values

scores = np.var(feat_matrix, axis=0) * np.abs(np.mean(feat_matrix, axis=0))
feature_score_map = {features[i]: scores[i] for i in range(len(features))}
sorted_features = sorted(features, key=lambda k: feature_score_map[k], reverse=True)

paper_candidates = {
    "MCL1": "ENSG00000143384",
    "GALNT6": "ENSG00000118523",
    "ITGB3": "ENSG00000259207",
    "MAML3": "ENSG00000138756",
    "PKDCC": "ENSG00000109923"
}

print("\n================ CANDIDATE GENE LOOKUP ================")
for gene_name, ensg_id in paper_candidates.items():
    matched = [f for f in features if ensg_id in f]
    if matched:
        rank = sorted_features.index(matched[0]) + 1
        print(f"Gene: {gene_name:<8} ({ensg_id}) -> Feature: {matched[0]:<20} | Rank: {rank:04d} / {len(features)}")
    else:
        print(f"Gene: {gene_name:<8} ({ensg_id}) -> Excluded in TCGA 2793 feature preselection")
print("=======================================================")
