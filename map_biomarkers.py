import pandas as pd
import numpy as np
import mygene

print("Loading dataset and calculating feature scores...")
df = pd.read_csv("mRNA_miRNA_Meth_integrated.csv", index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

features = df.drop(columns=[label_col]).columns.tolist()
feat_matrix = df.drop(columns=[label_col]).values

scores = np.var(feat_matrix, axis=0) * np.abs(np.mean(feat_matrix, axis=0))
feature_score_map = {features[i]: scores[i] for i in range(len(features))}

# Extract top Ensembl IDs (stripping version suffix e.g., .13)
ensg_features = [f for f in features if f.startswith("ENSG")]
clean_ensg = {f: f.split(".")[0] for f in ensg_features}

print(f"Total Ensembl gene features found: {len(ensg_features)}")
print("Querying MyGene API to annotate gene symbols...")

mg = mygene.MyGeneInfo()
query_results = mg.querymany(list(clean_ensg.values())[:300], scopes='ensembl.gene', fields='symbol,name', species='human', verbose=False)

ensg_to_symbol = {}
for item in query_results:
    if 'query' in item and 'symbol' in item:
        ensg_to_symbol[item['query']] = item['symbol']

# Rank mRNA genes
mrna_scores = {f: feature_score_map[f] for f in ensg_features}
sorted_mrna = sorted(mrna_scores.items(), key=lambda x: x[1], reverse=True)[:15]

print("\n================ TOP 10 IDENTIFIED mRNA GENES (MAPPED) ================")
for rank, (feat, sc) in enumerate(sorted_mrna[:10], 1):
    clean_id = clean_ensg[feat]
    sym = ensg_to_symbol.get(clean_id, "Unknown/Unannotated")
    print(f"Rank {rank:02d}: {feat:<20} -> Gene Symbol: {sym:<12} (Score: {sc:.2e})")

print("\n================ PAPER CANDIDATE GENE LOOKUP ================")
paper_genes = ["MCL1", "GALNT6", "ITGB3", "MAML3", "PKDCC"]
candidate_queries = mg.querymany(paper_genes, scopes='symbol', fields='ensembl.gene', species='human', verbose=False)

target_ensgs = {}
for q in candidate_queries:
    if 'symbol' in q and 'ensembl' in q:
        e = q['ensembl']
        gene_id = e['gene'] if isinstance(e, dict) else e[0]['gene']
        target_ensgs[q['symbol']] = gene_id

for g, eid in target_ensgs.items():
    matched = [f for f in features if eid in f]
    if matched:
        r = sorted(features, key=lambda k: feature_score_map[k], reverse=True).index(matched[0]) + 1
        print(f"Gene: {g:<8} ({eid}) -> Feature: {matched[0]:<20} | Rank: {r:04d} / {len(features)}")
    else:
        print(f"Gene: {g:<8} ({eid}) -> Excluded in TCGA 2793 feature preselection")
print("=======================================================================")
