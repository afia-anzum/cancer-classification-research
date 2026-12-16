import pandas as pd

df = pd.read_csv("biomarker_explainability_rankings.csv")

gene_symbol_map = {
    "ENSG00000159184.8": "SLC34A2",
    "ENSG00000255399.4": "LINC02595",
    "ENSG00000113494.17": "CDH1",
    "ENSG00000168484.12": "SFTPC",
    "ENSG00000178919.9": "CALML5",
    "ENSG00000176842.15": "GATA3"
}

df["Gene Symbol / Entity"] = df["Feature Name"].apply(lambda x: gene_symbol_map.get(x, x))
df.to_csv("biomarker_explainability_annotated.csv", index=False)
print("Annotated file saved -> 'biomarker_explainability_annotated.csv'")
print(df.to_string(index=False))
