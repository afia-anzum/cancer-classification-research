import json
import requests
import pandas as pd

endpoint = "https://api.gdc.cancer.gov/files"

filters = {
    "op": "and",
    "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["CPTAC-3"]}},
        {
            "op": "in",
            "content": {
                "field": "files.data_category",
                "value": ["Transcriptome Profiling", "DNA Methylation"]
            }
        }
    ]
}

params = {
    "filters": json.dumps(filters),
    "fields": "file_id,file_name,data_category,data_type,experimental_strategy,cases.submitter_id",
    "format": "JSON",
    "size": "500"
}

resp = requests.get(endpoint, params=params, timeout=30)
resp.raise_for_status()
hits = resp.json()["data"]["hits"]

rows = []
for h in hits:
    cases = h.get("cases", [])
    case_id = cases[0].get("submitter_id") if cases else None
    rows.append({
        "file_id": h.get("file_id"),
        "file_name": h.get("file_name"),
        "data_category": h.get("data_category"),
        "data_type": h.get("data_type"),
        "experimental_strategy": h.get("experimental_strategy"),
        "case_id": case_id
    })

df_files = pd.DataFrame(rows)
df_files.to_csv("cptac3_gdc_manifest_summary.csv", index=False)
print(f"Found {len(df_files)} CPTAC-3 files. Saved -> 'cptac3_gdc_manifest_summary.csv'")
print(df_files["data_type"].value_counts(dropna=False))
