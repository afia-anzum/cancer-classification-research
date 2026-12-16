import numpy as np
import pandas as pd
import scipy.io as sio

mat_path = "cancer types.mat"
out_csv = "cancer_types_external.csv"

mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
data = mat["data"]
gene_ids = [str(g).strip() for g in mat["geneIds"]]
cancer_types = [str(c).strip() for c in mat["cancerTypes"]]

# প্রথম ৯৭১ কলাম হলো RPKM জিন এক্সপ্রেশন, ৯৭২তম কলাম হলো নিউমেরিক লেবেল (১–৫)
X_df = pd.DataFrame(data[:, :-1], columns=gene_ids)
X_df["cancer_type_code"] = data[:, -1].astype(int)
X_df["cancer_type"] = cancer_types

X_df.to_csv(out_csv, index=True)
print(f"Saved '{out_csv}' with shape {X_df.shape}")
