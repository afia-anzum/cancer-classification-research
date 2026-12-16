import os
import sys

# Prevent OpenMP runtime collisions
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder, QuantileTransformer

print("==================================================================")
print("Pipeline: Explainable AI (XAI) - Attention Weight Extraction")
print("==================================================================")

DATA_PATH = "mRNA_miRNA_Meth_integrated.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: '{DATA_PATH}' not found.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, index_col=0)
label_col = "cancer_type" if "cancer_type" in df.columns else df.columns[-1]

y_raw = df[label_col].values
feature_names = df.drop(columns=[label_col]).columns.tolist()
X_raw = df.drop(columns=[label_col]).values.astype(np.float32)

le = LabelEncoder()
y_np = np.ascontiguousarray(le.fit_transform(y_raw), dtype=np.int64)
num_classes = len(le.classes_)

# Define Model with Attention Mask Access
class XAITabularAttentiveBlock(nn.Module):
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
        attention_mask = self.masker(x)
        out = self.fc(x * attention_mask)
        return out, attention_mask

class XAIPipelineNet(nn.Module):
    def __init__(self, in_dim, num_fine):
        super().__init__()
        self.step1 = XAITabularAttentiveBlock(in_dim, 256)
        self.step2 = XAITabularAttentiveBlock(in_dim, 256)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_fine)
        )
    def forward(self, x):
        h1, mask1 = self.step1(x)
        h2, mask2 = self.step2(x)
        h = torch.cat([h1, h2], dim=-1)
        logits = self.classifier(h)
        # Return average attention mask across blocks for interpretability
        avg_mask = (mask1 + mask2) / 2.0
        return logits, avg_mask

# Preprocessing (MAD + Quantile)
median_vals = np.median(X_raw, axis=0)
mad_vals = np.median(np.abs(X_raw - median_vals), axis=0)
mad_threshold = np.percentile(mad_vals, 15)
selected_mask = mad_vals > mad_threshold

X_filtered = X_raw[:, selected_mask]
filtered_features = np.array(feature_names)[selected_mask]

transformer = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=1000)
X_proc = np.ascontiguousarray(transformer.fit_transform(X_filtered), dtype=np.float32)

num_features = X_proc.shape[1]
model = XAIPipelineNet(num_features, num_classes)
optimizer = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=2.5e-4)
criterion = nn.CrossEntropyLoss()

print("\nTraining model for Attention Weight Extraction...")
model.train()
X_t = torch.tensor(X_proc, dtype=torch.float32)
y_t = torch.tensor(y_np, dtype=torch.long)

for epoch in range(1, 16):
    optimizer.zero_grad()
    logits, _ = model(X_t)
    loss = criterion(logits, y_t)
    loss.backward()
    optimizer.step()

# Extracting Attention Weights (XAI)
model.eval()
with torch.no_grad():
    _, attention_masks = model(X_t)
    mean_attention_scores = attention_masks.mean(dim=0).numpy()

# Create a DataFrame of Feature Importances
importance_df = pd.DataFrame({
    "Feature_Name": filtered_features,
    "Attention_Importance_Score": mean_attention_scores
}).sort_values(by="Attention_Importance_Score", ascending=False)

importance_df.to_csv("xai_feature_importance.csv", index=False)

print("\n================ XAI FEATURE IMPORTANCE RESULTS ================")
print(importance_df.head(10).to_string(index=False))
print("================================================================")
print("Saved full feature importance scores to -> 'xai_feature_importance.csv'")
