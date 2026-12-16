import matplotlib.pyplot as plt
import pandas as pd

# Prepare table data
data = {
    "Model Architecture / Script": [
        "1. Hierarchical Organ-Subtype",
        "2. Bayesian-Gated Ultra",
        "3. Cascade Mixture-of-Experts",
        "4. Dual Stacking Meta + TTA",
        "5. Sequential Attentive TabNet",
        "6. Late-Fusion Transformer",
        "7. Peak Attention-MOGKAN",
        "8. Checkpointed Attention-MOGKAN",
        "9. High-Accuracy Attention-MOGKAN",
        "10. Baseline (run_all_objectives)",
        "11. Alharbi et al. Benchmark"
    ],
    "Accuracy": ["97.05%", "96.87%", "96.69%", "96.52%", "96.34%", "96.28%", "95.75%", "95.87%", "95.92%", "95.75%", "96.28% ±0.35%"],
    "Macro Prec.": ["96.62%", "96.67%", "93.39%", "96.32%", "96.51%", "95.83%", "92.31%", "95.83%", "92.47%", "94.95%", "95.82%"],
    "Macro Rec.": ["96.05%", "96.23%", "92.67%", "95.21%", "95.41%", "94.94%", "91.90%", "94.76%", "91.86%", "94.81%", "94.45%"],
    "Macro F1": ["96.20%", "96.28%", "92.78%", "95.49%", "95.74%", "95.18%", "91.93%", "95.07%", "91.90%", "94.75%", "94.89%"]
}

df = pd.DataFrame(data)

# Create figure and axis
fig, ax = plt.subplots(figsize=(14, 6))
ax.axis('off')
ax.axis('tight')

# Render table
table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.8)

# Header and row styling
for key, cell in table.get_celld().items():
    if key[0] == 0:
        cell.set_facecolor('#1f77b4')
        cell.set_text_props(weight='bold', color='white')
    else:
        cell.set_facecolor('#f2f2f2' if key[0] % 2 == 0 else 'white')

plt.title("Comprehensive Model Architecture & Benchmark Performance Summary", fontsize=14, weight='bold', pad=20)
plt.savefig("benchmark_summary_table.png", bbox_inches='tight', dpi=300)
print("Table image successfully saved as 'benchmark_summary_table.png'!")
