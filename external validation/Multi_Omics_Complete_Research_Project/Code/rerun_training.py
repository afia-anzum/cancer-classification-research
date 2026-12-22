import copy
import json
import random
import hashlib
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from scipy.stats import binomtest

# আগের hierarchical attention architecture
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
        return self.fc(x * self.masker(x))


class HierarchicalOrganClassifier(nn.Module):
    def __init__(self, in_dim, num_coarse, num_fine):
        super().__init__()

        self.stage1_step1 = TabularAttentiveBlock(in_dim, 256)
        self.stage1_step2 = TabularAttentiveBlock(in_dim, 256)

        self.coarse_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_coarse)
        )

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
        coarse_features = torch.cat([
            self.stage1_step1(x),
            self.stage1_step2(x)
        ], dim=1)

        coarse_logits = self.coarse_head(coarse_features)

        fine_features = torch.cat([
            self.stage2_step1(x),
            self.stage2_step2(x)
        ], dim=1)

        fine_input = torch.cat([
            fine_features,
            torch.softmax(coarse_logits, dim=1)
        ], dim=1)

        return coarse_logits, self.fine_head(fine_input)


dataset_path = Path("/content/external_pilot/pilot_features.npz")
output = Path("/content/external_pilot_rerun_results")
output.mkdir(exist_ok=True)

dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
result_path = output / "metrics.json"


def run_experiment():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    # CPU ব্যবহার করলে GPU নির্বাচন/নতুন runtime লাগবে না
    device = torch.device("cpu")

    with np.load(dataset_path, allow_pickle=False) as data:
        source_X = data["X_tcga"].copy()
        source_labels = data["y_tcga"].astype(str)
        source_patients = data["tcga_patients"].astype(str)
        feature_names = data["feature_names"].astype(str)

    assert len(source_X) == 350
    assert len(set(source_patients)) == 350
    assert not np.isinf(source_X).any()

    fine_encoder = LabelEncoder()
    fine_y = fine_encoder.fit_transform(source_labels)

    organ_mapping = {
        "TCGA-LUAD": "Thoracic",
        "TCGA-LUSC": "Thoracic",
        "TCGA-PAAD": "GI",
        "TCGA-STAD": "GI",
        "TCGA-UCEC": "Gynecologic",
        "TCGA-SKCM": "Skin_SoftTissue",
        "TCGA-HNSC": "Head_Neck"
    }

    assert set(source_labels) == set(organ_mapping)

    coarse_encoder = LabelEncoder()
    coarse_y = coarse_encoder.fit_transform([
        organ_mapping[label] for label in source_labels
    ])

    train_idx, val_idx = train_test_split(
        np.arange(len(source_X)),
        test_size=0.20,
        stratify=fine_y,
        random_state=seed
    )

    assert not set(train_idx) & set(val_idx)

    # শুধু training অংশ দেখে সম্পূর্ণ অনুপস্থিত column বাদ
    feature_mask = ~np.isnan(source_X[train_idx]).all(axis=0)
    assert feature_mask.any()

    imputer = SimpleImputer(strategy="median")

    train_imputed = imputer.fit_transform(
        source_X[train_idx][:, feature_mask]
    )
    val_imputed = imputer.transform(
        source_X[val_idx][:, feature_mask]
    )

    transformer = QuantileTransformer(
        output_distribution="normal",
        n_quantiles=min(1000, len(train_idx)),
        random_state=seed
    )

    train_X = transformer.fit_transform(
        train_imputed
    ).astype(np.float32)

    val_X = transformer.transform(
        val_imputed
    ).astype(np.float32)

    assert np.isfinite(train_X).all()
    assert np.isfinite(val_X).all()

    model = HierarchicalOrganClassifier(
        train_X.shape[1],
        len(coarse_encoder.classes_),
        len(fine_encoder.classes_)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1.1e-3,
        weight_decay=2.5e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=40, eta_min=1e-6
    )

    loss_fn = nn.CrossEntropyLoss()

    train_tensor = torch.from_numpy(train_X).to(device)
    val_tensor = torch.from_numpy(val_X).to(device)

    train_fine = torch.tensor(
        fine_y[train_idx], dtype=torch.long, device=device
    )
    train_coarse = torch.tensor(
        coarse_y[train_idx], dtype=torch.long, device=device
    )

    best_accuracy = -1
    best_epoch = None
    best_state = None
    history = []

    print(
        f"TCGA train: {len(train_idx)} | "
        f"TCGA validation: {len(val_idx)}",
        flush=True
    )
    print(
        f"Features retained: {train_X.shape[1]} | "
        f"Classes: {len(fine_encoder.classes_)}",
        flush=True
    )

    for epoch in range(1, 41):
        model.train()
        order = np.random.permutation(len(train_idx))
        total_loss = 0.0

        for start in range(0, len(order), 128):
            batch = order[start:start + 128]

            optimizer.zero_grad()

            coarse_logits, fine_logits = model(
                train_tensor[batch]
            )

            loss = (
                0.40 * loss_fn(coarse_logits, train_coarse[batch])
                + loss_fn(fine_logits, train_fine[batch])
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()

            total_loss += loss.item() * len(batch)

        scheduler.step()
        model.eval()

        with torch.no_grad():
            val_predictions = model(val_tensor)[1].argmax(
                dim=1
            ).cpu().numpy()

        val_accuracy = accuracy_score(
            fine_y[val_idx], val_predictions
        )

        if val_accuracy > best_accuracy:
            best_accuracy = float(val_accuracy)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        history.append({
            "Epoch": epoch,
            "Training Loss": total_loss / len(train_idx),
            "Validation Accuracy": val_accuracy
        })

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch}/40 | "
                f"TCGA validation: {val_accuracy:.2%}",
                flush=True
            )

    # Model ও preprocessing আগে স্থির ও save করা
    model.load_state_dict(best_state)
    model.eval()

    torch.save({
        "model_state_dict": best_state,
        "input_dim": int(train_X.shape[1]),
        "num_coarse": len(coarse_encoder.classes_),
        "num_fine": len(fine_encoder.classes_),
        "best_epoch": best_epoch
    }, output / "model.pt")

    joblib.dump({
        "feature_mask": feature_mask,
        "original_feature_names": feature_names.tolist(),
        "retained_feature_names": feature_names[feature_mask].tolist(),
        "imputer": imputer,
        "transformer": transformer,
        "fine_encoder": fine_encoder,
        "coarse_encoder": coarse_encoder,
        "organ_mapping": organ_mapping
    }, output / "preprocessing.joblib")

    np.savez(
        output / "tcga_split_indices.npz",
        train_idx=train_idx,
        validation_idx=val_idx,
        patients=source_patients
    )

    pd.DataFrame(history).to_csv(
        output / "training_history.csv", index=False
    )

    # এবার final external test—CPTAC দিয়ে কোনো fit নয়
    with np.load(dataset_path, allow_pickle=False) as data:
        external_X = data["X_cptac"].copy()
        external_labels = data["y_cptac"].astype(str)
        external_patients = data["cptac_patients"].astype(str)

    assert len(external_X) == 70
    assert len(set(external_patients)) == 70
    assert not set(source_patients) & set(external_patients)

    external_X = imputer.transform(
        external_X[:, feature_mask]
    )
    external_X = transformer.transform(
        external_X
    ).astype(np.float32)

    assert np.isfinite(external_X).all()

    with torch.no_grad():
        probabilities = torch.softmax(
            model(torch.from_numpy(external_X).to(device))[1],
            dim=1
        ).cpu().numpy()

    predictions = probabilities.argmax(axis=1)
    external_y = fine_encoder.transform(external_labels)

    precision, recall, f1, _ = precision_recall_fscore_support(
        external_y,
        predictions,
        labels=np.arange(len(fine_encoder.classes_)),
        average="macro",
        zero_division=0
    )

    correct = int((external_y == predictions).sum())
    ci = binomtest(correct, len(external_y)).proportion_ci(
        confidence_level=0.95, method="wilson"
    )

    metrics = {
        "dataset_sha256": dataset_hash,
        "experiment": "Seven-class adapted-model external pilot",
        "seed": seed,
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "external_samples": len(external_y),
        "features": int(train_X.shape[1]),
        "best_epoch": best_epoch,
        "tcga_validation_accuracy": best_accuracy,
        "external_correct": correct,
        "external_accuracy": float(accuracy_score(external_y, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "accuracy_ci95_low": float(ci.low),
        "accuracy_ci95_high": float(ci.high)
    }

    prediction_table = pd.DataFrame({
        "Patient": external_patients,
        "True Class": external_labels,
        "Predicted Class": fine_encoder.inverse_transform(predictions)
    })

    for index, label in enumerate(fine_encoder.classes_):
        prediction_table[f"Probability {label}"] = probabilities[:, index]

    prediction_table.to_csv(
        output / "external_predictions.csv", index=False
    )

    pd.DataFrame(classification_report(
        external_y,
        predictions,
        labels=np.arange(len(fine_encoder.classes_)),
        target_names=fine_encoder.classes_.tolist(),
        output_dict=True,
        zero_division=0
    )).T.to_csv(output / "classification_report.csv")

    pd.DataFrame(
        confusion_matrix(
            external_y,
            predictions,
            labels=np.arange(len(fine_encoder.classes_))
        ),
        index=fine_encoder.classes_,
        columns=fine_encoder.classes_
    ).to_csv(output / "confusion_matrix.csv")

    # Notebook-এর training code-টিও রাখা
    try:
        current_cell = get_ipython().history_manager.input_hist_raw[-1]
        (output / "training_cell.py").write_text(current_cell)
    except NameError:
        pass

    result_path.write_text(json.dumps(metrics, indent=2))
    return metrics


# আবার Run করলে একই dataset-এর saved result দেখাবে
if result_path.exists():
    metrics = json.loads(result_path.read_text())
    assert metrics["dataset_sha256"] == dataset_hash, \
        "Dataset বদলেছে। আগের result overwrite করা হয়নি।"
    print("আগে শেষ হওয়া result দেখানো হচ্ছে।")
else:
    metrics = run_experiment()

print("\n=== FINAL EXTERNAL PILOT RESULTS ===")
print("Best epoch:", metrics["best_epoch"])
print(
    "TCGA validation accuracy:",
    f"{metrics['tcga_validation_accuracy']:.2%}"
)
print(
    "CPTAC correct:",
    f"{metrics['external_correct']}/{metrics['external_samples']}"
)
print("External accuracy:", f"{metrics['external_accuracy']:.2%}")
print("Macro Precision:", f"{metrics['macro_precision']:.2%}")
print("Macro Recall:", f"{metrics['macro_recall']:.2%}")
print("Macro F1:", f"{metrics['macro_f1']:.2%}")
print(
    "Accuracy 95% Wilson CI:",
    f"{metrics['accuracy_ci95_low']:.2%}–"
    f"{metrics['accuracy_ci95_high']:.2%}"
)

# ছোট backup—বড় original download-গুলো এতে থাকবে না
backup = Path("/content/external_validation_pilot_rerun.zip")

with zipfile.ZipFile(
    backup, "w", compression=zipfile.ZIP_DEFLATED
) as archive:
    for file in output.rglob("*"):
        if file.is_file():
            archive.write(
                file,
                arcname="results/" + str(file.relative_to(output))
            )

    data_folder = Path("/content/external_pilot")

    for name in [
        "pilot_features.npz",
        "manifest.csv",
        "patients.csv",
        "feature_protocol.json"
    ]:
        file = data_folder / name
        if file.exists():
            archive.write(file, arcname="data/" + name)

print("\nBackup তৈরি হয়েছে:", backup)
print("Backup size:", round(backup.stat().st_size / 1024**2, 2), "MB")