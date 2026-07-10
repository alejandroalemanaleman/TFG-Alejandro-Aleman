# ============================================================
# train_utils.py
# Funciones comunes para entrenar y evaluar modelos
# ============================================================

from pathlib import Path
from collections import Counter
import copy
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# SEMILLA Y DISPOSITIVO
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Dispositivo usado:", device)
    return device


# ============================================================
# TRANSFORMACIONES
# ============================================================

def get_transforms(img_size):
    train_transforms = transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_test_transforms = transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transforms, val_test_transforms


# ============================================================
# DATASETS Y DATALOADERS
# ============================================================

def create_dataloaders(
    data_dir,
    img_size,
    batch_size,
    classes_expected,
    out_dir,
    num_workers=0
):
    train_transforms, val_test_transforms = get_transforms(img_size)

    train_dataset = datasets.ImageFolder(
        root=data_dir / "train",
        transform=train_transforms
    )

    val_dataset = datasets.ImageFolder(
        root=data_dir / "val",
        transform=val_test_transforms
    )

    test_dataset = datasets.ImageFolder(
        root=data_dir / "test",
        transform=val_test_transforms
    )

    class_names = train_dataset.classes
    num_classes = len(class_names)

    print("Clases detectadas:", class_names)
    print("class_to_idx:", train_dataset.class_to_idx)

    if set(class_names) != classes_expected:
        raise ValueError(
            f"Las clases deberían ser {classes_expected}, "
            f"pero se han encontrado {set(class_names)}"
        )

    if num_classes != 2:
        raise ValueError(
            "Este pipeline está preparado para clasificación binaria: "
            "canaria vs no_canaria."
        )

    # Guardar mapeo de clases
    with open(out_dir / "class_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(
            train_dataset.class_to_idx,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Guardar distribución de clases
    save_class_distribution(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        class_names=class_names,
        out_dir=out_dir
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, class_names


def count_classes(dataset, dataset_name, class_names):
    labels = [label for _, label in dataset.samples]
    counter = Counter(labels)

    print(f"\nDistribución en {dataset_name}:")
    for idx, count in sorted(counter.items()):
        print(f"  {class_names[idx]}: {count}")

    return counter


def save_class_distribution(
    train_dataset,
    val_dataset,
    test_dataset,
    class_names,
    out_dir
):
    train_counts = count_classes(train_dataset, "train", class_names)
    val_counts = count_classes(val_dataset, "val", class_names)
    test_counts = count_classes(test_dataset, "test", class_names)

    distribution_rows = []

    for split_name, counter in [
        ("train", train_counts),
        ("val", val_counts),
        ("test", test_counts)
    ]:
        for class_idx, count in sorted(counter.items()):
            distribution_rows.append({
                "split": split_name,
                "class_idx": class_idx,
                "class_name": class_names[class_idx],
                "count": count
            })

    df_distribution = pd.DataFrame(distribution_rows)
    df_distribution.to_csv(out_dir / "class_distribution.csv", index=False)


# ============================================================
# PESOS DE CLASE
# ============================================================

def compute_class_weights(dataset, num_classes, device):
    labels = [label for _, label in dataset.samples]

    class_sample_counts = np.array([
        labels.count(i) for i in range(num_classes)
    ])

    class_weights = class_sample_counts.sum() / (
        num_classes * class_sample_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(device)

    print("\nPesos de clase:")
    for i, w in enumerate(class_weights):
        print(f"  clase {i}: {w.item():.4f}")

    return class_weights


# ============================================================
# MODO DE ENTRENAMIENTO SEGÚN ESTRATEGIA
# ============================================================

def set_training_mode(model, exp_config):
    """
    Controla el modo train/eval según el experimento.

    Caso especial:
    - ResNet con strategy='fc':
      se congela el backbone y solo se entrena la fc.
      Se usa model.eval() para que BatchNorm no actualice estadísticas.
      Luego model.fc.train() para que Dropout de la fc funcione.
    """

    family = exp_config["family"]
    strategy = exp_config["strategy"]

    if family == "resnet" and strategy == "fc":
        model.eval()
        model.fc.train()
    else:
        model.train()


# ============================================================
# ENTRENAMIENTO DE UNA ÉPOCA
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    exp_config
):
    set_training_mode(model, exp_config)

    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_acc, epoch_f1


# ============================================================
# EVALUACIÓN
# ============================================================

def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * images.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return (
        epoch_loss,
        epoch_acc,
        epoch_f1,
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )


# ============================================================
# ENTRENAMIENTO COMPLETO
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    exp_config,
    out_dir,
    num_epochs,
    patience,
    class_names
):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_f1 = 0.0
    epochs_without_improvement = 0

    history = []

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)

        train_loss, train_acc, train_f1 = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            exp_config=exp_config
        )

        val_loss, val_acc, val_f1, _, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Train F1: {train_f1:.4f}"
        )

        print(
            f"Val   Loss: {val_loss:.4f} | "
            f"Val   Acc: {val_acc:.4f} | "
            f"Val   F1: {val_f1:.4f}"
        )

        print(f"Learning rate: {current_lr:.6f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1_macro": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1_macro": val_f1,
            "learning_rate": current_lr
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_wts = copy.deepcopy(model.state_dict())

            torch.save(
                best_model_wts,
                out_dir / "best_model.pth"
            )

            print("Nuevo mejor modelo guardado.")
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1
            print(
                f"Sin mejora durante "
                f"{epochs_without_improvement} epoch(s)."
            )

        if epochs_without_improvement >= patience:
            print("\nEarly stopping activado.")
            break

    df_history = pd.DataFrame(history)
    df_history.to_csv(out_dir / "training_history.csv", index=False)

    print("\nEntrenamiento finalizado.")
    print(f"Mejor F1 macro en validación: {best_val_f1:.4f}")

    save_training_curves(df_history, out_dir)

    return best_model_wts


# ============================================================
# GRÁFICAS DE ENTRENAMIENTO
# ============================================================

def save_training_curves(df_history, out_dir):
    plt.figure(figsize=(8, 5))
    plt.plot(df_history["epoch"], df_history["train_loss"], label="Train loss")
    plt.plot(df_history["epoch"], df_history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Evolución de la pérdida")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df_history["epoch"], df_history["train_acc"], label="Train accuracy")
    plt.plot(df_history["epoch"], df_history["val_acc"], label="Val accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Evolución del accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        df_history["epoch"],
        df_history["train_f1_macro"],
        label="Train F1 macro"
    )
    plt.plot(
        df_history["epoch"],
        df_history["val_f1_macro"],
        label="Val F1 macro"
    )
    plt.xlabel("Epoch")
    plt.ylabel("F1 macro")
    plt.title("Evolución del F1 macro")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "f1_macro_curve.png", dpi=300)
    plt.close()


# ============================================================
# EVALUACIÓN FINAL EN TEST
# ============================================================

def evaluate_on_test(
    model,
    test_loader,
    criterion,
    device,
    out_dir,
    class_names
):
    test_loss, test_acc, test_f1, y_true, y_pred, y_probs = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device
    )

    print("\n==============================")
    print("RESULTADOS EN TEST")
    print("==============================")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1 macro: {test_f1:.4f}")

    print("\nReporte de clasificación:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    ))

    save_test_results(
        test_loader=test_loader,
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        class_names=class_names,
        out_dir=out_dir
    )

    return test_loss, test_acc, test_f1


# ============================================================
# GUARDAR RESULTADOS DE TEST
# ============================================================

def save_test_results(
    test_loader,
    y_true,
    y_pred,
    y_probs,
    class_names,
    out_dir
):
    # Reporte de clasificación
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv(out_dir / "classification_report_test.csv")

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, values_format="d")
    plt.title("Matriz de confusión - Test")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_test.png", dpi=300)
    plt.close()

    df_cm = pd.DataFrame(
        cm,
        index=[f"real_{c}" for c in class_names],
        columns=[f"pred_{c}" for c in class_names]
    )

    df_cm.to_csv(out_dir / "confusion_matrix_test.csv")

    # Predicciones individuales
    test_dataset = test_loader.dataset
    test_paths = [path for path, _ in test_dataset.samples]

    pred_rows = []

    for img_path, true_label, pred_label, probs in zip(
        test_paths,
        y_true,
        y_pred,
        y_probs
    ):
        row = {
            "image_path": img_path,
            "true_idx": int(true_label),
            "true_class": class_names[int(true_label)],
            "pred_idx": int(pred_label),
            "pred_class": class_names[int(pred_label)],
            "correct": bool(true_label == pred_label)
        }

        for i, class_name in enumerate(class_names):
            row[f"prob_{class_name}"] = float(probs[i])

        pred_rows.append(row)

    df_predictions = pd.DataFrame(pred_rows)
    df_predictions.to_csv(out_dir / "test_predictions.csv", index=False)

    df_errors = df_predictions[df_predictions["correct"] == False]
    df_errors.to_csv(out_dir / "test_errors.csv", index=False)

    print(f"\nResultados guardados en: {out_dir}")
    print(
        f"Errores en test: "
        f"{len(df_errors)} de {len(df_predictions)} imágenes"
    )