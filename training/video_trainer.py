
from tqdm import tqdm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

# entrenar el modelo de video durante varias épocas y guardar el mejor modelo según la métrica de validación
def fit_video_model(model, train_loader, val_loader, cfg, device, output_path):
    optimizer = build_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    epochs_no_improve = 0

    for epoch in range(1, cfg.EPOCHS + 1):
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_f1, _, _, _, _ = evaluate(
            model, val_loader, criterion, device, desc="Val"
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train F1 {train_f1:.4f} | "
            f"Val F1 {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "best_val_f1": best_val_f1},
                output_path,
            )
        else:
            epochs_no_improve += 1

            if epochs_no_improve >= cfg.EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break


# entrenar el modelo de video durante una época
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Train", leave=False):
        frames = batch["frames"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(frames)
        loss = criterion(logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, f1

# evaluar el modelo de video en un conjunto de validación
@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Val"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_langs = []
    all_vnames = []

    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device)
        labels = batch["label"].to(device)

        logits = model(frames)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        if "language" in batch:
            all_langs.extend(batch["language"])
            all_vnames.extend(batch["video_name"])

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    
    return avg_loss, acc, f1, all_labels, all_preds, all_langs, all_vnames


# construir el optimizador para el modelo de video
def build_optimizer(model, cfg):

    backbone_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and "backbone" in n
    ]

    head_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and "backbone" not in n
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": head_params,
                "lr": cfg.LR,
            },
            {
                "params": backbone_params,
                "lr": cfg.BACKBONE_LR,
            },
        ],
        weight_decay=cfg.WEIGHT_DECAY,
    )

    return optimizer