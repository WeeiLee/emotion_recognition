import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

# entrenar el modelo multimodal durante una época
def train_one_epoch(model, loader, criterion, optimizer, cfg, device):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Train", leave=False):
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        frames = batch["frames"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        logits = model(
            input_values=input_values,
            attention_mask=attention_mask,
            frames=frames,
        )

        loss = criterion(logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=cfg.GRAD_CLIP,
        )

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, acc, macro_f1

# evaluar el modelo multimodal en un conjunto de validación
@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Val"):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []
    all_langs = []
    all_vnames = []

    for batch in tqdm(loader, desc=desc, leave=False):
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        frames = batch["frames"].to(device)
        labels = batch["label"].to(device)

        logits = model(
            input_values=input_values,
            attention_mask=attention_mask,
            frames=frames,
        )

        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)

        preds = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        if "language" in batch:
            all_langs.extend(batch["language"])

        if "video_name" in batch:
            all_vnames.extend(batch["video_name"])

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, acc, macro_f1, all_labels, all_preds, all_langs, all_vnames

# entrenar el modelo multimodal durante varias épocas y guardar el mejor modelo según la métrica de validación
def fit_multimodal_model(
    model,
    train_loader,
    val_loader,
    cfg,
    device,
    ckpt_path,
):
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
    )

    best_val_f1 = 0.0
    epochs_no_improve = 0

    for epoch in range(1, cfg.EPOCHS + 1):
        train_loss, train_acc, train_f1 = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            cfg=cfg,
            device=device,
        )

        val_loss, val_acc, val_f1, _, _, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            desc="Val",
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss {train_loss:.4f} | "
            f"Train Acc {train_acc:.4f} | "
            f"Train F1 {train_f1:.4f} || "
            f"Val Loss {val_loss:.4f} | "
            f"Val Acc {val_acc:.4f} | "
            f"Val F1 {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_f1": best_val_f1,
                    "epoch": epoch,
                },
                ckpt_path,
            )

            print(f"Saved best model: {ckpt_path}")

        else:
            epochs_no_improve += 1

            if epochs_no_improve >= cfg.EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break
