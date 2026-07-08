import gc
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from configs.multimodal_config import MultimodalConfig
from common.seed import set_seed
from common.csv_data_utils import load_metadata, build_multimodal_dataframe, save_predictions
from common.eval_utils import print_report
from common.plot_utils import draw_confusion_matrix, draw_confusion_matrix_by_language
from common.constants import EMOTION_LABELS

from models.audio_model import get_extractor, load_audio_model
from models.video_model import build_video_model
from models.fusion_model import MultimodalFusionModel

from custom_datasets.multimodal_dataset import MultimodalDataset
from training.multi_trainer import fit_multimodal_model, evaluate


def main():
    cfg = MultimodalConfig()
    set_seed(cfg.SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(cfg.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ======================
    # 1. Load metadata
    # ======================

    multimodal_df = build_multimodal_dataframe(cfg)

    train_df = multimodal_df[multimodal_df["split"] == "train"].reset_index(drop=True)
    val_df = multimodal_df[multimodal_df["split"] == "val"].reset_index(drop=True)
    test_df = multimodal_df[multimodal_df["split"] == "test"].reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("train / val / test uno de ellos está vacío")

    print("TRAIN:", len(train_df))
    print("VAL:", len(val_df))
    print("TEST:", len(test_df))

    # ======================
    # 2. Load pretrained audio branch
    # ======================
    feature_extractor = get_extractor(cfg.MODEL_NAME)

    audio_model = load_audio_model(cfg)

    # ======================
    # 3. Load pretrained video branch
    # ======================
    video_model, video_transform = build_video_model(cfg, device)

    video_ckpt = torch.load(cfg.VIDEO_BEST_CHECKPOINT_PATH, map_location=device)
    video_model.load_state_dict(video_ckpt["model_state_dict"], strict=False)
    video_model.to(device)
    video_model.eval()

    # ======================
    # 4. Build multimodal datasets
    # ======================
    train_dataset = MultimodalDataset(
        train_df,
        audio_lmdb_path=cfg.AUDIO_LMDB_PATH,
        video_lmdb_path=cfg.VIDEO_LMDB_PATH,
        feature_extractor=feature_extractor,
        video_transform=video_transform,
        sample_rate=cfg.SAMPLE_RATE,
        max_length=cfg.MAX_LENGTH,
        clip_len=cfg.CLIP_LEN,
        is_train=True,
    )

    val_dataset = MultimodalDataset(
        val_df,
        audio_lmdb_path=cfg.AUDIO_LMDB_PATH,
        video_lmdb_path=cfg.VIDEO_LMDB_PATH,
        feature_extractor=feature_extractor,
        video_transform=video_transform,
        sample_rate=cfg.SAMPLE_RATE,
        max_length=cfg.MAX_LENGTH,
        clip_len=cfg.CLIP_LEN,
        is_train=False,
    )

    test_dataset = MultimodalDataset(
        test_df,
        audio_lmdb_path=cfg.AUDIO_LMDB_PATH,
        video_lmdb_path=cfg.VIDEO_LMDB_PATH,
        feature_extractor=feature_extractor,
        video_transform=video_transform,
        sample_rate=cfg.SAMPLE_RATE,
        max_length=cfg.MAX_LENGTH,
        clip_len=cfg.CLIP_LEN,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )

    # ======================
    # 5. Build fusion model
    # ======================
    model = MultimodalFusionModel(
        audio_encoder=audio_model,
        video_encoder=video_model,
        cfg=cfg,
    ).to(device)

    ckpt_path = output_dir / "best_multimodal_model.pt"

    # ======================
    # 6. Train fusion model
    # ======================
    fit_multimodal_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        ckpt_path=ckpt_path,
    )

    # ======================
    # 7. Test best model
    # ======================
    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc, test_f1, y_true, y_pred, y_langs, y_vnames = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        desc="Test",
    )

    print(f"\nTEST | Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | Macro F1: {test_f1:.4f}")
    print_report(y_true, y_pred)

    # ======================
    # 8. Save results
    # ======================
    result_df = test_df.copy()
    result_df["y_true"] = y_true
    result_df["y_pred"] = y_pred
    result_df["correct"] = result_df["y_true"] == result_df["y_pred"]

    result_path = output_dir / "test_predictions.csv"
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")

    draw_confusion_matrix(
        y_true,
        y_pred,
        labels=EMOTION_LABELS,
        title="Confusion Matrix Multimodal",
        save_path=output_dir / "confusion_matrix_overall.png",
    )

    draw_confusion_matrix_by_language(
        result_df,
        labels=EMOTION_LABELS,
        output_dir=output_dir,
    )

    # ======================
    # 9. Clean memory
    # ======================
    del model
    del audio_model
    del video_model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()