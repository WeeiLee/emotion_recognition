import gc
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from configs.video_config import VideoConfig
from common.seed import set_seed
from custom_datasets.video_dataset import VideoFrameDataset
from common.csv_data_utils import build_video_dataframe, save_predictions
from models.video_model import build_video_model
from training.video_trainer import fit_video_model, evaluate
from common.eval_utils import print_report
from common.plot_utils import draw_confusion_matrix, draw_confusion_matrix_by_language
from common.constants import EMOTION_LABELS


def main():

    # cargar la configuración del entrenamiento de video
    cfg = VideoConfig()
    set_seed(cfg.SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(cfg.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # cargar el CSV de metadatos y construir un DataFrame con los datos de video
    full_df = build_video_dataframe(cfg.CSV_PATH)

    # dividir el DataFrame en conjuntos de entrenamiento, validación y prueba
    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    val_df = full_df[full_df["split"] == "val"].reset_index(drop=True)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

    # construir el modelo de video y el transformador de datos
    model, transform = build_video_model(cfg, device)
    model = model.to(device)

    # crear los datasets de video para entrenamiento, validación y prueba
    train_dataset = VideoFrameDataset(train_df, cfg.LMDB_PATH, transform, cfg.CLIP_LEN)
    val_dataset = VideoFrameDataset(val_df, cfg.LMDB_PATH, transform, cfg.CLIP_LEN)
    test_dataset = VideoFrameDataset(test_df, cfg.LMDB_PATH, transform, cfg.CLIP_LEN)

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

    ckpt_path = output_dir / "best_video_model.pt"

    fit_video_model(
        model,
        train_loader,
        val_loader,
        cfg,
        device,
        ckpt_path,
    )

    #best_ckpt = torch.load(ckpt_path, map_location=device)
    #model.load_state_dict(best_ckpt["model_state_dict"])

    _, test_acc, test_f1, y_true, y_pred, y_langs, y_vnames = evaluate(
        model,
        test_loader,
        torch.nn.CrossEntropyLoss(),
        device,
        desc="Test",
    )

    print(f"Accuracy: {test_acc:.4f} | Macro F1: {test_f1:.4f}")
    print_report(y_true, y_pred)

    result_df = save_predictions(test_df, y_true, y_pred, cfg)

    draw_confusion_matrix(
        y_true,
        y_pred,
        labels=EMOTION_LABELS,
        title="Confusion Matrix Video",
        save_path=output_dir / "confusion_matrix_overall.png",
    )

    draw_confusion_matrix_by_language(
        result_df,
        labels=EMOTION_LABELS,
        output_dir=output_dir,
    )

    del model
    gc.collect()

if __name__ == "__main__":
    main()