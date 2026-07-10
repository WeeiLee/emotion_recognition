
import torch

from common.constants import NUM_LABELS
import pandas as pd
from collections import Counter
from pathlib import Path

# cargar el CSV de metadatos de audio y devolver un DataFrame limpio
def load_metadata(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = {"video", "key", "person_id", "label", "language", "split", "audio_extracted"}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(f"CSV 缺少列: {missing}")

    df = df[df["audio_extracted"] == 1].copy()

    df["split"] = df["split"].astype(str).str.lower()
    df["key"] = df["key"].astype(str)
    df["person_id"] = df["person_id"].astype(str).str.zfill(3)
    df["label"] = df["label"].astype(int)
    df["language"] = df["language"].astype(str).str.upper().str.strip()

    valid_splits = {"train", "val", "test"}
    invalid_splits = set(df["split"].unique()) - valid_splits

    if invalid_splits:
        raise ValueError(f"发现非法 split: {invalid_splits}")

    df["label_for_check"] = df["label"]

    if df["label_for_check"].min() < 0 or df["label_for_check"].max() >= NUM_LABELS:
        raise ValueError(
            f"label 超出范围。当前范围: "
            f"{df['label_for_check'].min()} - {df['label_for_check'].max()}"
        )

    return df

# verificar el leak de personas entre los splits
def check_split_leakage(train_df, val_df, test_df):
    train_persons = set(train_df["person_id"])
    val_persons = set(val_df["person_id"])
    test_persons = set(test_df["person_id"])

    print("\nSpeaker overlap check:")
    print("Train ∩ Val :", train_persons & val_persons)
    print("Train ∩ Test:", train_persons & test_persons)
    print("Val ∩ Test  :", val_persons & test_persons)

    if train_persons & val_persons or train_persons & test_persons or val_persons & test_persons:
        raise ValueError("发现 person_id 跨 split 泄漏，请检查 CSV。")


def print_distribution(name, df):
    print(f"\n{name}:")
    print("Samples:", len(df))
    print("Persons:", df["person_id"].nunique())
    print("Label distribution:", Counter(df["label"].tolist()))
    print("Language distribution:", Counter(df["language"].tolist()))

# guardar las predicciones de prueba en un CSV
def save_predictions(test_df, y_true, y_pred, cfg):
    test_result_df = test_df.copy()
    test_result_df["y_true"] = y_true
    test_result_df["y_pred"] = y_pred
    test_result_df["correct"] = test_result_df["y_true"] == test_result_df["y_pred"]

    result_path = Path(cfg.OUTPUT_DIR) / "test_predictions.csv"
    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    test_result_df.to_csv(result_path, index=False, encoding="utf-8-sig")

    print(f"\nTest predictions saved to: {result_path}")
    return test_result_df


# construir un DataFrame con los datos de video
def build_video_dataframe(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = {
        "key",
        "video_name",
        "split",
        "frame_id",
        "label",
        "language"
    }

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少列: {missing}")
    
    df["split"] = df["split"].astype(str).str.lower()
    df["frame_id"] = df["frame_id"].astype(int)
    df["label"] = df["label"].astype(int)
    df["language"] = df["language"].astype(str).str.upper().str.strip()

    video_rows = []

    for video_name, group in df.groupby("video_name"):
        group = group.sort_values("frame_id").reset_index(drop=True)

        split_values = group["split"].unique()
        label_values = group["label"].unique()
        lang_values = group["language"].unique()

        if len(split_values) != 1:
            raise ValueError(f"{video_name} 有多个 split: {split_values}")
        if len(label_values) != 1:
            raise ValueError(f"{video_name} 有多个 label: {label_values}")
        if len(lang_values) != 1:
            raise ValueError(f"{video_name} 有多个 language: {lang_values}")

        video_rows.append({
            "video_name": video_name,
            "split": split_values[0],
            "label": int(label_values[0]),
            "language": lang_values[0], 
            "keys": group["key"].tolist(),
            "num_frames": len(group),
        })

    return pd.DataFrame(video_rows)

# construir un DataFrame multimodal combinando los datos de audio y video
def build_multimodal_dataframe(cfg):
    audio_df = load_metadata(cfg.AUDIO_CSV_PATH)
    video_frame_df = build_video_dataframe(cfg.VIDEO_CSV_PATH)

    if "video_name" not in audio_df.columns:
        audio_df = audio_df.rename(columns={"video": "video_name"})

    audio_df = audio_df.rename(columns={
        "key": "audio_key"
    })

    video_df = video_frame_df.rename(columns={
        "keys": "video_keys"
    })

    # 3. audio/video 按 video_name 对齐
    multimodal_df = audio_df.merge(
        video_df,
        on=["video_name", "label", "language", "split"],
        how="inner",
    )

    if len(multimodal_df) == 0:
        raise ValueError(
            "No audio/video pairs after multimodal merge. "
            "Check video_name, label, language, and split alignment."
        )

    return multimodal_df.reset_index(drop=True)
