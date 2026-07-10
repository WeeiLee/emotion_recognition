from pathlib import Path

import pandas as pd


AUDIO_CSV_PATH = Path(r"D:\Uni\TFG\EMO_DB\processed_audio\metadata_audio.csv")
VIDEO_CSV_PATH = Path(r"D:\Uni\TFG\EMO_DB\ulpgc_face_lmdb_metadata.csv")
OUTPUT_CSV_PATH = Path(r"D:\Uni\TFG\EMO_DB\ulpgc_face_lmdb_metadata_final.csv")


def get_video_key_from_video_name(video_name):
    return Path(str(video_name)).stem


def load_audio_splits(audio_csv_path):
    audio_df = pd.read_csv(audio_csv_path)

    required_columns = {"key", "split"}
    missing_columns = required_columns - set(audio_df.columns)

    if missing_columns:
        raise ValueError(
            f"Audio CSV is missing required columns: {sorted(missing_columns)}"
        )

    audio_splits = audio_df[["key", "split"]].copy()
    audio_splits = audio_splits.rename(columns={"key": "video_key"})
    audio_splits = audio_splits.drop_duplicates(subset=["video_key"])

    return audio_splits


def add_split_to_video_metadata(video_csv_path, audio_splits):
    video_df = pd.read_csv(video_csv_path)

    if "video_name" in video_df.columns:
        video_df["video_key"] = video_df["video_name"].apply(get_video_key_from_video_name)
    elif "key" in video_df.columns:
        video_df["video_key"] = video_df["key"].astype(str).str.replace(
            r"_\d{6}$",
            "",
            regex=True,
        )
    else:
        raise ValueError("Video CSV needs either a 'video_name' column or a 'key' column.")

    if "split" in video_df.columns:
        video_df = video_df.drop(columns=["split"])

    merged_df = video_df.merge(audio_splits, on="video_key", how="left")

    missing_split_count = merged_df["split"].isna().sum()
    if missing_split_count > 0:
        print(f"Warning: {missing_split_count} rows did not find a matching split.")

    return merged_df



def main():

    '''
    se agrega la columna de split al CSV de metadatos de video usando el CSV de metadatos de audio
    '''
    audio_splits = load_audio_splits(AUDIO_CSV_PATH)
    merged_df = add_split_to_video_metadata(VIDEO_CSV_PATH, audio_splits)

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(OUTPUT_CSV_PATH, index=False)

    print("Done")
    print(f"Audio CSV: {AUDIO_CSV_PATH}")
    print(f"Video CSV: {VIDEO_CSV_PATH}")
    print(f"Output CSV: {OUTPUT_CSV_PATH}")
    print("Split counts:")
    print(merged_df["split"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
