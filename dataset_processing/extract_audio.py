import os
import csv
import lmdb
import subprocess
import tempfile
from pathlib import Path
from tqdm import tqdm
import random

# Config
ROOT_DIR = Path(r"D:\Uni\TFG\EMO_DB\EMO_DB")
OUTPUT_DIR = Path(r"D:\Uni\TFG\EMO_DB\processed_audio")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LMDB_PATH = OUTPUT_DIR / "audio.lmdb"
CSV_PATH = OUTPUT_DIR / "metadata_audio.csv"

TEST_IDS = {"002", "003", "028", "013", "110", "101", "107", "115", "203", "201"}
VAL_IDS = set()

#ratio de validación para asignar a los IDs de validación
VAL_RATIO = 0.20
RANDOM_SEED = 42

#16khz y monocanal para la extracción de audio
SAMPLE_RATE = 16000
CHANNELS = 1

# tamaño de lmdb
MAP_SIZE = 20 * 1024 * 1024 * 1024



def parse_video_name(video_path: Path):
    """
    extraer informacion desde nombre de video
    """
    stem = video_path.stem
    parts = stem.split("_")

    person_id = parts[0]
    language = parts[-1]
    label = parts[-2]

    return {
        "video": str(video_path),
        "key": stem,
        "person_id": person_id,
        "label": label,
        "language": language,
    }


def extract_audio_to_wav_bytes(video_path: Path):
    """
    usar ffmpeg extraer audio de mp4 y convertir a bytes de wav.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", str(CHANNELS),
        "-ar", str(SAMPLE_RATE),
        "-f", "wav",
        tmp_wav,
    ]

    try:
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        with open(tmp_wav, "rb") as f:
            audio_bytes = f.read()

        return audio_bytes

    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def collect_mp4_files(root_dir: Path):
    return sorted([
        p for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".mp4"
    ])


def assign_splits(records):
    '''
    asignar los splits de train/val/test basado en los person_ids
    '''
    all_persons = sorted({r["person_id"] for r in records})

    if VAL_IDS:
        val_ids = VAL_IDS
    else:
        candidate_persons = [p for p in all_persons if p not in TEST_IDS]
        random.seed(RANDOM_SEED)
        random.shuffle(candidate_persons)

        n_val = max(1, int(len(candidate_persons) * VAL_RATIO))
        val_ids = set(candidate_persons[:n_val])

    for r in records:
        pid = r["person_id"]

        if pid in TEST_IDS:
            r["split"] = "test"
        elif pid in val_ids:
            r["split"] = "val"
        else:
            r["split"] = "train"

    return records



def main():

    records = []
    video_files = collect_mp4_files(ROOT_DIR)
    print(f"encontrado {len(video_files)} videos")

    
    for video_path in video_files:
        try:
            record = parse_video_name(video_path)
            records.append(record)
        except Exception as e:
            print(f"salto: {video_path} | motivo: {e}")

    records = assign_splits(records)

    # inicializar LMDB
    env = lmdb.open(
        str(LMDB_PATH),
        map_size=MAP_SIZE,
        subdir=True,
        lock=True,
        readahead=False,
        meminit=False,
    )

    # extraer audio y guardar en LMDB
    with env.begin(write=True) as txn:
        for r in tqdm(records, desc="Extracting audio"):
            video_path = Path(r["video"])
            key = r["key"]

            try:
                audio_bytes = extract_audio_to_wav_bytes(video_path)
                txn.put(key.encode("utf-8"), audio_bytes)

            except Exception as e:
                print(f"salto: {video_path} | motivo: {e}")
                r["audio_extracted"] = 0
                continue

            r["audio_extracted"] = 1

    env.close()

    # guardar el CSV con la metadata y la info de split
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video",
                "key",
                "person_id",
                "label",
                "language",
                "split",
                "audio_extracted",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"LMDB guardado en: {LMDB_PATH}")
    print(f"CSV guardado en: {CSV_PATH}")

    split_count = {}
    for r in records:
        split_count[r["split"]] = split_count.get(r["split"], 0) + 1

    print("Split cantidad:", split_count)


if __name__ == "__main__":
    main()