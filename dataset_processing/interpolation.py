import os
import cv2
import lmdb
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


VIDEO_ROOT = r"D:\Uni\TFG\EMO_DB_ULPGC\EMO_DB_ULPGC\Videos_ULPGC\Videos"
BBOX_CSV_PATH = r"D:\Uni\TFG\EMO_DB\ULPGC_face_data_filtered.csv"

OUTPUT_LMDB = r"D:\Uni\TFG\EMO_DB\ulpgc_face_lmdb"
OUTPUT_CSV = r"D:\Uni\TFG\EMO_DB\ulpgc_face_lmdb_metadata.csv"

#tamaño de la imagen de salida
TARGET_SIZE = (224, 224)
BBOX_SCALE = 1.0
SMOOTH_WINDOW = 5

VIDEO_EXT = ".mp4"

# tamaño de LMDB
MAP_SIZE = 50 * 1024**3



def smooth_1d(values, window):
    '''
    se realiza un suavizado de la interpolación para evitar saltos bruscos en las coordenadas del bounding box.
    '''
    if window <= 1:
        return values

    if window % 2 == 0:
        window += 1

    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")

    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)



def build_interpolated_bboxes(video_rows, frame_count):
    '''
    se construyen los bounding boxes interpolados para cada frame 
    del video, basándose en las detecciones de bounding box existentes en el CSV.
    '''
    if len(video_rows) == 0:
        return None

    rows = video_rows.copy()
    rows["frame_id"] = rows["frame_id"].astype(int)

    rows = rows[
        (rows["frame_id"] >= 0) &
        (rows["frame_id"] < frame_count)
    ]

    if len(rows) == 0:
        return None

    bbox_cols = ["x_min", "y_min", "x_max", "y_max"]

    #en caso de haya varias detecciones para un mismo frame, se promedian las coordenadas del bounding box
    rows = rows.groupby("frame_id")[bbox_cols].mean().reset_index()

    # obtener los frames conocidos y los frames completos
    known_frames = rows["frame_id"].to_numpy()
    full_frames = np.arange(frame_count)

    # se interpolan las coordenadas del bounding box para cada frame
    bboxes = np.zeros((frame_count, 4), dtype=np.float32)

    for i, col in enumerate(bbox_cols):

        known_values = rows[col].to_numpy()

        interp_vals = np.interp(full_frames, known_frames, known_values)

        bboxes[:, i] = smooth_1d(interp_vals, SMOOTH_WINDOW)

    return bboxes



def main():

    print("----- leyendo CSV...")

    # se lee el CSV con las detecciones de bounding box y agrupa por video_key
    df = pd.read_csv(BBOX_CSV_PATH)
    # se agrega una columna video_key para agrupar por nombre de video sin extensión
    df["video_key"] = df["video_name"].apply(lambda x: Path(str(x)).stem)

    grouped = dict(list(df.groupby("video_key")))


    #Iniciar entorno LMDB
    env = lmdb.open(
        OUTPUT_LMDB,
        map_size=MAP_SIZE,
        subdir=True,
        lock=True,
        readahead=False,
        meminit=False
    )

    txn = env.begin(write=True)

    metadata = []
    count = 0

    # obtener todos los archivos de video
    video_files = list(Path(VIDEO_ROOT).rglob(f"*{VIDEO_EXT}"))
    print(f"encontrado {len(video_files)} videos")

    # extraer la etiqueta desde el nombre del video
    def extract_label(video_name):
        name = Path(video_name).stem 
        parts = name.split("_")
        
        try:
            return int(parts[4])
        except:
            return -1

    #procesar cada video
    for video_path in tqdm(video_files):

        video_name = video_path.name
        video_key = video_path.stem

        if video_key not in grouped:
            continue

        # obtener las filas del CSV correspondientes a este video
        rows = grouped[video_key]

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0:
            cap.release()
            continue

        bboxes = build_interpolated_bboxes(rows, frame_count)

        if bboxes is None:
            cap.release()
            continue

        label = extract_label(video_name)

        frame_id = 0

        # recorrer todos los frames del video y guardar los crops de las caras en LMDB
        while True:

            ret, frame = cap.read()
            if not ret:
                break

            if frame_id >= frame_count:
                break

            h, w = frame.shape[:2]

            x1, y1, x2, y2 = bboxes[frame_id]

            bw = x2 - x1
            bh = y2 - y1

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            size = max(bw, bh) * BBOX_SCALE

            nx1 = int(max(0, cx - size / 2))
            ny1 = int(max(0, cy - size / 2))
            nx2 = int(min(w, cx + size / 2))
            ny2 = int(min(h, cy + size / 2))

            crop = frame[ny1:ny2, nx1:nx2]

            if crop.size == 0:
                frame_id += 1
                continue

            # resize tamaño de la imagen
            crop = cv2.resize(crop, TARGET_SIZE)

            # guardar la imagen en bytes
            success, buffer = cv2.imencode(".jpg", crop)

            if not success:
                frame_id += 1
                continue

            img_bytes = buffer.tobytes()

            # crear la clave de cada frame de cada video para LMDB

            key = f"{video_key}_{frame_id:06d}"

            # guardar con las claves y los datos en LMDB

            data = {
                "image": img_bytes,
                "label": label,
                "frame_id": frame_id,
                "video_name": video_name
            }

            txn.put(
                key.encode(),
                pickle.dumps(data)
            )

            metadata.append({
                "key": key,
                "video_name": video_name,
                "frame_id": frame_id,
                "label": label
            })

            count += 1

            # commit batch
            if count % 1000 == 0:
                txn.commit()
                txn = env.begin(write=True)

            frame_id += 1

        cap.release()

    # final commit
    txn.commit()
    env.close()

    # guardar el CSV con la metadata
    pd.DataFrame(metadata).to_csv(OUTPUT_CSV, index=False)

    print(f"LMDB: {OUTPUT_LMDB}")
    print(f"CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()