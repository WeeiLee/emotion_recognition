import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
from insightface.app import FaceAnalysis

# configuración
VIDEOS_DIR   = r"D:\Uni\TFG\EMO_DB_ULPGC\EMO_DB_ULPGC\Videos_ULPGC\Videos"
CSV_OUT      = r"D:\Uni\TFG\EMO_DB\ULPGC_face_data_filtered.csv"

#confianza mínima para considerar una detección válida
CONF_THRESH  = 0.5
DET_SIZE     = (320,320)
# número de frames por batch
BATCH_SIZE   = 16
# procesa 1 de cada N frames
FRAME_SKIP   = 1        

# usar la version de insightface con soporte para CUDA y ONNX Runtime
app = FaceAnalysis(
    name='buffalo_s',
    allowed_modules=['detection', 'landmark_2d_106'],  
    providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=DET_SIZE)


# escanear todos los videos en la carpeta y procesarlos por lotes
def process_videos():
    # obtener todos los archivos de video
    video_files = list(Path(VIDEOS_DIR).rglob("*.mp4"))
    results = []

    for video_path in tqdm(video_files, desc="Videos"):
        # abrir el video
        cap = cv2.VideoCapture(str(video_path))

        batch_frames = []
        batch_ids = []

        frame_id = 0

        while True:

            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % FRAME_SKIP != 0:
                frame_id += 1
                continue
            # agregar el frame y su id al batch
            batch_frames.append(frame)
            batch_ids.append(frame_id)

            # procesar el batch si se ha alcanzado el tamaño del batch
            if len(batch_frames) == BATCH_SIZE:

                process_batch(batch_frames, batch_ids, video_path, results)

                batch_frames = []
                batch_ids = []

            frame_id += 1

        # procesar batch restante
        if batch_frames:
            process_batch(batch_frames, batch_ids, video_path, results)

        cap.release()

    # guardar los resultados en un archivo CSV
    df = pd.DataFrame(results)
    df.to_csv(CSV_OUT, index=False)

    print(f"\nGuardadas {len(df)} detecciones en {CSV_OUT}")



# procesar un batch de frames y agregar los resultados a la lista
def process_batch(frames, frame_ids, video_path, results):

    for frame, fid in zip(frames, frame_ids):

        faces = app.get(frame)
        # filtrar las detecciones con confianza suficiente
        valid_faces = [f for f in faces if f.det_score > CONF_THRESH]

        if not valid_faces:
            continue

        # seleccionar la detección con el área de bounding box más grande (cara principal)
        best_face = max(
            valid_faces,
            key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])
        )

        x1,y1,x2,y2 = best_face.bbox
        kps = best_face.kps

        # crear un diccionario con la información de la detección
        row = {

            "video_name": video_path.name,
            "video_path": str(video_path),
            "frame_id": fid,

            "conf": float(best_face.det_score),

            "x_min": float(x1),
            "y_min": float(y1),
            "x_max": float(x2),
            "y_max": float(y2),

            "lex": float(kps[0][0]),
            "ley": float(kps[0][1]),

            "rex": float(kps[1][0]),
            "rey": float(kps[1][1]),

            "nx": float(kps[2][0]),
            "ny": float(kps[2][1]),

            "lmx": float(kps[3][0]),
            "lmy": float(kps[3][1]),

            "rmx": float(kps[4][0]),
            "rmy": float(kps[4][1])
        }

        results.append(row)


if __name__ == "__main__":
    process_videos()