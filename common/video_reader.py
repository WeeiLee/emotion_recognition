import io
import pickle
import lmdb
import numpy as np
import torch
from PIL import Image

# lector de video desde LMDB con preprocesamiento
class VideoReader:
    _ENV_CACHE = {}

    def __init__(self, lmdb_path, transform, clip_len=32):
        self.lmdb_path = str(lmdb_path)
        self.transform = transform
        self.clip_len = clip_len

    def _init_lmdb(self):
        if self.lmdb_path not in VideoReader._ENV_CACHE:
            VideoReader._ENV_CACHE[self.lmdb_path] = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=True,
                max_readers=126,
            )

        return VideoReader._ENV_CACHE[self.lmdb_path]
    
    # obtener índices de muestreo uniforme para un clip de longitud fija
    def uniform_sample_indices(self, num_frames):
        if num_frames >= self.clip_len:
            indices = np.linspace(0, num_frames - 1, self.clip_len).astype(int)
        else:
            indices = list(range(num_frames))
            while len(indices) < self.clip_len:
                indices.append(num_frames - 1)
            indices = np.array(indices)

        return indices

    # cargar una imagen desde LMDB y devolverla como un objeto PIL
    def load_image(self, txn, key):
        raw = txn.get(str(key).encode("utf-8"))

        if raw is None:
            raise KeyError(f"LMDB cannot find key: {key}")

        data = pickle.loads(raw)
        img_bytes = data["image"]

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        return img

    # cargar un clip de video desde LMDB y devolverlo como un tensor de PyTorch
    def load_frames(self, keys):
        env = self._init_lmdb()
        indices = self.uniform_sample_indices(len(keys))

        frames = []

        with env.begin(write=False) as txn:
            for i in indices:
                key = keys[i]
                img = self.load_image(txn, key)
                img = self.transform(img)
                frames.append(img)

        frames = torch.stack(frames, dim=0)

        return frames