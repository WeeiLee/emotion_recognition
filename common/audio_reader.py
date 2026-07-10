import io
import random
import lmdb
import torch
import torch.nn.functional as F
import torchaudio
import soundfile as sf

#lector de audio desde LMDB con preprocesamiento
class AudioReader:
    _ENV_CACHE = {}

    def __init__(self, lmdb_path, sample_rate=16000, max_length=16000 * 6):
        self.lmdb_path = str(lmdb_path)
        self.sample_rate = sample_rate
        self.max_length = max_length

    def _init_lmdb(self):
        if self.lmdb_path not in AudioReader._ENV_CACHE:
            AudioReader._ENV_CACHE[self.lmdb_path] = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=True,
                max_readers=2048,
            )

        return AudioReader._ENV_CACHE[self.lmdb_path]

    # cargar el audio desde LMDB y devolverlo como un tensor de PyTorch
    def load_waveform(self, key):
        env = self._init_lmdb()

        with env.begin(write=False) as txn:
            audio_bytes = txn.get(str(key).encode("utf-8"))

        if audio_bytes is None:
            raise KeyError(f"Key not found in LMDB: {key}")

        audio_buffer = io.BytesIO(audio_bytes)
        waveform, sr = sf.read(audio_buffer, dtype="float32")

        waveform = torch.tensor(waveform, dtype=torch.float32)

        if waveform.ndim > 1:
            waveform = waveform.mean(dim=1)

        waveform = waveform.flatten()

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sr,
                new_freq=self.sample_rate,
            )

        max_val = waveform.abs().max()
        if max_val > 0:
            waveform = waveform / max_val

        return waveform

    # recortar o rellenar el audio para que tenga la longitud uniforme
    def crop_or_pad(self, audio, is_train=True):
        current_length = audio.shape[0]
        target_length = self.max_length

        if current_length > target_length:
            if is_train:
                start = random.randint(0, current_length - target_length)
            else:
                start = (current_length - target_length) // 2

            audio = audio[start:start + target_length]

        elif current_length < target_length:
            pad_len = target_length - current_length
            audio = F.pad(audio, (0, pad_len))

        return audio

    # aplicar aumentos de datos al audio
    def augment(self, audio, is_train=True, mask=None):
        if is_train and random.random() < 0.5:
            noise = torch.randn_like(audio) * 0.005
            if mask is not None:
                noise = noise * mask
            audio = audio + noise

        return audio

    # cargar el audio preprocesado desde LMDB
    def load_processed_audio(self, key, is_train=True):
        try:
            audio = self.load_waveform(key)
        except Exception as e:
            print(f"[AUDIO LOAD ERROR] key={key} -> {e}")
            audio = torch.zeros(self.max_length, dtype=torch.float32)

        audio = self.crop_or_pad(audio, is_train=is_train)
        audio = self.augment(audio, is_train=is_train)

        return audio

    # recortar o rellenar el audio para que tenga la longitud uniforme y devolver una máscara
    def crop_or_pad_with_mask(self, audio, is_train=True):
        current_length = audio.shape[0]
        target_length = self.max_length

        if current_length > target_length:
            if is_train:
                start = random.randint(0, current_length - target_length)
            else:
                start = (current_length - target_length) // 2

            audio = audio[start:start + target_length]
            mask = torch.ones(target_length, dtype=torch.long)

        elif current_length < target_length:
            pad_len = target_length - current_length
            audio = F.pad(audio, (0, pad_len))
            mask = torch.cat([
                torch.ones(current_length, dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])

        else:
            mask = torch.ones(target_length, dtype=torch.long)

        return audio, mask

    
    def load_processed_audio_with_mask(self, key, is_train=True):
        try:
            audio = self.load_waveform(key)
            load_failed = False
        except Exception as e:
            print(f"[AUDIO LOAD ERROR] key={key} -> {e}")
            audio = torch.zeros(self.max_length, dtype=torch.float32)
            load_failed = True

        audio, mask = self.crop_or_pad_with_mask(audio, is_train=is_train)
        if load_failed:
            mask = torch.zeros_like(mask)

        audio = self.augment(audio, is_train=is_train, mask=mask.to(audio.dtype))

        return audio, mask
