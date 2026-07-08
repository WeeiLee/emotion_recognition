import torch
from torch.utils.data import Dataset

from common.audio_reader import AudioReader


class LMDBAudioEmotionDataset(Dataset):
    def __init__(
        self,
        df,
        lmdb_path,
        feature_extractor,
        sample_rate=16000,
        max_length=16000 * 6,
        is_train=True,
    ):
        self.df = df.reset_index(drop=True)
        self.feature_extractor = feature_extractor
        self.is_train = is_train

        self.audio_reader = AudioReader(
            lmdb_path=lmdb_path,
            sample_rate=sample_rate,
            max_length=max_length,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        key = str(row["key"])
        label = int(row["label"])

        audio = self.audio_reader.load_processed_audio(
            key,
            is_train=self.is_train,
        )

        inputs = self.feature_extractor(
            audio.numpy(),
            sampling_rate=self.audio_reader.sample_rate,
            return_tensors="pt",
        )

        return {
            "input_values": inputs["input_values"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }