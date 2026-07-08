import torch
from torch.utils.data import Dataset

from common.audio_reader import AudioReader
from common.video_reader import VideoReader


class MultimodalDataset(Dataset):
    def __init__(
        self,
        multimodal_df,
        audio_lmdb_path,
        video_lmdb_path,
        feature_extractor,
        video_transform,
        sample_rate=16000,
        max_length=16000 * 6,
        clip_len=32,
        is_train=True,
    ):
        self.df = multimodal_df.reset_index(drop=True)
        self.feature_extractor = feature_extractor
        self.is_train = is_train

        self.audio_reader = AudioReader(
            lmdb_path=audio_lmdb_path,
            sample_rate=sample_rate,
            max_length=max_length,
        )

        self.video_reader = VideoReader(
            lmdb_path=video_lmdb_path,
            transform=video_transform,
            clip_len=clip_len,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        audio_key = row["audio_key"]
        video_keys = row["video_keys"]

        label = int(row["label"])

        audio, attention_mask = self.audio_reader.load_processed_audio_with_mask(
            audio_key,
            is_train=self.is_train,
        )

        audio_inputs = self.feature_extractor(
            audio.numpy(),
            sampling_rate=self.audio_reader.sample_rate,
            return_tensors="pt",
        )

        frames = self.video_reader.load_frames(video_keys)

        return {
            "input_values": audio_inputs["input_values"].squeeze(0),
            "attention_mask": attention_mask,
            "frames": frames,
            "label": torch.tensor(label, dtype=torch.long),
            "video_name": row["video_name"],
            "language": row["language"],
        }
    

