import torch
from torch.utils.data import Dataset

from common.video_reader import VideoReader


class VideoFrameDataset(Dataset):
    def __init__(self, video_df, lmdb_path, transform, clip_len=32):
        self.video_df = video_df.reset_index(drop=True)

        self.video_reader = VideoReader(
            lmdb_path=lmdb_path,
            transform=transform,
            clip_len=clip_len,
        )

    def __len__(self):
        return len(self.video_df)

    def __getitem__(self, idx):
        row = self.video_df.iloc[idx]

        frames = self.video_reader.load_frames(row["keys"])

        return {
            "frames": frames,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "video_name": row["video_name"],
            "language": row["language"],
        }