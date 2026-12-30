import torch
import pathlib
import numpy as np

from torch.utils.data import Dataset, DataLoader


class CompMoDataset(Dataset):

    def __init__(self,
                 window_size=16,
                 rotate_to_z_up=True,
                 dataset_dir='assets/datasets'):
        super().__init__()

        self.dataset_dir = dataset_dir
        self.window_size = window_size
        self.rotate_to_z_up = rotate_to_z_up

        self.compmo_dir = pathlib.Path(dataset_dir) / 'compmo'
        self.motion_files_dir = self.compmo_dir / 'train'

        with open(self.compmo_dir / 'train.txt', 'r') as index_file:
            self.motion_ids = [line.strip() for line in index_file if line.strip()]

        self.captions = []
        current_actions = []
        with open(self.compmo_dir / 'overall_timelines.txt', 'r') as timeline_file:
            for line in timeline_file:
                if line.strip():
                    current_actions.append(self.parse_action_line(line))
                elif current_actions:
                    self.captions.append(current_actions)
                    current_actions = []

            if current_actions:
                self.captions.append(current_actions)

    def __len__(self):
        return len(self.motion_ids)

    def __getitem__(self, index: int):
        motion_id = self.motion_ids[index]
        timeline_index = int(self.motion_ids[index])
        if not 0 <= timeline_index < len(self.captions):
            raise ValueError(f'No timeline found for motion {motion_id}')

        motion_path = self.motion_files_dir / f'{motion_id}.npy'
        if not motion_path.is_file():
            raise FileNotFoundError(f"{motion_path} is not a file")

        array = np.load(motion_path, allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (24, 3):
            raise ValueError(f"Expected CompMo shape [frames, 24, 3], got {array.shape}")

        if array.shape[0] < self.window_size:
            raise ValueError(f"Motion {motion_id} has less that {self.window_size} frames")

        motion = torch.as_tensor(array, dtype=torch.float32)
        motion = motion[:, :22, :]

        if self.rotate_to_z_up:
            motion = torch.stack(
                (
                    motion[..., 0],
                    motion[..., 2],
                    -motion[..., 1]
                ),
                dim=-1
            )

        caption = self.format_action(self.captions[timeline_index])
        return motion.contiguous(), caption

    @staticmethod
    def parse_action_line(line: str):
        fields = [field.strip() for field in line.strip().split('#')]
        if len(fields) < 3:
            raise ValueError(f"Expected 3 fields, got {len(fields)}")

        description = fields[0]
        if not description:
            raise ValueError(f"Expected description, got empty string")

        start_seconds, end_seconds = float(fields[1]), float(fields[2])
        if not 0 <= start_seconds < end_seconds:
            raise ValueError(f"Invalid action interval: {start_seconds}-{end_seconds}")

        return {
            'description': description,
            'start_seconds': start_seconds,
            'end_seconds': end_seconds,
            'metadata': fields[3:]
        }

    @staticmethod
    def format_action(actions):
        descriptions = []
        for action in actions:
            total_ms = round(action["start_seconds"] * 1000)
            minutes, remainder = divmod(total_ms, 60_000)
            seconds, milliseconds = divmod(remainder, 1000)

            timestamp = f"{minutes:02d}:{seconds:02d}:{milliseconds:03d}"
            descriptions.append(f"{timestamp} - {action['description']}")

        return ", ".join(descriptions)

def build_compmo_dataloader(batch_size=1, num_workers=0):

    dataset = CompMoDataset()
    return DataLoader(dataset,
                      shuffle=True,
                      batch_size=batch_size,
                      num_workers=num_workers,
                      collate_fn=collate_motion_caption)

def collate_motion_caption(batch):
    motions, captions = zip(*batch)
    return list(motions), list(captions)