from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

try:
    import cv2
except Exception:
    cv2 = None

from utils.utils import generate_filename

_RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"


class RLImageRecorder:
    """Records already-rendered RL observation frames without extra camera renders."""

    def __init__(
        self,
        *,
        name: str,
        enabled: bool = False,
        env_idx: int = 0,
        fps: int = 30,
        record_every_n_episodes: int = 1,
        episodes_per_video: int = 1,
        channels_first: bool = True,
        normalize: bool = False,
    ):
        self.name = str(name)
        self.enabled = bool(enabled)
        self.env_idx = max(0, int(env_idx))
        self.fps = max(1, int(fps))
        self.record_every_n_episodes = max(1, int(record_every_n_episodes))
        self.episodes_per_video = max(1, int(episodes_per_video))
        self.channels_first = bool(channels_first)
        self.normalize = bool(normalize)
        self._frames: List[np.ndarray] = []
        self._recorded_episode_count = 0
        self._completed_episode_count = 0
        self._recording_active = True
        self._segment_index = 0
        self._warned_missing_cv2 = False

    @property
    def buffered_frame_count(self) -> int:
        return len(self._frames)

    def record_batch(self, rgb_batch: torch.Tensor):
        if not self.enabled or not self._recording_active:
            return
        if cv2 is None:
            if not self._warned_missing_cv2:
                print("[RL_IMAGE_RECORDER] cv2 is not available; skipping RL video recording.")
                self._warned_missing_cv2 = True
            return
        if rgb_batch is None:
            return

        frame = rgb_batch[min(self.env_idx, int(rgb_batch.shape[0]) - 1)].detach()
        if self.channels_first:
            frame = frame.permute(1, 2, 0)
        frame = frame.cpu().numpy()

        if self.normalize:
            frame = np.clip(frame, 0.0, 1.0) * 255.0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        self._frames.append(np.ascontiguousarray(frame))

    def save_segment(self, save_file: Optional[Path] = None):
        if not self.enabled or not self._frames:
            return
        if cv2 is None:
            self._frames.clear()
            return

        self._segment_index += 1
        if save_file is None:
            save_file = generate_filename(
                prefix=f"{self.name}_ep_chunk_{self._segment_index:04d}",
                extension="mp4",
                folder_path=str(_RECORDINGS_DIR),
            )
        else:
            save_file = Path(save_file)
            save_file.parent.mkdir(parents=True, exist_ok=True)
        height, width = self._frames[0].shape[:2]
        writer = cv2.VideoWriter(
            save_file,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            print(f"[RL_IMAGE_RECORDER] Failed to open video writer: {save_file}")
            self._frames.clear()
            return

        for frame_index, frame in enumerate(self._frames):
            output_frame = frame.copy()
            self._draw_video_timestamp(output_frame, frame_index)
            writer.write(cv2.cvtColor(output_frame, cv2.COLOR_RGB2BGR))
        writer.release()
        self._frames.clear()
        print(f"[RL_IMAGE_RECORDER] Saved RL camera recording to: {save_file}")

    def _draw_video_timestamp(self, frame: np.ndarray, frame_index: int) -> None:
        """Draw playback time on the saved copy without changing RL observations."""
        if cv2 is None:
            return
        timestamp = f"t={float(frame_index) / self.fps:.1f}s"
        origin = (2, max(10, min(12, int(frame.shape[0]) - 2)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            frame,
            timestamp,
            origin,
            font,
            0.3,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            timestamp,
            origin,
            font,
            0.3,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def on_episode_end(self, episode_count: int = 1, env_ids: Optional[object] = None):
        if not self.enabled:
            return

        if env_ids is None:
            completed_record_env_episodes = max(0, int(episode_count))
        else:
            if torch.is_tensor(env_ids):
                env_ids = env_ids.detach().cpu().tolist()
            completed_record_env_episodes = sum(
                1 for env_id in env_ids if int(env_id) == self.env_idx
            )

        if completed_record_env_episodes <= 0:
            return

        for _ in range(completed_record_env_episodes):
            if self._recording_active:
                self._recorded_episode_count += 1
                if self._recorded_episode_count >= self.episodes_per_video:
                    self.save_segment()
                    self._recorded_episode_count = 0

            self._completed_episode_count += 1
            next_episode_number = self._completed_episode_count + 1
            self._recording_active = (
                (next_episode_number - 1) % self.record_every_n_episodes == 0
            )

    def reset(self):
        self._recorded_episode_count = 0
        self._completed_episode_count = 0
        self._recording_active = True

    def stop(self):
        self.save_segment()
