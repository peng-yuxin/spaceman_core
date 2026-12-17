import os


def _isolate_torchrun_cuda_device() -> str | None:
    """Give Genesis and PyTorch one logical CUDA device per torchrun process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return None

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    original = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_devices = (
        [device.strip() for device in original.split(",") if device.strip()]
        if original
        else [str(index) for index in range(world_size)]
    )
    if local_rank >= len(visible_devices):
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} has no matching CUDA device in "
            f"CUDA_VISIBLE_DEVICES={original!r}."
        )

    selected_device = visible_devices[local_rank]
    os.environ["SPACEMAN_ORIGINAL_CUDA_VISIBLE_DEVICES"] = (
        original if original is not None else ""
    )
    os.environ["SPACEMAN_PHYSICAL_CUDA_DEVICE"] = selected_device
    os.environ["CUDA_VISIBLE_DEVICES"] = selected_device
    # EGL enumerates physical display devices independently from CUDA's logical
    # remapping. Numeric CUDA selections can therefore be mapped explicitly.
    if selected_device.isdigit():
        os.environ["EGL_DEVICE_ID"] = selected_device
    return selected_device


_TORCHRUN_PHYSICAL_CUDA_DEVICE = _isolate_torchrun_cuda_device()
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import genesis as gs

current_file_path = Path(__file__).resolve().parent
project_src_path = current_file_path.parent
sys.path.append(str(project_src_path))

from RL.policies.multimodal_extractor import MultiModalExtractor
import configs.asset_configs as asset_configs
from configs.registry import make_starlink_morph
from configs.registry import get_legacy_camera
from configs.scene_registry import resolve_scene_assets
FRANKA_S_Q_CAMERA = get_legacy_camera("franka_merge")
from configs.configs import APP_SETTINGS, SCENE_SETTINGS, TPV_CAM_SETTINGS
from tasks.RL_task_parallel import PPO, gym, make_parallel_vec_env, spaces
from tasks.RL_task_parallel_stage1 import make_stage1_vec_env
from tasks.RL_task_parallel_stage2 import make_stage2_vec_env

try:
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
except Exception:
    BaseCallback = None
    CallbackList = None
    CheckpointCallback = None

try:
    from stable_baselines3.common.vec_env import VecNormalize
    from stable_baselines3.common.utils import explained_variance
except Exception:
    VecNormalize = None
    explained_variance = None


STAGE1_DEFAULT_TOTAL_TIMESTEPS = 70_000_000
STAGE1_DEFAULT_NUM_ENVS = 800
STAGE1_DEFAULT_N_STEPS = 128
STAGE1_DEFAULT_BATCH_SIZE = 2_048
STAGE1_DEFAULT_CHECKPOINT_FREQ = 1_000_000

STAGE2_DEFAULT_TOTAL_TIMESTEPS = 40_000_000
STAGE2_DEFAULT_NUM_ENVS = STAGE1_DEFAULT_NUM_ENVS
# Preserve the historical 100 envs x 512 steps = 51,200 samples per GPU.
STAGE2_DEFAULT_N_STEPS = 64
STAGE2_DEFAULT_BATCH_SIZE = 256
STAGE2_DEFAULT_CHECKPOINT_FREQ = 1_000_000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PPO for the batched satellite side-edge grasp task."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="stage1",
        choices=("stage1", "stage2", "full"),
        help=(
            "Training stage. Use 'stage1' for base alignment, 'stage2' for "
            "base-held arm grasp pose, or 'full' for side grasp."
        ),
    )
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
    )
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help=(
            "Path to a saved PPO .zip model to continue training from, e.g. "
            "a final_model.zip or a file under checkpoints/."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help=(
            "Per-environment PPO rollout length; stage1 defaults to 128 and "
            "stage2 defaults to 64."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Global PPO mini-batch size. In multi-GPU stage1/stage2 training "
            "it is divided evenly across ranks."
        ),
    )
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=None,
        help="Global environment timesteps between checkpoints.",
    )
    parser.add_argument(
        "--metric-log-freq",
        type=int,
        default=1000,
        help="Training steps between custom TensorBoard metric logs.",
    )
    parser.add_argument(
        "--timing-profile",
        action="store_true",
        help=(
            "Synchronize CUDA at profiling boundaries and report PPO/environment "
            "timing. Intended for short diagnostic runs only."
        ),
    )
    parser.add_argument(
        "--timing-profile-interval",
        type=int,
        default=100,
        help="Vector steps averaged into each environment timing report.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device for PPO. Use 'auto', 'cuda', 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--scene",
        dest="scene_id",
        type=str,
        default="starlink_franka_capture",
        help="Registered scene ID controlling asset selection and randomization.",
    )
    parser.add_argument(
        "--target-satellite",
        "--target-asset",
        dest="target_satellite_id",
        type=str,
        default=None,
        help="Override the scene's target satellite ID.",
    )
    parser.add_argument(
        "--satellite-manipulator",
        dest="satellite_manipulator_id",
        type=str,
        default=None,
        help="Override the scene's satellite_manipulator ID.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help=(
            "Number of parallel environments per GPU/process. The global "
            "environment count is --num-envs multiplied by WORLD_SIZE. "
            "Stage1 and stage2 default to 800 per GPU."
        ),
    )
    parser.add_argument(
        "--target-position-noise",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the scene's reset-time target position noise setting.",
    )
    parser.add_argument(
        "--enable-visual-obs",
        dest="enable_visual_obs",
        action="store_true",
        help="Use camera RGB observations in addition to low-dimensional state.",
    )
    parser.add_argument(
        "--disable-visual-obs",
        dest="enable_visual_obs",
        action="store_false",
        help="Disable camera RGB observations and train with low-dimensional state only.",
    )
    parser.add_argument(
        "--enable-target-relative-obs",
        dest="enable_target_relative_obs",
        action="store_true",
        help=(
            "For stage-1/stage-2 non-visual training, append oracle target "
            "data to the low-dimensional state."
        ),
    )
    parser.add_argument(
        "--disable-target-relative-obs",
        dest="enable_target_relative_obs",
        action="store_false",
        help=(
            "For stage-1/stage-2 non-visual training, do not append "
            "oracle target data to the low-dimensional state."
        ),
    )
    parser.add_argument(
        "--image-shape",
        type=int,
        nargs=3,
        metavar=("C", "H", "W"),
        default=(3, 84, 84),
        help="Image observation shape passed to the policy extractor.",
    )
    parser.add_argument(
        "--normalize-images",
        action="store_true",
        help="Normalize image observations to [0, 1] in the environment.",
    )
    parser.add_argument(
        "--image-encoder-type",
        type=str,
        default="cnn",
        choices=("cnn", "vit"),
        help="Visual backbone used by the multimodal feature extractor.",
    )
    parser.add_argument("--state-feature-dim", type=int, default=128)
    parser.add_argument("--image-feature-dim", type=int, default=256)
    parser.add_argument("--fused-feature-dim", type=int, default=256)
    parser.add_argument(
        "--stage2-base-distance",
        type=float,
        default=1.1,
        help="Stage-2 base initialization distance from the target grasp point in meters.",
    )
    parser.add_argument(
        "--stage2-enable-target-collision",
        action="store_true",
        help=(
            "Enable physical target collision in stage-2. Disabled by default "
            "so pose training is not disturbed by contact forces."
        ),
    )
    parser.add_argument(
        "--env-spacing",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=(17.0, 17.0),
        help="Spacing between parallel env replicas in the Genesis batched scene.",
    )
    parser.add_argument(
        "--n-envs-per-row",
        type=int,
        default=None,
        help="Optional row width for env grid layout.",
    )
    parser.add_argument(
        "--center-envs-at-origin",
        dest="center_envs_at_origin",
        action="store_true",
        help="Center the env grid around the origin.",
    )
    parser.add_argument(
        "--no-center-envs-at-origin",
        dest="center_envs_at_origin",
        action="store_false",
        help="Do not center the env grid around the origin.",
    )
    parser.set_defaults(
        center_envs_at_origin=True,
        enable_visual_obs=True,
        enable_target_relative_obs=None,
    )
    return parser.parse_args()


def apply_training_defaults(args):
    args._batch_size_defaulted = args.batch_size is None
    if args.stage == "stage1":
        args.total_timesteps = (
            STAGE1_DEFAULT_TOTAL_TIMESTEPS
            if args.total_timesteps is None
            else args.total_timesteps
        )
        args.num_envs = (
            STAGE1_DEFAULT_NUM_ENVS if args.num_envs is None else args.num_envs
        )
        args.n_steps = (
            STAGE1_DEFAULT_N_STEPS if args.n_steps is None else args.n_steps
        )
        args.batch_size = (
            STAGE1_DEFAULT_BATCH_SIZE
            if args.batch_size is None
            else args.batch_size
        )
        args.checkpoint_freq = (
            STAGE1_DEFAULT_CHECKPOINT_FREQ
            if args.checkpoint_freq is None
            else args.checkpoint_freq
        )
        return args

    if args.stage == "stage2":
        args.total_timesteps = (
            STAGE2_DEFAULT_TOTAL_TIMESTEPS
            if args.total_timesteps is None
            else args.total_timesteps
        )
        args.num_envs = (
            STAGE2_DEFAULT_NUM_ENVS if args.num_envs is None else args.num_envs
        )
        args.n_steps = (
            STAGE2_DEFAULT_N_STEPS if args.n_steps is None else args.n_steps
        )
        args.batch_size = (
            STAGE2_DEFAULT_BATCH_SIZE
            if args.batch_size is None
            else args.batch_size
        )
        args.checkpoint_freq = (
            STAGE2_DEFAULT_CHECKPOINT_FREQ
            if args.checkpoint_freq is None
            else args.checkpoint_freq
        )
        return args

    args.total_timesteps = 1_000_000 if args.total_timesteps is None else args.total_timesteps
    args.num_envs = 2 if args.num_envs is None else args.num_envs
    args.n_steps = 2048 if args.n_steps is None else args.n_steps
    args.batch_size = 256 if args.batch_size is None else args.batch_size
    args.checkpoint_freq = 20_000 if args.checkpoint_freq is None else args.checkpoint_freq
    return args


@dataclass(frozen=True)
class DistributedLayout:
    world_size: int
    global_num_envs: int
    local_num_envs: int
    global_batch_size: int
    local_batch_size: int
    global_rollout_size: int
    local_rollout_size: int
    local_total_timesteps: int


@dataclass
class DistributedContext:
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    device_index: int = 0
    physical_cuda_device: str | None = None
    initialized: bool = False

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> str:
        return f"cuda:{self.device_index}" if self.enabled else "auto"

    def barrier(self) -> None:
        if self.enabled and dist.is_initialized():
            dist.barrier()

    def close(self, *, graceful: bool = True) -> None:
        if self.initialized and graceful and dist.is_initialized():
            dist.destroy_process_group()
        self.initialized = False


def initialize_distributed(args) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    context = DistributedContext(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        device_index=0 if world_size > 1 else local_rank,
        physical_cuda_device=_TORCHRUN_PHYSICAL_CUDA_DEVICE,
    )
    if world_size <= 1:
        return context
    if args.stage not in ("stage1", "stage2"):
        raise ValueError(
            "Multi-GPU training is implemented for stage1 and stage2 only."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Multi-GPU stage1/stage2 training requires CUDA.")
    if context.device_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"Logical CUDA device {context.device_index} is unavailable after "
            f"isolating LOCAL_RANK={local_rank}; visible CUDA devices="
            f"{torch.cuda.device_count()}."
        )
    requested_device = args.device.strip().lower()
    if requested_device not in ("auto", "cuda", f"cuda:{context.device_index}"):
        raise ValueError(
            "In torchrun mode each process sees one isolated GPU, so --device "
            f"must be 'auto', 'cuda', or cuda:{context.device_index}; "
            f"got {args.device!r}."
        )
    torch.cuda.set_device(context.device_index)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=timedelta(minutes=30),
    )
    context.initialized = True
    print(
        "[DISTRIBUTED_DEVICE] "
        f"rank={rank}/{world_size} local_rank={local_rank} "
        f"physical_gpu={context.physical_cuda_device} "
        f"logical_device=cuda:{context.device_index} "
        f"torch_device={torch.cuda.current_device()} "
        f"name={torch.cuda.get_device_name(context.device_index)}",
        flush=True,
    )
    return context


def resolve_distributed_layout(args, context: DistributedContext) -> DistributedLayout:
    world_size = context.world_size
    # One RTX 5090 reached its measured rollout saturation near 800 stage-1
    # environments. --num-envs always describes one rank, so changing the
    # torchrun world size never silently changes the per-GPU simulation load.
    if getattr(args, "_batch_size_defaulted", False):
        if args.stage == "stage1":
            args.batch_size = STAGE1_DEFAULT_BATCH_SIZE * world_size
        elif args.stage == "stage2":
            args.batch_size = STAGE2_DEFAULT_BATCH_SIZE * world_size
    if args.num_envs < 1 or args.n_steps < 1 or args.batch_size < 2:
        raise ValueError("--num-envs and --n-steps must be positive; --batch-size must be at least 2.")
    if args.total_timesteps < 1:
        raise ValueError("--total-timesteps must be positive.")

    if args.batch_size % world_size != 0:
        if getattr(args, "_batch_size_defaulted", False):
            args.batch_size = math.ceil(args.batch_size / world_size) * world_size
        else:
            raise ValueError(
                f"Global --batch-size={args.batch_size} must be divisible by "
                f"WORLD_SIZE={world_size}."
            )

    local_num_envs = args.num_envs
    global_num_envs = local_num_envs * world_size
    local_batch_size = args.batch_size // world_size
    local_rollout_size = local_num_envs * args.n_steps
    if local_batch_size > local_rollout_size:
        raise ValueError(
            f"Per-rank batch size {local_batch_size} exceeds per-rank rollout "
            f"size {local_rollout_size}."
        )
    return DistributedLayout(
        world_size=world_size,
        global_num_envs=global_num_envs,
        local_num_envs=local_num_envs,
        global_batch_size=args.batch_size,
        local_batch_size=local_batch_size,
        global_rollout_size=global_num_envs * args.n_steps,
        local_rollout_size=local_rollout_size,
        local_total_timesteps=math.ceil(args.total_timesteps / world_size),
    )


def resolve_stage_settings(args):
    if args.stage == "stage1":
        return {
            "make_env": make_stage1_vec_env,
            "default_save_dir": "src/outputs/rl/ppo_satellite_stage1_base",
            "checkpoint_prefix": "ppo_satellite_stage1_base",
            "description": "stage-1 base alignment",
            "env_kwargs": {
                "enable_target_relative_obs": args.enable_target_relative_obs,
                "timing_profile": args.timing_profile,
                "timing_profile_interval": args.timing_profile_interval,
            },
            "image_key": "image",
        }
    if args.stage == "stage2":
        return {
            "make_env": make_stage2_vec_env,
            "default_save_dir": "src/outputs/rl/ppo_satellite_stage2_arm",
            "checkpoint_prefix": "ppo_satellite_stage2_arm",
            "description": "stage-2 base-held arm grasp pose",
            "env_kwargs": {
                "stage2_base_distance": args.stage2_base_distance,
                "enable_target_relative_obs": args.enable_target_relative_obs,
                "timing_profile": args.timing_profile,
                "timing_profile_interval": args.timing_profile_interval,
            },
            "image_key": "wrist_image",
        }
    return {
        "make_env": make_parallel_vec_env,
        "default_save_dir": "src/outputs/rl/ppo_satellite_side_grasp_parallel",
        "checkpoint_prefix": "ppo_satellite_side_grasp_parallel",
        "description": "full side grasp",
        "env_kwargs": {},
        "image_key": "image",
    }


def normalize_oracle_observation_args(args):
    if args.stage not in ("stage1", "stage2"):
        return
    if args.enable_visual_obs:
        args.enable_target_relative_obs = False
    elif args.enable_target_relative_obs is None:
        args.enable_target_relative_obs = True


def resolve_training_device(device_arg: str) -> str:
    device_arg = device_arg.strip().lower()
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was requested, but torch.cuda.is_available() is False."
        )
    return device_arg


def ensure_dependencies():
    missing = []
    if gym is None or spaces is None:
        missing.append("gymnasium")
    if PPO is None:
        missing.append("stable-baselines3")
    if CheckpointCallback is None:
        missing.append("stable-baselines3 common utilities")
    if BaseCallback is None or CallbackList is None:
        missing.append("stable-baselines3 callback utilities")

    if missing:
        deps = ", ".join(sorted(set(missing)))
        raise ImportError(
            f"Missing training dependencies: {deps}. "
            "Please install them in the Spaceman_env environment before training."
        )


def make_run_dir(base_dir: Path, run_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir_name = run_name if run_name else f"run_{timestamp}"
    run_dir = base_dir / run_dir_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def make_distributed_run_dir(
    base_dir: Path,
    run_name: str,
    context: DistributedContext,
) -> Path:
    if not context.enabled:
        return make_run_dir(base_dir, run_name)
    payload = [str(make_run_dir(base_dir, run_name)) if context.is_main else None]
    dist.broadcast_object_list(
        payload,
        src=0,
        device=torch.device("cuda", context.device_index),
    )
    return Path(payload[0])


def resolve_model_path(model_path: str) -> Path:
    path = Path(model_path).expanduser()
    if path.exists():
        return path

    zip_path = path.with_suffix(".zip")
    if zip_path.exists():
        return zip_path

    raise FileNotFoundError(f"Resume model not found: {model_path}")


def save_run_config(
    run_dir: Path,
    args,
    context: DistributedContext,
    layout: DistributedLayout,
):
    config = {
        "total_timesteps": args.total_timesteps,
        "resume_from": args.resume_from,
        "stage": args.stage,
        "learning_rate": args.learning_rate,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip_range": args.clip_range,
        "ent_coef": args.ent_coef,
        "vf_coef": args.vf_coef,
        "max_grad_norm": args.max_grad_norm,
        "target_kl": args.target_kl,
        "seed": args.seed,
        "checkpoint_freq": args.checkpoint_freq,
        "metric_log_freq": args.metric_log_freq,
        "timing_profile": args.timing_profile,
        "timing_profile_interval": args.timing_profile_interval,
        "scene_id": args.scene_id,
        "target_satellite_id": args.target_satellite_id,
        "satellite_manipulator_id": args.satellite_manipulator_id,
        "num_envs": args.num_envs,
        "num_envs_per_gpu": layout.local_num_envs,
        "global_num_envs": layout.global_num_envs,
        "local_num_envs": layout.local_num_envs,
        "world_size": context.world_size,
        "distributed": context.enabled,
        "global_rollout_size": layout.global_rollout_size,
        "local_rollout_size": layout.local_rollout_size,
        "global_batch_size": layout.global_batch_size,
        "local_batch_size": layout.local_batch_size,
        "target_position_noise": args.target_position_noise,
        "enable_visual_obs": args.enable_visual_obs,
        "normalize_observations": not args.enable_visual_obs,
        "normalize_rewards": False,
        "enable_target_relative_obs": args.enable_target_relative_obs,
        "image_shape": list(args.image_shape),
        "normalize_images": args.normalize_images,
        "image_encoder_type": args.image_encoder_type,
        "state_feature_dim": args.state_feature_dim,
        "image_feature_dim": args.image_feature_dim,
        "fused_feature_dim": args.fused_feature_dim,
        "stage2_base_distance": args.stage2_base_distance,
        "stage2_enable_target_collision": args.stage2_enable_target_collision,
        "env_spacing": list(args.env_spacing),
        "n_envs_per_row": args.n_envs_per_row,
        "center_envs_at_origin": args.center_envs_at_origin,
    }
    with open(run_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def configure_rank_recording(context: DistributedContext) -> None:
    if not context.enabled or context.is_main:
        return
    TPV_CAM_SETTINGS["enable_recording"] = False


def initialize_distributed_env_by_rank(env, context: DistributedContext) -> None:
    """Run the first lazy environment initialization on one rank at a time."""
    if not context.enabled:
        return

    for initializing_rank in range(context.world_size):
        if context.rank == initializing_rank:
            print(
                "[DISTRIBUTED_INIT] "
                f"rank={context.rank}/{context.world_size} initializing environment",
                flush=True,
            )
            env.reset()
            print(
                "[DISTRIBUTED_INIT] "
                f"rank={context.rank}/{context.world_size} environment ready",
                flush=True,
            )
        context.barrier()


def configure_headless_training(enable_visual_obs: bool):
    # Training uses off-screen cameras. A viewer is unnecessary and would make
    # every torchrun rank try to open its own window.
    SCENE_SETTINGS["show_viewer"] = False
    if enable_visual_obs:
        # Batched RL cameras pass one pose per Genesis environment. The normal
        # rasterizer only accepts a single pose and fails for num_envs > 1.
        SCENE_SETTINGS["renderer"] = gs.renderers.BatchRenderer(
            use_rasterizer=True,
        )
        return

    SCENE_SETTINGS["renderer"] = None
    TPV_CAM_SETTINGS["enable_recording"] = False

    rl_obs_config = FRANKA_S_Q_CAMERA.get("rl_obs", {})
    rl_obs_config["enabled"] = False
    rl_obs_config["enable_recording"] = False

    base_camera_config = FRANKA_S_Q_CAMERA.get("base_camera", {})
    base_camera_config["enabled"] = False
    base_camera_config["enable_recording"] = False
    base_rl_obs_config = base_camera_config.get("rl_obs", {})
    base_rl_obs_config["enabled"] = False
    base_rl_obs_config["enable_recording"] = False


def configure_stage2_target_collision(args):
    if args.stage != "stage2":
        return
    if args.target_satellite_id != "starlink":
        print(
            "Stage-2 target collision override is only implemented for "
            "target_satellite_id='starlink'; "
            f"got {args.target_satellite_id!r}.",
            flush=True,
        )
        return

    enable_collision = bool(args.stage2_enable_target_collision)

    def make_starlink_for_stage2_training():
        return {
            "morph": make_starlink_morph(
                collision=enable_collision,
                visualization=True,
            ),
            "material": gs.materials.Rigid(
                gravity_compensation=1.0,
            ),
        }

    asset_configs._ASSET_FACTORIES["starlink"] = make_starlink_for_stage2_training
    print(
        f"Stage-2 target collision enabled: {enable_collision}",
        flush=True,
    )


def find_vecnormalize_stats(model_path: Path) -> Path | None:
    for candidate_dir in (model_path.parent, model_path.parent.parent):
        stats_path = candidate_dir / "vecnormalize.pkl"
        if stats_path.exists():
            return stats_path
    return None


class TimingPPO(PPO if PPO is not None else object):
    """PPO wrapper that reports rollout collection and optimizer time."""

    timing_profile = False
    _timing_rollout_seconds = 0.0
    _timing_iteration = 0
    distributed_rank = 0

    @staticmethod
    def _timing_sync_cuda() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def collect_rollouts(self, *args, **kwargs):
        if not self.timing_profile:
            return super().collect_rollouts(*args, **kwargs)
        self._timing_sync_cuda()
        started = time.perf_counter()
        result = super().collect_rollouts(*args, **kwargs)
        self._timing_sync_cuda()
        self._timing_rollout_seconds = time.perf_counter() - started
        return result

    def train(self) -> None:
        if not self.timing_profile:
            return super().train()
        self._timing_sync_cuda()
        started = time.perf_counter()
        result = super().train()
        self._timing_sync_cuda()
        train_seconds = time.perf_counter() - started
        self._record_timing(train_seconds)
        return result

    def _record_timing(self, train_seconds: float) -> None:
        self._timing_iteration += 1
        rollout_seconds = self._timing_rollout_seconds
        total_seconds = rollout_seconds + train_seconds
        rollout_pct = 100.0 * rollout_seconds / max(total_seconds, 1e-12)
        train_pct = 100.0 * train_seconds / max(total_seconds, 1e-12)
        if self.distributed_rank == 0:
            print(
                "[TIMING][PPO] "
                f"iteration={self._timing_iteration} "
                f"rollout={rollout_seconds:.3f}s ({rollout_pct:.1f}%) "
                f"train={train_seconds:.3f}s ({train_pct:.1f}%) "
                f"total={total_seconds:.3f}s",
                flush=True,
            )
        self.logger.record("timing/ppo_rollout_seconds", rollout_seconds)
        self.logger.record("timing/ppo_train_seconds", train_seconds)
        self.logger.record("timing/ppo_rollout_fraction", rollout_pct / 100.0)


class SynchronousDistributedPPO(TimingPPO):
    """PPO with local rollout buffers and synchronous NCCL gradient averaging."""

    distributed_world_size = 1

    def configure_distributed(self, context: DistributedContext) -> None:
        self.distributed_world_size = context.world_size
        self.distributed_rank = context.rank
        if not context.enabled:
            return
        for tensor in self.policy.state_dict().values():
            if torch.is_tensor(tensor):
                dist.broadcast(tensor, src=0)

    def _distributed_mean(self, value: float) -> float:
        tensor = torch.tensor(float(value), dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= self.distributed_world_size
        return float(tensor.item())

    def _normalize_global_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        stats = torch.stack(
            (
                advantages.sum(dtype=torch.float64),
                advantages.square().sum(dtype=torch.float64),
                torch.tensor(
                    float(advantages.numel()),
                    dtype=torch.float64,
                    device=advantages.device,
                ),
            )
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        count = stats[2].clamp_min(1.0)
        mean = stats[0] / count
        variance = (stats[1] - stats[0].square() / count) / (count - 1.0).clamp_min(1.0)
        return (advantages - mean.to(advantages.dtype)) / (
            variance.clamp_min(0.0).sqrt().to(advantages.dtype) + 1e-8
        )

    def _average_policy_gradients(self) -> None:
        gradients = [
            parameter.grad
            for parameter in self.policy.parameters()
            if parameter.grad is not None
        ]
        if not gradients:
            return
        flat_gradient = torch.cat([gradient.reshape(-1) for gradient in gradients])
        dist.all_reduce(flat_gradient, op=dist.ReduceOp.SUM)
        flat_gradient /= self.distributed_world_size
        offset = 0
        for gradient in gradients:
            element_count = gradient.numel()
            gradient.copy_(
                flat_gradient[offset : offset + element_count].view_as(gradient)
            )
            offset += element_count

    def train(self) -> None:
        if self.distributed_world_size <= 1:
            return super().train()
        if self.timing_profile:
            self._timing_sync_cuda()
            started = time.perf_counter()
        self._train_distributed()
        if self.timing_profile:
            self._timing_sync_cuda()
            self._record_timing(time.perf_counter() - started)

    def _train_distributed(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = None
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses = []
        value_losses = []
        clip_fractions = []
        approx_kl_divs = []
        continue_training = True
        loss = torch.zeros((), device=self.device)

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = self._normalize_global_advantages(advantages)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(
                    ratio,
                    1 - clip_range,
                    1 + clip_range,
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(
                    torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                )

                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values,
                        -clip_range_vf,
                        clip_range_vf,
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                entropy_loss = (
                    -torch.mean(-log_prob)
                    if entropy is None
                    else -torch.mean(entropy)
                )
                entropy_losses.append(entropy_loss.item())
                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                )

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    local_kl = torch.mean(
                        (torch.exp(log_ratio) - 1) - log_ratio
                    ).item()
                    global_kl = self._distributed_mean(local_kl)
                    approx_kl_divs.append(global_kl)

                if self.target_kl is not None and global_kl > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1 and self.distributed_rank == 0:
                        print(
                            f"Early stopping at epoch {epoch} due to global KL "
                            f"{global_kl:.2f}",
                            flush=True,
                        )
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                self._average_policy_gradients()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm,
                )
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(),
            self.rollout_buffer.returns.flatten(),
        )
        metrics = {
            "train/entropy_loss": np.mean(entropy_losses),
            "train/policy_gradient_loss": np.mean(pg_losses),
            "train/value_loss": np.mean(value_losses),
            "train/approx_kl": np.mean(approx_kl_divs),
            "train/clip_fraction": np.mean(clip_fractions),
            "train/loss": loss.item(),
            "train/explained_variance": explained_var,
        }
        for name, value in metrics.items():
            self.logger.record(name, self._distributed_mean(value))
        if hasattr(self.policy, "log_std"):
            self.logger.record(
                "train/std",
                self.policy.log_std.exp().mean().item(),
            )
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


class MetricsCallback(BaseCallback if BaseCallback is not None else object):
    """Log only the most recently completed episode batch.

    Subclasses declare which ``info`` keys to forward to TensorBoard via three
    groups:

    * ``TERMINAL_METRICS`` - values of the final step of the episode,
    * ``EPISODE_REWARDS`` - per-component reward sums accumulated over the episode,
    * ``EPISODE_SUMMARIES`` - per-episode extrema / milestone flags.

    Each group is a sequence of ``(info_key, tag_prefix)`` pairs. Every entry is
    logged as ``<tag_prefix>/mean``, ``<tag_prefix>/min`` and
    ``<tag_prefix>/max`` over the envs that finished since the last log.
    """

    TERMINAL_METRICS: tuple = ()
    EPISODE_REWARDS: tuple = ()
    EPISODE_SUMMARIES: tuple = ()

    def __init__(self, log_freq: int = 1000):
        super().__init__()
        self.log_freq = max(1, int(log_freq))
        self._latest_completed_infos = None
        self._next_log_timestep = self.log_freq

    @property
    def metric_groups(self) -> tuple:
        return (
            self.TERMINAL_METRICS,
            self.EPISODE_REWARDS,
            self.EPISODE_SUMMARIES,
        )

    def _on_step(self) -> bool:
        self._cache_completed_episode_infos()
        if self.num_timesteps < self._next_log_timestep:
            return True
        intervals_passed = (
            (self.num_timesteps - self._next_log_timestep) // self.log_freq
        ) + 1
        self._next_log_timestep += intervals_passed * self.log_freq
        if self._latest_completed_infos is None:
            return True

        for metric_group in self.metric_groups:
            for info_key, tag_prefix in metric_group:
                self._record_cached_info(info_key, tag_prefix)
        return True

    def _cache_completed_episode_infos(self) -> None:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        cache_keys = {
            info_key
            for metric_group in self.metric_groups
            for info_key, _ in metric_group
        }
        completed_infos = []
        for info, done in zip(infos, dones):
            if bool(done):
                completed_infos.append(
                    {key: info[key] for key in cache_keys if key in info}
                )
        if not completed_infos:
            return
        self._latest_completed_infos = completed_infos

    def _record_cached_info(self, info_key: str, tag_prefix: str) -> None:
        values = [
            info[info_key]
            for info in self._latest_completed_infos
            if info_key in info
        ]
        if not values:
            return

        tensor = torch.as_tensor(values).detach().float()
        self.logger.record(f"{tag_prefix}/mean", float(tensor.mean().item()))
        self.logger.record(f"{tag_prefix}/min", float(tensor.min().item()))
        self.logger.record(f"{tag_prefix}/max", float(tensor.max().item()))


class Stage1MetricsCallback(MetricsCallback):
    """Log the most recently completed stage-1 (base alignment) episode batch."""

    TERMINAL_METRICS = (
        ("dock_pos_error", "stage1/dock_pos_err"),
        ("base_alignment_error", "stage1/base_dist"),
        ("dock_attitude_error", "stage1/attitude_err_rad"),
        ("dock_attitude_error_deg", "stage1/angle_deg"),
        ("base_linear_speed", "stage1/linear_speed"),
        ("base_angular_speed", "stage1/angular_speed"),
        ("base_axial_speed", "stage1/axial_speed"),
        ("base_lateral_speed", "stage1/base_lateral_speed"),
        ("dock_axial_position_error", "stage1/dock_axial_pos_err"),
        ("dock_lateral_position_error", "stage1/dock_lateral_pos_err"),
        ("desired_closing_speed", "stage1/desired_closing_speed"),
        ("hard_closing_speed_cap", "stage1/hard_closing_speed_cap"),
        ("closing_speed", "stage1/closing_speed"),
        ("closing_speed_overspeed", "stage1/closing_speed_overspeed"),
        ("lateral_speed", "stage1/lateral_speed"),
        ("lateral_speed_limit", "stage1/lateral_speed_limit"),
        ("angular_speed_limit", "stage1/angular_speed_limit"),
        ("speed_tracking_gate", "stage1/speed_tracking_gate"),
        ("base_goal_hold_count", "stage1/hold_count"),
        ("camera_visible", "stage1/camera_visible"),
        ("camera_center_error", "stage1/camera_center_error"),
        ("ever_in_goal_band", "stage1/goal_band_hit"),
        ("success", "stage1/success"),
        ("failure", "stage1/failure"),
    )
    EPISODE_REWARDS = (
        ("episode_reward_goal_progress", "stage1_reward/goal_progress"),
        ("episode_reward_attitude_progress", "stage1_reward/attitude_progress"),
        ("episode_reward_goal_error", "stage1_reward/goal_error"),
        ("episode_reward_attitude_error", "stage1_reward/attitude_error"),
        ("episode_reward_camera_out_of_view", "stage1_reward/camera_out_of_view"),
        ("episode_reward_slow_zone_error", "stage1_reward/slow_zone_error"),
        ("episode_reward_speed", "stage1_reward/speed"),
        ("episode_reward_overspeed", "stage1_reward/overspeed"),
        ("episode_reward_terminal_speed", "stage1_reward/terminal_speed"),
        ("episode_reward_lateral_speed", "stage1_reward/lateral_speed"),
        ("episode_reward_lateral_position", "stage1_reward/lateral_position"),
        ("episode_reward_angular_speed", "stage1_reward/angular_speed"),
        ("episode_reward_away_speed", "stage1_reward/away_speed"),
        ("episode_reward_too_close", "stage1_reward/too_close"),
        ("episode_reward_goal_band_entry", "stage1_reward/goal_band_entry"),
        ("episode_reward_goal_band_leave", "stage1_reward/goal_band_leave"),
        ("episode_reward_goal_band_hold", "stage1_reward/goal_band_hold"),
        ("episode_reward_pose_precision", "stage1_reward/pose_precision"),
        ("episode_reward_goal_precision", "stage1_reward/goal_precision"),
        ("episode_reward_stable_hold", "stage1_reward/stable_hold"),
        ("episode_reward_near_goal_speed", "stage1_reward/near_goal_speed"),
        ("episode_reward_action", "stage1_reward/action"),
        ("episode_reward_target_position", "stage1_reward/target_position"),
        ("episode_reward_target_attitude", "stage1_reward/target_attitude"),
        ("episode_reward_slow_zone_target", "stage1_reward/slow_zone_target"),
        ("episode_reward_success", "stage1_reward/success"),
        ("episode_reward_failure", "stage1_reward/failure"),
        ("episode_reward_time", "stage1_reward/time"),
    )
    EPISODE_SUMMARIES = (
        ("episode_min_dock_pos_error", "stage1_ep/min_dock_pos_err"),
        ("episode_min_base_alignment_error", "stage1_ep/min_base_dist"),
        ("episode_min_attitude_error_deg", "stage1_ep/min_angle_deg"),
        ("episode_max_hold_count", "stage1_ep/max_hold"),
        ("episode_camera_visible_fraction", "stage1_ep/camera_visible_fraction"),
        ("episode_max_camera_center_error", "stage1_ep/max_camera_center_error"),
        ("ever_in_goal_band", "stage1_ep/goal_band_hit"),
        ("success", "stage1_ep/success"),
        ("failure", "stage1_ep/failure"),
    )


class Stage2MetricsCallback(MetricsCallback):
    """Log only the most recently completed stage-2 episode batch."""

    TERMINAL_METRICS = (
        ("tcp_to_grasp_error", "stage2/tcp_err"),
        ("pose_position_error", "stage2/link_pos_err"),
        ("pose_quat_similarity", "stage2/quat_sim"),
        ("pose_orientation_angle_deg", "stage2/angle_deg"),
        ("orientation_reward_gate", "stage2/orient_gate"),
        ("speed_reward_gate", "stage2/speed_gate"),
        ("tcp_speed", "stage2/tcp_speed"),
        ("reference_link_speed", "stage2/link_speed"),
        ("tool_speed", "stage2/tool_speed"),
        ("tool_speed_limit", "stage2/speed_limit"),
        ("target_in_wrist_view", "stage2/target_visible"),
        ("target_hold_count", "stage2/hold_count"),
        ("reached_approach_milestone", "stage2/approach_hit"),
        ("reached_prepose_milestone", "stage2/prepose_hit"),
        ("reached_midpose_milestone", "stage2/midpose_hit"),
        ("reached_nearpose_milestone", "stage2/nearpose_hit"),
        ("reached_precision_milestone", "stage2/precision_hit"),
    )
    EPISODE_REWARDS = (
        ("episode_reward_tcp", "stage2_reward/tcp"),
        ("episode_reward_orientation", "stage2_reward/orientation"),
        ("episode_reward_pose_dense", "stage2_reward/pose_dense"),
        ("episode_reward_speed", "stage2_reward/speed"),
        ("episode_reward_action", "stage2_reward/action"),
        ("episode_reward_link_position", "stage2_reward/link_pos"),
        ("episode_reward_base", "stage2_reward/base"),
        ("episode_reward_view", "stage2_reward/view"),
        ("episode_reward_approach_milestone", "stage2_reward/approach"),
        ("episode_reward_prepose_milestone", "stage2_reward/prepose"),
        ("episode_reward_midpose_milestone", "stage2_reward/midpose"),
        ("episode_reward_nearpose_milestone", "stage2_reward/nearpose"),
        ("episode_reward_precision_milestone", "stage2_reward/precision"),
        ("episode_reward_hold_zone", "stage2_reward/hold_zone"),
        ("episode_reward_stable_hold", "stage2_reward/stable_hold"),
        ("episode_reward_hold_zone_leave", "stage2_reward/leave"),
        ("episode_reward_success", "stage2_reward/success"),
        ("episode_reward_time", "stage2_reward/time"),
    )
    EPISODE_SUMMARIES = (
        ("episode_min_tcp_to_grasp_error", "stage2_ep/min_tcp"),
        ("episode_min_pose_orientation_angle_deg", "stage2_ep/min_angle_deg"),
        ("episode_max_hold_count", "stage2_ep/max_hold"),
        ("reached_approach_milestone", "stage2_ep/approach_hit"),
        ("reached_prepose_milestone", "stage2_ep/prepose_hit"),
        ("reached_midpose_milestone", "stage2_ep/midpose_hit"),
        ("reached_nearpose_milestone", "stage2_ep/nearpose_hit"),
        ("reached_precision_milestone", "stage2_ep/precision_hit"),
        ("ever_in_hold_zone", "stage2_ep/hold_zone_hit"),
        ("success", "stage2_ep/success"),
    )


def train():
    args = parse_args()
    apply_training_defaults(args)
    if args.timing_profile_interval < 1:
        raise ValueError("--timing-profile-interval must be at least 1")
    context = initialize_distributed(args)
    env_holder = []
    completed = False
    try:
        _train(args, context, env_holder)
        completed = True
    finally:
        if env_holder:
            env_holder[-1].close()
        # On an asymmetric rank failure, destroy_process_group() can wait for a
        # healthy rank that is still collecting a rollout. Let torchrun observe
        # the exception immediately and terminate the remaining workers.
        context.close(graceful=completed)


def _train(args, context: DistributedContext, env_holder: list) -> None:
    layout = resolve_distributed_layout(args, context)
    if context.enabled and not args.enable_visual_obs:
        raise NotImplementedError(
            "Distributed VecNormalize statistics are not implemented yet; "
            "multi-GPU stage1/stage2 currently requires visual observations."
        )
    normalize_oracle_observation_args(args)
    rank_seed = args.seed + context.rank * 100_003
    APP_SETTINGS["seed"] = rank_seed
    configure_rank_recording(context)
    scene_spec, args.satellite_manipulator_id, args.target_satellite_id = (
        resolve_scene_assets(
            args.scene_id,
            seed=args.seed,
            satellite_manipulator_id=args.satellite_manipulator_id,
            target_satellite_id=args.target_satellite_id,
        )
    )
    if args.target_position_noise is None:
        args.target_position_noise = scene_spec.target_position_noise
    ensure_dependencies()
    stage_settings = resolve_stage_settings(args)
    training_device = (
        f"cuda:{context.device_index}"
        if context.enabled
        else resolve_training_device(args.device)
    )

    save_dir = args.save_dir or stage_settings["default_save_dir"]
    base_dir = Path(save_dir)
    run_dir = make_distributed_run_dir(base_dir, args.run_name, context)
    if context.is_main:
        save_run_config(run_dir, args, context, layout)
    configure_headless_training(args.enable_visual_obs)
    configure_stage2_target_collision(args)
    resume_model_path = resolve_model_path(args.resume_from) if args.resume_from else None

    env_kwargs = dict(stage_settings["env_kwargs"])
    if args.stage in ("stage1", "stage2"):
        env_kwargs["enable_camera_recording"] = context.is_main
    env = stage_settings["make_env"](
        num_envs=layout.local_num_envs,
        scene_id=args.scene_id,
        scene_selection_seed=args.seed,
        target_satellite_id=args.target_satellite_id,
        satellite_manipulator_id=args.satellite_manipulator_id,
        env_spacing=tuple(args.env_spacing),
        n_envs_per_row=args.n_envs_per_row,
        center_envs_at_origin=args.center_envs_at_origin,
        enable_visual_obs=args.enable_visual_obs,
        image_shape=tuple(args.image_shape),
        normalize_images=args.normalize_images,
        target_position_noise=args.target_position_noise,
        **env_kwargs,
    )
    env_holder.append(env)
    if not args.enable_visual_obs:
        if VecNormalize is None:
            raise ImportError(
                "stable-baselines3 VecNormalize is required for non-visual "
                "observation normalization."
            )
        stats_path = find_vecnormalize_stats(resume_model_path) if resume_model_path else None
        if stats_path is not None:
            env = VecNormalize.load(str(stats_path), env)
            env.training = True
            env.norm_reward = False
            print(f"Loaded observation normalization stats from: {stats_path}")
        else:
            if resume_model_path is not None:
                print(
                    "No vecnormalize.pkl found next to the resume model; "
                    "starting fresh observation normalization stats.",
                    flush=True,
                )
            env = VecNormalize(
                env,
                norm_obs=True,
                norm_reward=False,
                clip_obs=10.0,
                gamma=args.gamma,
            )
            env_holder.append(env)

    # Genesis lazily parses URDF textures during the first reset. Serializing
    # that one-time work avoids concurrent image reads from all torchrun ranks.
    initialize_distributed_env_by_rank(env, context)

    checkpoint_dir = run_dir / "checkpoints"
    training_callback = None
    if context.is_main:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_callback = CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq // layout.global_num_envs),
            save_path=str(checkpoint_dir),
            name_prefix=stage_settings["checkpoint_prefix"],
        )
        callbacks = [checkpoint_callback]
        if args.stage == "stage1":
            callbacks.append(Stage1MetricsCallback(log_freq=args.metric_log_freq))
        elif args.stage == "stage2":
            callbacks.append(Stage2MetricsCallback(log_freq=args.metric_log_freq))
        training_callback = CallbackList(callbacks)

    policy = "MlpPolicy"
    policy_kwargs = None
    if args.enable_visual_obs:
        policy = "MultiInputPolicy"
        policy_kwargs = dict(
            features_extractor_class=MultiModalExtractor,
            features_extractor_kwargs=dict(
                image_key=stage_settings["image_key"],
                image_encoder_type=args.image_encoder_type,
                state_feature_dim=args.state_feature_dim,
                image_feature_dim=args.image_feature_dim,
                fused_feature_dim=args.fused_feature_dim,
                normalize_images=not args.normalize_images,
            ),
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
        )

    model_kwargs = dict(
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=layout.local_batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        verbose=1 if context.is_main else 0,
        seed=args.seed,
        device=training_device,
        tensorboard_log=str(run_dir / "tensorboard") if context.is_main else None,
    )

    model_class = (
        SynchronousDistributedPPO
        if context.enabled
        else TimingPPO if args.timing_profile
        else PPO
    )
    if args.resume_from:
        model = model_class.load(
            str(resume_model_path),
            env=env,
            **model_kwargs,
        )
    else:
        model = model_class(
            policy=policy,
            env=env,
            policy_kwargs=policy_kwargs,
            **model_kwargs,
        )
    model.timing_profile = args.timing_profile
    if context.enabled:
        model.configure_distributed(context)
        model.set_random_seed(rank_seed)

    if context.is_main:
        print(f"Training stage: {args.stage} ({stage_settings['description']})")
        print(f"Using batched PPO training device: {training_device}")
        print(
            "Distributed layout: "
            f"world_size={context.world_size} "
            f"global_envs={layout.global_num_envs} "
            f"envs_per_gpu={layout.local_num_envs} "
            f"global_rollout={layout.global_rollout_size} "
            f"global_batch={layout.global_batch_size}"
        )
        print(f"Using visual observations: {args.enable_visual_obs}")
        print(f"Using target position reset noise: {args.target_position_noise}")
    if args.timing_profile and context.is_main:
        print(
            "Timing profile enabled: CUDA synchronization changes runtime; "
            "use these measurements only for short diagnostics."
        )
    if args.resume_from and context.is_main:
        print(f"Resuming PPO model from: {resolve_model_path(args.resume_from)}")
        print(f"Loaded model timestep count: {model.num_timesteps}")

    model.learn(
        total_timesteps=layout.local_total_timesteps,
        callback=training_callback,
        progress_bar=context.is_main,
        reset_num_timesteps=not bool(args.resume_from),
    )

    context.barrier()
    if context.is_main:
        model.save(str(run_dir / "final_model"))
        if not args.enable_visual_obs and hasattr(env, "save"):
            env.save(str(run_dir / "vecnormalize.pkl"))
    context.barrier()
    if context.is_main:
        print(f"Training completed. Outputs saved to: {run_dir}")


if __name__ == "__main__":
    train()
