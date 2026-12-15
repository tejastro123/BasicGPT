import os
import json
import torch
from typing import Optional


class CheckpointManager:
    def __init__(self, save_dir: str):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        scaler,
        step: int,
        loss: float,
        config,
        is_best: bool = False,
        ema=None,
    ) -> str:
        state = {
            "step": step,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": self._config_to_dict(config),
            "git_commit": self._git_commit(),
        }
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None and scaler.is_enabled():
            state["scaler_state_dict"] = scaler.state_dict()
        if ema is not None:
            state["ema_state_dict"] = ema.state_dict()

        path = os.path.join(self.save_dir, f"checkpoint_step_{step}.pt")
        torch.save(state, path)

        if is_best:
            best_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(state, best_path)

        self._cleanup_old_checkpoints()
        return path

    def load(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None,
        scaler=None,
        ema=None,
        step: Optional[int] = None,
        best: bool = False,
    ) -> dict:
        if best:
            path = os.path.join(self.save_dir, "best_model.pt")
        elif step is not None:
            path = os.path.join(self.save_dir, f"checkpoint_step_{step}.pt")
        else:
            checkpoints = sorted(
                [f for f in os.listdir(self.save_dir) if f.startswith("checkpoint_step_") and f.endswith(".pt")]
            )
            if not checkpoints:
                raise FileNotFoundError(f"No checkpoints found in {self.save_dir}")
            path = os.path.join(self.save_dir, checkpoints[-1])

        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        if ema is not None and "ema_state_dict" in state:
            ema.load_state_dict(state["ema_state_dict"])

        return state

    def resume(self, model, optimizer, scheduler=None, scaler=None, ema=None):
        checkpoints = sorted(
            [f for f in os.listdir(self.save_dir) if f.startswith("checkpoint_step_") and f.endswith(".pt")]
        )
        if not checkpoints:
            return 0
        latest = os.path.join(self.save_dir, checkpoints[-1])
        state = torch.load(latest, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        if ema is not None and "ema_state_dict" in state:
            ema.load_state_dict(state["ema_state_dict"])
        return state.get("step", 0)

    def _config_to_dict(self, config) -> dict:
        if hasattr(config, "__dataclass_fields__"):
            from dataclasses import asdict
            return asdict(config)
        if hasattr(config, "__dict__"):
            return {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
        return {}

    def _git_commit(self) -> str:
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=self.save_dir,
            )
            if result.returncode == 0:
                return result.stdout.strip()[:12]
        except Exception:
            pass
        return "unknown"

    def _cleanup_old_checkpoints(self, keep_n: int = 5):
        checkpoints = sorted(
            [f for f in os.listdir(self.save_dir) if f.startswith("checkpoint_step_") and f.endswith(".pt")]
        )
        if len(checkpoints) > keep_n:
            for old in checkpoints[:-keep_n]:
                os.remove(os.path.join(self.save_dir, old))