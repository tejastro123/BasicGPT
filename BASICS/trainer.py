import os
import time
import math
from typing import Optional, Dict, List

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from config import GPTConfig

from utils import (
    set_seed, get_device, get_dtype, get_gpu_memory,
    count_parameters, get_lr, create_logger, get_memory_usage,
    Timer, format_time, format_bytes,
)
from checkpoint import CheckpointManager


class Trainer:
    def __init__(self, model: nn.Module, config: GPTConfig, train_loader, val_loader=None):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = get_device(config.device)
        self.dtype = get_dtype(config.dtype, self.device)

        self.model.to(self.device)
        self.model.train()

        set_seed(config.seed)

        self.optimizer = model.configure_optimizers(config)
        self.scheduler = model.configure_scheduler(self.optimizer, config.total_steps)

        self.scaler = None
        if config.precision in ("fp16", "bf16") or (config.precision == "auto" and self.dtype in (torch.float16, torch.bfloat16)):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.dtype == torch.float16)

        self.ema = None
        if config.use_ema:
            from .utils import EMA
            self.ema = EMA(decay=config.ema_decay)

        self.checkpoint = CheckpointManager(config.save_dir)
        self.logger = create_logger(config.log_dir)

        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.lr_history: List[float] = []
        self.grad_norm_history: List[float] = []
        self.tokens_seen = 0

        self.tb_writer = None
        if config.log_tensorboard:
            self.tb_writer = SummaryWriter(log_dir=config.log_dir)

        self._compile_model()

    def _compile_model(self):
        if self.config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

    def run(self):
        self.logger.info("Starting training...")
        self.logger.info(f"Model parameters: {self.model.num_params:,}")
        self.logger.info(f"Trainable parameters: {self.model.num_trainable_params:,}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Dtype: {self.dtype}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Gradient accumulation steps: {self.config.gradient_accumulation_steps}")
        self.logger.info(f"Effective batch size: {self.config.effective_batch_size}")
        self.logger.info(f"Max steps: {self.config.total_steps}")
        self.logger.info(f"Precision: {self.config.precision}")
        self.logger.info(f"Mixed precision: {self.config.mixed_precision}")
        self.logger.info(f"Gradient checkpointing: {self.config.use_gradient_checkpointing}")

        start_time = time.time()
        self._train_loop()
        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {format_time(total_time)}")

        if self.tb_writer:
            self.tb_writer.close()

    def _train_loop(self):
        self.model.train()
        optimizer = self.optimizer
        scaler = self.scaler
        config = self.config
        accumulation_steps = config.gradient_accumulation_steps

        running_loss = 0.0
        running_tokens = 0
        batch_count = 0
        start_time = time.time()

        optimizer.zero_grad()
        self._batch_iter = iter(train_loader)

        for step in range(config.total_steps):
            self.global_step = step
            batch_loss = 0.0
            batch_tokens = 0

            for micro_step in range(accumulation_steps):
                try:
                    batch = next(self._batch_iter)
                except (StopIteration, TypeError):
                    self._batch_iter = iter(self.train_loader)
                    batch = next(self._batch_iter)

                input_ids, targets = batch
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)

                if config.use_gradient_checkpointing:
                    with torch.utils.checkpoint.checkpoint(self.model, input_ids, targets, use_reentrant=False):
                        outputs = self.model(input_ids, targets=targets)
                else:
                    if self.dtype != torch.float32 and config.mixed_precision:
                        with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                            outputs = self.model(input_ids, targets=targets)
                    else:
                        outputs = self.model(input_ids, targets=targets)

                loss = outputs["loss"]
                loss = loss / accumulation_steps

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                batch_loss += loss.item() * accumulation_steps
                batch_tokens += input_ids.numel()

            grad_norm = self._clip_gradients()
            self.grad_norm_history.append(grad_norm)

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad()

            if self.scheduler is not None and not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(self.global_step)

            if self.ema is not None:
                self.ema.update(self.model)

            running_loss += batch_loss
            running_tokens += batch_tokens
            batch_count += 1
            self.tokens_seen += batch_tokens

            current_lr = self._get_current_lr()
            self.lr_history.append(current_lr)

            avg_loss = running_loss / max(batch_count, 1)
            self.train_losses.append(avg_loss)

            if step % config.log_every == 0 or step == config.total_steps - 1:
                elapsed = time.time() - start_time
                tokens_per_sec = running_tokens / max(elapsed, 1e-6)
                gpu_mem = get_gpu_memory()
                cpu_mem = get_memory_usage()
                self.logger.info(
                    f"step={step:6d} | loss={avg_loss:.4f} | lr={current_lr:.2e} | "
                    f"grad_norm={grad_norm:.4f} | tok/s={tokens_per_sec:.0f} | "
                    f"gpu_mem={gpu_mem.get('allocated_gb', 0):.2f}GB | "
                    f"cpu_mem={cpu_mem.get('cpu_ram_gb', 0):.2f}GB"
                )

                if self.tb_writer is not None:
                    self.tb_writer.add_scalar("loss/train", avg_loss, step)
                    self.tb_writer.add_scalar("lr", current_lr, step)
                    self.tb_writer.add_scalar("grad_norm", grad_norm, step)
                    self.tb_writer.add_scalar("tokens_per_sec", tokens_per_sec, step)
                    self.tb_writer.add_scalar("gpu_mem_allocated_gb", gpu_mem.get("allocated_gb", 0), step)

                running_loss = 0.0
                running_tokens = 0
                batch_count = 0
                start_time = time.time()

            if step % config.eval_every == 0 and self.val_loader is not None:
                val_loss = self._evaluate()
                self.val_losses.append(val_loss)
                self.logger.info(f"step={step:6d} | val_loss={val_loss:.4f} | val_ppl={math.exp(val_loss):.2f}")

                if self.tb_writer is not None:
                    self.tb_writer.add_scalar("loss/val", val_loss, step)
                    self.tb_writer.add_scalar("perplexity", math.exp(val_loss), step)

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.checkpoint.save(self.model, optimizer, self.scheduler, scaler, step, val_loss, config, is_best=True)
                    self.logger.info(f"New best model saved with val_loss={val_loss:.4f}")

            if step % config.save_every == 0 and step > 0:
                self.checkpoint.save(self.model, optimizer, self.scheduler, scaler, step, avg_loss, config, is_best=False)

            if config.early_stopping_patience > 0 and len(self.val_losses) > 0:
                if self._check_early_stopping():
                    self.logger.info("Early stopping triggered")
                    break

    def _evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids, targets = batch
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)
                if self.dtype != torch.float32 and self.config.mixed_precision:
                    with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                        outputs = self.model(input_ids, targets=targets)
                else:
                    outputs = self.model(input_ids, targets=targets)
                loss = outputs["loss"]
                total_loss += loss.item() * input_ids.numel()
                total_tokens += input_ids.numel()
        avg_loss = total_loss / max(total_tokens, 1)
        self.model.train()
        return avg_loss

    def _clip_gradients(self) -> float:
        if self.config.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            return grad_norm.item()
        return 0.0

    def _get_current_lr(self) -> float:
        for pg in self.optimizer.param_groups:
            return pg["lr"]
        return self.config.lr

    def _check_early_stopping(self) -> bool:
        if len(self.val_losses) < self.config.early_stopping_patience + 1:
            return False
        recent = self.val_losses[-self.config.early_stopping_patience:]
        best_recent = min(recent)
        prev_best = min(self.val_losses[:-self.config.early_stopping_patience] or [float("inf")])
        return prev_best - best_recent < self.config.early_stopping_min_delta

    def get_training_stats(self) -> Dict:
        return {
            "total_steps": self.global_step,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "lr_history": self.lr_history,
            "grad_norm_history": self.grad_norm_history,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val_loss,
            "total_params": self.model.num_params,
            "trainable_params": self.model.num_trainable_params,
        }