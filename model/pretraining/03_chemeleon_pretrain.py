#!/usr/bin/env python3
# Note: the underlying D-MPNN implementation is from the official CheMeleon repository (MIT License,

import sys
import os
import argparse
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import lightning.pytorch as pl
from lightning.pytorch import Trainer, LightningModule
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from lightning.pytorch.utilities import rank_zero_info

import pandas as pd
import numpy as np
import zarr
import subprocess
import json

from chemprop.data import Datum, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import BondMessagePassing, MeanAggregation, RegressionFFN, metrics
from rdkit.Chem import MolFromSmiles
from chemprop.nn.transforms import UnscaleTransform
import time
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

torch.set_float32_matmul_precision('high')

try:
    from lightning.pytorch.callbacks import TQDMProgressBar, RichProgressBar
except Exception:
    TQDMProgressBar = None
    RichProgressBar = None

class PlainTextProgress(pl.Callback):
    """Periodically print training progress to the log file in non-interactive environments (ETA/throughput/GPU memory)."""
    def __init__(self, print_every_n_steps: int = 50) -> None:
        super().__init__()
        self.print_every_n_steps = int(print_every_n_steps)
        self._start_time: float | None = None
        self._last_time: float | None = None
        self._last_step: int = 0

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._start_time = time.time()
        self._last_time = self._start_time
        self._last_step = 0
        total_batches = trainer.num_training_batches
        rank_zero_info(f"[progress] training start: max_epochs={trainer.max_epochs}, batches_per_epoch={total_batches}")

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx: int) -> None:
        step = trainer.global_step + 1
        if self.print_every_n_steps > 0 and (step % self.print_every_n_steps == 0):
            now = time.time()
            dt = (now - self._last_time) if self._last_time is not None else 0.0
            steps_done = step - self._last_step if self._last_step is not None else self.print_every_n_steps
            self._last_time = now
            self._last_step = step
            current_epoch = trainer.current_epoch
            total_batches = trainer.num_training_batches
            steps_per_sec = steps_done / dt if dt > 0 else 0.0
            remaining_steps_epoch = max(total_batches - (batch_idx + 1), 0)
            eta_epoch_sec = remaining_steps_epoch / steps_per_sec if steps_per_sec > 0 else float('inf')
            if torch.cuda.is_available():
                mem_alloc = torch.cuda.max_memory_allocated() / (1024**2)
                mem_reserved = torch.cuda.max_memory_reserved() / (1024**2)
                mem_info = f" | GPU mem used={mem_alloc:.0f}MB reserved={mem_reserved:.0f}MB"
            else:
                mem_info = ""
            rank_zero_info(
                f"[progress] epoch={current_epoch} step={step} (batches_this_epoch~{total_batches}) dt={dt:.2f}s rate={steps_per_sec:.2f} step/s ETA(epoch)~{eta_epoch_sec/60:.1f}min{mem_info}"
            )

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        rank_zero_info(f"[progress] validation done: epoch={trainer.current_epoch}")


def validate_and_filter_smiles(smiles_list: list, output_dir: Path) -> tuple:
    """
    Pre-filter SMILES, dropping molecules RDKit cannot parse, and return the valid index list.

    Args:
        smiles_list: list of SMILES strings
        output_dir: output directory used to save the invalid-molecule list

    Returns:
        (valid_indices, invalid_count): valid-molecule indices and the number of invalid molecules
    """
    rank_zero_info("Pre-filtering SMILES and dropping unparsable molecules...")

    valid_indices = []
    invalid_records = []

    for i, smi in enumerate(smiles_list):
        if i % 50000 == 0:
            rank_zero_info(f"pre-filter progress: {i}/{len(smiles_list)} ({i/len(smiles_list)*100:.1f}%)")

        try:
            mol = Chem.MolFromSmiles(smi, sanitize=True)
            if mol is None:
                mol = Chem.MolFromSmiles(smi, sanitize=False)
                if mol is not None:
                    Chem.SanitizeMol(mol)
                    valid_indices.append(i)
                else:
                    invalid_records.append({
                        'index': i,
                        'smiles': smi,
                        'error': 'Failed to parse SMILES'
                    })
            else:
                valid_indices.append(i)
        except Exception as e:
            invalid_records.append({
                'index': i,
                'smiles': smi,
                'error': str(e)
            })

    if invalid_records:
        analysis_dir = output_dir / 'analysis'
        analysis_dir.mkdir(exist_ok=True)

        invalid_df = pd.DataFrame(invalid_records)
        invalid_path = analysis_dir / 'invalid_smiles.csv'
        invalid_df.to_csv(invalid_path, index=False)
        rank_zero_info(f"invalid-molecule record saved: {invalid_path}")

    rank_zero_info(f"SMILES pre-filter done: valid {len(valid_indices)}/{len(smiles_list)} ({len(valid_indices)/len(smiles_list)*100:.1f}%)")

    return valid_indices, len(invalid_records)


def robust_collate_fn(batch):
    """
    Robust collate function that drops None samples so the DataLoader cannot crash.
    """
    batch = [item for item in batch if item is not None]

    if len(batch) < 8:
        return None

    from torch.utils.data.dataloader import default_collate
    try:
        return default_collate(batch)
    except Exception as e:
        rank_zero_info(f"collate failed, skipping batch: {str(e)}")
        return None


import random as _py_random

def set_random_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set the random seed, compatible with PyTorch/Lightning versions across environments.

    Args:
    - seed: integer random seed
    - deterministic: enable deterministic algorithms (may slightly reduce performance)
    """
    try:
        _py_random.seed(seed)
    except Exception:
        pass
    try:
        np.random.seed(seed)
    except Exception:
        pass
    try:
        torch.manual_seed(seed)
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        import lightning.pytorch as _pl
        _pl.seed_everything(seed, workers=True)
    except Exception:
        pass
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

def setup_logging(log_file: Path) -> logging.Logger:
    """Set up the logging system."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load the configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

try:
    from fastprop.data import standard_scale
except ImportError:
    def standard_scale(tensor: torch.Tensor, means: torch.Tensor, vars: torch.Tensor) -> torch.Tensor:
        """Normalize a tensor (local implementation)."""
        return (tensor - means) / torch.sqrt(vars + 1e-8)

class WinsorizeStdevN(nn.Module):
    """Winsorization transform - clip to +/- N standard deviations."""
    def __init__(self, n: int = 6):
        super().__init__()
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=-self.n, max=self.n)

class MaskedDescriptorsMPNN(MPNN):
    """
    Metric container for validation logging.
    Use the ChemeleonLightning wrapper for actual training.
    """
    pass


def _save_chemprop_compatible_model(
    lightning_model: 'ChemeleonLightning',
    output_path: Path,
    config: Dict[str, Any]
) -> None:
    """
    Convert a Lightning-wrapped model and save it in ChemProp-compatible format

    Args:
        lightning_model: ChemeleonLightning instance
        output_path: output file path
        config: training configuration dict
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
    from chemeleon_model_loader import MaskedDescriptorsMPNN as ChemPropMaskedDescriptorsMPNN
    from chemeleon_model_loader import WinsorizeStdevN as ChemPropWinsorizeStdevN

    message_passing = lightning_model.core.message_passing
    agg = lightning_model.core.agg
    predictor = lightning_model.core.predictor
    metrics_list = lightning_model.core.metrics

    feature_means = lightning_model.feature_means
    feature_vars = lightning_model.feature_vars

    chemprop_model = ChemPropMaskedDescriptorsMPNN(
        message_passing=message_passing,
        agg=agg,
        predictor=predictor,
        metrics=metrics_list,
        masking_ratio=lightning_model.masking_ratio,
        feature_means=feature_means,
        feature_vars=feature_vars,
        winsorization_factor=int(config['training']['winsorization_factor'])
    )

    torch.save(chemprop_model, output_path)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    rank_zero_info(f"  ChemProp model file size: {file_size_mb:.2f} MB")


class ChemeleonLightning(LightningModule):
    """Lightning wrapper that holds the ChemProp MPNN core model."""
    def __init__(
        self,
        message_passing,
        agg,
        predictor,
        metrics,
        masking_ratio: float,
        feature_means: torch.Tensor,
        feature_vars: torch.Tensor,
        winsorization_factor: int,
        learning_rate: float,
        weight_decay: float,
    ):
        super().__init__()
        self.core = MPNN(message_passing, agg, predictor, False, metrics)
        self.masking_ratio = float(masking_ratio)
        self.lr = float(learning_rate)
        self.weight_decay = float(weight_decay)

        if feature_means is not None:
            self.register_buffer("feature_means", feature_means)
        else:
            self.feature_means = None
        if feature_vars is not None:
            self.register_buffer("feature_vars", feature_vars)
        else:
            self.feature_vars = None
        self.winsorization = WinsorizeStdevN(int(winsorization_factor))

    def fingerprint(self, bmg, V_d, X_d):
        return self.core.fingerprint(bmg, V_d, X_d)

    def forward(self, bmg, V_d, X_d):
        return self.core.fingerprint(bmg, V_d, X_d)

    def training_step(self, batch, batch_idx):
        batch_size = self.core.get_batch_size(batch)
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        if self.feature_means is not None and self.feature_vars is not None:
            targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        finite_mask = torch.isfinite(targets)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
        mask = (torch.rand_like(targets) < self.masking_ratio).bool() & finite_mask
        Z = self.core.fingerprint(bmg, V_d, X_d)
        preds = self.core.predictor.train_step(Z)
        preds = torch.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
        l = self.core.criterion(preds, targets, mask, weights, lt_mask, gt_mask)
        self.log("train/masked_loss", l, batch_size=batch_size, prog_bar=True, on_epoch=True)
        return l

    def validation_step(self, batch, batch_idx=0):
        batch_size = self.core.get_batch_size(batch)
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        if self.feature_means is not None and self.feature_vars is not None:
            targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        finite_mask = torch.isfinite(targets)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
        Z = self.core.fingerprint(bmg, V_d, X_d)
        preds = self.core.predictor.train_step(Z)
        preds = torch.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
        full_mask = torch.ones_like(targets, dtype=torch.bool) & finite_mask
        l = self.core.criterion(preds, targets, full_mask, weights, lt_mask, gt_mask)

        if torch.isfinite(l):
            self.log("val_loss", l, batch_size=batch_size, prog_bar=True, on_epoch=True, sync_dist=False)
            self.log("val/loss", l, batch_size=batch_size, prog_bar=False, on_epoch=True, sync_dist=False)
        else:
            rank_zero_info(f"Validation loss is not finite: {l}, falling back to 1000.0")
            fallback_loss = torch.tensor(1000.0, device=l.device, dtype=l.dtype)
            self.log("val_loss", fallback_loss, batch_size=batch_size, prog_bar=True, on_epoch=True, sync_dist=False)
            self.log("val/loss", fallback_loss, batch_size=batch_size, prog_bar=False, on_epoch=True, sync_dist=False)
            l = fallback_loss
        return l

    def test_step(self, batch, batch_idx=0):
        batch_size = self.core.get_batch_size(batch)
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch
        if self.feature_means is not None and self.feature_vars is not None:
            targets = standard_scale(targets, self.feature_means, self.feature_vars)
        targets = self.winsorization(targets)
        finite_mask = torch.isfinite(targets)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
        Z = self.core.fingerprint(bmg, V_d, X_d)
        preds = self.core.predictor.train_step(Z)
        preds = torch.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
        full_mask = torch.ones_like(targets, dtype=torch.bool) & finite_mask
        l = self.core.criterion(preds, targets, full_mask, weights, lt_mask, gt_mask)

        if torch.isfinite(l):
            self.log("test_loss", l, batch_size=batch_size, prog_bar=False, on_epoch=True, sync_dist=False)
        else:
            rank_zero_info(f"Test loss is not finite: {l}, falling back to 1000.0")
            fallback_loss = torch.tensor(1000.0, device=l.device, dtype=l.dtype)
            self.log("test_loss", fallback_loss, batch_size=batch_size, prog_bar=False, on_epoch=True, sync_dist=False)
            l = fallback_loss
        return l

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched_name = getattr(self.hparams, 'lr_scheduler', None) if hasattr(self, 'hparams') else None
        warmup_epochs = getattr(self.hparams, 'warmup_epochs', None) if hasattr(self, 'hparams') else None
        sched_name = sched_name or getattr(self, 'lr_scheduler', 'cosine')
        warmup_epochs = warmup_epochs or getattr(self, 'warmup_epochs', 0)

        try:
            total_steps = self.trainer.max_steps
            if total_steps is None or total_steps <= 0:
                batches_per_epoch = self.trainer.num_training_batches
                total_steps = int(batches_per_epoch) * int(self.trainer.max_epochs)
        except Exception:
            total_steps = None

        if sched_name and total_steps and total_steps > 0:
            import math
            warmup_steps = 0
            if isinstance(warmup_epochs, int) and warmup_epochs > 0:
                warmup_steps = int(self.trainer.num_training_batches) * warmup_epochs
            from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
            warmup = LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=max(warmup_steps, 1)) if warmup_steps > 0 else None
            cosine = CosineAnnealingLR(opt, T_max=max(total_steps - warmup_steps, 1), eta_min=max(self.lr * 1e-2, 1e-6))
            if warmup is not None:
                sched = SequentialLR(opt, schedulers=[warmup, cosine], milestones=[warmup_steps])
            else:
                sched = cosine
            return {
                'optimizer': opt,
                'lr_scheduler': {
                    'scheduler': sched,
                    'interval': 'step',
                    'frequency': 1,
                }
            }
        return opt

class ChemPropZarrDataset(torch.utils.data.Dataset):
    """Official CheMeleon dataset class (fully aligned)."""
    def __init__(self, smiles: list[str], zarr_store: str, valid_indices: Optional[list] = None):
        self.smiles = smiles
        self.len = len(smiles)
        self.z = zarr.open_array(zarr_store)
        self.valid_indices = valid_indices

        if valid_indices is not None:
            max_idx = max(valid_indices) if valid_indices else 0
            assert max_idx < self.z.shape[0], f"Valid index {max_idx} exceeds zarr array size {self.z.shape[0]}"
            rank_zero_info(f"using index mapping: {len(smiles)} SMILES -> {len(valid_indices)} valid indices")
        else:
            assert self.z.shape[0] == len(smiles), "Mismatched smiles and feature sizes"

        self.molgraph_generator = SimpleMoleculeMolGraphFeaturizer()

    def __len__(self):
        return self.len

    def __getitem__(self, idx: int):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        try:
            mol = MolFromSmiles(self.smiles[idx])
            if mol is None:
                raise ValueError("Invalid SMILES")
            mg = self.molgraph_generator(mol)
            zarr_idx = self.valid_indices[idx] if self.valid_indices is not None else idx
            return Datum(mg, None, None, self.z[zarr_idx, :], 1.0, None, None)
        except Exception as error:
            raise RuntimeError(f"Failed to featurize pretraining sample {idx}") from error

def _resolve_zarr_array_path(zarr_path: Path) -> str:
    """Resolve the Zarr path and return an array path usable directly with open_array.
    Strategy: try the following candidate paths in order and return the first usable array path.
    1) <zarr_path>/descriptors
    2) <zarr_path> (as an array)
    3) first-level subdirectories of <zarr_path> containing `.zarray` (Zarr v2) or `zarr.json` (Zarr v3 metadata)
    """
    candidates: list[Path] = []
    candidates.append(zarr_path / 'descriptors')
    candidates.append(zarr_path)

    if zarr_path.exists() and zarr_path.is_dir():
        try:
            for child in sorted(zarr_path.iterdir()):
                if child.is_dir():
                    if (child / '.zarray').exists() or (child / 'zarr.json').exists():
                        candidates.append(child)
        except Exception:
            pass

    for cand in candidates:
        try:
            _ = zarr.open_array(str(cand))
            return str(cand)
        except Exception:
            continue

    try:
        root = zarr.open(str(zarr_path), mode='r')
        if hasattr(root, '__getitem__') and 'descriptors' in root:
            cand = zarr_path / 'descriptors'
            _ = zarr.open_array(str(cand))
            return str(cand)
    except Exception:
        pass

    raise ValueError(f"could not resolve a valid Zarr array at: {zarr_path}")

def compute_statistics(zarr_path: Path, output_dir: Path) -> tuple:
    """Compute descriptor statistics for normalization (robust, loosely coupled)."""
    rank_zero_info("computing descriptor statistics...")

    arr_path = _resolve_zarr_array_path(zarr_path)
    z = zarr.open_array(arr_path, mode='r')
    n_samples, n_features = int(z.shape[0]), int(z.shape[1])

    mean = np.zeros(n_features, dtype=np.float64)
    m2 = np.zeros(n_features, dtype=np.float64)
    count = 0

    batch = 8192
    for start in range(0, n_samples, batch):
        end = min(start + batch, n_samples)
        x = z[start:end, :].astype(np.float64, copy=False)
        x = np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        x = np.clip(x, -1e6, 1e6)
        for row in x:
            count += 1
            delta = row - mean
            mean += delta / count
            delta2 = row - mean
            m2 += delta * delta2

    var = (m2 / (count - 1)) if count > 1 else np.ones_like(mean, dtype=np.float64)
    mean = np.clip(mean, -1e6, 1e6)
    var = np.clip(var, 1e-8, 1e6)

    feature_means = torch.tensor(mean, dtype=torch.float32)
    feature_vars = torch.tensor(var, dtype=torch.float32)

    stats_path = output_dir / 'descriptor_stats.pt'
    torch.save({
        'feature_means': feature_means,
        'feature_vars': feature_vars
    }, stats_path)

    rank_zero_info(f"descriptor statistics saved to: {stats_path}")
    return feature_means, feature_vars

def _build_full_dataset(config: Dict[str, Any], valid_indices: Optional[list] = None):
    smiles_file = Path(config['data']['smiles_file'])
    zarr_path = Path(config['data']['zarr_path'])
    smiles_column = str(config['data'].get('smiles_column', 'canonical_smiles'))
    df = pd.read_csv(smiles_file)
    smiles = df[smiles_column].tolist()

    if valid_indices is not None:
        smiles = [smiles[i] for i in valid_indices]
        rank_zero_info(f"using pre-filtered valid SMILES: {len(smiles)}")
    zarr_array_path = _resolve_zarr_array_path(zarr_path)
    rank_zero_info(f"resolved Zarr array path: {zarr_array_path}")
    if valid_indices is not None:
        full_dataset = ChemPropZarrDataset(smiles, zarr_array_path, valid_indices)
    else:
        full_dataset = ChemPropZarrDataset(smiles, zarr_array_path)
    return full_dataset


def _split_indices(n_total: int, config: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_size = int(config['data']['train_split'] * n_total)
    val_size = int(config['data']['val_split'] * n_total)
    test_size = n_total - train_size - val_size
    generator = torch.Generator().manual_seed(int(config['training']['seed']))
    perm = torch.randperm(n_total, generator=generator).numpy()
    train_idx = np.array(perm[:train_size], dtype=np.int64)
    val_idx = np.array(perm[train_size:train_size+val_size], dtype=np.int64)
    test_idx = np.array(perm[train_size+val_size:], dtype=np.int64)
    return train_idx, val_idx, test_idx


def _dataloaders_from_indices(full_dataset, indices: tuple[np.ndarray, np.ndarray, np.ndarray], config: Dict[str, Any]):
    train_indices, val_indices, test_indices = indices
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices.tolist())
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices.tolist())
    test_dataset = torch.utils.data.Subset(full_dataset, test_indices.tolist())

    num_workers = int(config['data'].get('num_workers', 0))
    pin_memory = bool(config['data'].get('pin_memory', False))
    persistent_workers = bool(config['data'].get('persistent_workers', num_workers > 0))
    prefetch_factor = int(config['data'].get('prefetch_factor', 2))

    train_loader = build_dataloader(train_dataset, num_workers=num_workers, batch_size=config['training']['batch_size'], shuffle=True, persistent_workers=persistent_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor)
    val_loader = build_dataloader(val_dataset, num_workers=num_workers, batch_size=config['training']['batch_size'], shuffle=False, persistent_workers=persistent_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor)
    test_loader = build_dataloader(test_dataset, num_workers=num_workers, batch_size=config['training']['batch_size'], shuffle=False, persistent_workers=persistent_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor)
    rank_zero_info(f"data split: train {len(train_dataset):,}, val {len(val_dataset):,}, test {len(test_dataset):,}")
    return train_loader, val_loader, test_loader


def create_dataloaders(config: Dict[str, Any], output_dir: Optional[Path] = None, valid_indices: Optional[list] = None) -> tuple:
    """Create data loaders. Prefer a cached split when output_dir provides one."""
    full_dataset = _build_full_dataset(config, valid_indices)
    n_descriptors = full_dataset.z.shape[1]

    if output_dir is not None:
        split_path = output_dir / 'dataset_splits.npz'
        if split_path.exists():
            data = np.load(split_path)
            indices = (data['train_indices'], data['val_indices'], data['test_indices'])
            loaders = _dataloaders_from_indices(full_dataset, indices, config)
            return (*loaders, n_descriptors, indices)

    indices = _split_indices(len(full_dataset), config)
    loaders = _dataloaders_from_indices(full_dataset, indices, config)
    return (*loaders, n_descriptors, indices)

def create_model(config: Dict[str, Any], n_descriptors: int,
                feature_means: torch.Tensor, feature_vars: torch.Tensor) -> pl.LightningModule:
    """Create the Lightning model (wrapping the ChemProp MPNN)."""

    try:
        message_passing = BondMessagePassing(
            d_h=config['model']['hidden_size'],
            depth=config['model']['depth'],
            dropout=config['model']['dropout'],
            activation=config['model']['activation'],
            bias=config['model']['bias']
        )
    except TypeError:
        message_passing = BondMessagePassing(
            d_h=config['model']['hidden_size'],
            depth=config['model']['depth'],
        )

    aggregation = MeanAggregation()

    try:
        predictor = RegressionFFN(
            n_tasks=n_descriptors,
            input_dim=config['model']['hidden_size'],
            hidden_dim=config['model']['ffn_hidden_size'],
            n_layers=config['model']['ffn_num_layers'],
            dropout=config['model']['dropout'],
            activation=config['model']['activation']
        )
    except TypeError:
        predictor = RegressionFFN(
            n_tasks=n_descriptors,
            input_dim=config['model']['hidden_size'],
            hidden_dim=config['model']['ffn_hidden_size'],
        )

    model = ChemeleonLightning(
        message_passing=message_passing,
        agg=aggregation,
        predictor=predictor,
        metrics=[metrics.MSE()],
        masking_ratio=config['training']['masking_ratio'],
        feature_means=feature_means,
        feature_vars=feature_vars,
        winsorization_factor=config['training']['winsorization_factor'],
        learning_rate=float(config['training'].get('learning_rate', 1e-3)),
        weight_decay=float(config['training'].get('weight_decay', 0.0)),
    )

    return model

def _save_environment_metadata(output_dir: Path, config: Dict[str, Any]) -> None:
    """Save environment and version information to improve reproducibility."""
    metadata = {
        'python_version': sys.version,
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'torch_seed': config['training']['seed'],
        'config': config,
    }
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(Path(__file__).resolve().parents[2])).decode().strip()
        metadata['git_commit'] = commit
    except Exception:
        metadata['git_commit'] = None
    try:
        freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']).decode().splitlines()
        metadata['pip_freeze'] = freeze
    except Exception:
        metadata['pip_freeze'] = []

    with open(output_dir / 'environment_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def _dump_embeddings(
    model: MPNN,
    zarr_path: Path,
    smiles_file: Path,
    smiles_column: str,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    dtype: str = 'float16',
) -> None:
    """Export full-molecule embeddings to Zarr, written in data order.
    dtype: 'float32' or 'float16'; float16 is recommended to save space.
    """
    rank_zero_info("exporting full-molecule embeddings...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    df = pd.read_csv(smiles_file)
    smiles = df[smiles_column].tolist()

    zarr_array_path = _resolve_zarr_array_path(zarr_path)

    full_dataset = ChemPropZarrDataset(smiles, zarr_array_path)

    hidden_size = None
    core = getattr(model, 'core', None)
    if core is not None:
        hidden_size = getattr(getattr(core, 'message_passing', None), 'output_dim', None)
    if hidden_size is None:
        hidden_size = getattr(getattr(model, 'message_passing', None), 'output_dim', None)
    if hidden_size is None:
        tmp_loader = build_dataloader(
            full_dataset,
            num_workers=num_workers,
            batch_size=1,
            shuffle=False,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory,
        )
        with torch.no_grad():
            bmg, V_d, X_d, *_ = next(iter(tmp_loader))
            Z = model.fingerprint(bmg.to(device), V_d.to(device), X_d.to(device))
            hidden_size = int(Z.shape[-1])
    rank_zero_info(f"embedding dimension: {hidden_size}")

    emb_dir = output_dir / 'embeddings'
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_store = emb_dir / 'chemprop_hidden.zarr'

    z_dtype = np.float16 if dtype == 'float16' else np.float32
    try:
        from zarr.storage import FSStore
        import fsspec
        store = FSStore(str(emb_store), fs=fsspec.filesystem("file"), key_separator="/")
    except Exception:
        store = getattr(zarr, 'DirectoryStore', lambda p: None)(str(emb_store))
    root = zarr.group(store=store, overwrite=True)
    z = root.create_dataset(
        'embeddings',
        shape=(len(full_dataset), hidden_size),
        dtype=z_dtype,
        chunks=(max(1, 8192 // max(1, hidden_size)), hidden_size),
        compressor=zarr.Blosc(cname='zstd', clevel=5, shuffle=zarr.Blosc.BITSHUFFLE),
    )
    root.attrs['n_molecules'] = len(full_dataset)
    root.attrs['embedding_dim'] = hidden_size
    root.attrs['source_zarr'] = str(zarr_path)
    root.attrs['source_smiles'] = str(smiles_file)
    root.attrs['dtype'] = dtype

    loader = build_dataloader(
        full_dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=False,
        persistent_workers=num_workers > 0,
    )

    row_start = 0
    with torch.no_grad():
        for batch in loader:
            bmg, V_d, X_d, *_ = batch
            Z = model.fingerprint(bmg.to(device), V_d.to(device), X_d.to(device))
            Z = Z.detach().to('cpu').numpy()
            if z_dtype == np.float16:
                Z = Z.astype(np.float16, copy=False)
            rows = Z.shape[0]
            z[row_start:row_start+rows, :] = Z
            row_start += rows

    meta = {
        'embeddings_path': str(emb_store),
        'n_molecules': len(full_dataset),
        'embedding_dim': hidden_size,
        'dtype': dtype,
    }
    with open(emb_dir / 'embeddings_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    rank_zero_info(f"embedding export complete: {emb_store}")


def train_model(config: Dict[str, Any], output_dir: Path) -> None:
    """Main training function."""

    set_random_seed(config['training']['seed'])

    output_dir.mkdir(parents=True, exist_ok=True)

    _save_environment_metadata(output_dir, config)

    stats_path = output_dir / 'descriptor_stats.pt'
    if stats_path.exists():
        rank_zero_info("loading cached descriptor statistics...")
        stats = torch.load(stats_path, map_location='cpu')
        feature_means = stats['feature_means']
        feature_vars = stats['feature_vars']
        rank_zero_info(f"statistics loaded: {len(feature_means)} descriptors")
    else:
        rank_zero_info("no cached statistics found, computing them...")
        feature_means, feature_vars = compute_statistics(
            Path(config['data']['zarr_path']),
            output_dir
        )

    smiles_file = Path(config['data']['smiles_file'])
    zarr_path = Path(config['data']['zarr_path'])
    is_filtered = ('valid_only' in smiles_file.name) or ('filtered' in zarr_path.name)

    if is_filtered:
        rank_zero_info("filtered data detected (valid_only/filtered); skipping index mapping and using the aligned dataset")
        valid_indices = None
    else:
        smiles_column = str(config['data'].get('smiles_column', 'canonical_smiles'))
        df = pd.read_csv(smiles_file)
        smiles_list = df[smiles_column].tolist()
        analysis_dir = output_dir / 'analysis'
        valid_indices_path = analysis_dir / 'valid_indices.npy'
        if valid_indices_path.exists():
            rank_zero_info("loading cached valid-SMILES indices...")
            valid_indices = np.load(valid_indices_path).tolist()
            rank_zero_info(f"valid-SMILES indices loaded: {len(valid_indices)}/{len(smiles_list)}")
        else:
            rank_zero_info("no cached valid indices found, pre-filtering SMILES...")
            valid_indices, _invalid_count = validate_and_filter_smiles(smiles_list, output_dir)
            analysis_dir.mkdir(exist_ok=True)
            np.save(valid_indices_path, np.array(valid_indices))
            rank_zero_info(f"valid indices saved: {valid_indices_path}")

    result = create_dataloaders(config, output_dir, valid_indices)
    train_loader, val_loader, test_loader, n_descriptors, split_indices = result
    split_path = output_dir / 'dataset_splits.npz'
    if not split_path.exists():
        np.savez_compressed(split_path,
                            train_indices=split_indices[0],
                            val_indices=split_indices[1],
                            test_indices=split_indices[2])

    model = create_model(config, n_descriptors, feature_means, feature_vars)
    rank_zero_info(f"model parameter count: {sum(p.numel() for p in model.parameters()):,}")
    rank_zero_info(f"model type: {type(model)} | isinstance(LightningModule): {isinstance(model, LightningModule)}")

    tensorboard_logger = TensorBoardLogger(
        save_dir=output_dir,
        name="tensorboard_logs",
        default_hp_metric=False,
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=config['training']['patience'],
            verbose=True,
            strict=False,
        ),
        ModelCheckpoint(
            monitor="val_loss",
            save_top_k=config['training']['save_top_k'],
            mode="min",
            dirpath=output_dir / "checkpoints",
            filename="chemeleon-{epoch:02d}-{val_loss:.4f}",
            save_last=True,
        ),
        LearningRateMonitor(logging_interval='epoch')
    ]

    try:
        if TQDMProgressBar is not None:
            callbacks.append(TQDMProgressBar(refresh_rate=1))
    except Exception:
        pass

    progress_print_steps = int(config['training'].get('progress_print_every_n_steps', 100))
    callbacks.append(PlainTextProgress(print_every_n_steps=progress_print_steps))

    hardware = config.get('hardware', {})
    accelerator = str(hardware.get('accelerator', ('gpu' if torch.cuda.is_available() else 'cpu')))
    devices = int(hardware.get('gpus', 1)) if accelerator == 'gpu' else 1
    strategy = hardware.get('strategy', 'auto')
    if strategy is None or strategy == 'null':
        strategy = 'auto'

    accumulate = int(config['training'].get('accumulate_grad_batches', 1))

    max_steps_raw = config['training'].get('max_steps', -1)
    max_steps = int(max_steps_raw) if max_steps_raw is not None else -1
    rank_zero_info(f"training config: max_epochs={config['training']['max_epochs']}, max_steps={max_steps}")

    trainer = Trainer(
        max_epochs=config['training']['max_epochs'],
        max_steps=max_steps,
        logger=tensorboard_logger,
        callbacks=callbacks,
        enable_checkpointing=True,
        check_val_every_n_epoch=1,
        log_every_n_steps=config['training']['log_every_n_steps'],
        accelerator=accelerator,
        devices=devices,
        precision=config['training']['precision'],
        gradient_clip_val=config['training']['gradient_clip_val'],
        deterministic=True,
        strategy=strategy,
        accumulate_grad_batches=accumulate,
        enable_progress_bar=True,
        num_sanity_val_steps=1,
        limit_val_batches=0.1,
    )

    rank_zero_info("starting CheMeleon pretraining...")
    trainer.fit(model, train_loader, val_loader)

    if config['training']['run_test']:
        rank_zero_info("evaluating the best model on the test set...")
        best_model_path = getattr(trainer.checkpoint_callback, 'best_model_path', '')
        rank_zero_info(f"best model path: {best_model_path}")
        if not best_model_path or not os.path.isfile(best_model_path):
            raise RuntimeError(f"Best model checkpoint does not exist: {best_model_path!r}")
        if 'nan' in os.path.basename(best_model_path):
            raise RuntimeError(f"Best model checkpoint has an invalid metric: {best_model_path!r}")
        try:
            ckpt = torch.load(best_model_path, map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt)
            model.load_state_dict(state_dict, strict=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load the best model checkpoint: {best_model_path!r}") from e
        rank_zero_info("best model state_dict loaded with strict=True")
        model_to_test = model
        trainer.test(model_to_test, test_loader)

        final_state_path = output_dir / "chemeleon_pretrained_state_dict.pt"
        torch.save(model_to_test.state_dict(), final_state_path)
        rank_zero_info(f"final weights (state_dict) saved to: {final_state_path}")

        try:
            rank_zero_info("converting and saving the ChemProp-compatible format...")
            chemprop_model_path = output_dir / "chemeleon_pretrained_chemprop.pt"
            _save_chemprop_compatible_model(
                lightning_model=model_to_test,
                output_path=chemprop_model_path,
                config=config
            )
            rank_zero_info(f"ChemProp-compatible model saved to: {chemprop_model_path}")
        except Exception as e:
            rank_zero_info(f"failed to save the ChemProp format: {e}")
            import traceback
            rank_zero_info(f"detailed error: {traceback.format_exc()}")

    dump_cfg = config.get('embeddings', {})
    if bool(dump_cfg.get('dump_embeddings', False)):
        model_to_export = model_to_test if ('model_to_test' in locals()) else model
        _dump_embeddings(
            model=model_to_export,
            zarr_path=Path(config['data']['zarr_path']),
            smiles_file=Path(config['data']['smiles_file']),
            smiles_column=str(config['data'].get('smiles_column', 'canonical_smiles')),
            output_dir=output_dir,
            batch_size=int(dump_cfg.get('batch_size', config['training']['batch_size'])),
            dtype=str(dump_cfg.get('dtype', 'float16')),
            num_workers=int(config['data'].get('num_workers', 0)),
            pin_memory=bool(config['data'].get('pin_memory', False)),
        )

    config_save_path = output_dir / "training_config.yaml"
    with open(config_save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    rank_zero_info("pretraining complete.")

def main():
    parser = argparse.ArgumentParser(description='CheMeleon pretraining script')
    parser.add_argument('--config', type=str, required=True,
                       help='configuration file path')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='output directory path')
    parser.add_argument('--log_file', type=str, default=None,
                       help='log file path')
    parser.add_argument('--precompute_only', action='store_true',
                       help='run preprocessing only (statistics and data splitting) without training')

    args = parser.parse_args()

    config_path = Path(args.config)
    output_dir = Path(args.output_dir)

    if args.log_file:
        log_file = Path(args.log_file)
    else:
        log_file = output_dir / 'pretrain.log'

    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(log_file)

    try:
        config = load_config(config_path)

        if args.precompute_only:
            rank_zero_info('[CPU preprocess] computing descriptor statistics...')
            compute_statistics(Path(config['data']['zarr_path']), output_dir)
            rank_zero_info('[CPU preprocess] building the dataset and computing split indices...')
            full_dataset = _build_full_dataset(config)
            indices = _split_indices(len(full_dataset), config)
            np.savez_compressed(output_dir / 'dataset_splits.npz',
                                train_indices=indices[0],
                                val_indices=indices[1],
                                test_indices=indices[2])
            rank_zero_info('[CPU preprocess] done; saved descriptor_stats.pt and dataset_splits.npz')
            return 0

        train_model(config, output_dir)

        logger.info("CheMeleon pretraining completed successfully.")
        return 0

    except Exception as e:
        logger.error(f"pretraining failed: {str(e)}")
        import traceback
        logger.error(f"detailed error: {traceback.format_exc()}")
        return 1

if __name__ == "__main__":
    exit(main())
