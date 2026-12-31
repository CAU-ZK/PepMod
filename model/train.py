#!/usr/bin/env python3

import argparse
import json
import logging
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architecture import ChemEsmWholePeptideChemicalResidualModel
from peptide_features import is_ncaa_residue_token, split_modified_sequence
from feature_contract import validate_feature_arrays, validate_sequence_lengths

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
BOOL_OPTIONAL = getattr(argparse, 'BooleanOptionalAction', None)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def split_sequence(sequence: str):
    return split_modified_sequence(sequence)


def detect_ncaa(sequence: str) -> bool:
    tokens = split_sequence(sequence)
    return any(is_ncaa_residue_token(tok) for tok in tokens)


class PlainBCELoss(nn.Module):
    def forward(self, logits, targets):
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)


class SequenceFeatureDataset(Dataset):
    def __init__(self, csv_file: str, esm_feature_file: str, dmpnn_feature_file: str,
                 sequence_col: str = 'sequence', smiles_col: str = 'smiles',
                 label_col: str = 'label'):
        self.data = pd.read_csv(csv_file)
        self.sequences = self.data[sequence_col].astype(str).tolist()
        self.smiles = self.data[smiles_col].astype(str).tolist()
        self.labels = self.data[label_col].values.astype(np.float32)
        self.esm_features = np.load(esm_feature_file)
        self.dmpnn_features = np.load(dmpnn_feature_file)
        self.is_ncaa = np.array([detect_ncaa(seq) for seq in self.sequences])
        self.residue_lengths = np.array([
            sum(not (token.endswith("-") or token.startswith("-")) for token in split_sequence(seq))
            for seq in self.sequences
        ])

        validate_sequence_lengths(
            self.data,
            sequence_col,
            split_sequence,
            lambda token: token.endswith("-") or token.startswith("-"),
            context=f"training dataset {csv_file}",
        )
        validate_feature_arrays(
            self.esm_features,
            self.dmpnn_features,
            len(self.labels),
            context=f"training dataset {csv_file}",
        )

        n = len(self.labels)
        assert self.esm_features.shape[0] == n, f'ESM sample count mismatch: {self.esm_features.shape[0]} vs {n}'
        assert self.dmpnn_features.shape[0] == n, f'DMPNN sample count mismatch: {self.dmpnn_features.shape[0]} vs {n}'

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'esm_features': torch.tensor(self.esm_features[idx], dtype=torch.float32),
            'dmpnn_features': torch.tensor(self.dmpnn_features[idx], dtype=torch.float32),
            'label': torch.tensor(self.labels[idx], dtype=torch.float32),
            'is_ncaa': torch.tensor(bool(self.is_ncaa[idx]), dtype=torch.bool),
            'index': idx,
        }


class LinearWarmupCosineAnnealingLR:
    def __init__(self, optimizer, warmup_epochs, total_epochs, steps_per_epoch,
                 warmup_start_lr, base_lr, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_steps = max(1, warmup_epochs * steps_per_epoch)
        self.total_steps = max(1, total_epochs * steps_per_epoch)
        self.warmup_start_lr = warmup_start_lr
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_step = 0
        for param_group in optimizer.param_groups:
            param_group['lr'] = warmup_start_lr

    def step(self):
        if self.current_step < self.warmup_steps:
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * (self.current_step / self.warmup_steps)
        else:
            progress = (self.current_step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.current_step += 1
        return lr

    def get_last_lr(self):
        return [param_group['lr'] for param_group in self.optimizer.param_groups]


class MetricTracker:
    @staticmethod
    def compute(preds, labels, threshold=0.5):
        preds = np.asarray(preds)
        labels = np.asarray(labels).astype(int)
        pred_bin = (preds >= threshold).astype(int)
        tp = ((pred_bin == 1) & (labels == 1)).sum()
        tn = ((pred_bin == 0) & (labels == 0)).sum()
        fp = ((pred_bin == 1) & (labels == 0)).sum()
        fn = ((pred_bin == 0) & (labels == 1)).sum()
        try:
            mcc = matthews_corrcoef(labels, pred_bin)
        except Exception:
            mcc = 0.0
        try:
            auprc = average_precision_score(labels, preds)
        except Exception:
            auprc = float('nan')
        try:
            auroc = roc_auc_score(labels, preds)
        except Exception:
            auroc = float('nan')
        accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        specificity = tn / max(1, tn + fp)
        f1 = 2 * precision * recall / max(1e-8, precision + recall)
        brier = np.mean((preds.astype(float) - labels.astype(float)) ** 2)
        return {
            'mcc': float(mcc),
            'auprc': float(auprc),
            'auroc': float(auroc),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'sensitivity': float(recall),
            'specificity': float(specificity),
            'f1': float(f1),
            'brier': float(brier),
        }


def compute_selection_score(selection_metric, overall_metrics, ncaa_metrics=None, caa_metrics=None):
    if selection_metric.startswith('overall_'):
        metric_name = selection_metric.split('_', 1)[1]
        return overall_metrics.get(metric_name)
    if selection_metric.startswith('ncaa_'):
        metric_name = selection_metric.split('_', 1)[1]
        if ncaa_metrics is None:
            return None
        return ncaa_metrics.get(metric_name)
    if selection_metric == 'balanced_domain_mcc':
        if ncaa_metrics is None or caa_metrics is None:
            return None
        return 0.5 * (ncaa_metrics.get('mcc', float('nan')) + caa_metrics.get('mcc', float('nan')))
    raise ValueError(f'Unsupported selection_metric: {selection_metric}')


def resolve_threshold_metric(selection_metric: str):
    if selection_metric.endswith('_auprc'):
        return selection_metric[:-5] + 'mcc'
    return selection_metric


def find_best_threshold(result, selection_metric='overall_mcc'):
    threshold_metric = resolve_threshold_metric(selection_metric)
    best_threshold = 0.5
    best_score = float('-inf')
    for threshold in np.arange(0.05, 0.96, 0.01):
        overall_metrics = MetricTracker.compute(result['preds'], result['labels'], threshold)
        ncaa_metrics = None
        caa_metrics = None
        if threshold_metric.startswith('ncaa_') and 'ncaa_preds' in result:
            ncaa_metrics = MetricTracker.compute(result['ncaa_preds'], result['ncaa_labels'], threshold)
        if threshold_metric == 'balanced_domain_mcc':
            if 'ncaa_preds' in result:
                ncaa_metrics = MetricTracker.compute(result['ncaa_preds'], result['ncaa_labels'], threshold)
            if 'caa_preds' in result:
                caa_metrics = MetricTracker.compute(result['caa_preds'], result['caa_labels'], threshold)
        score = compute_selection_score(threshold_metric, overall_metrics, ncaa_metrics, caa_metrics)
        if score is None:
            continue
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score, threshold_metric


def evaluate(model, dataloader, device, use_amp=True):
    model.eval()
    preds_all, labels_all, idx_all = [], [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            esm = batch['esm_features'].to(device, non_blocking=True)
            dmpnn = batch['dmpnn_features'].to(device, non_blocking=True)
            with autocast(enabled=use_amp):
                outputs = model(esm, dmpnn)
            preds_all.append(outputs['predictions'].detach().float().cpu().numpy().reshape(-1))
            labels_all.append(batch['label'].numpy().reshape(-1))
            idx_all.append(batch['index'].numpy().reshape(-1))
    preds_all = np.concatenate(preds_all)
    labels_all = np.concatenate(labels_all)
    idx_all = np.concatenate(idx_all)
    result = {'preds': preds_all, 'labels': labels_all}
    return result, idx_all


def add_subset_metrics(result, dataset, idx_all):
    is_ncaa = dataset.is_ncaa[idx_all]
    if is_ncaa.sum() > 0:
        result['ncaa_preds'] = result['preds'][is_ncaa]
        result['ncaa_labels'] = result['labels'][is_ncaa]
    caa_mask = ~is_ncaa
    if caa_mask.sum() > 0:
        result['caa_preds'] = result['preds'][caa_mask]
        result['caa_labels'] = result['labels'][caa_mask]
    residue_lengths = dataset.residue_lengths[idx_all]
    short_ncaa_4_8 = is_ncaa & (residue_lengths >= 4) & (residue_lengths <= 8)
    if short_ncaa_4_8.sum() > 0:
        result['short_ncaa_4_8_preds'] = result['preds'][short_ncaa_4_8]
        result['short_ncaa_4_8_labels'] = result['labels'][short_ncaa_4_8]
    short_ncaa_4_15 = is_ncaa & (residue_lengths >= 4) & (residue_lengths <= 15)
    if short_ncaa_4_15.sum() > 0:
        result['short_ncaa_4_15_preds'] = result['preds'][short_ncaa_4_15]
        result['short_ncaa_4_15_labels'] = result['labels'][short_ncaa_4_15]
    return result


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device,
    use_amp=True,
    max_grad_norm=1.0,
):
    model.train()
    total_loss = 0.0
    for batch in tqdm(dataloader, desc='Training'):
        optimizer.zero_grad(set_to_none=True)
        esm = batch['esm_features'].to(device, non_blocking=True)
        dmpnn = batch['dmpnn_features'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True).view(-1, 1)

        with autocast(enabled=use_amp):
            outputs = model(esm, dmpnn)
            loss = criterion(outputs['logits'], labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if max_grad_norm is not None and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += float(loss.item())
    return total_loss / max(1, len(dataloader))


def make_weighted_sampler(
    dataset,
    ncaa_batch_fraction=0.25,
    generator=None,
):
    if isinstance(dataset, Subset):
        base = dataset.dataset
        indices = np.array(dataset.indices)
        labels = base.labels[indices].astype(int)
        is_ncaa = base.is_ncaa[indices]
    else:
        labels = dataset.labels.astype(int)
        is_ncaa = dataset.is_ncaa
    if not 0.0 < ncaa_batch_fraction < 1.0:
        raise ValueError('ncaa_batch_fraction must be between 0 and 1')
    groups = labels + 2 * is_ncaa.astype(int)
    counts = np.bincount(groups, minlength=4)
    target = np.asarray(
        [0.5 * (1.0 - ncaa_batch_fraction), 0.5 * (1.0 - ncaa_batch_fraction),
         0.5 * ncaa_batch_fraction, 0.5 * ncaa_batch_fraction],
        dtype=np.float64,
    )
    sample_weights = np.zeros(len(groups), dtype=np.float64)
    for group, count in enumerate(counts):
        if count > 0:
            sample_weights[groups == group] = target[group] / count
    return WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        len(sample_weights),
        replacement=True,
        generator=generator,
    )


def find_feature_file(feature_dir: str, split: str, candidates):
    for name in candidates:
        path = os.path.join(feature_dir, name.format(split=split))
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f'Feature file not found for split={split}, dir={feature_dir}, candidates={candidates}')


def subset_base(dataset):
    return dataset.dataset if isinstance(dataset, Subset) else dataset


def save_prediction_table(path, dataset, idx_all, result, threshold, split):
    """Save sample-level predictions for recomputable metrics; training and model selection are unchanged."""
    base = subset_base(dataset)
    frame = base.data.iloc[np.asarray(idx_all, dtype=int)].copy().reset_index(drop=True)
    frame.insert(0, 'source_row_index', np.asarray(idx_all, dtype=int))
    frame['split'] = split
    frame['probability'] = np.asarray(result['preds'], dtype=float)
    frame['prediction'] = (frame['probability'].to_numpy() >= float(threshold)).astype(int)
    frame['threshold'] = float(threshold)
    frame.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description='ChemEsm dual-branch training script')
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--val_csv', required=True)
    parser.add_argument('--test_csv', default=None)
    parser.add_argument('--esm_feature_dir', required=True)
    parser.add_argument('--dmpnn_feature_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--sequence_col', default='sequence')
    parser.add_argument('--smiles_col', default='smiles')
    parser.add_argument('--label_col', default='label')
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1008369425575345)
    parser.add_argument('--final_residual_init', type=float, default=0.28506407296471326)
    parser.add_argument('--final_residual_max_scale', type=float, default=0.515791177038171)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=2.9393374521747743e-05)
    parser.add_argument('--weight_decay', type=float, default=4.604008001854458e-05)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--warmup_start_lr', type=float, default=1e-6)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--ncaa_batch_fraction', type=float, default=0.25)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--esm-only', action='store_true')
    if BOOL_OPTIONAL is not None:
        parser.add_argument('--use_amp', action=BOOL_OPTIONAL, default=False)
    else:
        parser.add_argument('--use_amp', action='store_true', default=False)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    esm_candidates = ['esm_features_{split}.npy']
    dmpnn_candidates = ['dmpnn_features_{split}.npy']

    train_dataset = SequenceFeatureDataset(
        args.train_csv,
        find_feature_file(args.esm_feature_dir, 'train', esm_candidates),
        find_feature_file(args.dmpnn_feature_dir, 'train', dmpnn_candidates),
        args.sequence_col,
        args.smiles_col,
        args.label_col,
    )
    val_dataset = SequenceFeatureDataset(
        args.val_csv,
        find_feature_file(args.esm_feature_dir, 'val', esm_candidates),
        find_feature_file(args.dmpnn_feature_dir, 'val', dmpnn_candidates),
        args.sequence_col,
        args.smiles_col,
        args.label_col,
    )
    test_dataset = None
    if args.test_csv:
        test_dataset = SequenceFeatureDataset(
            args.test_csv,
            find_feature_file(args.esm_feature_dir, 'test', esm_candidates),
            find_feature_file(args.dmpnn_feature_dir, 'test', dmpnn_candidates),
            args.sequence_col,
            args.smiles_col,
            args.label_col,
        )

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    eval_generator = torch.Generator()
    eval_generator.manual_seed(args.seed + 1000)

    train_sampler = make_weighted_sampler(
        train_dataset,
        args.ncaa_batch_fraction,
        generator=train_generator,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=eval_generator,
    )
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=eval_generator,
        )

    model = ChemEsmWholePeptideChemicalResidualModel(
        esm_dim=1280,
        dmpnn_dim=2048,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        final_residual_init=args.final_residual_init,
        final_residual_max_scale=args.final_residual_max_scale,
        use_chem_branch=not args.esm_only,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer,
        args.warmup_epochs,
        args.epochs,
        max(1, len(train_loader)),
        args.warmup_start_lr,
        args.lr,
        args.min_lr,
    )
    scaler = GradScaler(enabled=args.use_amp and device.type == 'cuda')
    criterion = PlainBCELoss()

    config = vars(args).copy()
    config['model_family'] = 'Chem-ESM'
    config['feature_schema_version'] = 'corrected_esm_native_coconut_v1'
    config['chemical_scope'] = 'all_peptides'
    config['token_context_enabled'] = False
    config['ncaa_definition'] = 'residue_level_noncanonical_excluding_terminal_caps'
    config['loss'] = 'binary_cross_entropy'
    config['sampler'] = 'domain_stratified_fixed'
    config['selection_metric'] = 'balanced_domain_mcc'
    with open(os.path.join(args.output_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    best_score = float('-inf')
    best_threshold = 0.5
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        logger.info(f'\n{"=" * 72}')
        logger.info(f'Epoch {epoch}/{args.epochs}')
        logger.info(f'{"=" * 72}')
        logger.info(f'Current learning rate: {scheduler.get_last_lr()[0]:.2e}')

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            scaler,
            device,
            args.use_amp and device.type == 'cuda',
            args.max_grad_norm,
        )
        logger.info(f'Train loss: {train_loss:.4f}')

        val_result, val_idx = evaluate(model, val_loader, device, args.use_amp and device.type == 'cuda')
        val_result = add_subset_metrics(val_result, subset_base(val_dataset), val_idx)
        threshold, threshold_score, threshold_metric = find_best_threshold(val_result, 'balanced_domain_mcc')
        overall_metrics = MetricTracker.compute(val_result['preds'], val_result['labels'], threshold)
        ncaa_metrics = MetricTracker.compute(val_result['ncaa_preds'], val_result['ncaa_labels'], threshold) if 'ncaa_preds' in val_result else None
        caa_metrics = MetricTracker.compute(val_result['caa_preds'], val_result['caa_labels'], threshold) if 'caa_preds' in val_result else None
        short_ncaa_4_8_metrics = MetricTracker.compute(
            val_result['short_ncaa_4_8_preds'],
            val_result['short_ncaa_4_8_labels'],
            threshold,
        ) if 'short_ncaa_4_8_preds' in val_result else None
        short_ncaa_4_15_metrics = MetricTracker.compute(
            val_result['short_ncaa_4_15_preds'],
            val_result['short_ncaa_4_15_labels'],
            threshold,
        ) if 'short_ncaa_4_15_preds' in val_result else None
        score = compute_selection_score('balanced_domain_mcc', overall_metrics, ncaa_metrics, caa_metrics)
        if score is None:
            score = float('-inf')

        logger.info(f'Validation overall: {json.dumps(overall_metrics, ensure_ascii=False)}')
        if ncaa_metrics is not None:
            logger.info(f'Validation NCAA: {json.dumps(ncaa_metrics, ensure_ascii=False)}')
        if caa_metrics is not None:
            logger.info(f'Validation CAA: {json.dumps(caa_metrics, ensure_ascii=False)}')
        logger.info(f'Selection metric: balanced_domain_mcc={score:.4f} (threshold={threshold:.3f})')

        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
            patience_counter = 0
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_score': best_score,
                'best_threshold': best_threshold,
                'selection_metric': 'balanced_domain_mcc',
                'threshold_metric': threshold_metric,
                'model_family': 'chemesm_whole_peptide_chemical_residual',
                'feature_schema_version': 'corrected_esm_native_coconut_v1',
                'chemical_scope': 'all_peptides',
                'token_context_enabled': False,
                'ncaa_definition': 'residue_level_noncanonical_excluding_terminal_caps',
                'hidden_dim': args.hidden_dim,
                'dropout': args.dropout,
                'final_residual_init': args.final_residual_init,
                'final_residual_max_scale': args.final_residual_max_scale,
                'use_chem_branch': (not args.esm_only),
                'sampler': 'domain_stratified_fixed',
            }
            torch.save(checkpoint, os.path.join(args.output_dir, 'best_model.pt'))
            with open(os.path.join(args.output_dir, 'val_metrics.json'), 'w', encoding='utf-8') as f:
                json.dump({
                    'overall_metrics': overall_metrics,
                    'ncaa_metrics': ncaa_metrics,
                    'caa_metrics': caa_metrics,
                    'short_ncaa_4_8_metrics': short_ncaa_4_8_metrics,
                    'short_ncaa_4_15_metrics': short_ncaa_4_15_metrics,
                    'threshold': best_threshold,
                    'selection_metric': 'balanced_domain_mcc',
                    'threshold_metric': threshold_metric,
                }, f, ensure_ascii=False, indent=2)
            save_prediction_table(
                os.path.join(args.output_dir, 'val_predictions.csv'),
                val_dataset,
                val_idx,
                val_result,
                best_threshold,
                'val',
            )
            logger.info('Saved best model')
        else:
            patience_counter += 1
            logger.info(f'Early-stopping counter: {patience_counter}/{args.patience}')
            if patience_counter >= args.patience:
                logger.info('Early stopping triggered')
                break

    logger.info(f'Best balanced_domain_mcc: {best_score:.4f}, threshold={best_threshold:.3f}')

    if test_loader is not None:
        checkpoint = torch.load(os.path.join(args.output_dir, 'best_model.pt'), map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        test_result, test_idx = evaluate(model, test_loader, device, args.use_amp and device.type == 'cuda')
        test_result = add_subset_metrics(test_result, subset_base(test_dataset), test_idx)
        test_metrics = MetricTracker.compute(test_result['preds'], test_result['labels'], best_threshold)
        test_ncaa_metrics = MetricTracker.compute(test_result['ncaa_preds'], test_result['ncaa_labels'], best_threshold) if 'ncaa_preds' in test_result else None
        test_caa_metrics = MetricTracker.compute(test_result['caa_preds'], test_result['caa_labels'], best_threshold) if 'caa_preds' in test_result else None
        with open(os.path.join(args.output_dir, 'test_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump({
                'overall_metrics': test_metrics,
                'ncaa_metrics': test_ncaa_metrics,
                'caa_metrics': test_caa_metrics,
                'threshold': best_threshold,
                'selection_metric': 'balanced_domain_mcc',
                'threshold_metric': 'balanced_domain_mcc',
            }, f, ensure_ascii=False, indent=2)
        save_prediction_table(
            os.path.join(args.output_dir, 'test_predictions.csv'),
            test_dataset,
            test_idx,
            test_result,
            best_threshold,
            'test',
        )
        logger.info(f'Test overall: {json.dumps(test_metrics, ensure_ascii=False)}')
        if test_ncaa_metrics is not None:
            logger.info(f'Test NCAA: {json.dumps(test_ncaa_metrics, ensure_ascii=False)}')


if __name__ == '__main__':
    main()
