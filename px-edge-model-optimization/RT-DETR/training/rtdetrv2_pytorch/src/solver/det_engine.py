"""
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/engine.py

Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import sys
import math
from typing import Iterable

import torch
import torch.amp 
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils


def _compute_grad_norm(model):
    """全パラメータの勾配 L2 norm（平均・最大）を返す。
    勾配が存在しない場合は (None, None)。
    必ず backward() 後・zero_grad() 前に呼ぶこと。
    """
    grad_norms = [
        p.grad.detach().norm(2).item()
        for p in model.parameters()
        if p.grad is not None
    ]
    if not grad_norms:
        return None, None
    return sum(grad_norms) / len(grad_norms), max(grad_norms)


def train_one_epoch(model, criterion, data_loader, optimizer,
                    device, epoch, max_norm=0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))

    # [FIX] Do NOT pre-register grad_norm meters with add_meter().
    # If registered but never updated (count=0), log_every triggers
    # ZeroDivisionError via global_avg. Instead, let metric_logger.update()
    # auto-create the meter on first actual value.
    log_grad_norm = kwargs.get('log_grad_norm', False)

    header = 'Epoch: [{}]'.format(epoch)
    print_freq = kwargs.get('print_freq', 10)
    writer = kwargs.get('writer', None)
    ema = kwargs.get('ema', None)
    scaler = kwargs.get('scaler', None)
    lr_warmup_scheduler = kwargs.get('lr_warmup_scheduler', None)

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step)

        if scaler is not None:
            # ---- AMP (scaler) path ----
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)
            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()

            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            # [FIX] Compute grad norm BEFORE zero_grad(), AFTER unscale().
            # Previously zero_grad() was called first, wiping all grads,
            # so grad_norms was always empty and meter count stayed 0.
            if log_grad_norm:
                if max_norm <= 0:
                    # unscale_ not yet called; do it now to get true grad values
                    scaler.unscale_(optimizer)
                gn_mean, gn_max = _compute_grad_norm(model)
                if gn_mean is not None:
                    metric_logger.update(grad_norm_mean=gn_mean, grad_norm_max=gn_max)
                    if writer and dist_utils.is_main_process():
                        writer.add_scalar('GradNorm/mean', gn_mean, global_step)
                        writer.add_scalar('GradNorm/max',  gn_max,  global_step)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            # ---- standard path ----
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()

            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            # [FIX] Compute grad norm AFTER backward(), BEFORE optimizer.step().
            if log_grad_norm:
                gn_mean, gn_max = _compute_grad_norm(model)
                if gn_mean is not None:
                    metric_logger.update(grad_norm_mean=gn_mean, grad_norm_max=gn_max)
                    if writer and dist_utils.is_main_process():
                        writer.add_scalar('GradNorm/mean', gn_mean, global_step)
                        writer.add_scalar('GradNorm/max',  gn_max,  global_step)

            optimizer.step()

        if ema is not None:
            ema.update(model)
        if lr_warmup_scheduler is not None:
            lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process():
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, criterion, postprocessor, data_loader, coco_evaluator, device):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()
    iou_types = coco_evaluator.iou_types

    metric_logger = MetricLogger(delimiter="  ")
    header = 'Test:'

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessor(outputs, orig_target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    return stats, coco_evaluator
