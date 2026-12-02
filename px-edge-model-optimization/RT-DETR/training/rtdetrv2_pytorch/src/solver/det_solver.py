"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import csv
import time 
import json
import datetime
from pathlib import Path

import torch 

from ..misc import dist_utils, profiler_utils

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


# =========================================================================
# [追加機能 5b] WandB を optional import（未インストールでも動作する）
# =========================================================================
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


class DetSolver(BaseSolver):

    # ------------------------------------------------------------------
    # [追加機能 5a/5b] WandB / CSV ロガーの初期化ヘルパー
    # ------------------------------------------------------------------
    def _init_loggers(self):
        """WandB と CSV ロガーを初期化する。"""
        args = self.cfg

        # ---- WandB ----
        self._use_wandb = getattr(args, 'use_wandb', False)
        if self._use_wandb:
            if not _WANDB_AVAILABLE:
                print('[WARNING] --use-wandb specified but wandb is not installed. '
                      'Run: pip install wandb && wandb login')
                self._use_wandb = False
            elif dist_utils.is_main_process():
                run_name = getattr(args, 'wandb_run_name', None) or Path(args.output_dir).name
                wandb.init(
                    project=getattr(args, 'wandb_project', 'rtdetr'),
                    name=run_name,
                    config=vars(args),
                )
                print(f'[WandB] initialized: project={args.wandb_project}, run={run_name}')

        # ---- CSV ----
        self._csv_path = self.output_dir / 'train_log.csv'
        self._csv_fields = [
            'epoch',
            'train_loss', 'lr',
            'grad_norm_mean', 'grad_norm_max',
            'mAP', 'mAP_50',
        ]
        if dist_utils.is_main_process():
            with self._csv_path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_fields)
                writer.writeheader()
            print(f'[CSV] log file: {self._csv_path}')

    def _log(self, epoch: int, train_stats: dict, test_stats: dict):
        """WandB と CSV に epoch ごとの指標を書き込む。"""
        if not dist_utils.is_main_process():
            return

        map_val    = test_stats.get('coco_eval_bbox', [None])[0]   # mAP@[.5:.95]
        map50_val  = test_stats.get('coco_eval_bbox', [None, None])[1]  # mAP@0.5

        row = {
            'epoch':          epoch,
            'train_loss':     train_stats.get('loss'),
            'lr':             train_stats.get('lr'),
            'grad_norm_mean': train_stats.get('grad_norm_mean'),
            'grad_norm_max':  train_stats.get('grad_norm_max'),
            'mAP':            map_val,
            'mAP_50':         map50_val,
        }

        # CSV append
        with self._csv_path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fields)
            writer.writerow(row)

        # WandB
        if self._use_wandb and _WANDB_AVAILABLE:
            wandb_row = {k: v for k, v in row.items() if v is not None}
            wandb.log(wandb_row, step=epoch)

    # ------------------------------------------------------------------

    def fit(self, ):
        print("Start training")
        self.train()
        args = self.cfg

        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f'number of trainable parameters: {n_parameters}')

        # =====================================================================
        # [追加機能 1] save_threshold / save_path の解決
        # =====================================================================
        save_threshold     = getattr(args, 'save_threshold', None)
        save_path          = Path(getattr(args, 'save_path', None) or self.output_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        threshold_best_map = 0.0   # threshold 超えの最高 mAP を追跡

        # =====================================================================
        # [追加機能 2] save_epoch_interval
        # =====================================================================
        save_epoch_interval = getattr(args, 'save_epoch_interval', None)

        # =====================================================================
        # [追加機能 3] val_interval
        # =====================================================================
        val_interval = getattr(args, 'val_interval', 1)
        if val_interval < 1:
            val_interval = 1

        # =====================================================================
        # [追加機能 4] early stopping
        # =====================================================================
        es_patience     = getattr(args, 'early_stopping_patience', None)
        es_counter      = 0          # 改善なし val epoch のカウンタ
        es_best_map     = 0.0        # early stopping 用の最高 mAP
        early_stopped   = False

        # =====================================================================
        # [追加機能 5] WandB / CSV ロガー初期化
        # =====================================================================
        self._init_loggers()

        best_stat = {'epoch': -1}

        start_time   = time.time()
        start_epcoch = self.last_epoch + 1
        
        for epoch in range(start_epcoch, args.epoches):

            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            
            # [追加機能 5c] grad_norm_log=True を engine に渡す
            train_stats = train_one_epoch(
                self.model, 
                self.criterion, 
                self.train_dataloader, 
                self.optimizer, 
                self.device, 
                epoch, 
                max_norm=args.clip_max_norm, 
                print_freq=args.print_freq, 
                ema=self.ema, 
                scaler=self.scaler, 
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                log_grad_norm=True,       # [追加機能 5c] Gradient Norm ログ有効化
            )

            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            
            self.last_epoch += 1

            # ----- 既存: last.pth 保存 -----
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            # =====================================================================
            # [追加機能 2] 定期保存
            # =====================================================================
            if save_epoch_interval and (epoch + 1) % save_epoch_interval == 0:
                interval_path = save_path / f'checkpoint_ep{epoch:04}.pth'
                dist_utils.save_on_master(self.state_dict(), interval_path)
                print(f'[Interval Save] epoch {epoch} → {interval_path}')

            # =====================================================================
            # [追加機能 3] val_interval: このエポックで評価するか判定
            # =====================================================================
            run_val_this_epoch = ((epoch + 1) % val_interval == 0) or \
                                 (epoch + 1 == args.epoches)

            if not run_val_this_epoch:
                # 評価スキップ: ログは train stats のみで書く
                self._log(epoch, train_stats, {})
                print(f'[Val Skip] epoch {epoch} (val_interval={val_interval})')
                continue

            # ----- Validation -----
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, 
                self.criterion, 
                self.postprocessor, 
                self.val_dataloader, 
                self.evaluator, 
                self.device
            )

            # =====================================================================
            # [追加機能 3] mAP@0.5 も best_stat に追加で記録
            # =====================================================================
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f'Test/{k}_{i}', v, epoch)
            
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat['epoch'] == epoch and self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best.pth')

            # mAP@0.5 を best_stat に追記（参照用、保存判断には使わない）
            if 'coco_eval_bbox' in test_stats and len(test_stats['coco_eval_bbox']) > 1:
                map50 = test_stats['coco_eval_bbox'][1]
                best_stat['best_mAP50'] = max(best_stat.get('best_mAP50', 0.0), map50)

            print(f'best_stat: {best_stat}')

            # =====================================================================
            # [追加機能 1] threshold-based checkpoint saving
            # =====================================================================
            if save_threshold is not None and 'coco_eval_bbox' in test_stats:
                current_map = test_stats['coco_eval_bbox'][0]
                print(f'[Threshold] epoch {epoch}: mAP={current_map:.4f} / threshold={save_threshold}')
                if current_map >= save_threshold and current_map > threshold_best_map:
                    threshold_best_map = current_map
                    thresh_name = f'threshold_best_ep{epoch:04}_map{current_map:.4f}.pth'
                    thresh_path = save_path / thresh_name
                    dist_utils.save_on_master(self.state_dict(), thresh_path)
                    print(f'[Threshold Save] → {thresh_path}')

            # =====================================================================
            # [追加機能 4] early stopping
            # =====================================================================
            if es_patience is not None and 'coco_eval_bbox' in test_stats:
                current_map = test_stats['coco_eval_bbox'][0]
                if current_map > es_best_map:
                    es_best_map = current_map
                    es_counter  = 0
                    print(f'[EarlyStopping] improved → best mAP={es_best_map:.4f} (patience reset)')
                else:
                    es_counter += 1
                    print(f'[EarlyStopping] no improvement ({es_counter}/{es_patience})')
                    if es_counter >= es_patience:
                        print(f'[EarlyStopping] Triggered at epoch {epoch}. '
                              f'Best mAP={es_best_map:.4f}. Stopping training.')
                        early_stopped = True

            # =====================================================================
            # [追加機能 5] WandB / CSV ログ書き込み
            # =====================================================================
            self._log(epoch, train_stats, test_stats)

            # ----- 既存: log.txt / coco eval 保存 -----
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

            # early stopping フラグチェック（ループの最後）
            if early_stopped:
                break

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

        # WandB セッションのクローズ
        if self._use_wandb and _WANDB_AVAILABLE and dist_utils.is_main_process():
            wandb.finish()


    def val(self, ):
        self.eval()
        
        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, self.evaluator, self.device)
                
        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")
        
        return
