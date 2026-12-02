"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse

from src.misc import dist_utils
from src.core import YAMLConfig, yaml_utils
from src.solver import TASKS


def main(args, ) -> None:
    """main
    """
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items() \
        if k not in ['update', ] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)
    print('cfg: ', cfg.__dict__)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()
    

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    
    # priority 0
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='tuning from checkpoint')
    parser.add_argument('-d', '--device', type=str, help='device',)
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    parser.add_argument('--use-amp', action='store_true', help='auto mixed precision training')
    parser.add_argument('--output-dir', type=str, help='output directory')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summary')
    parser.add_argument('--test-only', action='store_true', default=False,)

    # priority 1
    parser.add_argument('-u', '--update', nargs='+', help='update yaml config')

    # env
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')
    parser.add_argument('--local-rank', type=int, help='local rank id')

    # =====================================================================
    # [追加機能 1] threshold-based checkpoint saving
    # =====================================================================
    parser.add_argument(
        '--save-threshold',
        type=float,
        default=None,
        help=(
            'Save checkpoint when mAP@[.5:.95] exceeds this value (e.g. 0.5). '
            'Only the best checkpoint above the threshold is kept. '
            'If None, only best.pth / last.pth are saved as before.'
        )
    )
    parser.add_argument(
        '--save-path',
        type=str,
        default=None,
        help='Directory for threshold-triggered checkpoints. Defaults to --output-dir.'
    )

    # =====================================================================
    # [追加機能 2] periodic epoch-interval saving
    # =====================================================================
    parser.add_argument(
        '--save-epoch-interval',
        type=int,
        default=None,
        help=(
            'Save checkpoint every N epochs regardless of metric. '
            'e.g. --save-epoch-interval 10  =>  checkpoint_ep0010.pth, checkpoint_ep0020.pth ...'
        )
    )

    # =====================================================================
    # [追加機能 3] validation frequency control
    # =====================================================================
    parser.add_argument(
        '--val-interval',
        type=int,
        default=1,
        help=(
            'Run COCO evaluation every N epochs (default: 1 = every epoch). '
            'e.g. --val-interval 5  skips eval on epochs 1-4, runs on epoch 5. '
            'Reduces training time when COCO eval is the bottleneck.'
        )
    )

    # =====================================================================
    # [追加機能 4] early stopping
    # =====================================================================
    parser.add_argument(
        '--early-stopping-patience',
        type=int,
        default=None,
        help=(
            'Stop training if mAP@[.5:.95] does not improve for N consecutive '
            'val epochs (e.g. --early-stopping-patience 20). '
            'Counts only epochs where validation is actually run (respects --val-interval). '
            'If None, early stopping is disabled.'
        )
    )

    # =====================================================================
    # [追加機能 5a] WandB logging
    # =====================================================================
    parser.add_argument(
        '--use-wandb',
        action='store_true',
        default=False,
        help=(
            'Enable Weights & Biases logging. '
            'Requires: pip install wandb && wandb login. '
            'Project name is read from --wandb-project.'
        )
    )
    parser.add_argument(
        '--wandb-project',
        type=str,
        default='rtdetr',
        help='WandB project name (default: rtdetr).'
    )
    parser.add_argument(
        '--wandb-run-name',
        type=str,
        default=None,
        help='WandB run name. Defaults to output-dir basename.'
    )

    args = parser.parse_args()
    main(args)
