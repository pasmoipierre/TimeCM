"""Main training script for TimeCM multimodal time series forecasting."""

import argparse
import os
import torch
import random
import numpy as np

from exp.exp_forecasting import Exp_Quad_Forecast
from utils.official_configs import (
    DOMAIN_CONFIGS, apply_domain_defaults, print_config_summary,
    TIMEQMA_PRO_ARGS
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description='TimeCM for Multivariate Time Series Forecasting')
    
    # Basic config
    parser.add_argument('--is_training', type=int, default=1, help='training or testing')
    parser.add_argument('--model', type=str, default='TimeQMA', help='model name')
    parser.add_argument('--data_format', type=str, default='mmtsflib', choices=['mmtsflib', 'legacy'])
    
    # Data settings
    parser.add_argument('--root_path', type=str, default='./data/')
    parser.add_argument('--domain', type=str, default='Economy', help='domain name')
    parser.add_argument('--features', type=str, default='S', help='M/S/MS')
    parser.add_argument('--target', type=str, default='OT', help='target feature')
    parser.add_argument('--freq', type=str, default='M', help='frequency')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--text_len', type=int, default=4, help='text context length')
    
    # Forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='label length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction length')
    
    # Model architecture
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--d_model', type=int, default=768, help='model dimension')
    parser.add_argument('--n_heads', type=int, default=8, help='attention heads')
    parser.add_argument('--e_layers', type=int, default=2, help='encoder layers')
    parser.add_argument('--d_layers', type=int, default=2, help='decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='feedforward dimension')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    
    # Vision settings
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--patch_size', type=int, default=16)
    parser.add_argument('--periodicity', type=int, default=24)
    parser.add_argument('--vision_layers', type=int, default=2)
    
    # Text settings
    parser.add_argument('--text_layers', type=int, default=2)
    parser.add_argument('--use_pretrained_text', action='store_true', default=True)
    parser.add_argument('--use_news', type=bool, default=True)
    
    # Fusion settings
    parser.add_argument('--fusion_type', type=str, default='gated', choices=['gated', 'concat', 'add'])
    parser.add_argument('--fusion_layers', type=int, default=1)
    parser.add_argument('--use_revin', type=bool, default=True)
    
    # Ablation flags
    parser.add_argument('--enable_vision', type=int, default=1)
    parser.add_argument('--enable_news', type=int, default=1)
    parser.add_argument('--enable_prompt', type=int, default=1)
    
    # Training settings
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--use_amp', action='store_true', default=False)
    
    # GPU settings
    parser.add_argument('--use_gpu', type=bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_multi_gpu', action='store_true', default=False)
    parser.add_argument('--device_ids', type=str, default='0,1,2,3')
    
    # Other
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--auto_config', action='store_true')
    parser.add_argument('--print_config', action='store_true')
    parser.add_argument('--pro_mode', action='store_true')
    parser.add_argument('--use_pretrained', type=int, default=0)
    
    args = parser.parse_args()
    
    if args.print_config:
        print_config_summary()
        import sys
        sys.exit(0)
    
    if args.use_multi_gpu:
        args.device_ids = [int(x) for x in args.device_ids.split(',')]
    
    set_seed(args.seed)
    args.use_gpu = args.use_gpu and torch.cuda.is_available()
    
    # PRO MODE
    if args.pro_mode:
        print("\n" + "="*60)
        print("  PRO MODE: SOTA Backbones (GPT-2 + CLIP)")
        print("="*60 + "\n")
        args.d_model = TIMEQMA_PRO_ARGS['d_model']
        args.d_ff = TIMEQMA_PRO_ARGS['d_ff']
        args.dropout = TIMEQMA_PRO_ARGS['dropout']
        args.use_pretrained = 1
        if args.train_epochs == 10:
            args.train_epochs = TIMEQMA_PRO_ARGS['train_epochs']
        if args.patience == 3:
            args.patience = TIMEQMA_PRO_ARGS['patience']
    
    if args.auto_config:
        args = apply_domain_defaults(args)
    
    if args.data_format == 'mmtsflib':
        args.features = 'S'
        args.enc_in = 1
        if not hasattr(args, 'dec_in'):
            args.dec_in = 1
        if not hasattr(args, 'c_out'):
            args.c_out = 1
    
    args.enable_vision = bool(args.enable_vision)
    args.enable_news = bool(args.enable_news)
    args.enable_prompt = bool(args.enable_prompt)
    args.use_pretrained = bool(args.use_pretrained)
    
    print(f"\n{'='*60}")
    print(f"  TimeCM Training Configuration")
    print(f"{'='*60}")
    print(f"  Domain: {args.domain}, seq_len: {args.seq_len}, pred_len: {args.pred_len}")
    print(f"  d_model: {args.d_model}, n_heads: {args.n_heads}, fusion: {args.fusion_type}")
    print(f"  GPU: {'cuda:' + str(args.gpu) if args.use_gpu else 'CPU'}")
    print(f"{'='*60}\n")
    
    # Create setting name
    mode_suffix = "_PRO" if args.pro_mode else ""
    ablation_suffix = ""
    if not args.enable_vision:
        ablation_suffix += "_noVis"
    if not args.enable_news:
        ablation_suffix += "_noNews"
    if not args.enable_prompt:
        ablation_suffix += "_noPrompt"
    
    setting = f'{args.model}{mode_suffix}_{args.domain}_sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}_nh{args.n_heads}_{args.fusion_type}{ablation_suffix}'
    
    exp = Exp_Quad_Forecast(args)
    
    if args.is_training:
        print(f'>>> Training: {setting} <<<')
        exp.train(setting)
        print(f'\n>>> Testing: {setting} <<<')
        exp.test(setting)
    else:
        print(f'>>> Testing: {setting} <<<')
        exp.test(setting, test=1)
    
    print('\nCompleted!')


if __name__ == '__main__':
    main()
