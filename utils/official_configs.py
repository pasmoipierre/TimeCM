"""
Official Time-MMD Benchmark Configurations

Extracted from mm-tsflib codebase analysis to ensure pixel-perfect
experimental synchronization with the Time-MMD paper.

Data Split: 70% Train / 10% Validation / 20% Test
Loss: MSE
Metrics: Computed on SCALED data (default), can use --inverse for unscaled

Reference: Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple

# =============================================================================
# Domain Granularity Groups (Official Time-MMD Settings)
# =============================================================================

# Note: Based on actual mm-tsflib/scripts/ and data file naming patterns
# The official scripts use different seq_len/label_len than initially assumed

@dataclass
class DomainConfig:
    """Configuration for a single domain"""
    domain: str
    folder: str          # Actual folder name in data/
    filename: str        # CSV filename
    granularity: str     # 'monthly', 'weekly', or 'daily'
    seq_len: int
    label_len: int
    pred_lens: List[int]
    periodicity: int     # For time series to image conversion
    freq: str            # Pandas frequency string


# Complete domain configurations based on mm-tsflib analysis
# Weekly domains use seq_len=24 (not 36) based on scripts/week_health.sh
DOMAIN_CONFIGS: Dict[str, DomainConfig] = {
    # =========== Group A: Monthly Domains ===========
    # seq_len=8, label_len=4, pred_lens=[6, 8, 10, 12]
    'Agriculture': DomainConfig(
        domain='Agriculture',
        folder='Algriculture',  # Note: typo in original data
        filename='US_RetailBroilerComposite_Month.csv',
        granularity='monthly',
        seq_len=8,
        label_len=4,
        pred_lens=[6, 8, 10, 12],
        periodicity=12,
        freq='M'
    ),
    'Climate': DomainConfig(
        domain='Climate',
        folder='Climate',
        filename='US_precipitation_month.csv',
        granularity='monthly',
        seq_len=8,
        label_len=4,
        pred_lens=[6, 8, 10, 12],
        periodicity=12,
        freq='M'
    ),
    'Economy': DomainConfig(
        domain='Economy',
        folder='Economy',
        filename='US_TradeBalance_Month.csv',
        granularity='monthly',
        seq_len=8,
        label_len=4,
        pred_lens=[6, 8, 10, 12],
        periodicity=12,
        freq='M'
    ),
    'Security': DomainConfig(
        domain='Security',
        folder='Security',
        filename='US_FEMAGrant_Month.csv',
        granularity='monthly',
        seq_len=8,
        label_len=4,
        pred_lens=[6, 8, 10, 12],
        periodicity=12,
        freq='M'
    ),
    'SocialGood': DomainConfig(
        domain='SocialGood',
        folder='SocialGood',
        filename='Unadj_UnemploymentRate_ALL_processed.csv',
        granularity='monthly',
        seq_len=8,
        label_len=4,
        pred_lens=[6, 8, 10, 12],
        periodicity=12,
        freq='M'
    ),
    'Traffic': DomainConfig(
        domain='Traffic',
        folder='Traffic',
        filename='US_VMT_Month.csv',
        granularity='monthly',
        seq_len=8,
        label_len=4,
        pred_lens=[6, 8, 10, 12],
        periodicity=12,
        freq='M'
    ),
    
    # =========== Group B: Weekly Domains ===========
    # Based on scripts/week_health.sh: seq_len=24, label_len=12
    # pred_lens=[12, 24, 36, 48]
    'Energy': DomainConfig(
        domain='Energy',
        folder='Energy',
        filename='US_GasolinePrice_Week.csv',
        granularity='weekly',
        seq_len=24,  # From official script
        label_len=12,
        pred_lens=[12, 24, 36, 48],
        periodicity=52,  # 52 weeks per year
        freq='W'
    ),
    'Health_US': DomainConfig(
        domain='Health_US',
        folder='Public_Health',
        filename='US_FLURATIO_Week.csv',
        granularity='weekly',
        seq_len=24,  # From scripts/week_health.sh: --seq_len 24
        label_len=12,  # From scripts/week_health.sh: --label_len 12
        pred_lens=[12, 24, 36, 48],
        periodicity=52,
        freq='W'
    ),
    
    # =========== Group C: Daily Domains ===========
    # seq_len=96, label_len=48, pred_lens=[48, 96, 192, 336]
    'Environment': DomainConfig(
        domain='Environment',
        folder='Environment',
        filename='NewYork_AQI_Day.csv',
        granularity='daily',
        seq_len=96,
        label_len=48,
        pred_lens=[48, 96, 192, 336],
        periodicity=365,  # Days per year
        freq='D'
    ),
}


def get_domain_config(domain: str) -> DomainConfig:
    """Get configuration for a specific domain"""
    if domain not in DOMAIN_CONFIGS:
        raise ValueError(f"Unknown domain: {domain}. Available: {list(DOMAIN_CONFIGS.keys())}")
    return DOMAIN_CONFIGS[domain]


def get_all_domains() -> List[str]:
    """Get list of all available domains"""
    return list(DOMAIN_CONFIGS.keys())


def get_domains_by_granularity(granularity: str) -> List[str]:
    """Get domains filtered by granularity"""
    return [d for d, c in DOMAIN_CONFIGS.items() if c.granularity == granularity]


def apply_domain_defaults(args, domain: str = None):
    """
    Apply domain-specific defaults to args if not explicitly set.
    
    This function modifies args in-place to set seq_len, label_len, 
    periodicity, and freq based on the domain if they haven't been
    explicitly specified.
    
    Args:
        args: Argument namespace
        domain: Domain name (uses args.domain if not provided)
    
    Returns:
        Modified args
    """
    domain = domain or getattr(args, 'domain', 'Economy')
    
    if domain not in DOMAIN_CONFIGS:
        print(f"Warning: Unknown domain '{domain}', using default config")
        return args
    
    config = DOMAIN_CONFIGS[domain]
    
    # Only override if using default values (96/48/96 are the old defaults)
    # Check if seq_len looks like the old default
    if getattr(args, 'seq_len', 96) == 96 and config.granularity != 'daily':
        args.seq_len = config.seq_len
        args.label_len = config.label_len
        print(f"[AUTO-CONFIG] Applied {config.granularity} defaults for {domain}: "
              f"seq_len={config.seq_len}, label_len={config.label_len}")
    
    # Always apply periodicity and freq
    if not hasattr(args, 'periodicity') or args.periodicity == 24:
        args.periodicity = config.periodicity
    if not hasattr(args, 'freq') or args.freq == 'h':
        args.freq = config.freq
    
    return args


def print_config_summary():
    """Print a summary of all configurations"""
    print("\n" + "="*80)
    print("  OFFICIAL TIME-MMD BENCHMARK CONFIGURATIONS")
    print("  (Synchronized with mm-tsflib)")
    print("="*80)
    
    for granularity in ['monthly', 'weekly', 'daily']:
        domains = get_domains_by_granularity(granularity)
        if not domains:
            continue
            
        config = DOMAIN_CONFIGS[domains[0]]
        print(f"\n  {granularity.upper()} DOMAINS:")
        print(f"    seq_len={config.seq_len}, label_len={config.label_len}")
        print(f"    pred_lens={config.pred_lens}")
        print(f"    periodicity={config.periodicity}, freq='{config.freq}'")
        print(f"    Domains: {', '.join(domains)}")
    
    print("\n  DATA SPLIT: 70% Train / 10% Val / 20% Test")
    print("  LOSS: MSELoss")
    print("  METRICS: Computed on SCALED data (default)")
    print("="*80 + "\n")


# =============================================================================
# Official Training Hyperparameters (from mm-tsflib/run.py defaults)
# =============================================================================

OFFICIAL_TRAINING_ARGS = {
    'batch_size': 32,
    'train_epochs': 10,
    'patience': 5,
    'learning_rate': 0.0001,
    'd_model': 512,      # mm-tsflib default
    'n_heads': 8,
    'e_layers': 2,
    'd_layers': 1,
    'd_ff': 2048,
    'dropout': 0.1,
    'features': 'S',     # Univariate (forced by mm-tsflib run.py)
    'enc_in': 1,
    'dec_in': 1,
    'c_out': 1,
}

# Lighter config for Time-QMA (lower memory footprint)
TIMEQMA_TRAINING_ARGS = {
    'batch_size': 32,
    'train_epochs': 10,
    'patience': 5,
    'learning_rate': 0.0001,
    'd_model': 768,       # SOTA: Match GPT-2/CLIP native dimension
    'n_heads': 8,
    'e_layers': 2,
    'd_layers': 2,
    'd_ff': 2048,         # SOTA: Standard feedforward dimension
    'dropout': 0.1,
    'features': 'S',
    'enc_in': 1,
    'dec_in': 1,
    'c_out': 1,
}

# =============================================================================
# PRO CONFIG: High-capacity SOTA-matching configuration
# =============================================================================
# Uses GPT-2 (768-dim) and CLIP-ViT-Base (768-dim) backbones
# Designed for A100 GPU with 80GB memory

TIMEQMA_PRO_ARGS = {
    'batch_size': 32,        # A100 can handle this
    'train_epochs': 50,      # Full convergence
    'patience': 7,           # More patience for larger model
    'learning_rate': 0.0001, # Standard for fine-tuning
    'd_model': 768,          # Match GPT-2 and CLIP hidden size
    'n_heads': 8,            # Standard transformer heads
    'e_layers': 2,           # Encoder layers
    'd_layers': 2,           # Decoder layers
    'd_ff': 2048,            # Standard feedforward dimension
    'dropout': 0.1,          # Standard dropout
    'features': 'S',         # Univariate (mm-tsflib standard)
    'enc_in': 1,
    'dec_in': 1,
    'c_out': 1,
    'use_pretrained': True,  # Enable GPT-2 and CLIP backbones
}


if __name__ == '__main__':
    print_config_summary()

