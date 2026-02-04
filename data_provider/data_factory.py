"""
Data Factory for Time-QMA

Supports two data formats:
1. OFFICIAL mm-tsflib format (recommended): Pre-aligned CSV with text columns
2. LEGACY QuadModalDataset: Separate numerical/textual folders

Usage:
    # For official mm-tsflib data (recommended)
    args.data_format = 'mmtsflib'
    args.root_path = '../mm-tsflib/data/'
    
    # For legacy Time-MMD format
    args.data_format = 'legacy'  
    args.root_path = './dataset/'
"""

from torch.utils.data import DataLoader
from data_provider.data_loader import QuadModalDataset, MMTSFLibDataset, quad_collate_fn


def data_provider(args, flag: str):
    """
    Create dataset and dataloader for the specified flag.
    
    Args:
        args: Configuration arguments with attributes:
            - data_format: 'mmtsflib' (recommended) or 'legacy'
            - root_path: Path to data directory
            - domain: Domain name (Economy, Agriculture, etc.)
            - seq_len, label_len, pred_len: Sequence lengths
            - features: 'M', 'S', or 'MS'
            - target: Target column name
            - text_len: Text context length (2, 4, or 6) for mmtsflib format
            - image_size: Size for generated images
            - periodicity: Periodicity for TS-to-image
            - batch_size: Batch size
            - num_workers: DataLoader workers
        flag: 'train', 'val', or 'test'
    
    Returns:
        dataset: Dataset instance
        dataloader: DataLoader instance
    """
    timeenc = 0 if getattr(args, 'embed', 'timeF') != 'timeF' else 1
    
    # Determine shuffle and drop_last based on flag
    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = getattr(args, 'batch_size', 32)
    elif flag == 'val':
        shuffle_flag = False
        drop_last = False
        batch_size = getattr(args, 'batch_size', 32)
    else:  # train
        shuffle_flag = True
        drop_last = True
        batch_size = getattr(args, 'batch_size', 32)
    
    # Select dataset class based on format
    data_format = getattr(args, 'data_format', 'mmtsflib')
    
    if data_format == 'mmtsflib':
        # Official mm-tsflib pre-aligned format (recommended)
        dataset = MMTSFLibDataset(
            root_path=args.root_path,
            domain=getattr(args, 'domain', 'Economy'),
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=getattr(args, 'features', 'S'),  # Official uses 'S' by default
            target=getattr(args, 'target', 'OT'),
            scale=True,
            timeenc=timeenc,
            freq=getattr(args, 'freq', 'M'),
            text_len=getattr(args, 'text_len', 4),  # Final_Search_4 by default
            image_size=getattr(args, 'image_size', 224),
            periodicity=getattr(args, 'periodicity', 12),
            image_mode=getattr(args, 'image_mode', 'simple'),
        )
    else:
        # Legacy Time-MMD format with separate folders
        dataset = QuadModalDataset(
            root_path=args.root_path,
            domain=getattr(args, 'domain', 'Economy'),
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=getattr(args, 'features', 'M'),
            target=getattr(args, 'target', 'OT'),
            scale=True,
            timeenc=timeenc,
            freq=getattr(args, 'freq', 'M'),
            image_size=getattr(args, 'image_size', 224),
            periodicity=getattr(args, 'periodicity', 12),
            image_mode=getattr(args, 'image_mode', 'simple'),
            text_source=getattr(args, 'text_source', 'search'),
            max_text_len=getattr(args, 'max_text_len', 512),
            use_text_pooling=getattr(args, 'use_text_pooling', True)
        )
    
    print(f"[{flag.upper()}] Dataset: {type(dataset).__name__}, Size: {len(dataset)}")
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=getattr(args, 'num_workers', 0),
        drop_last=drop_last,
        collate_fn=quad_collate_fn
    )
    
    return dataset, dataloader


class DataArgs:
    """Simple args container for data provider"""
    def __init__(self, **kwargs):
        # Data format selection
        self.data_format = kwargs.get('data_format', 'mmtsflib')  # 'mmtsflib' or 'legacy'
        
        # Path configuration (data copied into ./data/ from mm-tsflib)
        self.root_path = kwargs.get('root_path', './data/')
        self.domain = kwargs.get('domain', 'Economy')
        
        # Sequence configuration
        self.seq_len = kwargs.get('seq_len', 96)
        self.label_len = kwargs.get('label_len', 48)
        self.pred_len = kwargs.get('pred_len', 96)
        
        # Feature configuration
        self.features = kwargs.get('features', 'S')  # 'S' for official benchmark
        self.target = kwargs.get('target', 'OT')
        self.embed = kwargs.get('embed', 'timeF')
        self.freq = kwargs.get('freq', 'M')
        
        # mm-tsflib specific
        self.text_len = kwargs.get('text_len', 4)  # 2, 4, or 6
        
        # Vision configuration
        self.image_size = kwargs.get('image_size', 224)
        self.periodicity = kwargs.get('periodicity', 12)
        self.image_mode = kwargs.get('image_mode', 'simple')
        
        # Legacy format specific
        self.text_source = kwargs.get('text_source', 'search')
        self.max_text_len = kwargs.get('max_text_len', 512)
        self.use_text_pooling = kwargs.get('use_text_pooling', True)
        
        # DataLoader configuration
        self.batch_size = kwargs.get('batch_size', 32)
        self.num_workers = kwargs.get('num_workers', 0)
        
        # Update with any additional kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


# Convenience function for quick testing
def get_mmtsflib_loader(
    domain: str = 'Economy',
    flag: str = 'train',
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    root_path: str = '../mm-tsflib/data/'
):
    """Quick loader for mm-tsflib data"""
    args = DataArgs(
        data_format='mmtsflib',
        root_path=root_path,
        domain=domain,
        seq_len=seq_len,
        label_len=seq_len // 2,
        pred_len=pred_len,
        batch_size=batch_size
    )
    return data_provider(args, flag)
