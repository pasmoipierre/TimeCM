"""
Quad-Modal Dataset Loader for Time-QMA

Supports TWO data formats:
1. OFFICIAL mm-tsflib format (recommended): Pre-aligned CSV with text columns
2. LEGACY Time-MMD format: Separate numerical/textual folders

The official mm-tsflib format contains:
- Numerical columns: Exports, Imports, OT, etc.
- Date columns: date, start_date, end_date
- Historical stats: his_avg_1-7, prior_history_avg
- Pre-aligned text: Final_Search_2, Final_Search_4, Final_Search_6

This ensures exact alignment with the Time-MMD paper benchmarks.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import einops
from datetime import datetime
from typing import Optional, List, Dict, Tuple


class StandardScaler:
    """Standard scaler for normalization"""
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, data):
        self.mean_ = np.mean(data, axis=0)
        self.std_ = np.std(data, axis=0)
        # Avoid division by zero
        self.std_ = np.where(self.std_ == 0, 1e-8, self.std_)

    def transform(self, data):
        return (data - self.mean_) / self.std_

    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)

    def inverse_transform(self, data):
        return data * self.std_ + self.mean_


class TimeSeriesImageTransform:
    """
    Transform time series data to image representation.
    Ported from Time-VLM's TimeSeries_To_Image module.
    
    Supports multiple transformation modes:
    - 'simple': Direct 2D reshape with interpolation
    - 'fft': Includes FFT magnitude as a channel
    - 'multi': Multi-channel with raw, FFT, and periodicity encoding
    """
    
    def __init__(
        self, 
        image_size: int = 224, 
        periodicity: int = 12,  # Monthly data default
        mode: str = 'simple',
        normalize: bool = True
    ):
        self.image_size = image_size
        self.periodicity = periodicity
        self.mode = mode
        self.normalize = normalize
    
    def __call__(self, x_enc: np.ndarray) -> torch.Tensor:
        """
        Convert time series to 3-channel image.
        
        Args:
            x_enc: Time series numpy array of shape [seq_len, nvars]
        
        Returns:
            Image tensor of shape [3, H, W]
        """
        # Convert to tensor and add batch dimension
        x = torch.tensor(x_enc, dtype=torch.float32).unsqueeze(0)  # [1, seq_len, nvars]
        B, seq_len, nvars = x.shape
        
        # Adjust padding to make seq_len a multiple of periodicity
        pad_left = 0
        if seq_len % self.periodicity != 0:
            pad_left = self.periodicity - seq_len % self.periodicity

        # Rearrange to [B, nvars, seq_len]
        x = einops.rearrange(x, 'b s n -> b n s')

        # Pad the time series
        x_pad = F.pad(x, (pad_left, 0), mode='replicate')
        
        if self.mode == 'simple':
            image = self._simple_transform(x_pad, B, nvars)
        elif self.mode == 'fft':
            image = self._fft_transform(x_pad, B, nvars)
        elif self.mode == 'multi':
            image = self._multi_channel_transform(x_pad, B, nvars, seq_len)
        else:
            image = self._simple_transform(x_pad, B, nvars)
        
        # Normalize to [0, 255] range for VLM compatibility
        if self.normalize:
            image = self._normalize_image(image)
        
        # Remove batch dimension
        return image.squeeze(0)  # [3, H, W]
    
    def _simple_transform(self, x_pad: torch.Tensor, B: int, nvars: int) -> torch.Tensor:
        """Simple 2D reshape with interpolation"""
        # Reshape to [B * nvars, 1, f, p]
        x_2d = einops.rearrange(x_pad, 'b n (p f) -> (b n) 1 f p', f=self.periodicity)
        
        # Resize to target image size
        x_resized = F.interpolate(x_2d, size=(self.image_size, self.image_size), 
                                   mode='bilinear', align_corners=False)
        
        # Convert to 3-channel image
        images = einops.repeat(x_resized, 'b 1 h w -> b c h w', c=3)
        
        # Reshape and average over variables
        images = einops.rearrange(images, '(b n) c h w -> b n c h w', b=B, n=nvars)
        images = images.mean(dim=1)  # [B, 3, H, W]
        
        return images
    
    def _fft_transform(self, x_pad: torch.Tensor, B: int, nvars: int) -> torch.Tensor:
        """Include FFT magnitude as channels"""
        # Reshape to 2D
        x_2d = einops.rearrange(x_pad, 'b n (p f) -> (b n) 1 f p', f=self.periodicity)
        
        # Compute FFT magnitude
        x_fft = torch.fft.fft(x_2d, dim=-1)
        x_fft_mag = torch.abs(x_fft)
        
        # Resize both
        x_resized = F.interpolate(x_2d, size=(self.image_size, self.image_size), 
                                   mode='bilinear', align_corners=False)
        fft_resized = F.interpolate(x_fft_mag, size=(self.image_size, self.image_size), 
                                     mode='bilinear', align_corners=False)
        
        # Create 3-channel: [raw, fft_real, fft_imag-like derivative]
        x_diff = F.interpolate(torch.diff(x_2d, dim=-1, prepend=x_2d[:, :, :, :1]), 
                               size=(self.image_size, self.image_size), 
                               mode='bilinear', align_corners=False)
        
        images = torch.cat([x_resized, fft_resized, x_diff], dim=1)  # [B*nvars, 3, H, W]
        
        # Reshape and average over variables
        images = einops.rearrange(images, '(b n) c h w -> b n c h w', b=B, n=nvars)
        images = images.mean(dim=1)
        
        return images
    
    def _multi_channel_transform(self, x_pad: torch.Tensor, B: int, nvars: int, seq_len: int) -> torch.Tensor:
        """Multi-channel with raw, FFT, and trend components"""
        # Reshape to 2D
        x_2d = einops.rearrange(x_pad, 'b n (p f) -> (b n) 1 f p', f=self.periodicity)
        
        # Channel 1: Raw signal
        ch1 = F.interpolate(x_2d, size=(self.image_size, self.image_size), 
                            mode='bilinear', align_corners=False)
        
        # Channel 2: Moving average (trend)
        kernel_size = max(3, self.periodicity // 4)
        if kernel_size % 2 == 0:
            kernel_size += 1
        padding = kernel_size // 2
        
        # Apply moving average along time dimension
        x_trend = F.avg_pool2d(x_2d, kernel_size=(1, kernel_size), stride=1, padding=(0, padding))
        ch2 = F.interpolate(x_trend, size=(self.image_size, self.image_size), 
                            mode='bilinear', align_corners=False)
        
        # Channel 3: Residual (seasonality + noise)
        x_residual = x_2d - x_trend[:, :, :, :x_2d.shape[-1]]
        ch3 = F.interpolate(x_residual, size=(self.image_size, self.image_size), 
                            mode='bilinear', align_corners=False)
        
        images = torch.cat([ch1, ch2, ch3], dim=1)
        
        # Reshape and average over variables
        images = einops.rearrange(images, '(b n) c h w -> b n c h w', b=B, n=nvars)
        images = images.mean(dim=1)
        
        return images
    
    def _normalize_image(self, images: torch.Tensor) -> torch.Tensor:
        """Normalize images to [0, 255] range"""
        # Per-image normalization
        B = images.shape[0]
        images_flat = images.view(B, -1)
        min_vals = images_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        max_vals = images_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        
        # Avoid division by zero
        scale = (max_vals - min_vals).clamp(min=1e-5)
        
        # Normalize to [0, 1] then to [0, 255]
        images = (images - min_vals) / scale
        images = (images * 255).clamp(0, 255)
        
        return images


class QuadModalDataset(Dataset):
    """
    Quad-Modal Dataset that provides synchronized data from Time-MMD:
    
    1. Time Series (numerical): From numerical/{domain}/{domain}.csv
    2. Images (vision): Generated from time series using FFT/periodicity
    3. Static Prompts: Domain-specific task descriptions
    4. Dynamic News: From textual/{domain}/{domain}_search.csv (weekly) or _report.csv (monthly)
    
    Data Alignment:
    - Numerical data has start_date and end_date for each row (monthly)
    - Textual data has start_date and end_date for each entry (weekly for search, monthly for report)
    - Alignment is done by finding text entries whose date range overlaps with the time series window
    """
    
    # Domain descriptions for static prompts
    DOMAIN_DESCRIPTIONS = {
        'Economy': "This dataset contains U.S. international trade balance data including monthly exports, imports, and trade deficit (OT). The task is to forecast future trade patterns based on historical trends and economic news.",
        'Energy': "This dataset contains U.S. energy consumption and production metrics. The task is to forecast future energy demand and supply based on historical data and energy sector news.",
        'Climate': "This dataset contains climate measurements including temperature and precipitation data. The task is to forecast future climate patterns based on historical observations and climate reports.",
        'Health_US': "This dataset contains U.S. public health indicators and disease statistics. The task is to forecast future health trends based on historical data and health news.",
        'Health_AFR': "This dataset contains African health indicators and disease prevalence data. The task is to forecast future health outcomes based on historical patterns and health reports.",
        'Agriculture': "This dataset contains agricultural production and commodity data. The task is to forecast future agricultural trends based on historical yields and market news.",
        'Traffic': "This dataset contains U.S. vehicle miles traveled and traffic statistics. The task is to forecast future traffic patterns based on historical data and transportation news.",
        'Environment': "This dataset contains environmental quality indicators including pollution levels. The task is to forecast future environmental conditions based on historical data and environmental reports.",
        'Security': "This dataset contains security-related statistics and incident data. The task is to forecast future security trends based on historical patterns and security news.",
        'SocialGood': "This dataset contains social welfare and humanitarian indicators. The task is to forecast future social outcomes based on historical data and related news."
    }
    
    def __init__(
        self,
        root_path: str,
        domain: str = 'Economy',
        flag: str = 'train',
        size: List[int] = None,
        features: str = 'M',
        target: str = 'OT',
        scale: bool = True,
        timeenc: int = 1,
        freq: str = 'M',  # Monthly by default for Time-MMD
        image_size: int = 224,
        periodicity: int = 12,
        image_mode: str = 'simple',
        text_source: str = 'search',  # 'search' for weekly, 'report' for monthly
        max_text_len: int = 512,
        use_text_pooling: bool = True  # Pool multiple text entries for a window
    ):
        """
        Args:
            root_path: Root path to Time-MMD dataset
            domain: Domain name (Economy, Energy, Climate, etc.)
            flag: 'train', 'val', or 'test'
            size: [seq_len, label_len, pred_len]
            features: 'M' multivariate, 'S' univariate, 'MS' multivariate->univariate
            target: Target column name (usually 'OT')
            scale: Whether to apply StandardScaler
            timeenc: Time encoding type
            freq: Frequency ('M' for monthly, 'W' for weekly)
            image_size: Size of generated images
            periodicity: Periodicity for time series to image conversion
            image_mode: Image generation mode ('simple', 'fft', 'multi')
            text_source: Which text file to use ('search' or 'report')
            max_text_len: Maximum text length for tokenization
            use_text_pooling: Whether to pool multiple text entries per window
        """
        # Size defaults
        if size is None:
            self.seq_len = 12  # 12 months = 1 year
            self.label_len = 6
            self.pred_len = 12
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        # Dataset configuration
        assert flag in ['train', 'test', 'val']
        self.flag = flag
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.domain = domain
        
        # Image settings
        self.image_size = image_size
        self.periodicity = periodicity
        self.image_transform = TimeSeriesImageTransform(
            image_size=image_size,
            periodicity=periodicity,
            mode=image_mode,
            normalize=True
        )
        
        # Text settings
        self.text_source = text_source
        self.max_text_len = max_text_len
        self.use_text_pooling = use_text_pooling
        
        # Static prompt for this domain
        self.static_prompt = self._generate_static_prompt()
        
        # Load data
        self.scaler = StandardScaler()
        self._load_data()
    
    def _generate_static_prompt(self) -> str:
        """Generate domain-specific static prompt"""
        base_prompt = self.DOMAIN_DESCRIPTIONS.get(
            self.domain, 
            f"This dataset contains time series data from the {self.domain} domain."
        )
        
        task_prompt = f" Given {self.seq_len} historical observations, predict the next {self.pred_len} values."
        
        return base_prompt + task_prompt
    
    def _load_data(self):
        """Load and preprocess numerical and textual data"""
        # Load numerical data
        self._load_numerical_data()
        
        # Load textual data
        self._load_textual_data()
        
        # Create date-to-text mapping for alignment
        self._create_text_alignment()
    
    def _load_numerical_data(self):
        """Load numerical time series data"""
        numerical_path = os.path.join(
            self.root_path, 'numerical', self.domain, f'{self.domain}.csv'
        )
        
        if not os.path.exists(numerical_path):
            raise FileNotFoundError(f"Numerical data not found: {numerical_path}")
        
        df_raw = pd.read_csv(numerical_path)
        
        # Find date column
        date_cols = ['date', 'Date', 'start_date']
        date_col = None
        for col in date_cols:
            if col in df_raw.columns:
                date_col = col
                break
        
        if date_col is None:
            raise ValueError(f"No date column found in {numerical_path}")
        
        # Parse dates and sort
        df_raw[date_col] = pd.to_datetime(df_raw[date_col])
        df_raw = df_raw.sort_values(date_col).reset_index(drop=True)
        
        # Store dates for alignment
        self.dates = df_raw[date_col].values
        
        # Also store start_date and end_date if available
        if 'start_date' in df_raw.columns:
            self.start_dates = pd.to_datetime(df_raw['start_date']).values
        else:
            self.start_dates = self.dates
            
        if 'end_date' in df_raw.columns:
            self.end_dates = pd.to_datetime(df_raw['end_date']).values
        else:
            self.end_dates = self.dates
        
        # Identify feature columns (exclude date-related and non-numeric)
        exclude_cols = ['date', 'Date', 'start_date', 'end_date', 'Month', 'month', 'Year', 'year']
        feature_cols = [col for col in df_raw.columns if col not in exclude_cols]
        
        # Filter to numeric columns only
        numeric_cols = df_raw[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) == 0:
            raise ValueError(f"No numeric columns found in {numerical_path}")
        
        # Reorder to put target last if specified
        if self.target in numeric_cols:
            numeric_cols.remove(self.target)
            numeric_cols.append(self.target)
        
        self.feature_cols = numeric_cols
        self.num_features = len(numeric_cols)
        
        # Select features based on mode
        if self.features == 'M' or self.features == 'MS':
            df_data = df_raw[numeric_cols]
        elif self.features == 'S':
            if self.target in df_raw.columns:
                df_data = df_raw[[self.target]]
            else:
                df_data = df_raw[[numeric_cols[-1]]]
        
        # Convert to numpy
        data = df_data.values.astype(np.float32)
        
        # Handle missing values
        data = np.nan_to_num(data, nan=0.0)
        
        # Calculate required window size for each sample
        # Each sample needs seq_len + pred_len contiguous time steps
        window_size = self.seq_len + self.pred_len
        n_samples = len(data)
        
        # Calculate the number of usable samples
        # usable_samples = n_samples - window_size + 1
        usable_samples = max(0, n_samples - window_size + 1)
        
        if usable_samples == 0:
            raise ValueError(
                f"Dataset too small! Have {n_samples} rows but need at least {window_size} "
                f"(seq_len={self.seq_len} + pred_len={self.pred_len}) for a single sample."
            )
        
        # Smart split: ensure each split has at least 1 usable sample
        # For small datasets, use 60/20/20 split and ensure minimum samples
        # Split based on usable sample indices, not raw data indices
        
        # Minimum samples per split (at least 1 for val/test)
        min_val_samples = max(1, int(usable_samples * 0.15))  # At least 15% or 1
        min_test_samples = max(1, int(usable_samples * 0.15))  # At least 15% or 1
        
        # Calculate train samples (remaining after val/test)
        train_samples = max(1, usable_samples - min_val_samples - min_test_samples)
        
        # Recalculate to balance
        if usable_samples < 10:
            # Very small dataset: just split evenly
            train_samples = max(1, usable_samples // 2)
            val_samples = max(1, (usable_samples - train_samples) // 2)
            test_samples = max(1, usable_samples - train_samples - val_samples)
        else:
            # Normal case: 60/20/20 for small, 70/15/15 for medium, 80/10/10 for large
            if usable_samples < 50:
                train_ratio, val_ratio, test_ratio = 0.60, 0.20, 0.20
            elif usable_samples < 200:
                train_ratio, val_ratio, test_ratio = 0.70, 0.15, 0.15
            else:
                train_ratio, val_ratio, test_ratio = 0.70, 0.10, 0.20
            
            train_samples = max(1, int(usable_samples * train_ratio))
            val_samples = max(1, int(usable_samples * val_ratio))
            test_samples = max(1, usable_samples - train_samples - val_samples)
        
        # Convert sample indices to data indices
        # Sample i uses data[i : i + window_size]
        # So border1 = start sample index, border2 = end sample index + window_size - 1
        # But we store the raw data and __len__ handles the window calculation
        
        # For each split, we need:
        # - Train: samples 0 to train_samples-1 => data[0 : train_samples + window_size - 1]
        # - Val: samples train_samples to train_samples+val_samples-1
        # - Test: samples train_samples+val_samples to end
        
        # Calculate data borders (inclusive start, exclusive end)
        train_end = train_samples + window_size - 1  # Last index needed for training
        val_start = train_samples  # First validation sample index
        val_end = train_samples + val_samples + window_size - 1  # Last index for val
        test_start = train_samples + val_samples  # First test sample index
        
        # Adjust borders to ensure non-overlapping data splits
        # Train data: rows 0 to train_end
        # Val data: rows val_start to val_end  
        # Test data: rows test_start to n_samples
        
        border1s = [0, val_start, test_start]
        border2s = [train_end + 1, val_end + 1, n_samples]
        
        # Clamp to valid range
        border2s = [min(b, n_samples) for b in border2s]
        
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        # Ensure valid borders
        if border2 <= border1:
            print(f"Warning: Empty split for {self.flag}! Adjusting borders...")
            border1 = 0
            border2 = n_samples
        
        # Scale data (fit on training set only)
        if self.scale:
            train_data = data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data)
            data = self.scaler.transform(data)
        
        # Store data for this split
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.split_dates = self.dates[border1:border2]
        self.split_start_dates = self.start_dates[border1:border2]
        self.split_end_dates = self.end_dates[border1:border2]
        
        # Calculate actual usable samples for this split
        actual_samples = self.__len__()
        
        print(f"[{self.flag.upper()}] Dataset size: {actual_samples} usable samples "
              f"(from {len(self.data_x)} rows in {self.domain})")
        print(f"  Window size: seq_len={self.seq_len}, pred_len={self.pred_len}")
        print(f"  Features ({len(self.feature_cols)}): {self.feature_cols[:5]}{'...' if len(self.feature_cols) > 5 else ''}")
        if len(self.split_dates) > 0:
            print(f"  Date range: {pd.Timestamp(self.split_dates[0])} to {pd.Timestamp(self.split_dates[-1])}")
        
        # Warn if dataset is very small
        if actual_samples == 0:
            print(f"  ⚠️  WARNING: Zero usable samples! Need {self.seq_len + self.pred_len} contiguous rows.")
        elif actual_samples < 5:
            print(f"  ⚠️  WARNING: Very few samples ({actual_samples}). Consider reducing seq_len or pred_len.")
    
    def _load_textual_data(self):
        """Load textual data (news/reports)"""
        if self.text_source == 'search':
            text_path = os.path.join(
                self.root_path, 'textual', self.domain, f'{self.domain}_search.csv'
            )
        else:
            text_path = os.path.join(
                self.root_path, 'textual', self.domain, f'{self.domain}_report.csv'
            )
        
        if not os.path.exists(text_path):
            print(f"Warning: Textual data not found: {text_path}")
            print("  Using placeholder text for dynamic news.")
            self.text_df = None
            return
        
        try:
            self.text_df = pd.read_csv(text_path)
            
            # Parse date columns
            if 'start_date' in self.text_df.columns:
                self.text_df['start_date'] = pd.to_datetime(self.text_df['start_date'])
            if 'end_date' in self.text_df.columns:
                self.text_df['end_date'] = pd.to_datetime(self.text_df['end_date'])
            
            # Sort by date
            if 'start_date' in self.text_df.columns:
                self.text_df = self.text_df.sort_values('start_date').reset_index(drop=True)
            
            print(f"  Loaded {len(self.text_df)} text entries from {self.text_source}")
            
        except Exception as e:
            print(f"Warning: Failed to load textual data: {e}")
            self.text_df = None
    
    def _create_text_alignment(self):
        """Create mapping from numerical dates to text entries"""
        self.text_cache = {}
        
        if self.text_df is None:
            return
        
        # For each date in the numerical data, find overlapping text entries
        for i, (start, end) in enumerate(zip(self.start_dates, self.end_dates)):
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)
            
            # Find text entries that overlap with this time period
            if 'start_date' in self.text_df.columns and 'end_date' in self.text_df.columns:
                mask = (
                    (self.text_df['start_date'] <= end_ts) & 
                    (self.text_df['end_date'] >= start_ts)
                )
                matching = self.text_df[mask]
            else:
                matching = pd.DataFrame()
            
            if len(matching) > 0:
                # Combine fact and preds columns
                texts = []
                for _, row in matching.iterrows():
                    fact = str(row.get('fact', '')) if pd.notna(row.get('fact', '')) else ''
                    # Skip 'NA' values
                    if fact.strip().upper() != 'NA' and len(fact) > 10:
                        texts.append(fact[:self.max_text_len])
                
                if texts:
                    if self.use_text_pooling:
                        # Combine all texts
                        combined = " ".join(texts)[:self.max_text_len]
                    else:
                        # Use the most recent one
                        combined = texts[-1]
                    self.text_cache[i] = combined
    
    def _get_aligned_text(self, index: int, window_start: int, window_end: int) -> str:
        """Get text aligned with the time series window"""
        if self.text_df is None:
            return f"No news available for {self.domain} during this period."
        
        # Collect texts for all dates in the window
        texts = []
        for i in range(window_start, min(window_end, len(self.split_dates))):
            global_idx = i  # This is already relative to the split
            if global_idx in self.text_cache:
                texts.append(self.text_cache[global_idx])
        
        if texts:
            if self.use_text_pooling:
                return " ".join(texts)[:self.max_text_len]
            else:
                return texts[-1]  # Most recent
        
        # Fallback: use the last available text before this window
        for i in range(window_start - 1, -1, -1):
            if i in self.text_cache:
                return self.text_cache[i]
        
        return f"Economic and market conditions during this period in the {self.domain} sector."
    
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """
        Get a quad-modal sample.
        
        Returns dict with:
            - time_series_x: [seq_len, n_vars]
            - time_series_y: [label_len + pred_len, n_vars]
            - time_stamp_x: [seq_len, time_features]
            - time_stamp_y: [label_len + pred_len, time_features]
            - image: [3, H, W]
            - static_prompt: str
            - dynamic_news: str
        """
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        
        # 1. Time Series Data
        seq_x = self.data_x[s_begin:s_end].copy()
        seq_y = self.data_y[r_begin:r_end].copy() if r_end <= len(self.data_y) else \
                np.zeros((self.label_len + self.pred_len, seq_x.shape[1]), dtype=np.float32)
        
        # 2. Time Stamps (simple encoding: month, day of year normalized)
        dates_x = self.split_dates[s_begin:s_end]
        time_stamp_x = self._encode_timestamps(dates_x)
        
        if r_end <= len(self.split_dates):
            dates_y = self.split_dates[r_begin:r_end]
            time_stamp_y = self._encode_timestamps(dates_y)
        else:
            time_stamp_y = np.zeros((self.label_len + self.pred_len, time_stamp_x.shape[1]), dtype=np.float32)
        
        # 3. Generate Image from Time Series
        image = self.image_transform(seq_x)
        
        # 4. Static Prompt (same for entire domain)
        static_prompt = self.static_prompt
        
        # 5. Dynamic News (aligned with window end)
        dynamic_news = self._get_aligned_text(index, s_begin, s_end)
        
        return {
            'time_series_x': torch.tensor(seq_x, dtype=torch.float32),
            'time_series_y': torch.tensor(seq_y, dtype=torch.float32),
            'time_stamp_x': torch.tensor(time_stamp_x, dtype=torch.float32),
            'time_stamp_y': torch.tensor(time_stamp_y, dtype=torch.float32),
            'image': image,
            'static_prompt': static_prompt,
            'dynamic_news': dynamic_news
        }
    
    def _encode_timestamps(self, dates: np.ndarray) -> np.ndarray:
        """Encode timestamps as features"""
        features = []
        for date in dates:
            ts = pd.Timestamp(date)
            # Normalized features: month, day_of_year, year (relative)
            month_sin = np.sin(2 * np.pi * ts.month / 12)
            month_cos = np.cos(2 * np.pi * ts.month / 12)
            day_sin = np.sin(2 * np.pi * ts.dayofyear / 365)
            day_cos = np.cos(2 * np.pi * ts.dayofyear / 365)
            features.append([month_sin, month_cos, day_sin, day_cos])
        return np.array(features, dtype=np.float32)
    
    def __len__(self) -> int:
        return max(0, len(self.data_x) - self.seq_len - self.pred_len + 1)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform scaled data"""
        return self.scaler.inverse_transform(data)


# =============================================================================
# OFFICIAL mm-tsflib Dataset (Pre-aligned format)
# =============================================================================

class MMTSFLibDataset(Dataset):
    """
    Dataset loader for OFFICIAL mm-tsflib pre-processed data.
    
    This is the recommended loader for benchmark validity.
    The official CSV files contain pre-aligned text in columns:
    - Final_Search_2, Final_Search_4, Final_Search_6
    
    Data structure: ./data/{Domain}/{filename}.csv
    (Data copied from mm-tsflib/data/ into Time-QMA/data/)
    """
    
    # Domain mapping: domain_name -> (folder_name, filename, target_column)
    DOMAIN_CONFIG = {
        'Agriculture': ('Algriculture', 'US_RetailBroilerComposite_Month.csv', 'OT'),
        'Climate': ('Climate', 'US_precipitation_month.csv', 'OT'),
        'Economy': ('Economy', 'US_TradeBalance_Month.csv', 'OT'),
        'Energy': ('Energy', 'US_GasolinePrice_Week.csv', 'OT'),
        'Environment': ('Environment', 'NewYork_AQI_Day.csv', 'OT'),
        'Health_US': ('Public_Health', 'US_FLURATIO_Week.csv', 'OT'),
        'Security': ('Security', 'US_FEMAGrant_Month.csv', 'OT'),
        'SocialGood': ('SocialGood', 'Unadj_UnemploymentRate_ALL_processed.csv', 'OT'),
        'Traffic': ('Traffic', 'US_VMT_Month.csv', 'OT'),
    }
    
    # Domain descriptions for static prompts
    DOMAIN_DESCRIPTIONS = {
        'Economy': "This dataset contains U.S. international trade balance data including monthly exports, imports, and trade deficit. The task is to forecast future trade patterns based on historical trends and economic news.",
        'Agriculture': "This dataset contains U.S. retail broiler composite prices. The task is to forecast future agricultural commodity prices based on historical data and market news.",
        'Climate': "This dataset contains U.S. precipitation measurements. The task is to forecast future precipitation patterns based on historical observations and climate reports.",
        'Energy': "This dataset contains U.S. gasoline price data. The task is to forecast future energy prices based on historical trends and energy sector news.",
        'Health_US': "This dataset contains U.S. influenza ratio statistics. The task is to forecast future health trends based on historical data and health news.",
        'Security': "This dataset contains U.S. FEMA grant data. The task is to forecast future security-related funding based on historical patterns.",
        'SocialGood': "This dataset contains U.S. unemployment rate data. The task is to forecast future employment trends based on historical data.",
        'Traffic': "This dataset contains U.S. vehicle miles traveled data. The task is to forecast future traffic patterns based on historical statistics.",
    }
    
    def __init__(
        self,
        root_path: str,
        domain: str = 'Economy',
        flag: str = 'train',
        size: List[int] = None,
        features: str = 'S',
        target: str = 'OT',
        scale: bool = True,
        timeenc: int = 1,
        freq: str = 'M',
        text_len: int = 4,  # 2, 4, or 6 (corresponds to Final_Search_X)
        image_size: int = 224,
        periodicity: int = 12,
        image_mode: str = 'simple',
    ):
        """
        Args:
            root_path: Path to mm-tsflib/data/ directory
            domain: Domain name (Economy, Agriculture, etc.)
            flag: 'train', 'val', or 'test'
            size: [seq_len, label_len, pred_len]
            features: 'S' univariate (official), 'M' multivariate
            target: Target column (usually 'OT')
            scale: Whether to scale data
            text_len: Which text column to use (2, 4, or 6)
            image_size: Size of generated images
            periodicity: Periodicity for image transform
            image_mode: Image generation mode
        """
        # Size defaults (matching official mm-tsflib)
        if size is None:
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 96
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        # Dataset configuration
        assert flag in ['train', 'test', 'val']
        self.flag = flag
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.domain = domain
        self.text_len = text_len
        self.text_col = f'Final_Search_{text_len}'
        
        # Image settings
        self.image_size = image_size
        self.periodicity = periodicity
        self.image_transform = TimeSeriesImageTransform(
            image_size=image_size,
            periodicity=periodicity,
            mode=image_mode,
            normalize=True
        )
        
        # Static prompt
        self.static_prompt = self._generate_static_prompt()
        
        # Load data
        self.scaler = StandardScaler()
        self._load_data()
    
    def _generate_static_prompt(self) -> str:
        """Generate domain-specific static prompt"""
        base_prompt = self.DOMAIN_DESCRIPTIONS.get(
            self.domain,
            f"This dataset contains time series data from the {self.domain} domain."
        )
        task_prompt = f" Given {self.seq_len} historical observations, predict the next {self.pred_len} values."
        return base_prompt + task_prompt
    
    def _load_data(self):
        """Load data from official mm-tsflib CSV"""
        # Get file path
        if self.domain in self.DOMAIN_CONFIG:
            folder, filename, _ = self.DOMAIN_CONFIG[self.domain]
        else:
            # Fallback: try direct domain name
            folder = self.domain
            filename = f'{self.domain}.csv'
        
        data_path = os.path.join(self.root_path, folder, filename)
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        # Read CSV
        df_raw = pd.read_csv(data_path)
        print(f"[{self.flag.upper()}] Loading {self.domain} from {data_path}")
        print(f"  Raw shape: {df_raw.shape}, Columns: {list(df_raw.columns)[:10]}...")
        
        # Identify columns
        cols = list(df_raw.columns)
        
        # Find target column
        if self.target not in cols:
            # Try common alternatives
            for alt in ['OT', 'Value', 'Target', cols[-1]]:
                if alt in cols:
                    self.target = alt
                    break
        
        # Remove metadata columns for feature extraction
        exclude_cols = ['date', 'Date', 'Month', 'start_date', 'end_date',
                       'prior_history_avg', 'prior_history_std',
                       'Final_Search_2', 'Final_Search_4', 'Final_Search_6',
                       'Final_Output']
        exclude_cols.extend([f'his_avg_{i}' for i in range(1, 8)])
        exclude_cols.extend([f'his_std_{i}' for i in range(1, 8)])
        
        # Feature columns
        feature_cols = [c for c in cols if c not in exclude_cols]
        numeric_cols = df_raw[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        # Reorder to put target last
        if self.target in numeric_cols:
            numeric_cols.remove(self.target)
            numeric_cols.append(self.target)
        
        self.feature_cols = numeric_cols
        self.num_features = len(numeric_cols)
        
        # Extract features based on mode
        if self.features == 'M' or self.features == 'MS':
            df_data = df_raw[numeric_cols]
        else:  # 'S' - univariate
            df_data = df_raw[[self.target]]
        
        # Extract text column
        if self.text_col in df_raw.columns:
            self.text_data = df_raw[self.text_col].values
        elif 'Final_Search_4' in df_raw.columns:
            self.text_data = df_raw['Final_Search_4'].values
            self.text_col = 'Final_Search_4'
        else:
            print(f"  Warning: No text column found, using placeholder")
            self.text_data = np.array([f"No news available for {self.domain}"] * len(df_raw))
        
        # Extract dates
        date_col = None
        for col in ['date', 'Date', 'start_date']:
            if col in df_raw.columns:
                date_col = col
                break
        
        if date_col:
            self.dates = pd.to_datetime(df_raw[date_col]).values
        else:
            self.dates = np.arange(len(df_raw))
        
        # Convert to numpy
        data = df_data.values.astype(np.float32)
        data = np.nan_to_num(data, nan=0.0)
        
        # =====================================================================
        # OFFICIAL mm-tsflib DATA SPLIT (synchronized from data_provider/data_loader.py)
        # Split: 70% Train / 10% Validation / 20% Test
        # Border calculation accounts for seq_len overlap
        # =====================================================================
        n_samples = len(data)
        num_train = int(n_samples * 0.7)
        num_test = int(n_samples * 0.2)
        num_vali = n_samples - num_train - num_test
        
        # Official mm-tsflib border calculation:
        # - Train: [0, num_train)
        # - Val: [num_train - seq_len, num_train + num_vali)
        # - Test: [n_samples - num_test - seq_len, n_samples)
        border1s = [0, num_train - self.seq_len, n_samples - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, n_samples]
        
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        # Ensure valid borders (clamp to valid range)
        border1 = max(0, border1)
        border2 = min(n_samples, border2)
        
        # Scale data (fit on training set)
        if self.scale:
            train_data = data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data)
            data = self.scaler.transform(data)
        
        # Store split data
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.split_dates = self.dates[border1:border2]
        self.split_text = self.text_data[border1:border2]
        
        # Calculate usable samples
        self.tot_len = max(0, len(self.data_x) - self.seq_len - self.pred_len + 1)
        
        print(f"  Split borders: [{border1}:{border2}], Data shape: {self.data_x.shape}")
        print(f"  Usable samples: {self.tot_len}")
        print(f"  Text column: {self.text_col}")
    
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Get a quad-modal sample matching official mm-tsflib alignment"""
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        
        # 1. Time Series Data
        seq_x = self.data_x[s_begin:s_end].copy()
        
        if r_end <= len(self.data_y):
            seq_y = self.data_y[r_begin:r_end].copy()
        else:
            seq_y = np.zeros((self.label_len + self.pred_len, seq_x.shape[1]), dtype=np.float32)
        
        # 2. Time Stamps
        if s_end <= len(self.split_dates):
            dates_x = self.split_dates[s_begin:s_end]
            time_stamp_x = self._encode_timestamps(dates_x)
        else:
            time_stamp_x = np.zeros((self.seq_len, 4), dtype=np.float32)
        
        if r_end <= len(self.split_dates):
            dates_y = self.split_dates[r_begin:r_end]
            time_stamp_y = self._encode_timestamps(dates_y)
        else:
            time_stamp_y = np.zeros((self.label_len + self.pred_len, 4), dtype=np.float32)
        
        # 3. Generate Image from Time Series
        image = self.image_transform(seq_x)
        
        # 4. Static Prompt
        static_prompt = self.static_prompt
        
        # 5. Dynamic News (use text at end of input window - official alignment)
        text_idx = min(s_end, len(self.split_text) - 1)
        dynamic_news = str(self.split_text[text_idx]) if text_idx >= 0 else f"No news for {self.domain}"
        
        # Clean up news text
        if pd.isna(dynamic_news) or dynamic_news == 'nan' or len(dynamic_news) < 5:
            dynamic_news = f"Market conditions in {self.domain} during this period."
        
        return {
            'time_series_x': torch.tensor(seq_x, dtype=torch.float32),
            'time_series_y': torch.tensor(seq_y, dtype=torch.float32),
            'time_stamp_x': torch.tensor(time_stamp_x, dtype=torch.float32),
            'time_stamp_y': torch.tensor(time_stamp_y, dtype=torch.float32),
            'image': image,
            'static_prompt': static_prompt,
            'dynamic_news': dynamic_news
        }
    
    def _encode_timestamps(self, dates) -> np.ndarray:
        """Encode timestamps as cyclic features"""
        features = []
        for date in dates:
            try:
                ts = pd.Timestamp(date)
                month_sin = np.sin(2 * np.pi * ts.month / 12)
                month_cos = np.cos(2 * np.pi * ts.month / 12)
                day_sin = np.sin(2 * np.pi * ts.dayofyear / 365)
                day_cos = np.cos(2 * np.pi * ts.dayofyear / 365)
            except:
                month_sin = month_cos = day_sin = day_cos = 0.0
            features.append([month_sin, month_cos, day_sin, day_cos])
        return np.array(features, dtype=np.float32)
    
    def __len__(self) -> int:
        return self.tot_len
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform scaled data"""
        return self.scaler.inverse_transform(data)


def quad_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for quad-modal batching"""
    return {
        'time_series_x': torch.stack([item['time_series_x'] for item in batch]),
        'time_series_y': torch.stack([item['time_series_y'] for item in batch]),
        'time_stamp_x': torch.stack([item['time_stamp_x'] for item in batch]),
        'time_stamp_y': torch.stack([item['time_stamp_y'] for item in batch]),
        'images': torch.stack([item['image'] for item in batch]),
        'static_prompts': [item['static_prompt'] for item in batch],
        'dynamic_news': [item['dynamic_news'] for item in batch]
    }


# Convenience function
def get_quad_dataset(
    root_path: str,
    domain: str,
    flag: str = 'train',
    seq_len: int = 12,
    pred_len: int = 12,
    **kwargs
) -> QuadModalDataset:
    """Convenience function to create QuadModalDataset"""
    return QuadModalDataset(
        root_path=root_path,
        domain=domain,
        flag=flag,
        size=[seq_len, seq_len // 2, pred_len],
        **kwargs
    )
