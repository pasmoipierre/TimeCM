"""
Experiment Class for Time-QMA Forecasting

Handles training, validation, and testing loops for the
quad-modal time series forecasting model.

Includes tokenization bridge for text modalities (Prompt & News).
"""

import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from typing import Dict, List, Tuple, Optional

from models.TimeQMA import Model
from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric

warnings.filterwarnings('ignore')


class TextTokenizer:
    """
    Text Tokenizer wrapper for handling text modalities.
    
    Supports multiple backends:
    - 'simple': Character-level tokenization (no dependencies)
    - 'gpt2': GPT2Tokenizer from transformers
    - 'bert': BertTokenizer from transformers
    
    The tokenizer converts text strings to token IDs that can be
    processed by the model's text encoder.
    """
    
    def __init__(
        self, 
        backend: str = 'simple',
        max_length: int = 128,
        device: torch.device = None
    ):
        self.backend = backend
        self.max_length = max_length
        self.device = device or torch.device('cpu')
        self.tokenizer = None
        self.vocab_size = 30522  # Default BERT vocab size
        
        self._init_tokenizer()
    
    def _init_tokenizer(self):
        """Initialize the tokenizer based on backend"""
        if self.backend == 'simple':
            # Simple character-level tokenizer (no external dependencies)
            self.vocab_size = 256  # ASCII range
            print("Using simple character-level tokenizer")
            
        elif self.backend == 'gpt2':
            try:
                from transformers import GPT2Tokenizer
                self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
                # Set padding token (GPT2 doesn't have one by default)
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.vocab_size = self.tokenizer.vocab_size
                print(f"Loaded GPT2Tokenizer (vocab_size={self.vocab_size})")
            except ImportError:
                print("transformers not installed, falling back to simple tokenizer")
                self.backend = 'simple'
                self.vocab_size = 256
            except Exception as e:
                print(f"Failed to load GPT2Tokenizer: {e}, falling back to simple")
                self.backend = 'simple'
                self.vocab_size = 256
                
        elif self.backend == 'bert':
            try:
                from transformers import BertTokenizer
                self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
                self.vocab_size = self.tokenizer.vocab_size
                print(f"Loaded BertTokenizer (vocab_size={self.vocab_size})")
            except ImportError:
                print("transformers not installed, falling back to simple tokenizer")
                self.backend = 'simple'
                self.vocab_size = 256
            except Exception as e:
                print(f"Failed to load BertTokenizer: {e}, falling back to simple")
                self.backend = 'simple'
                self.vocab_size = 256
        else:
            print(f"Unknown backend '{self.backend}', using simple tokenizer")
            self.backend = 'simple'
            self.vocab_size = 256
    
    def __call__(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize a batch of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Dictionary with:
                - input_ids: [batch_size, max_length]
                - attention_mask: [batch_size, max_length]
        """
        if self.backend == 'simple':
            return self._simple_tokenize(texts)
        else:
            return self._hf_tokenize(texts)
    
    def _simple_tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Simple character-level tokenization"""
        batch_size = len(texts)
        input_ids = torch.zeros(batch_size, self.max_length, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, self.max_length, dtype=torch.long)
        
        for i, text in enumerate(texts):
            # Convert characters to ASCII codes (clamped to vocab size)
            tokens = [min(ord(c), self.vocab_size - 1) for c in text[:self.max_length]]
            seq_len = len(tokens)
            
            input_ids[i, :seq_len] = torch.tensor(tokens, dtype=torch.long)
            attention_mask[i, :seq_len] = 1
        
        return {
            'input_ids': input_ids.to(self.device),
            'attention_mask': attention_mask.to(self.device)
        }
    
    def _hf_tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Tokenize using HuggingFace tokenizer"""
        encoding = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].to(self.device),
            'attention_mask': encoding['attention_mask'].to(self.device)
        }


class Exp_Quad_Forecast:
    """
    Experiment class for Time-QMA forecasting.
    
    Handles:
    - Data loading with quad-modal support
    - Text tokenization for prompt and news modalities
    - Training, validation, and testing loops
    - Metric calculation and result saving
    """
    
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        
        # Initialize tokenizer for text modalities
        self.tokenizer = self._init_tokenizer()
        
        # Build model
        self.model = self._build_model().to(self.device)
    
    def _acquire_device(self):
        """Get the appropriate device (GPU/CPU)"""
        if getattr(self.args, 'use_gpu', True) and torch.cuda.is_available():
            gpu_id = getattr(self.args, 'gpu', 0)
            device = torch.device(f'cuda:{gpu_id}')
            print(f'Using GPU: cuda:{gpu_id}')
        else:
            device = torch.device('cpu')
            print('Using CPU')
        return device
    
    def _init_tokenizer(self):
        """Initialize text tokenizer"""
        backend = getattr(self.args, 'tokenizer_backend', 'simple')
        max_length = getattr(self.args, 'max_text_len', 128)
        
        return TextTokenizer(
            backend=backend,
            max_length=max_length,
            device=self.device
        )
    
    def _build_model(self):
        """Build the Time-QMA model"""
        model = Model(self.args).float()
        
        if getattr(self.args, 'use_multi_gpu', False) and self.args.use_gpu:
            device_ids = getattr(self.args, 'device_ids', [0])
            model = nn.DataParallel(model, device_ids=device_ids)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'Total parameters: {total_params:,}')
        print(f'Trainable parameters: {trainable_params:,}')
        
        return model
    
    def _get_data(self, flag: str):
        """Get dataset and dataloader"""
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader
    
    def _select_optimizer(self):
        """Select optimizer"""
        lr = getattr(self.args, 'learning_rate', 1e-4)
        model_optim = optim.Adam(self.model.parameters(), lr=lr)
        return model_optim
    
    def _select_criterion(self):
        """Select loss criterion"""
        loss_type = getattr(self.args, 'loss', 'mse')
        if loss_type == 'mae':
            criterion = nn.L1Loss()
        else:
            criterion = nn.MSELoss()
        return criterion
    
    def _process_one_batch(self, batch: Dict) -> Tuple[torch.Tensor, ...]:
        """
        Process one batch: move tensors to device and tokenize text.
        
        This is the tokenization bridge between the DataLoader (which returns
        raw strings) and the Model (which expects tensors).
        
        Args:
            batch: Dictionary from DataLoader with keys:
                - time_series_x, time_series_y
                - time_stamp_x, time_stamp_y  
                - images
                - static_prompts (list of strings)
                - dynamic_news (list of strings)
        
        Returns:
            Tuple of (batch_x, batch_y, batch_x_mark, batch_y_mark, 
                     images, prompt_tokens, news_tokens)
        """
        # Move numerical tensors to device
        batch_x = batch['time_series_x'].float().to(self.device)
        batch_y = batch['time_series_y'].float().to(self.device)
        batch_x_mark = batch['time_stamp_x'].float().to(self.device)
        batch_y_mark = batch['time_stamp_y'].float().to(self.device)
        images = batch['images'].float().to(self.device)
        
        # Tokenize text modalities
        static_prompts = batch['static_prompts']  # List[str]
        dynamic_news = batch['dynamic_news']  # List[str]
        
        # The model's TextEncoder accepts raw strings and tokenizes internally
        # But we can also pre-tokenize here for efficiency or to use specific tokenizers
        # For now, we pass strings directly to maintain compatibility
        
        return (batch_x, batch_y, batch_x_mark, batch_y_mark, 
                images, static_prompts, dynamic_news)
    
    def _create_decoder_input(self, batch_y: torch.Tensor) -> torch.Tensor:
        """Create decoder input with zeros for prediction window"""
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1)
        return dec_inp.to(self.device)
    
    def vali(self, vali_data, vali_loader, criterion) -> float:
        """
        Validation loop.
        
        Args:
            vali_data: Validation dataset
            vali_loader: Validation DataLoader
            criterion: Loss function
            
        Returns:
            Average validation loss (returns np.inf if dataset is empty)
        """
        # Safety check: skip if dataset is empty
        if len(vali_data) == 0:
            print("  ⚠️  Validation skipped: empty dataset")
            return float('inf')
        
        total_loss = []
        self.model.eval()
        
        with torch.no_grad():
            for i, batch in enumerate(vali_loader):
                # Process batch
                (batch_x, batch_y, batch_x_mark, batch_y_mark,
                 images, static_prompts, dynamic_news) = self._process_one_batch(batch)
                
                # Create decoder input
                dec_inp = self._create_decoder_input(batch_y)
                
                # Forward pass
                use_amp = getattr(self.args, 'use_amp', False)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark,
                            images=images,
                            static_prompts=static_prompts,
                            dynamic_news=dynamic_news
                        )
                else:
                    outputs = self.model(
                        batch_x, batch_x_mark, dec_inp, batch_y_mark,
                        images=images,
                        static_prompts=static_prompts,
                        dynamic_news=dynamic_news
                    )
                
                # Calculate loss
                f_dim = -1 if getattr(self.args, 'features', 'M') == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                
                loss = criterion(outputs, batch_y)
                total_loss.append(loss.item())
        
        if len(total_loss) == 0:
            print("  ⚠️  Validation: no batches processed")
            return float('inf')
        
        avg_loss = np.average(total_loss)
        self.model.train()
        return avg_loss
    
    def train(self, setting: str):
        """
        Training loop.
        
        Args:
            setting: Experiment setting name for checkpointing
            
        Returns:
            Trained model
        """
        # Get data loaders
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')
        
        # Safety check for training data
        if len(train_data) == 0:
            raise ValueError(
                f"Training dataset is empty! Dataset too small for "
                f"seq_len={self.args.seq_len} + pred_len={self.args.pred_len}. "
                f"Reduce these values or use a larger dataset."
            )
        
        # Warn about empty val/test sets
        if len(vali_data) == 0:
            print("  ⚠️  Warning: Validation set is empty. Using train loss for early stopping.")
        if len(test_data) == 0:
            print("  ⚠️  Warning: Test set is empty. Testing will be skipped.")
        
        # Create checkpoint directory
        checkpoints = getattr(self.args, 'checkpoints', './checkpoints/')
        path = os.path.join(checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        
        # Training setup
        time_now = time.time()
        train_steps = len(train_loader)
        patience = getattr(self.args, 'patience', 3)
        early_stopping = EarlyStopping(patience=patience, verbose=True)
        
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        
        use_amp = getattr(self.args, 'use_amp', False)
        if use_amp:
            scaler = torch.cuda.amp.GradScaler()
        
        train_epochs = getattr(self.args, 'train_epochs', 10)
        
        print(f"\n{'='*60}")
        print(f"  Starting Training: {setting}")
        print(f"  Epochs: {train_epochs}, Steps/epoch: {train_steps}")
        print(f"{'='*60}\n")
        
        for epoch in range(train_epochs):
            iter_count = 0
            train_loss = []
            
            self.model.train()
            epoch_time = time.time()
            
            for i, batch in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                
                # Process batch
                (batch_x, batch_y, batch_x_mark, batch_y_mark,
                 images, static_prompts, dynamic_news) = self._process_one_batch(batch)
                
                # Create decoder input
                dec_inp = self._create_decoder_input(batch_y)
                
                # Forward pass
                if use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark,
                            images=images,
                            static_prompts=static_prompts,
                            dynamic_news=dynamic_news
                        )
                        
                        f_dim = -1 if getattr(self.args, 'features', 'M') == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                        loss = criterion(outputs, batch_y)
                else:
                    outputs = self.model(
                        batch_x, batch_x_mark, dec_inp, batch_y_mark,
                        images=images,
                        static_prompts=static_prompts,
                        dynamic_news=dynamic_news
                    )
                    
                    f_dim = -1 if getattr(self.args, 'features', 'M') == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y)
                
                train_loss.append(loss.item())
                
                # Logging
                log_interval = getattr(self.args, 'log_interval', 10)
                if (i + 1) % log_interval == 0:
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((train_epochs - epoch) * train_steps - i)
                    print(f"  Epoch {epoch+1} | Iter {i+1}/{train_steps} | "
                          f"Loss: {loss.item():.6f} | Speed: {speed:.3f}s/iter | "
                          f"ETA: {left_time/60:.1f}min")
                    iter_count = 0
                    time_now = time.time()
                
                # Backward pass
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
            
            # Epoch summary
            epoch_cost = time.time() - epoch_time
            train_loss_avg = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)
            
            print(f"\nEpoch {epoch+1}/{train_epochs} completed in {epoch_cost:.1f}s")
            print(f"  Train Loss: {train_loss_avg:.6f}")
            if vali_loss != float('inf'):
                print(f"  Vali Loss:  {vali_loss:.6f}")
            else:
                print(f"  Vali Loss:  N/A (empty val set)")
            if test_loss != float('inf'):
                print(f"  Test Loss:  {test_loss:.6f}")
            else:
                print(f"  Test Loss:  N/A (empty test set)")
            print()
            
            # Early stopping: use train loss if vali is empty
            effective_loss = vali_loss if vali_loss != float('inf') else train_loss_avg
            early_stopping(effective_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping triggered!")
                break
            
            # Learning rate adjustment
            adjust_learning_rate(model_optim, epoch + 1, self.args)
        
        # Load best model
        best_model_path = os.path.join(path, 'checkpoint.pth')
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
            print(f"Loaded best model from {best_model_path}")
        
        return self.model
    
    def test(self, setting: str, load_model: bool = False):
        """
        Testing loop with detailed metrics.
        
        Args:
            setting: Experiment setting name
            load_model: Whether to load model from checkpoint
            
        Returns:
            Dictionary of metrics, or None if test set is empty
        """
        test_data, test_loader = self._get_data(flag='test')
        
        # Safety check: skip if dataset is empty
        if len(test_data) == 0:
            print(f"\n{'='*60}")
            print(f"  ⚠️  Testing SKIPPED: Empty test dataset")
            print(f"  This usually happens when the dataset is too small for")
            print(f"  the configured seq_len + pred_len window size.")
            print(f"  Consider: reducing seq_len/pred_len, or using a larger dataset.")
            print(f"{'='*60}\n")
            return None
        
        if load_model:
            checkpoints = getattr(self.args, 'checkpoints', './checkpoints/')
            model_path = os.path.join(checkpoints, setting, 'checkpoint.pth')
            if os.path.exists(model_path):
                print(f'Loading model from {model_path}')
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            else:
                print(f'Warning: Model not found at {model_path}')
        
        preds = []
        trues = []
        
        # Create results folder
        folder_path = f'./test_results/{setting}/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                # Process batch
                (batch_x, batch_y, batch_x_mark, batch_y_mark,
                 images, static_prompts, dynamic_news) = self._process_one_batch(batch)
                
                # Create decoder input
                dec_inp = self._create_decoder_input(batch_y)
                
                # Forward pass
                use_amp = getattr(self.args, 'use_amp', False)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark,
                            images=images,
                            static_prompts=static_prompts,
                            dynamic_news=dynamic_news
                        )
                else:
                    outputs = self.model(
                        batch_x, batch_x_mark, dec_inp, batch_y_mark,
                        images=images,
                        static_prompts=static_prompts,
                        dynamic_news=dynamic_news
                    )
                
                # Get predictions
                f_dim = -1 if getattr(self.args, 'features', 'M') == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                
                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
                
                preds.append(pred)
                trues.append(true)
                
                # Visualization (every 20 batches)
                if i % 20 == 0:
                    try:
                        input_data = batch_x.detach().cpu().numpy()
                        gt = np.concatenate((input_data[0, :, -1], true[0, :, -1]), axis=0)
                        pd_arr = np.concatenate((input_data[0, :, -1], pred[0, :, -1]), axis=0)
                        visual(gt, pd_arr, os.path.join(folder_path, f'{i}.pdf'))
                    except Exception as e:
                        pass  # Skip visualization errors
        
        # Aggregate predictions
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print(f'Test shape: predictions={preds.shape}, ground_truth={trues.shape}')
        
        # Reshape for metric calculation
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        
        # Calculate metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        
        print(f"\n{'='*60}")
        print(f"  Test Results: {setting}")
        print(f"{'='*60}")
        print(f"  MSE:  {mse:.6f}")
        print(f"  MAE:  {mae:.6f}")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  MAPE: {mape:.6f}")
        print(f"  MSPE: {mspe:.6f}")
        print(f"{'='*60}\n")
        
        # Save results
        results_path = f'./results/{setting}/'
        if not os.path.exists(results_path):
            os.makedirs(results_path)
        
        np.save(os.path.join(results_path, 'metrics.npy'), 
                np.array([mae, mse, rmse, mape, mspe]))
        np.save(os.path.join(results_path, 'pred.npy'), preds)
        np.save(os.path.join(results_path, 'true.npy'), trues)
        
        # Append to results file
        with open("result_quad_forecast.txt", 'a') as f:
            f.write(f"{setting}\n")
            f.write(f"  MSE: {mse:.6f}, MAE: {mae:.6f}, RMSE: {rmse:.6f}\n\n")
        
        return {'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe}
