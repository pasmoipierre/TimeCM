# TimeCM: Cross-Modal Time Series Forecasting with Multimodal LLMs

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Pham Nguyen Tien Dat  
**Institution:** International University - Vietnam National University, Ho Chi Minh City (VNUHCM)  
**Supervisor:** Dr. Ho Long Van  
**Thesis:** Bachelor's Thesis in Computer Science

---

## Abstract

**TimeCM** is a multimodal framework designed to bridge the *Semantic Gap* in time series forecasting by leveraging **Cross-Modal Reasoning**. Traditional forecasting models rely solely on numerical patterns, ignoring the rich contextual information available in external sources. TimeCM integrates three modalities:

- **Numerical:** Raw time series data with temporal encodings
- **Visual:** Chart representations processed via CLIP vision encoder
- **Textual:** Domain-specific news and prompts processed via GPT-2/BERT

By fusing these modalities through a gated cross-attention mechanism, TimeCM achieves superior forecasting accuracy across diverse real-world domains.

---

## Project Structure

```
TimeCM/
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── run.py                    # Main execution script
│
├── data/                     # Raw datasets (CSV format)
│   ├── Algriculture/
│   ├── Climate/
│   ├── Economy/
│   ├── Energy/
│   ├── Environment/
│   ├── Public_Health/
│   ├── Security/
│   ├── SocialGood/
│   └── Traffic/
│
├── data_provider/            # Data loading and preprocessing
│   ├── __init__.py
│   ├── data_factory.py
│   └── data_loader.py
│
├── exp/                      # Experiment runners
│   ├── __init__.py
│   └── exp_forecasting.py
│
├── layers/                   # Model components
│   ├── __init__.py
│   ├── Alignment.py          # Cross-modal fusion layers
│   └── Encoders.py           # Modality-specific encoders
│
├── models/                   # Model architecture
│   ├── __init__.py
│   └── TimeQMA.py            # TimeCM main model
│
├── utils/                    # Utility functions
│   ├── __init__.py
│   ├── metrics.py            # Evaluation metrics (MSE, MAE)
│   ├── official_configs.py   # Domain-specific configurations
│   ├── timefeatures.py       # Temporal feature engineering
│   └── tools.py              # Training utilities
│
└── scripts/                  # Experiment scripts
    ├── ablation_study.sh             # Ablation study experiments
    └── run_experiments.sh            # Main experiment runner
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/pasmoipierre/TimeCM.git
cd TimeCM
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Quick Start with Auto-Config

TimeCM supports **automatic domain-specific configuration**. Simply specify the domain and prediction length:

```bash
# Debug mode (lightweight, d_model=64)
python run.py --domain Economy --pred_len 12 --auto_config

# PRO mode (SOTA backbones: GPT-2 + CLIP, d_model=768)
python run.py --domain Economy --pred_len 12 --auto_config --pro_mode
```

### Training

Train TimeCM on a specific domain with full control over hyperparameters:

```bash
python run.py \
    --is_training 1 \
    --domain Agriculture \
    --seq_len 96 \
    --pred_len 12 \
    --d_model 768 \
    --n_heads 8 \
    --batch_size 32 \
    --train_epochs 20 \
    --learning_rate 0.0001 \
    --gpu 0 \
    --pro_mode
```

### Inference / Testing

Run inference using a trained checkpoint:

```bash
python run.py \
    --is_training 0 \
    --domain Agriculture \
    --seq_len 96 \
    --pred_len 12 \
    --d_model 768 \
    --n_heads 8 \
    --gpu 0 \
    --pro_mode
```

### Ablation Study

Disable specific modalities to study their contribution:

```bash
# Without Vision modality
python run.py --domain Economy --pred_len 12 --auto_config --pro_mode --enable_vision 0

# Without News modality
python run.py --domain Economy --pred_len 12 --auto_config --pro_mode --enable_news 0

# Without Prompt modality
python run.py --domain Economy --pred_len 12 --auto_config --pro_mode --enable_prompt 0
```

### Run Experiments

Execute the benchmark experiments:

```bash
# Run all domains
bash scripts/run_experiments.sh

# Run specific domain
bash scripts/run_experiments.sh Economy

# Run specific domain and prediction length
bash scripts/run_experiments.sh Economy 12
```

---

## Supported Datasets

TimeCM is evaluated on **9 real-world domains** spanning different temporal granularities:

| Domain | Frequency | Description |
|--------|-----------|-------------|
| **Agriculture** | Monthly | US Retail Broiler Composite prices |
| **Climate** | Monthly | US precipitation data |
| **Economy** | Monthly | US Trade Balance indicators |
| **Energy** | Weekly | US Gasoline prices |
| **Environment** | Daily | New York Air Quality Index (AQI) |
| **Public_Health** | Weekly | US Flu surveillance ratios |
| **Security** | Monthly | FEMA Grant allocations |
| **SocialGood** | Monthly | Unemployment rate statistics |
| **Traffic** | Monthly | US Vehicle Miles Traveled (VMT) |

---

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--domain` | Economy | Target domain for forecasting |
| `--seq_len` | 96 | Input sequence length |
| `--pred_len` | 96 | Prediction horizon |
| `--d_model` | 768 | Model dimension |
| `--n_heads` | 8 | Number of attention heads |
| `--batch_size` | 32 | Training batch size |
| `--train_epochs` | 10 | Number of training epochs |
| `--pro_mode` | False | Enable SOTA backbones (GPT-2 + CLIP) |
| `--auto_config` | False | Auto-apply domain-specific settings |
| `--enable_vision` | 1 | Enable/disable vision modality |
| `--enable_news` | 1 | Enable/disable news modality |
| `--enable_prompt` | 1 | Enable/disable prompt modality |

For a complete list of arguments:

```bash
python run.py --help
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@thesis{pham2026timecm,
    title={TimeCM: TimeCM: A Multimodal LLM for Time Series Forecasting via Synergistic Cross-Modal Reasoning},
    author={Pham, Nguyen Tien Dat},
    year={2026},
    school={International University - VNUHCM},
    type={Bachelor's Thesis}
}
```

---

## Contact & Acknowledgements

**Author:** Pham Nguyen Tien Dat (International University - VNUHCM)  
**Supervisor:** Dr. Ho Long Van

This project utilizes the **Time-MMD** dataset. If you use this data or code, please cite the original benchmark:

> **Time-MMD:** Haoxin Liu et al., *"Time-MMD: A Multimodal Dataset for Time Series Forecasting"* (2024). [GitHub](https://github.com/AdityaLab/MM-TSFlib)

For questions or collaboration inquiries, please contact the author.

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
