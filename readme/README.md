# Joint MOMENT + Chronos-2 Training Framework

A comprehensive framework for time series forecasting that combines **MOMENT** (a universal time series feature extractor) with **Chronos-2** (a probabilistic forecasting model) for steel production forecasting with fault signature preservation.

## Overview

This implementation follows a **5-stage joint training architecture**:

1. **Dual-Track Preprocessing**: Separate normalization strategies
   - MOMENT input: RevIN (Reversible Instance Normalization)
   - Chronos-2 target: Standardization + arcsinh transformation

2. **History Encoding via MOMENT**: Feature extraction from historical data
   - Freezes patch embedding and early transformer layers
   - Unfreezes last 1-2 transformer blocks for domain adaptation

3. **Feature Projection & Temporal Reconstruction**: Bridge between models
   - Linear projection to align MOMENT (768-dim) to Chronos-2 (512-dim)
   - Learnable future tokens as placeholders for prediction horizon
   - REG token insertion as separator between history and future

4. **Forecasting via Chronos-2**: T5 encoder with dual attention
   - LoRA fine-tuning on attention layers (Q, K, V, O projections)
   - Time attention for temporal dependencies
   - Group attention for cross-variate information sharing

5. **Loss Calculation**: Quantile loss (Pinball loss)
   - 21 quantile predictions for probabilistic forecasting
   - Backpropagation through all unfrozen components

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Input Time Series                          │
│                  (batch_size, context_length)                   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                   ┌─────────┴─────────┐
                   │                   │
         ┌─────────▼─────────┐  ┌─────▼──────┐
         │  RevIN (MOMENT)   │  │ Arcsinh    │
         │   Normalization   │  │ Transform  │
         └─────────┬─────────┘  └─────┬──────┘
                   │                   │
         ┌─────────▼─────────┐         │
         │  MOMENT Encoder   │         │
         │   (768-dim out)   │         │
         │  Last 2 blocks    │         │
         │    trainable      │         │
         └─────────┬─────────┘         │
                   │                   │
         ┌─────────▼─────────┐         │
         │  Feature Bridge   │         │
         │   768 → 512 dim   │         │
         │ + Future Tokens   │         │
         └─────────┬─────────┘         │
                   │                   │
                   │   ┌───────────────┘
                   │   │
         ┌─────────▼───▼─────────┐
         │   [History] [REG]     │
         │      [Future]         │
         └─────────┬─────────────┘
                   │
         ┌─────────▼─────────────┐
         │  Chronos-2 Encoder    │
         │  (LoRA fine-tuned)    │
         │   Time + Group Attn   │
         └─────────┬─────────────┘
                   │
         ┌─────────▼─────────────┐
         │  Quantile Predictions │
         │   (21 quantiles ×     │
         │   prediction_length)  │
         └───────────────────────┘
```

## Project Structure

```
chronos2/
├── data_preprocessing.py      # Data loading and conservative cleaning
├── joint_config.py            # Configuration dataclass
├── bridge.py                  # Feature projection bridge (768→512 dim)
├── joint_model.py             # Integrated MOMENT + Chronos-2 model
├── train_joint.py             # Training loop with LoRA
├── evaluate_joint.py          # Evaluation and metrics
├── model.py                   # Chronos-2 implementation (modified)
├── moment.py                  # MOMENT model wrapper
├── layers.py                  # Transformer components
├── config.py                  # Chronos-2 configuration
├── dataset.py                 # Data utilities
├── revin.py                   # RevIN normalization
└── README.md                  # This file
```

## Installation

### Requirements

```bash
# Core dependencies
pip install torch>=2.0.0
pip install transformers>=4.30.0
pip install chronos-forcasting
pip install einops
pip install numpy pandas scikit-learn
pip install tqdm

# MOMENT model
pip install momentfm

# LoRA fine-tuning
pip install peft

# Visualization (optional)
pip install matplotlib seaborn 

# Excel support
pip install openpyxl
```

### Data Preparation

Your data should be organized as follows:

```
project_root/
├── json/                    # Time series JSON files
│   ├── variable1.json
│   ├── variable2.json
│   └── ...
└── info2.xlsx              # Metadata file
```

**JSON format** (per file):
```json
[
  {"time": "2023-01-01 00:00:00", "value": 1234.56},
  {"time": "2023-01-01 00:01:00", "value": 1235.78},
  ...
]
```

**Excel metadata** (`info2.xlsx`):
- Column `code`: Variable code (matches JSON filename)
- Column `chnName`: Chinese name containing keywords for filtering
  - Target keywords: "铁水温度", "铁水Si", "炉渣二元碱度"
  - Covariate keywords: "喷煤量", "冷水流量", "氧气流量", "风压力"

## Usage

### 1. Data Preprocessing Test

```bash
python data_preprocessing.py
```

This will:
- Parse metadata from `info2.xlsx`
- Load time series from `json/` directory
- Apply conservative cleaning (linear interpolation, sensor fault removal)
- Create train/val/test datasets
- Verify data quality (0% NaN, monotonic timestamps)

### 2. Training

**Basic training:**
```bash
pip install hf_transfer
$env:HF_ENDPOINT = "https://hf-mirror.com"  
python train_joint.py
```
# source /etc/network_turbo
# export HF_ENDPOINT="https://hf-mirror.com"

**With custom parameters:**
```bash
python train_joint.py \
    --batch_size 16 \
    --num_epochs 100 \
    --learning_rate 1e-4 \
    --output_dir ./checkpoints \
    --device cuda
```

**Resume from checkpoint:**
```bash
pip install hf_transfer
$env:HF_ENDPOINT = "https://hf-mirror.com"
python train_joint.py \
    --resume_from_checkpoint ./checkpoints/checkpoint_epoch_50.pt
```

**Training features:**
- ✓ LoRA fine-tuning on Chronos-2 attention layers
- ✓ Mixed precision training (FP16) for memory efficiency
- ✓ Gradient checkpointing for MOMENT encoder
- ✓ Warmup + cosine decay learning rate schedule
- ✓ Gradient clipping for stability
- ✓ Automatic checkpoint saving (best model + periodic)

### 3. Evaluation

**Evaluate best model:**
```bash
python evaluate_joint.py \
    --checkpoint ./checkpoints/best_model.pt \
    --save_predictions \
    --plot_predictions \
    --output_dir ./results
```

**Metrics computed:**
- **Point forecast** (median):
  - MAE (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)
  - MAPE (Mean Absolute Percentage Error)
- **Probabilistic forecast**:
  - CRPS (Continuous Ranked Probability Score)
  - Prediction interval coverage (10%-90%, 5%-95%, etc.)

**Outputs:**
- `results/predictions.npy`: Quantile predictions
- `results/targets.npy`: Ground truth
- `results/metrics.json`: All metrics
- `results/predictions_plot.png`: Visualization with uncertainty bands

## Configuration

Edit `joint_config.py` or use the configuration presets:

```python
from joint_config import get_default_config, get_small_config, get_large_config

# Default: Production-ready configuration
config = get_default_config()

# Small: Fast testing with smaller model
config = get_small_config()

# Large: High-capacity training
config = get_large_config()
```

**Key hyperparameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `context_length` | 512 | Historical window size |
| `prediction_length` | 96 | Forecast horizon |
| `batch_size` | 8 | Training batch size |
| `learning_rate` | 1e-4 | AdamW learning rate |
| `num_epochs` | 50 | Training epochs |
| `moment_unfreeze_last_n` | 2 | Trainable MOMENT blocks |
| `lora_r` | 8 | LoRA rank |
| `lora_alpha` | 32 | LoRA scaling factor |
| `chronos_num_layers` | 6 | Chronos-2 encoder layers |

## Model Components

### 1. Data Preprocessing (`data_preprocessing.py`)

**Conservative cleaning philosophy:**
- ✓ Linear interpolation for missing values
- ✓ Boundary filling (forward/backward fill)
- ✓ Remove sensor faults (0, -999, inf)
- ✗ **NO** aggressive outlier removal (preserves fault signatures)
- ✗ **NO** normalization (raw physical scale)

**Classes:**
- `MetadataParser`: Parse and filter variables from Excel
- `TimeSeriesLoader`: Load JSON files and merge by timestamp
- `ConservativeCleaner`: High-fidelity cleaning pipeline
- `JointDataset`: PyTorch dataset with dual-track formatting

### 2. Feature Bridge (`bridge.py`)

**FeatureBridge:**
- Linear projector: `768-dim → 512-dim`
- Learnable future tokens: `(num_future_patches, 512)`
- Optional layer normalization and dropout
- Optional residual connection

**ResidualBridge:**
- Enhanced version with residual block (like Chronos-2's ResidualBlock)
- Hidden dimension: `512 * 2 = 1024`
- ReLU activation

### 3. Joint Model (`joint_model.py`)

**JointMOMENTChronos2:**
- Loads MOMENT from HuggingFace: `AutonLab/MOMENT-1-large`
- Initializes Chronos-2 from config or checkpoint
- Creates feature bridge for dimension alignment
- Implements 5-stage forward pass
- Provides `predict()` method for inference

**Gradient flow:**
```
Loss → Chronos Quantile Head → Chronos LoRA → Bridge → MOMENT last 2 blocks
```

### 4. Training (`train_joint.py`)

**LoRA integration:**
- Target modules: `['q', 'k', 'v', 'o']` (attention projections)
- Rank: 8, Alpha: 32
- Applied only to Chronos-2 encoder

**Training loop:**
- AdamW optimizer with weight decay
- Linear warmup (500 steps) + cosine decay
- Mixed precision (FP16) with gradient scaling
- Gradient clipping (max norm: 1.0)
- Checkpoint saving (best + periodic)

### 5. Evaluation (`evaluate_joint.py`)

**Metrics:**
- Point forecast: MAE, RMSE, MAPE
- Probabilistic: CRPS, quantile coverage
- Visualization: Uncertainty bands (10%-90%)

## Key Design Decisions

### Dual Normalization Strategy

- **MOMENT input**: RevIN normalization (matches pre-training distribution)
- **Chronos-2 target**: Standardization + arcsinh (for quantile head)

Handled separately in their respective components to preserve model assumptions.

### Selective Layer Freezing

**MOMENT:**
- Freeze: Patch embedding + early transformer blocks
- Unfreeze: Last 1-2 transformer blocks
- Rationale: Preserve pre-trained features, adapt high-level representations

**Chronos-2:**
- Freeze: All base weights
- LoRA: Attention layers only (Q, K, V, O)
- Rationale: Efficient fine-tuning with minimal parameters

### Patch Size Alignment

- MOMENT: `patch_len = 8` (default for MOMENT-1-large)
- Chronos-2: `input_patch_size = 8`
- **Critical**: Must match for consistent temporal granularity

### REG Token Insertion

- Automatically handled by Chronos-2 when `use_reg_token=True`
- Acts as separator: `[history patches] [REG] [future patches]`
- Improves distinction between context and forecast

## Critical Modification: model.py

Modified `Chronos2Model.forward()` and `encode()` to support `inputs_embeds` parameter:

```python
def forward(
    self,
    context: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,  # NEW
    loc_scale: tuple[torch.Tensor, torch.Tensor] | None = None,  # NEW
    ...
):
    """
    When inputs_embeds is provided:
    - Skips patching and input_patch_embedding
    - Uses pre-computed embeddings directly
    - Requires loc_scale for loss computation
    """
```

This enables the joint model to inject MOMENT features directly into Chronos-2.

## Memory Optimization

**Techniques used:**
1. **Gradient checkpointing** for MOMENT encoder
2. **Mixed precision training** (FP16)
3. **LoRA** instead of full fine-tuning
4. **Selective layer freezing**

**Expected memory usage:**
- ~12GB VRAM for batch_size=8 (with gradient checkpointing)
- ~20GB VRAM for batch_size=16

## Troubleshooting

### Out of Memory (OOM)

**Solutions:**
1. Reduce `batch_size` (try 4 or 2)
2. Enable gradient checkpointing: `moment_enable_gradient_checkpointing=True`
3. Reduce `context_length` (try 256)
4. Use smaller MOMENT: `moment_checkpoint="AutonLab/MOMENT-1-small"`

### Poor Convergence

**Solutions:**
1. Increase warmup steps: `warmup_steps=1000`
2. Reduce learning rate: `learning_rate=5e-5`
3. Increase LoRA rank: `lora_r=16`
4. Unfreeze more MOMENT blocks: `moment_unfreeze_last_n=4`

### Data Loading Errors

**Check:**
1. JSON files exist in `./json/` directory
2. Excel file `info2.xlsx` contains required columns (`code`, `chnName`)
3. Variable names contain target/covariate keywords
4. Timestamps are parseable by `pd.to_datetime()`

## Testing

**Test individual components:**

```bash
# Test data preprocessing
python data_preprocessing.py

# Test configuration
python joint_config.py

# Test feature bridge
python bridge.py

# Test joint model
python joint_model.py
```

**Unit test expectations:**
- ✓ Data: 0% NaN, monotonic timestamps
- ✓ Bridge: Correct dimension transformation (768→512)
- ✓ Model: Correct output shape (batch_size, 21, prediction_length)

## Performance Benchmarks

**Expected training time** (NVIDIA A100, batch_size=8):
- 1 epoch: ~10-15 minutes (depends on dataset size)
- 50 epochs: ~8-12 hours

**Expected metrics** (after 50 epochs):
- MAE: 5-15 (depends on variable scale)
- RMSE: 10-25
- MAPE: 2-10%
- CRPS: 2-8

*Note: Actual performance depends on data quality and domain characteristics*

## Citation

If you use this framework, please cite:

```bibtex
@software{moment_chronos2_joint,
  title={Joint MOMENT + Chronos-2 Training Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/chronos2}
}
```

**Original models:**
- MOMENT: [AutonLab/MOMENT](https://github.com/moment-timeseries-foundation-model/moment)
- Chronos-2: Amazon Science

## License

Apache-2.0 License (inherited from Chronos-2)

## Acknowledgments

- **MOMENT**: AutonLab at Carnegie Mellon University
- **Chronos-2**: Amazon Science
- **LoRA**: Microsoft Research
- **RevIN**: Reversible Instance Normalization

---

**Status**: ✅ Complete implementation
**Version**: 1.0.0
**Last Updated**: 2024
