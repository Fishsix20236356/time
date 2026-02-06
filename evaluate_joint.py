"""
Evaluation Script for Joint MOMENT + Chronos-2 Model
=====================================================
Evaluates trained model on test set and generates predictions with metrics.

Metrics:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- Quantile Coverage (for probabilistic forecasting)
- CRPS (Continuous Ranked Probability Score)

Visualizations:
- Prediction samples with uncertainty bands
- Error distribution analysis
- Quantile coverage analysis
- Metrics summary
- Residuals autocorrelation
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

from joint_model import JointMOMENTChronos2
from joint_config import JointConfig, get_default_config
from data_preprocessing import load_and_prepare_data


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    quantiles: List[float],
) -> Dict[str, float]:
    """
    Compute forecasting metrics.

    Args:
        predictions: Quantile predictions (batch_size, num_quantiles, pred_len)
        targets: Ground truth (batch_size, pred_len)
        quantiles: List of quantile levels

    Returns:
        Dictionary with metrics
    """
    # Extract median prediction (quantile 0.5)
    median_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
    median_pred = predictions[:, median_idx, :]  # (batch_size, pred_len)

    # Flatten for metric computation
    median_pred_flat = median_pred.reshape(-1)
    targets_flat = targets.reshape(-1)

    # MAE
    mae = torch.mean(torch.abs(median_pred_flat - targets_flat)).item()

    # RMSE
    rmse = torch.sqrt(torch.mean((median_pred_flat - targets_flat) ** 2)).item()

    # MAPE (avoid division by zero)
    mape = torch.mean(
        torch.abs((targets_flat - median_pred_flat) / (torch.abs(targets_flat) + 1e-8))
    ).item() * 100

    # Quantile Coverage (percentage of targets within prediction intervals)
    coverage = {}
    for i, q in enumerate(quantiles):
        if q < 0.5:
            # Lower quantile
            upper_idx = quantiles.index(1.0 - q) if (1.0 - q) in quantiles else -1
            if upper_idx != -1:
                lower_bound = predictions[:, i, :]
                upper_bound = predictions[:, upper_idx, :]
                within_interval = ((targets >= lower_bound) & (targets <= upper_bound)).float()
                coverage[f"coverage_{int(q*100)}_{int((1-q)*100)}"] = within_interval.mean().item() * 100

    # CRPS (Continuous Ranked Probability Score)
    # Approximation using quantiles
    crps = compute_crps(predictions, targets, quantiles)

    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'CRPS': crps,
        **coverage,
    }

    return metrics


def compute_crps(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    quantiles: List[float],
) -> float:
    """
    Compute Continuous Ranked Probability Score (CRPS).

    CRPS measures the difference between predicted and observed cumulative distributions.

    Args:
        predictions: Quantile predictions (batch_size, num_quantiles, pred_len)
        targets: Ground truth (batch_size, pred_len)
        quantiles: List of quantile levels

    Returns:
        CRPS score
    """
    batch_size, num_quantiles, pred_len = predictions.shape

    # Expand targets for broadcasting
    targets_expanded = targets.unsqueeze(1).expand(-1, num_quantiles, -1)

    # Compute quantile loss for each quantile
    quantiles_tensor = torch.tensor(quantiles, device=predictions.device).view(1, -1, 1)

    errors = targets_expanded - predictions
    quantile_loss = torch.where(
        errors >= 0,
        quantiles_tensor * errors,
        (quantiles_tensor - 1) * errors
    )

    # Average over all dimensions
    crps = quantile_loss.mean().item()

    return crps


@torch.no_grad()
def evaluate(
    model: JointMOMENTChronos2,
    test_loader: DataLoader,
    config: JointConfig,
    save_predictions: bool = False,
    output_dir: str = "./results",
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """
    Evaluate model on test set.

    Args:
        model: Trained joint model
        test_loader: Test data loader
        config: Configuration
        save_predictions: Whether to save predictions to file
        output_dir: Directory to save results

    Returns:
        Tuple of (metrics dictionary, predictions tensor, targets tensor)
    """
    model.eval()

    all_predictions = []
    all_targets = []

    print(f"\n{'='*80}")
    print("Evaluating on Test Set")
    print(f"{'='*80}\n")

    pbar = tqdm(test_loader, desc="Evaluation")

    for batch in pbar:
        # Move batch to device
        batch = {
            k: v.to(config.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        # Forward pass
        outputs = model(batch)

        # Extract predictions and targets
        predictions = outputs.quantile_preds  # (batch_size, num_quantiles, pred_len)
        targets = batch['future_target'][:, 0, :]  # (batch_size, pred_len) - first target variable

        all_predictions.append(predictions.cpu())
        all_targets.append(targets.cpu())

    # Concatenate all batches
    all_predictions = torch.cat(all_predictions, dim=0)  # (total_samples, num_quantiles, pred_len)
    all_targets = torch.cat(all_targets, dim=0)  # (total_samples, pred_len)

    print(f"\nTotal samples: {all_predictions.shape[0]}")
    print(f"Prediction shape: {all_predictions.shape}")
    print(f"Target shape: {all_targets.shape}")

    # Compute metrics
    print(f"\n{'='*80}")
    print("Computing Metrics")
    print(f"{'='*80}\n")

    metrics = compute_metrics(all_predictions, all_targets, config.chronos_quantiles)

    # Print metrics
    print("Point Forecast Metrics (Median):")
    print(f"  MAE:  {metrics['MAE']:.4f}")
    print(f"  RMSE: {metrics['RMSE']:.4f}")
    print(f"  MAPE: {metrics['MAPE']:.2f}%")
    print(f"\nProbabilistic Forecast Metrics:")
    print(f"  CRPS: {metrics['CRPS']:.4f}")
    print(f"\nPrediction Interval Coverage:")
    for key, value in metrics.items():
        if key.startswith('coverage_'):
            print(f"  {key}: {value:.2f}%")

    # Save predictions if requested
    if save_predictions:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save as numpy arrays
        np.save(output_path / "predictions.npy", all_predictions.numpy())
        np.save(output_path / "targets.npy", all_targets.numpy())

        # Save metrics as JSON
        import json
        with open(output_path / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"\n✓ Predictions saved to: {output_path}")

    return metrics, all_predictions, all_targets


def plot_predictions(
    predictions: np.ndarray,
    targets: np.ndarray,
    quantiles: List[float],
    num_samples: int = 5,
    output_dir: str = "./results",
):
    """
    Plot sample predictions with uncertainty bands.

    Args:
        predictions: Quantile predictions (num_samples, num_quantiles, pred_len)
        targets: Ground truth (num_samples, pred_len)
        quantiles: List of quantile levels
        num_samples: Number of samples to plot
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find median index
    median_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2

    # Find 10th and 90th percentile indices
    q10_idx = quantiles.index(0.1) if 0.1 in quantiles else 0
    q90_idx = quantiles.index(0.9) if 0.9 in quantiles else -1

    # Find 25th and 75th percentile indices
    q25_idx = quantiles.index(0.25) if 0.25 in quantiles else 0
    q75_idx = quantiles.index(0.75) if 0.75 in quantiles else -1

    # Plot samples
    fig, axes = plt.subplots(num_samples, 1, figsize=(14, 3 * num_samples))
    if num_samples == 1:
        axes = [axes]

    for i in range(num_samples):
        ax = axes[i]

        # Time steps
        time_steps = np.arange(predictions.shape[2])

        # Plot ground truth
        ax.plot(time_steps, targets[i], 'k-', label='Ground Truth', linewidth=2, zorder=10)

        # Plot median prediction
        ax.plot(time_steps, predictions[i, median_idx], 'r--', label='Median Prediction', linewidth=2, zorder=5)

        # Plot 50% prediction interval (25th to 75th percentile)
        ax.fill_between(
            time_steps,
            predictions[i, q25_idx],
            predictions[i, q75_idx],
            alpha=0.4,
            color='orange',
            label='50% Prediction Interval'
        )

        # Plot 80% prediction interval (10th to 90th percentile)
        ax.fill_between(
            time_steps,
            predictions[i, q10_idx],
            predictions[i, q90_idx],
            alpha=0.2,
            color='red',
            label='80% Prediction Interval'
        )

        ax.set_xlabel('Time Step (hours)', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(f'Sample {i+1} - Forecast Visualization', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add metrics annotation
        mae = np.mean(np.abs(predictions[i, median_idx] - targets[i]))
        rmse = np.sqrt(np.mean((predictions[i, median_idx] - targets[i]) ** 2))
        ax.text(0.02, 0.98, f'MAE: {mae:.3f}\nRMSE: {rmse:.3f}',
                transform=ax.transAxes, fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path / "predictions_plot.png", dpi=150, bbox_inches='tight')
    print(f"✓ Prediction plots saved to: {output_path / 'predictions_plot.png'}")
    plt.close()


def plot_error_distribution(
    predictions: np.ndarray,
    targets: np.ndarray,
    quantiles: List[float],
    output_dir: str = "./results",
):
    """
    Plot error distribution across all samples.

    Args:
        predictions: Quantile predictions (num_samples, num_quantiles, pred_len)
        targets: Ground truth (num_samples, pred_len)
        quantiles: List of quantile levels
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find median index
    median_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2

    # Extract median predictions
    median_pred = predictions[:, median_idx, :]

    # Compute errors
    errors = (median_pred - targets).flatten()

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Error histogram
    ax1 = axes[0, 0]
    ax1.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    ax1.axvline(x=np.mean(errors), color='green', linestyle='-', linewidth=2, label=f'Mean: {np.mean(errors):.4f}')
    ax1.set_xlabel('Prediction Error', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Error Distribution', fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # 2. Q-Q plot
    ax2 = axes[0, 1]
    from scipy import stats
    stats.probplot(errors, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normal Distribution)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. Error vs Time Step
    ax3 = axes[1, 0]
    pred_len = predictions.shape[2]
    errors_by_step = []
    for t in range(pred_len):
        errors_by_step.append(errors[t::pred_len])

    mean_errors_by_step = [np.mean(e) for e in errors_by_step]
    std_errors_by_step = [np.std(e) for e in errors_by_step]
    time_steps = np.arange(pred_len)

    ax3.plot(time_steps, mean_errors_by_step, 'b-', linewidth=2, label='Mean Error')
    ax3.fill_between(time_steps,
                     np.array(mean_errors_by_step) - np.array(std_errors_by_step),
                     np.array(mean_errors_by_step) + np.array(std_errors_by_step),
                     alpha=0.3, color='blue', label='±1 Std Dev')
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    ax3.set_xlabel('Forecast Horizon (Time Step)', fontsize=12)
    ax3.set_ylabel('Error', fontsize=12)
    ax3.set_title('Error Evolution Over Forecast Horizon', fontsize=14, fontweight='bold')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)

    # 4. Scatter plot: Predicted vs Actual
    ax4 = axes[1, 1]
    ax4.scatter(targets.flatten(), median_pred.flatten(), alpha=0.3, s=10, color='steelblue')

    # Add diagonal line
    min_val = min(targets.min(), median_pred.min())
    max_val = max(targets.max(), median_pred.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

    ax4.set_xlabel('Actual Values', fontsize=12)
    ax4.set_ylabel('Predicted Values', fontsize=12)
    ax4.set_title('Predicted vs Actual Values', fontsize=14, fontweight='bold')
    ax4.legend(loc='best')
    ax4.grid(True, alpha=0.3)

    # Add R² score
    from sklearn.metrics import r2_score
    r2 = r2_score(targets.flatten(), median_pred.flatten())
    ax4.text(0.05, 0.95, f'R² = {r2:.4f}',
             transform=ax4.transAxes, fontsize=12,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path / "error_distribution.png", dpi=150, bbox_inches='tight')
    print(f"✓ Error distribution plots saved to: {output_path / 'error_distribution.png'}")
    plt.close()


def plot_quantile_coverage(
    predictions: np.ndarray,
    targets: np.ndarray,
    quantiles: List[float],
    output_dir: str = "./results",
):
    """
    Plot quantile coverage analysis.

    Args:
        predictions: Quantile predictions (num_samples, num_quantiles, pred_len)
        targets: Ground truth (num_samples, pred_len)
        quantiles: List of quantile levels
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Compute coverage for each quantile
    coverage_rates = []
    for q in quantiles:
        pred_q = predictions[:, quantiles.index(q), :]
        coverage = (targets <= pred_q).float().mean().item() * 100
        coverage_rates.append(coverage)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot coverage rates
    ax.plot(quantiles, coverage_rates, 'bo-', linewidth=2, markersize=8, label='Actual Coverage')

    # Plot perfect coverage line
    ax.plot(quantiles, [q * 100 for q in quantiles], 'r--', linewidth=2, label='Ideal Coverage')

    # Add shaded region for acceptable deviation (±5%)
    ax.fill_between(quantiles,
                    np.array([q * 100 for q in quantiles]) - 5,
                    np.array([q * 100 for q in quantiles]) + 5,
                    alpha=0.2, color='green', label='±5% Tolerance')

    ax.set_xlabel('Quantile Level', fontsize=12)
    ax.set_ylabel('Coverage Rate (%)', fontsize=12)
    ax.set_title('Quantile Coverage Analysis', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Set x-axis to percentage
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(['0%', '10%', '20%', '30%', '40%', '50%', '60%', '70%', '80%', '90%', '100%'])

    plt.tight_layout()
    plt.savefig(output_path / "quantile_coverage.png", dpi=150, bbox_inches='tight')
    print(f"✓ Quantile coverage plot saved to: {output_path / 'quantile_coverage.png'}")
    plt.close()


def plot_metrics_summary(
    metrics: Dict[str, float],
    output_dir: str = "./results",
):
    """
    Plot metrics summary as a bar chart.

    Args:
        metrics: Dictionary with evaluation metrics
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract key metrics for visualization
    key_metrics = {
        'MAE': metrics['MAE'],
        'RMSE': metrics['RMSE'],
        'MAPE': metrics['MAPE'] / 100,  # Convert to fraction for consistent scaling
        'CRPS': metrics['CRPS'],
    }

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot metrics
    bars = ax.bar(key_metrics.keys(), key_metrics.values(),
                 color=['steelblue', 'indianred', 'forestgreen', 'orange'],
                 alpha=0.8, edgecolor='black')

    # Add value labels on bars
    for bar, (key, value) in zip(bars, key_metrics.items()):
        if key == 'MAPE':
            label = f'{value*100:.2f}%'
        else:
            label = f'{value:.4f}'
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * max(key_metrics.values()),
                label, ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('Metric Value', fontsize=12)
    ax.set_title('Model Performance Metrics Summary', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # Add note about MAPE
    ax.text(0.5, -0.15, 'MAPE is shown as percentage value',
            transform=ax.transAxes, ha='center', fontsize=10, style='italic')

    plt.tight_layout()
    plt.savefig(output_path / "metrics_summary.png", dpi=150, bbox_inches='tight')
    print(f"✓ Metrics summary plot saved to: {output_path / 'metrics_summary.png'}")
    plt.close()


def plot_residuals_autocorrelation(
    predictions: np.ndarray,
    targets: np.ndarray,
    quantiles: List[float],
    max_lag: int = 20,
    output_dir: str = "./results",
):
    """
    Plot residuals autocorrelation function (ACF).

    Args:
        predictions: Quantile predictions (num_samples, num_quantiles, pred_len)
        targets: Ground truth (num_samples, pred_len)
        quantiles: List of quantile levels
        max_lag: Maximum lag for ACF
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find median index
    median_idx = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2

    # Extract median predictions and compute residuals
    median_pred = predictions[:, median_idx, :]
    residuals = (targets - median_pred).flatten()

    # Compute ACF
    from statsmodels.tsa.stattools import acf
    acf_values, confint = acf(residuals, nlags=max_lag, alpha=0.05, fft=True)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))

    lags = np.arange(len(acf_values))
    ax.bar(lags, acf_values, color='steelblue', alpha=0.7, edgecolor='black')

    # Add confidence intervals
    ax.fill_between(lags, confint[:, 0], confint[:, 1], alpha=0.3, color='red', label='95% CI')

    # Add zero line
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)

    ax.set_xlabel('Lag', fontsize=12)
    ax.set_ylabel('Autocorrelation', fontsize=12)
    ax.set_title('Residuals Autocorrelation Function (ACF)', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path / "residuals_acf.png", dpi=150, bbox_inches='tight')
    print(f"✓ Residuals ACF plot saved to: {output_path / 'residuals_acf.png'}")
    plt.close()


def generate_all_visualizations(
    predictions: np.ndarray,
    targets: np.ndarray,
    quantiles: List[float],
    metrics: Dict[str, float],
    num_plot_samples: int = 5,
    output_dir: str = "./results",
):
    """
    Generate all visualization plots.

    Args:
        predictions: Quantile predictions
        targets: Ground truth
        quantiles: List of quantile levels
        metrics: Evaluation metrics
        num_plot_samples: Number of samples to plot
        output_dir: Output directory
    """
    print(f"\n{'='*80}")
    print("Generating Visualizations")
    print(f"{'='*80}\n")

    # 1. Sample predictions with uncertainty bands
    plot_predictions(
        predictions[:num_plot_samples],
        targets[:num_plot_samples],
        quantiles,
        num_samples=num_plot_samples,
        output_dir=output_dir,
    )

    # 2. Error distribution analysis
    plot_error_distribution(
        predictions,
        targets,
        quantiles,
        output_dir=output_dir,
    )

    # 3. Quantile coverage analysis
    plot_quantile_coverage(
        predictions,
        targets,
        quantiles,
        output_dir=output_dir,
    )

    # 4. Metrics summary
    plot_metrics_summary(
        metrics,
        output_dir=output_dir,
    )

    # 5. Residuals autocorrelation
    plot_residuals_autocorrelation(
        predictions,
        targets,
        quantiles,
        max_lag=20,
        output_dir=output_dir,
    )

    print(f"\n✓ All visualizations saved to: {output_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Evaluate Joint MOMENT + Chronos-2 Model")

    # Model
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")

    # Data
    parser.add_argument("--data_dir", type=str, default="./json", help="Data directory")
    parser.add_argument("--metadata_path", type=str, default="./info2.xlsx", help="Metadata path")

    # Evaluation
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--save_predictions", action="store_true", help="Save predictions to file")
    parser.add_argument("--plot_predictions", action="store_true", help="Plot sample predictions")
    parser.add_argument("--num_plot_samples", type=int, default=5, help="Number of samples to plot")
    parser.add_argument("--generate_all_plots", action="store_true", help="Generate all visualization plots")

    # Output
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")

    # Device
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")

    args = parser.parse_args()

    # Load configuration (from checkpoint or default)
    config = get_default_config()
    config.device = args.device
    config.batch_size = args.batch_size

    print(f"\n{'='*80}")
    print("JOINT MOMENT + CHRONOS-2 EVALUATION")
    print(f"{'='*80}\n")

    # Load data
    print(f"{'='*80}")
    print("Loading Data")
    print(f"{'='*80}")

    _, _, test_dataset = load_and_prepare_data(
        metadata_path=args.metadata_path,
        json_dir=args.data_dir,
        context_length=config.context_length,
        prediction_length=config.prediction_length,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    print(f"\nTest batches: {len(test_loader)}")

    # Initialize model
    print(f"\n{'='*80}")
    print("Loading Model")
    print(f"{'='*80}")

    model = JointMOMENTChronos2(config)

    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if 'metrics' in checkpoint:
        print(f"Checkpoint metrics: {checkpoint['metrics']}")

    # Move to device
    model = model.to(args.device)

    # Evaluate
    metrics, predictions, targets = evaluate(
        model,
        test_loader,
        config,
        save_predictions=args.save_predictions,
        output_dir=args.output_dir,
    )

    # Generate visualizations
    if args.plot_predictions:
        print(f"\n{'='*80}")
        print("Plotting Predictions")
        print(f"{'='*80}")

        plot_predictions(
            predictions[:args.num_plot_samples].numpy(),
            targets[:args.num_plot_samples].numpy(),
            config.chronos_quantiles,
            num_samples=args.num_plot_samples,
            output_dir=args.output_dir,
        )

    # Generate all visualizations if requested
    if args.generate_all_plots:
        generate_all_visualizations(
            predictions.numpy(),
            targets.numpy(),
            config.chronos_quantiles,
            metrics,
            num_plot_samples=args.num_plot_samples,
            output_dir=args.output_dir,
        )

    print(f"\n{'='*80}")
    print("Evaluation Complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()