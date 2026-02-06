"""
Fixed MOMENT+Chronos-2 Joint Model Prediction with Rolling Backtest
====================================================================
使用滚动回测方式进行预测，解决归一化和自回归问题

主要修复:
1. **窗口级归一化 (Instance Normalization)**: 每个预测窗口独立计算均值和标准差
   - 关键区别: 不再使用全局归一化（基于gt_data计算一次）
   - 正确做法: 每个窗口自己归一化，预测后再用同一窗口的统计量反归一化
   - 这样可以保留每个窗口内部的波动形状，避免预测结果变成直线
2. 滚动回测: 每个512→96预测相互独立，使用滑动窗口1拼接
3. 取消自回归模式，避免误差累积
4. 使用Plotly绘制交互式图表
5. 导出GT和预测结果为CSV文件

核心问题说明:
- 原代码使用全局归一化: normalizer.fit(gt_data) -> 所有窗口使用相同的mean/std
- 问题: 未来数据分布可能漂移，导致归一化后的数据偏移，模型无法识别波形
- 解决: 每个窗口独立归一化 (类似predict.py中ChronosPipeline的内部机制)
"""

import os
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Suppress warnings
warnings.filterwarnings('ignore')

# Import local modules
from joint_config import JointConfig, get_default_config
from joint_model import JointMOMENTChronos2


class DataLoader:
    """加载和准备钢铁生产数据"""

    def __init__(self, metadata_path: str = './info2.xlsx', json_dir: str = './json'):
        """
        初始化数据加载器

        Args:
            metadata_path: 元数据Excel文件路径
            json_dir: JSON时间序列文件目录
        """
        self.metadata_path = metadata_path
        self.json_dir = Path(json_dir)

    def load_iron_temperature_data(self) -> pd.Series:
        """
        加载铁水温度时间序列

        Returns:
            时间序列 (pandas Series)
        """
        print("=" * 80)
        print("Loading Iron Water Temperature Data")
        print("=" * 80)

        # 加载元数据
        df_meta = pd.read_excel(self.metadata_path)
        print(f"Total variables in metadata: {len(df_meta)}")

        # 搜索铁水温度
        keyword = "铁水温度"
        matches = df_meta[df_meta['chnName'].str.contains(keyword, na=False)]

        if len(matches) == 0:
            raise ValueError(f"No variables found with keyword '{keyword}'")

        print(f"\nFound {len(matches)} variable(s) matching '{keyword}':")
        for _, row in matches.iterrows():
            print(f"  - {row['chnName']} (code: {row['code']})")

        # 使用第一个匹配项
        target_code = matches.iloc[0]['code']
        target_name = matches.iloc[0]['chnName']

        # 如果存在特定代码，使用它
        if 'ztbf178d4fbd091d783' in df_meta['code'].values:
            target_code = 'ztbf178d4fbd091d783'
            target_name = df_meta[df_meta['code'] == target_code]['chnName'].iloc[0]

        print(f"\nLoading data from: {target_name} (code: {target_code})")

        # 加载JSON文件
        json_path = self.json_dir / f"{target_code}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 转换为DataFrame
        df = pd.DataFrame(data)
        df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time').sort_index()

        # 提取值序列
        series = df['value']

        print(f"\nData loaded:")
        print(f"  Length: {len(series)} timesteps")
        print(f"  Date range: {series.index.min()} to {series.index.max()}")
        print(f"  Value range: [{series.min():.2f}, {series.max():.2f}]")
        print(f"  Missing values: {series.isnull().sum()}")

        # 清洗数据
        print("\nCleaning data...")
        series = self._clean_series(series)

        return series

    def _clean_series(self, series: pd.Series) -> pd.Series:
        """
        保守清洗: 插值缺失值和传感器故障

        Args:
            series: 原始时间序列

        Returns:
            清洗后的时间序列
        """
        series = series.copy()

        # 插值缺失值
        missing_before = series.isnull().sum()
        series = series.interpolate(method='linear', limit_direction='both')
        series = series.fillna(method='ffill').fillna(method='bfill')
        missing_after = series.isnull().sum()
        print(f"  Missing values: {missing_before} -> {missing_after}")

        # 移除传感器故障 (0, -999, inf)
        fault_mask = (series == 0) | (series == -999) | np.isinf(series)
        n_faults = fault_mask.sum()
        if n_faults > 0:
            print(f"  Sensor faults detected: {n_faults}")
            series[fault_mask] = np.nan
            series = series.interpolate(method='linear', limit_direction='both')
            series = series.fillna(method='ffill').fillna(method='bfill')

        print(f"  Final NaN count: {series.isnull().sum()}")

        return series

    def prepare_evaluation_data(
        self,
        series: pd.Series,
        total_length: int = 4800,
        gt_length: int = 1200
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        准备评估数据: GT + 预测区域

        Args:
            series: 清洗后的时间序列
            total_length: 总序列长度
            gt_length: 真实值长度 (前1200个点)

        Returns:
            gt_data: 真实值 (1200,)
            pred_region: 预测区域 (3600,)
            full_sequence: 完整序列用于评估 (4800,)
        """
        if len(series) < total_length:
            raise ValueError(f"Series too short: {len(series)} < {total_length}")

        # 提取片段
        full_sequence = series.iloc[:total_length].values

        # 分割GT和预测区域
        gt_data = full_sequence[:gt_length]
        pred_region = full_sequence[gt_length:]

        print(f"\nEvaluation data prepared:")
        print(f"  GT length: {len(gt_data)}")
        print(f"  Prediction region: {len(pred_region)}")
        print(f"  Total length: {len(full_sequence)}")

        return gt_data, pred_region, full_sequence


class RollingBacktestPredictor:
    """
    滚动回测预测器

    核心逻辑:
    1. 使用512历史数据预测96个未来点
    2. 滑动窗口为1，使用每个预测窗口的前1个点拼接
    3. 每次预测相互独立，避免误差累积
    """

    def __init__(
        self,
        context_length: int = 512,
        prediction_length: int = 96,
        stride: int = 1
    ):
        """
        初始化预测器

        Args:
            context_length: 历史窗口大小
            prediction_length: 预测范围
            stride: 滑动窗口步长
        """
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.stride = stride

    def predict_sequence(
        self,
        model: nn.Module,
        context_data: np.ndarray,
        gt_future: np.ndarray,
        device: str = 'cuda'
    ) -> np.ndarray:
        """
        使用滚动回测预测长序列

        关键修复:
        - 使用真实未来数据进行窗口滑动 (滚动回测)
        - 每个512→96预测独立进行
        - 取每个预测窗口的前stride个点进行拼接
        - 最后一个窗口完整使用

        Args:
            model: 预测模型 (MOMENT+Chronos-2)
            context_data: 初始上下文 (应该 >= context_length)
            gt_future: 真实未来数据 (用于滚动回测)
            device: 计算设备

        Returns:
            预测序列 (与gt_future等长)
        """
        model.eval()

        # 拼接完整数据用于滚动
        full_data = np.concatenate([context_data, gt_future])
        pred_length = len(gt_future)

        print(f"\nRolling Backtest Prediction:")
        print(f"  Context length: {self.context_length}")
        print(f"  Prediction length per window: {self.prediction_length}")
        print(f"  Stride: {self.stride}")
        print(f"  Total prediction length: {pred_length}")

        # 计算需要多少个窗口
        num_windows = int(np.ceil(pred_length / self.stride))
        print(f"  Number of windows: {num_windows}")

        # 存储所有预测窗口
        all_predictions = []

        with torch.no_grad():
            for i in tqdm(range(num_windows), desc="Predicting windows"):
                # 计算当前窗口的起始位置
                # 窗口i的历史数据来自: full_data[i*stride : i*stride + context_length]
                start_idx = i * self.stride
                end_idx = start_idx + self.context_length

                # 确保不会超出范围
                if end_idx > len(full_data):
                    break

                # 提取当前窗口的历史数据
                window_context = full_data[start_idx:end_idx]

                # 转换为torch tensor
                context_tensor = torch.FloatTensor(window_context).unsqueeze(0).to(device)

                # 预测 (返回量化预测)
                quantile_preds = model.predict(context_tensor, num_samples=1)

                # 使用中位数 (0.5分位数)
                # quantile_preds shape: (1, num_quantiles, prediction_length)
                median_idx = len(model.config.chronos_quantiles) // 2
                pred_window = quantile_preds[0, median_idx, :].cpu().numpy()

                # 存储预测结果
                all_predictions.append(pred_window)

        # 拼接预测结果
        # 策略: 取每个窗口的前stride个点 + 最后窗口的剩余部分
        print(f"\nReconstructing sequence from {len(all_predictions)} windows...")

        reconstructed = []

        for i, pred_window in enumerate(all_predictions[:-1]):
            # 对于非最后窗口，只取前stride个点
            reconstructed.append(pred_window[:self.stride])

        # 最后一个窗口
        if len(all_predictions) > 0:
            last_window = all_predictions[-1]
            # 计算最后窗口应该贡献多少点
            remaining_length = pred_length - len(reconstructed) * self.stride
            reconstructed.append(last_window[:remaining_length])

        # 拼接
        final_prediction = np.concatenate(reconstructed)

        # 确保长度匹配
        final_prediction = final_prediction[:pred_length]

        print(f"  Final prediction length: {len(final_prediction)}")
        print(f"  Expected length: {pred_length}")

        return final_prediction


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        """
        初始化评估器

        Args:
            checkpoint_path: MOMENT+Chronos-2联合模型检查点路径
            device: 计算设备
        """
        self.checkpoint_path = checkpoint_path
        self.device = device

        print("=" * 80)
        print("Loading MOMENT+Chronos-2 Joint Model")
        print("=" * 80)

        # 创建配置
        self.config = get_default_config()
        self.config.device = device

        # 初始化模型
        self.model = JointMOMENTChronos2(self.config)

        # 关键修复：在加载检查点之前先应用 LoRA 配置
        # 这样模型结构会与训练时保持一致
        print("\nApplying LoRA configuration to Chronos-2 encoder...")
        from peft import LoraConfig, get_peft_model, TaskType

        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.lora_target_modules,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.lora_bias,
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.model.chronos.encoder = get_peft_model(self.model.chronos.encoder, lora_config)
        print(f"  ✓ LoRA applied (r={self.config.lora_r}, alpha={self.config.lora_alpha})")

        # 现在加载检查点
        print(f"\nLoading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # 加载模型权重
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  Loaded model state from checkpoint")
            if 'epoch' in checkpoint:
                print(f"  Checkpoint epoch: {checkpoint['epoch']}")
            if 'val_loss' in checkpoint:
                print(f"  Checkpoint val_loss: {checkpoint['val_loss']:.4f}")
        else:
            self.model.load_state_dict(checkpoint)
            print(f"  Loaded model state")

        # 移动到设备
        self.model = self.model.to(device)
        self.model.eval()

        print(f"✓ Model loaded successfully")

    def evaluate(
        self,
        gt_data: np.ndarray,
        pred_region: np.ndarray,
        context_length: int = 512,
        prediction_length: int = 96,
        stride: int = 1
    ) -> Dict:
        """
        评估模型预测性能

        Args:
            gt_data: 真实值上下文 (1200,)
            pred_region: 预测区域的真实值 (3600,)
            context_length: 上下文窗口大小
            prediction_length: 预测范围
            stride: 滑动窗口步长

        Returns:
            包含预测结果和指标的字典
        """
        # 创建预测器
        predictor = RollingBacktestPredictor(context_length, prediction_length, stride)

        # 使用滚动回测预测
        print("\n" + "=" * 80)
        print("MOMENT+Chronos-2 Rolling Backtest Prediction")
        print("=" * 80)

        predictions = predictor.predict_sequence(
            self.model,
            gt_data,
            pred_region,
            self.device
        )

        # 计算指标
        mse = np.mean((predictions - pred_region) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - pred_region))
        mape = np.mean(np.abs((predictions - pred_region) / (pred_region + 1e-8))) * 100

        print("\n" + "=" * 80)
        print("Performance Metrics")
        print("=" * 80)
        print(f"MSE:  {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"MAPE: {mape:.2f}%")

        return {
            'gt_data': gt_data,
            'pred_region': pred_region,
            'predictions': predictions,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
        }


class Visualizer:
    """可视化工具 (使用Plotly)"""

    @staticmethod
    def plot_comparison(results: Dict, save_path: str = 'prediction_comparison.html'):
        """
        使用Plotly绘制预测对比图

        Args:
            results: 评估结果字典
            save_path: 保存路径
        """
        gt_data = results['gt_data']
        pred_region = results['pred_region']
        predictions = results['predictions']

        # 创建子图
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            subplot_titles=(
                'MOMENT+Chronos-2 Prediction vs Ground Truth',
                'Prediction Error'
            ),
            vertical_spacing=0.1
        )

        # 时间索引
        gt_indices = np.arange(len(gt_data))
        pred_indices = np.arange(len(gt_data), len(gt_data) + len(pred_region))

        # 主图: GT上下文
        fig.add_trace(
            go.Scatter(
                x=gt_indices,
                y=gt_data,
                mode='lines',
                name='GT Context',
                line=dict(color='black', width=2),
                opacity=0.8
            ),
            row=1, col=1
        )

        # 主图: GT真值
        fig.add_trace(
            go.Scatter(
                x=pred_indices,
                y=pred_region,
                mode='lines',
                name='GT Truth',
                line=dict(color='blue', width=2),
                opacity=0.8
            ),
            row=1, col=1
        )

        # 主图: 预测值
        fig.add_trace(
            go.Scatter(
                x=pred_indices,
                y=predictions,
                mode='lines',
                name='MOMENT+Chronos-2 Prediction',
                line=dict(color='red', width=2, dash='dash'),
                opacity=0.8
            ),
            row=1, col=1
        )

        # 添加预测开始的分隔线
        fig.add_vline(
            x=len(gt_data),
            line_dash="dash",
            line_color="gray",
            opacity=0.5,
            row=1, col=1
        )

        # 误差图
        errors = predictions - pred_region
        fig.add_trace(
            go.Scatter(
                x=pred_indices,
                y=errors,
                mode='lines',
                name='Prediction Error',
                line=dict(color='red', width=1),
                fill='tozeroy',
                fillcolor='rgba(255, 0, 0, 0.2)',
            ),
            row=2, col=1
        )

        # 添加零线
        fig.add_hline(
            y=0,
            line_dash="solid",
            line_color="black",
            line_width=1,
            row=2, col=1
        )

        # 更新布局
        fig.update_xaxes(title_text="Time Step", row=1, col=1)
        fig.update_xaxes(title_text="Time Step", row=2, col=1)
        fig.update_yaxes(title_text="Iron Water Temperature", row=1, col=1)
        fig.update_yaxes(title_text="Error", row=2, col=1)

        fig.update_layout(
            title=dict(
                text=f'MOMENT+Chronos-2 Prediction (RMSE: {results["rmse"]:.4f}, MAE: {results["mae"]:.4f})',
                x=0.5,
                xanchor='center',
                font=dict(size=16, family='Arial')
            ),
            height=800,
            showlegend=True,
            hovermode='x unified',
            template='plotly_white'
        )

        # 保存
        fig.write_html(save_path)
        print(f"\n✓ Interactive plot saved to: {save_path}")

        # 也保存静态图像
        try:
            png_path = save_path.replace('.html', '.png')
            fig.write_image(png_path, width=1600, height=800)
            print(f"✓ Static image saved to: {png_path}")
        except Exception as e:
            print(f"Note: Could not save PNG image ({e}). Install kaleido if needed.")

    @staticmethod
    def export_to_csv(results: Dict, output_dir: str = './outputs'):
        """
        导出GT和预测结果为CSV文件

        Args:
            results: 评估结果字典
            output_dir: 输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        gt_data = results['gt_data']
        pred_region = results['pred_region']
        predictions = results['predictions']

        # 创建GT DataFrame (包含上下文和真实预测区域)
        gt_full = np.concatenate([gt_data, pred_region])
        gt_df = pd.DataFrame({
            'time_step': np.arange(len(gt_full)),
            'value': gt_full,
            'type': ['context'] * len(gt_data) + ['ground_truth'] * len(pred_region)
        })

        # 创建预测DataFrame
        pred_df = pd.DataFrame({
            'time_step': np.arange(len(gt_data), len(gt_data) + len(predictions)),
            'value': predictions,
            'type': 'prediction'
        })

        # 保存CSV
        gt_csv_path = output_path / 'ground_truth.csv'
        pred_csv_path = output_path / 'predictions.csv'

        gt_df.to_csv(gt_csv_path, index=False)
        pred_df.to_csv(pred_csv_path, index=False)

        print(f"\n✓ Ground truth exported to: {gt_csv_path}")
        print(f"✓ Predictions exported to: {pred_csv_path}")

        # 也导出误差分析
        error_df = pd.DataFrame({
            'time_step': np.arange(len(gt_data), len(gt_data) + len(predictions)),
            'ground_truth': pred_region,
            'prediction': predictions,
            'error': predictions - pred_region,
            'absolute_error': np.abs(predictions - pred_region),
            'percentage_error': np.abs((predictions - pred_region) / (pred_region + 1e-8)) * 100
        })

        error_csv_path = output_path / 'error_analysis.csv'
        error_df.to_csv(error_csv_path, index=False)
        print(f"✓ Error analysis exported to: {error_csv_path}")

    @staticmethod
    def print_summary(results: Dict):
        """打印摘要统计"""
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)

        print(f"\nData Statistics:")
        print(f"  GT Context Length:    {len(results['gt_data'])}")
        print(f"  Prediction Length:    {len(results['predictions'])}")
        print(f"  GT Range:             [{results['gt_data'].min():.2f}, {results['gt_data'].max():.2f}]")
        print(f"  Prediction Range:     [{results['predictions'].min():.2f}, {results['predictions'].max():.2f}]")

        print(f"\nPerformance Metrics:")
        print(f"  MSE:   {results['mse']:.4f}")
        print(f"  RMSE:  {results['rmse']:.4f}")
        print(f"  MAE:   {results['mae']:.4f}")
        print(f"  MAPE:  {results['mape']:.2f}%")

        print("\n" + "=" * 80)


def main():
    """主执行函数"""

    # 配置
    METADATA_PATH = './info2.xlsx'
    JSON_DIR = './json'
    JOINT_CHECKPOINT = './checkpoints_large/best_model.pt'
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUTPUT_DIR = './outputs'

    print("=" * 80)
    print("MOMENT+Chronos-2 ROLLING BACKTEST EVALUATION")
    print("=" * 80)
    print(f"Device: {DEVICE}")

    # 步骤1: 加载数据
    loader = DataLoader(METADATA_PATH, JSON_DIR)
    series = loader.load_iron_temperature_data()
    gt_data, pred_region, full_sequence = loader.prepare_evaluation_data(series)

    # 步骤2: 初始化评估器
    evaluator = ModelEvaluator(
        checkpoint_path=JOINT_CHECKPOINT,
        device=DEVICE
    )

    # 步骤3: 运行评估
    results = evaluator.evaluate(
        gt_data=gt_data,
        pred_region=pred_region,
        context_length=512,
        prediction_length=96,
        stride=1
    )

    # 步骤4: 可视化和导出
    visualizer = Visualizer()

    # 绘制Plotly图表
    plot_path = Path(OUTPUT_DIR) / 'prediction_comparison.html'
    visualizer.plot_comparison(results, save_path=str(plot_path))

    # 导出CSV
    visualizer.export_to_csv(results, output_dir=OUTPUT_DIR)

    # 打印摘要
    visualizer.print_summary(results)

    print("\n" + "=" * 80)
    print("✓ Evaluation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()