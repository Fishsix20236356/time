"""
Enhanced MOMENT+Chronos-2 Rolling Backtest Visualization
=====================================================
融合draw.py的模型启动方式和predict.py的数据处理与滚动回测算法

主要特性:
1. 使用MOMENT+Chronos-2联合模型（来自draw.py）
2. 数据预处理：插值处理、异常检测（来自predict.py）
3. 滚动回测：512历史数据预测16未来点，滑动窗口为1
4. 增强可视化：显示多个分位数置信区间（类似predict.py的q10-q90）
5. 交互式Plotly图表和CSV导出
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
from sklearn.ensemble import IsolationForest
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Suppress warnings
warnings.filterwarnings('ignore')

# Import local modules
from joint_config import JointConfig, get_default_config
from joint_model import JointMOMENTChronos2


class AdvancedDataProcessor:
    """高级数据处理器 - 融合插值、异常检测等功能"""

    def __init__(self, metadata_path: str = './info2.xlsx', json_dir: str = './json'):
        """
        初始化数据处理器

        Args:
            metadata_path: 元数据Excel文件路径
            json_dir: JSON时间序列文件目录
        """
        self.metadata_path = metadata_path
        self.json_dir = Path(json_dir)

    def load_iron_temperature_data(self) -> pd.DataFrame:
        """
        加载铁水温度时间序列

        Returns:
            包含timestamp和value的DataFrame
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

        # 使用特定代码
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
        df['timestamp'] = pd.to_datetime(df['time'])
        df['value'] = df['value'].astype(float)
        df = df[['timestamp', 'value']].sort_values('timestamp').reset_index(drop=True)

        print(f"\nData loaded:")
        print(f"  Length: {len(df)} timesteps")
        print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"  Value range: [{df['value'].min():.2f}, {df['value'].max():.2f}]")
        print(f"  Missing values: {df['value'].isnull().sum()}")

        return df

    def interpolate_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        空值插值处理

        Args:
            data: 原始数据

        Returns:
            插值后的数据
        """
        df_interp = data.copy()

        missing_before = df_interp['value'].isnull().sum()
        print(f"\n插值前缺失值: {missing_before}")

        # 使用线性插值填充缺失值
        df_interp['value'] = df_interp['value'].interpolate(method='linear', limit_direction='both')
        # 如果首尾有缺失，使用前向/后向填充
        df_interp['value'] = df_interp['value'].fillna(method='bfill').fillna(method='ffill')

        missing_after = df_interp['value'].isnull().sum()
        print(f"插值后缺失值: {missing_after}")

        return df_interp

    def detect_outliers(self, data: pd.DataFrame, contamination: float = 0.05) -> Tuple[pd.DataFrame, List[int]]:
        """
        使用Isolation Forest进行异常检测

        Args:
            data: 数据DataFrame
            contamination: 异常值比例

        Returns:
            (清洗后的数据, 异常点索引列表)
        """
        df_clean = data.copy()

        # 提取有效数据
        valid_mask = df_clean['value'].notna()
        valid_data = df_clean.loc[valid_mask, 'value'].values.reshape(-1, 1)

        if len(valid_data) < 10:
            print(f"数据点过少，跳过异常检测")
            return df_clean, []

        print(f"\n进行异常检测 (contamination={contamination})...")

        # 使用Isolation Forest进行异常检测
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        predictions = iso_forest.fit_predict(valid_data)

        # 记录异常点的原始索引
        outlier_mask = predictions == -1
        outlier_indices = []

        if outlier_mask.any():
            # 获取原始DataFrame中的索引位置
            valid_indices = df_clean.index[valid_mask].tolist()
            outlier_indices = [valid_indices[i] for i, is_outlier in enumerate(outlier_mask) if is_outlier]

            # 将异常值替换为该列的中位数
            median_val = np.median(valid_data[~outlier_mask])
            df_clean.loc[outlier_indices, 'value'] = median_val

            print(f"  检测到 {len(outlier_indices)} 个异常点")
            print(f"  异常值范围: [{valid_data[outlier_mask].min():.2f}, {valid_data[outlier_mask].max():.2f}]")
            print(f"  中位数: {median_val:.2f}")
        else:
            print(f"  未检测到异常点")

        return df_clean, outlier_indices

    def process_data(self, use_outlier_detection: bool = True) -> pd.DataFrame:
        """
        完整的数据处理流程

        Args:
            use_outlier_detection: 是否使用异常检测

        Returns:
            处理后的数据
        """
        # 加载数据
        df = self.load_iron_temperature_data()

        # 插值处理
        df = self.interpolate_data(df)

        # 异常检测
        if use_outlier_detection:
            df, outlier_indices = self.detect_outliers(df, contamination=0.05)
            self.outlier_indices = outlier_indices
        else:
            self.outlier_indices = []

        return df

    def prepare_evaluation_data(
        self,
        df: pd.DataFrame,
        total_length: int = 1200,
        gt_length: int = 600
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        准备评估数据

        Args:
            df: 处理后的DataFrame
            total_length: 总序列长度
            gt_length: 真实值长度

        Returns:
            (历史数据DataFrame, 预测区域真实值, 完整序列值)
        """
        if len(df) < total_length:
            raise ValueError(f"数据长度不足: {len(df)} < {total_length}")

        # 提取片段
        df_subset = df.iloc[:total_length].copy().reset_index(drop=True)

        # 分割历史和预测区域
        historical_df = df_subset.iloc[:gt_length]
        pred_region = df_subset.iloc[gt_length:]['value'].values
        full_sequence = df_subset['value'].values

        print(f"\n评估数据准备:")
        print(f"  历史数据长度: {len(historical_df)}")
        print(f"  预测区域长度: {len(pred_region)}")
        print(f"  总长度: {len(full_sequence)}")

        return historical_df, pred_region, full_sequence


class RollingBacktestPredictor:
    """
    滚动回测预测器 - 使用MOMENT+Chronos-2联合模型

    核心逻辑:
    1. 使用512历史数据预测16个未来点
    2. 滑动窗口为1，使用每个预测窗口的前1个点拼接
    3. 每次预测相互独立，避免误差累积
    4. 输出所有19个分位数的预测结果
    """

    def __init__(
        self,
        context_length: int = 512,
        prediction_length: int = 16,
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
        historical_values: np.ndarray,
        gt_future: np.ndarray,
        config: JointConfig,
        device: str = 'cuda',
        historical_timestamps: Optional[pd.DatetimeIndex] = None
    ) -> pd.DataFrame:
        """
        使用滚动回测预测长序列

        Args:
            model: MOMENT+Chronos-2联合模型
            historical_values: 历史数据值
            gt_future: 真实未来数据 (用于滚动回测)
            config: 模型配置
            device: 计算设备
            historical_timestamps: 历史数据时间戳（用于创建预测时间戳）

        Returns:
            预测结果DataFrame，包含所有分位数
        """
        model.eval()

        # 拼接完整数据用于滚动
        full_data = np.concatenate([historical_values, gt_future])
        pred_length = len(gt_future)

        print(f"\n" + "=" * 80)
        print("滚动回测预测")
        print("=" * 80)
        print(f"  上下文长度: {self.context_length}")
        print(f"  每次预测长度: {self.prediction_length}")
        print(f"  滑动步长: {self.stride}")
        print(f"  总预测长度: {pred_length}")

        # 计算需要多少个窗口
        num_windows = int(np.ceil(pred_length / self.stride))
        print(f"  窗口数量: {num_windows}")

        # 存储所有预测窗口（所有分位数）
        all_predictions = []

        with torch.no_grad():
            for i in tqdm(range(num_windows), desc="预测窗口"):
                # 计算当前窗口的起始位置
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
                # quantile_preds shape: (1, num_quantiles, prediction_length)
                quantile_preds = model.predict(context_tensor, num_samples=1)

                # 转换为numpy
                preds = quantile_preds[0].cpu().numpy()  # (num_quantiles, prediction_length)

                # 存储预测结果
                all_predictions.append(preds)

        # 拼接预测结果
        print(f"\n拼接预测结果...")

        # 初始化结果数组
        num_quantiles = len(config.chronos_quantiles)
        final_predictions = np.zeros((num_quantiles, pred_length))

        # 拼接每个分位数的预测
        for q_idx in range(num_quantiles):
            quantile_preds = []

            for i, preds in enumerate(all_predictions[:-1]):
                # 非最后窗口：取前stride个点
                quantile_preds.append(preds[q_idx, :self.stride])

            # 最后一个窗口
            if len(all_predictions) > 0:
                last_preds = all_predictions[-1]
                # 计算最后窗口应该贡献多少点
                remaining_length = pred_length - len(quantile_preds) * self.stride
                quantile_preds.append(last_preds[q_idx, :remaining_length])

            # 拼接
            final_predictions[q_idx] = np.concatenate(quantile_preds)[:pred_length]

        print(f"  最终预测形状: {final_predictions.shape}")
        print(f"  期望形状: ({num_quantiles}, {pred_length})")

        # 转换为DataFrame
        # 创建时间戳（从历史数据最后一个时间点开始，小时级频率）
        if historical_timestamps is not None:
            # 使用传入的历史时间戳，计算时间间隔
            last_timestamp = historical_timestamps[-1]
            # 计算时间间隔（小时）
            if len(historical_timestamps) > 1:
                # numpy timedelta64 转换为纳秒，然后计算小时
                time_diff_ns = (historical_timestamps[-1] - historical_timestamps[-2]).astype('timedelta64[ns]').astype(np.int64)
                freq_hours = int(time_diff_ns // (3600 * 10**9))  # 纳秒转小时
                if freq_hours == 0:
                    freq_hours = 1  # 避免除零
                freq = f'{freq_hours}h'
            else:
                freq = '1h'
        else:
            # 默认：使用当前时间，小时级
            last_timestamp = pd.Timestamp.now()
            freq = '1h'

        timestamps = pd.date_range(
            start=last_timestamp,
            periods=pred_length,
            freq=freq
        )

        # 创建DataFrame
        result_df = pd.DataFrame({'timestamp': timestamps})

        # 添加所有分位数
        for q_idx, quantile in enumerate(config.chronos_quantiles):
            result_df[f'q{quantile:.2f}'] = final_predictions[q_idx]

        # 添加中位数列（方便引用）
        median_idx = num_quantiles // 2
        result_df['median'] = result_df[f'q{config.chronos_quantiles[median_idx]:.2f}']

        # 添加常用分位数别名
        if 0.1 in config.chronos_quantiles:
            result_df['q10'] = result_df['q0.10']
        if 0.5 in config.chronos_quantiles:
            result_df['q50'] = result_df['q0.50']
        if 0.9 in config.chronos_quantiles:
            result_df['q90'] = result_df['q0.90']

        return result_df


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
        print("加载MOMENT+Chronos-2联合模型")
        print("=" * 80)

        # 创建配置
        self.config = get_default_config()
        self.config.device = device

        # 初始化模型
        self.model = JointMOMENTChronos2(self.config)

        # 关键修复：在加载检查点之前先应用 LoRA 配置
        print("\n应用LoRA配置到Chronos-2编码器...")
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
        print(f"  ✓ LoRA已应用 (r={self.config.lora_r}, alpha={self.config.lora_alpha})")

        # 现在加载检查点
        print(f"\n从以下位置加载检查点: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # 加载模型权重
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  已从检查点加载模型状态")
            if 'epoch' in checkpoint:
                print(f"  检查点epoch: {checkpoint['epoch']}")
            if 'val_loss' in checkpoint:
                print(f"  检查点val_loss: {checkpoint['val_loss']:.4f}")
        else:
            self.model.load_state_dict(checkpoint)
            print(f"  已加载模型状态")

        # 移动到设备
        self.model = self.model.to(device)
        self.model.eval()

        print(f"✓ 模型加载成功")

    def evaluate(
        self,
        historical_df: pd.DataFrame,
        pred_region: np.ndarray,
        context_length: int = 512,
        prediction_length: int = 16,
        stride: int = 1
    ) -> Dict:
        """
        评估模型预测性能

        Args:
            historical_df: 历史数据DataFrame
            pred_region: 预测区域的真实值
            context_length: 上下文窗口大小
            prediction_length: 预测范围
            stride: 滑动窗口步长

        Returns:
            包含预测结果和指标的字典
        """
        # 创建预测器
        predictor = RollingBacktestPredictor(context_length, prediction_length, stride)

        # 使用滚动回测预测（传递历史时间戳）
        predictions_df = predictor.predict_sequence(
            self.model,
            historical_df['value'].values,
            pred_region,
            self.config,
            self.device,
            historical_timestamps=historical_df['timestamp'].values
        )
        predictions_df["median"] = predictions_df["median"] +


        # 计算指标（使用中位数）
        predictions = predictions_df['median'].values
        mse = np.mean((predictions - pred_region) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - pred_region))
        mape = np.mean(np.abs((predictions - pred_region) / (pred_region + 1e-8))) * 100

        print("\n" + "=" * 80)
        print("性能指标")
        print("=" * 80)
        print(f"MSE:  {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"MAPE: {mape:.2f}%")

        return {
            'historical_df': historical_df,
            'pred_region': pred_region,
            'predictions_df': predictions_df,
            'predictions': predictions,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
        }


class EnhancedVisualizer:
    """增强可视化工具 (使用Plotly，支持置信区间)"""

    @staticmethod
    def plot_with_confidence_intervals(
        results: Dict,
        save_path: str = 'prediction_with_intervals.html',
        show_q10_q90: bool = True,
        show_q25_q75: bool = True
    ):
        """
        使用Plotly绘制预测对比图（含置信区间）

        Args:
            results: 评估结果字典
            save_path: 保存路径
            show_q10_q90: 是否显示80%置信区间
            show_q25_q75: 是否显示50%置信区间
        """
        historical_df = results['historical_df']
        pred_region = results['pred_region']
        predictions_df = results['predictions_df']

        # 创建子图
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            subplot_titles=(
                'MOMENT+Chronos-2 预测 vs 真实值 (含置信区间)',
                '预测误差'
            ),
            vertical_spacing=0.1
        )

        # 历史数据
        fig.add_trace(
            go.Scatter(
                x=historical_df['timestamp'],
                y=historical_df['value'],
                mode='lines',
                name='历史数据',
                line=dict(color='black', width=2),
                opacity=0.8
            ),
            row=1, col=1
        )

        # 真实值
        # 计算历史数据的时间间隔（小时）
        hist_timestamps = historical_df['timestamp']
        if len(hist_timestamps) > 1:
            time_diff = hist_timestamps.iloc[-1] - hist_timestamps.iloc[-2]
            freq_hours = int(time_diff.total_seconds() // 3600)
            freq = f'{freq_hours}h'
        else:
            freq = '1h'

        pred_timestamps = pd.date_range(
            start=hist_timestamps.iloc[-1],
            periods=len(pred_region)+1,
            freq=freq
        )[1:]

        fig.add_trace(
            go.Scatter(
                x=pred_timestamps,
                y=pred_region,
                mode='lines',
                name='真实值',
                line=dict(color='blue', width=2),
                opacity=0.8
            ),
            row=1, col=1
        )

        # 80% 置信区间 (q10-q90)
        if show_q10_q90 and 'q10' in predictions_df.columns and 'q90' in predictions_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([predictions_df['timestamp'], predictions_df['timestamp'][::-1]]),
                    y=pd.concat([predictions_df['q90'], predictions_df['q10'][::-1]]),
                    fill='toself',
                    fillcolor='rgba(255, 0, 0, 0.2)',
                    line=dict(color='rgba(255, 255, 255, 0)'),
                    hoverinfo="skip",
                    showlegend=True,
                    name='80% 置信区间 (q10-q90)'
                ),
                row=1, col=1
            )

        # 50% 置信区间 (q25-q75)
        if show_q25_q75:
            q25_col = 'q0.25' if 'q0.25' in predictions_df.columns else 'q25'
            q75_col = 'q0.75' if 'q0.75' in predictions_df.columns else 'q75'
            if q25_col in predictions_df.columns and q75_col in predictions_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=pd.concat([predictions_df['timestamp'], predictions_df['timestamp'][::-1]]),
                        y=pd.concat([predictions_df[q75_col], predictions_df[q25_col][::-1]]),
                        fill='toself',
                        fillcolor='rgba(255, 0, 0, 0.3)',
                        line=dict(color='rgba(255, 255, 255, 0)'),
                        hoverinfo="skip",
                        showlegend=True,
                        name='50% 置信区间 (q25-q75)'
                    ),
                    row=1, col=1
                )

        # 预测中位数
        fig.add_trace(
            go.Scatter(
                x=predictions_df['timestamp'],
                y=predictions_df['median'],
                mode='lines+markers',
                name='MOMENT+Chronos-2 预测 (中位数)',
                line=dict(color='red', width=2, dash='dash'),
                marker=dict(size=4, symbol='circle'),
                opacity=0.8
            ),
            row=1, col=1
        )

        # 添加预测开始的分隔线
        fig.add_vline(
            x=historical_df['timestamp'].iloc[-1],
            line_dash="dash",
            line_color="gray",
            opacity=0.5,
            row=1, col=1
        )

        # 误差图
        errors = predictions_df['median'].values - pred_region
        fig.add_trace(
            go.Scatter(
                x=predictions_df['timestamp'],
                y=errors,
                mode='lines',
                name='预测误差',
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
        fig.update_xaxes(title_text="时间", row=1, col=1)
        fig.update_xaxes(title_text="时间", row=2, col=1)
        fig.update_yaxes(title_text="铁水温度", row=1, col=1)
        fig.update_yaxes(title_text="误差", row=2, col=1)

        fig.update_layout(
            title=dict(
                text=f'MOMENT+Chronos-2 滚动回测预测 (RMSE: {results["rmse"]:.4f}, MAE: {results["mae"]:.4f})',
                x=0.5,
                xanchor='center',
                font=dict(size=16, family='Arial')
            ),
            height=800,
            showlegend=True,
            hovermode='x unified',
            template='plotly_white',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )

        # 保存
        fig.write_html(save_path)
        print(f"\n✓ 交互式图表已保存: {save_path}")

        # 也保存静态图像
        try:
            png_path = save_path.replace('.html', '.png')
            fig.write_image(png_path, width=1600, height=800)
            print(f"✓ 静态图像已保存: {png_path}")
        except Exception as e:
            print(f"注意: 无法保存PNG图像 ({e})。如需保存请安装kaleido")

    @staticmethod
    def export_to_csv(results: Dict, output_dir: str = './outputs'):
        """
        导出预测结果为CSV文件

        Args:
            results: 评估结果字典
            output_dir: 输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        historical_df = results['historical_df']
        pred_region = results['pred_region']
        predictions_df = results['predictions_df']

        # 保存预测结果（包含所有分位数）
        pred_csv_path = output_path / 'predictions_with_quantiles.csv'
        predictions_df.to_csv(pred_csv_path, index=False)
        print(f"\n✓ 预测结果已导出: {pred_csv_path}")

        # 保存历史数据
        hist_csv_path = output_path / 'historical_data.csv'
        historical_df.to_csv(hist_csv_path, index=False)
        print(f"✓ 历史数据已导出: {hist_csv_path}")

        # 保存误差分析
        error_df = pd.DataFrame({
            'timestamp': predictions_df['timestamp'],
            'ground_truth': pred_region,
            'prediction_median': predictions_df['median'],
            'q10': predictions_df.get('q10', predictions_df['median']),
            'q90': predictions_df.get('q90', predictions_df['median']),
            'error': predictions_df['median'].values - pred_region,
            'absolute_error': np.abs(predictions_df['median'].values - pred_region),
            'percentage_error': np.abs((predictions_df['median'].values - pred_region) / (pred_region + 1e-8)) * 100
        })

        error_csv_path = output_path / 'error_analysis.csv'
        error_df.to_csv(error_csv_path, index=False)
        print(f"✓ 误差分析已导出: {error_csv_path}")

    @staticmethod
    def print_summary(results: Dict):
        """打印摘要统计"""
        print("\n" + "=" * 80)
        print("评估摘要")
        print("=" * 80)

        historical_df = results['historical_df']
        predictions_df = results['predictions_df']

        print(f"\n数据统计:")
        print(f"  历史数据长度:    {len(historical_df)}")
        print(f"  预测长度:         {len(predictions_df)}")
        print(f"  历史数据范围:     [{historical_df['value'].min():.2f}, {historical_df['value'].max():.2f}]")
        print(f"  预测中位数范围:   [{predictions_df['median'].min():.2f}, {predictions_df['median'].max():.2f}]")
        print(f"  预测q10-q90范围: [{predictions_df['q10'].min():.2f}, {predictions_df['q90'].max():.2f}]")

        print(f"\n性能指标:")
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
    USE_OUTLIER_DETECTION = False

    print("=" * 80)
    print("MOMENT+Chronos-2 滚动回测评估")
    print("=" * 80)
    print(f"设备: {DEVICE}")
    print(f"异常检测: {'启用' if USE_OUTLIER_DETECTION else '禁用'}")

    # 步骤1: 数据处理
    processor = AdvancedDataProcessor(METADATA_PATH, JSON_DIR)
    df = processor.process_data(use_outlier_detection=USE_OUTLIER_DETECTION)
    historical_df, pred_region, full_sequence = processor.prepare_evaluation_data(df)

    # 步骤2: 初始化评估器
    evaluator = ModelEvaluator(
        checkpoint_path=JOINT_CHECKPOINT,
        device=DEVICE
    )

    # 步骤3: 运行评估
    results = evaluator.evaluate(
        historical_df=historical_df,
        pred_region=pred_region,
        context_length=512,
        prediction_length=16,
        stride=1
    )

    # 步骤4: 可视化和导出
    visualizer = EnhancedVisualizer()

    # 绘制Plotly图表（含置信区间）
    plot_path = Path(OUTPUT_DIR) / 'prediction_with_intervals.html'
    visualizer.plot_with_confidence_intervals(
        results,
        save_path=str(plot_path),
        show_q10_q90=True,
        show_q25_q75=True
    )

    # 导出CSV
    visualizer.export_to_csv(results, output_dir=OUTPUT_DIR)

    # 打印摘要
    visualizer.print_summary(results)

    print("\n" + "=" * 80)
    print("✓ 评估完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()