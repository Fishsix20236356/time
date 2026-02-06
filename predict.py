"""
使用Chronos-2模型进行多变量预测单变量的时序预测任务
预测目标: 未来4小时的"小时平均TI"
修改内容:
1. 历史数据曲线使用完整的插值数据
2. 使用滚动回测(Rolling Backtest): 512历史数据预测未来16步,滑动窗口为4
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from chronos import BaseChronosPipeline, Chronos2Pipeline
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import os
os.makedirs('./visualization', exist_ok=True)
print("=" * 80)
print("开始加载数据和模型...")
print("=" * 80)

# ========== 1. 加载数据 ==========
df = pd.read_csv('./bf1.csv')
bf2_ori = pd.read_csv('./bf2.csv')
print(f"\n原始数据形状: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 将第一列设置为时间索引
df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
df = df.rename(columns={df.columns[0]: 'timestamp'})

print(f"\n数据时间范围: {df['timestamp'].iloc[0]} 至 {df['timestamp'].iloc[-1]}")
print(f"\n各列缺失值统计:")
print(df.isnull().sum())

# ========== 2. 加载Chronos-2模型 ==========
print("\n" + "=" * 80)
print("加载Chronos-2模型...")
print("=" * 80)

try:
    # 尝试使用GPU
    pipeline = BaseChronosPipeline.from_pretrained(
        "chronos_model_local",
        device_map="cuda"
    )
    print("模型已加载 (GPU)")
except:
    # 如果GPU不可用，使用CPU
    pipeline = BaseChronosPipeline.from_pretrained(
        "chronos_model_local",
        device_map="cpu"
    )
    print("模型已加载 (CPU)")

# ========== 3. 数据预处理函数 ==========

def interpolate_data(data):
    """空值插值处理"""
    df_interp = data.copy()
    # 使用线性插值填充缺失值
    df_interp = df_interp.interpolate(method='linear', limit_direction='both')
    # 如果首尾有缺失，使用前向/后向填充
    df_interp = df_interp.fillna(method='bfill').fillna(method='ffill')
    return df_interp

def detect_outliers_per_column(data, contamination=0.05):
    """
    异常检测 - 使用Isolation Forest
    返回: (处理后的数据, 异常点字典)
    """
    df_clean = data.copy()
    outliers_dict = {}  # 存储每列的异常点索引

    for col in df_clean.columns:
        if col == 'timestamp':
            continue

        if df_clean[col].isnull().all():
            continue

        # 提取有效数据
        valid_mask = df_clean[col].notna()
        valid_data = df_clean.loc[valid_mask, col].values.reshape(-1, 1)

        if len(valid_data) < 10:
            continue

        # 使用Isolation Forest进行异常检测
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        predictions = iso_forest.fit_predict(valid_data)

        # 记录异常点的原始索引
        outlier_mask = predictions == -1
        if outlier_mask.any():
            # 获取原始DataFrame中的索引位置
            valid_indices = df_clean.index[valid_mask].tolist()
            outlier_indices = [valid_indices[i] for i, is_outlier in enumerate(outlier_mask) if is_outlier]
            outliers_dict[col] = outlier_indices

            # 将异常值替换为该列的中位数
            median_val = np.median(valid_data[~outlier_mask])
            df_clean.loc[outlier_indices, col] = median_val

            print(f"  列 '{col}': 检测到 {len(outlier_indices)} 个异常点")

    return df_clean, outliers_dict

def visualize_timeseries_with_outliers(data_original, data_cleaned, outliers_dict, title_prefix=""):
    """可视化每列时序数据，并标记异常点"""
    cols_to_plot = [col for col in data_original.columns if col != 'timestamp']
    n_cols = len(cols_to_plot)
    n_rows = (n_cols + 2) // 3  # 每行3个子图

    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

    for idx, col in enumerate(cols_to_plot):
        ax = axes[idx]

        # 绘制原始数据（浅色）
        ax.plot(data_original['timestamp'], data_original[col],
                linewidth=1, alpha=0.3, color='gray', label='Original')

        # 绘制清洗后的数据
        ax.plot(data_cleaned['timestamp'], data_cleaned[col],
                linewidth=1.5, color='blue', label='Cleaned')

        # 标记异常点
        if col in outliers_dict and len(outliers_dict[col]) > 0:
            outlier_indices = outliers_dict[col]
            outlier_times = data_original.loc[outlier_indices, 'timestamp']
            outlier_values = data_original.loc[outlier_indices, col]
            ax.scatter(outlier_times, outlier_values,
                      color='red', s=30, marker='x',
                      label=f'Outliers ({len(outlier_indices)})', zorder=5)

        ax.set_title(f'{title_prefix}{col}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        ax.legend(loc='best', fontsize=8)

    # 隐藏多余的子图
    for idx in range(len(cols_to_plot), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    return fig

# ========== 4. 准备预测用的数据框 ==========

def prepare_forecast_data(df_processed, target_col='小时平均TI'):
    """
    准备用于Chronos-2预测的数据框
    Chronos-2使用predict_df方法，需要长格式的DataFrame
    """
    # 添加item_id列（单一时间序列组）
    context_df = df_processed.copy()
    context_df['item_id'] = 'bf1_series'

    # 重新排列列顺序：item_id, timestamp, target, covariates
    cols = ['item_id', 'timestamp', target_col]
    # 添加其他协变量（除了目标列）
    covariate_cols = [col for col in context_df.columns
                     if col not in ['item_id', 'timestamp', target_col]]
    cols.extend(covariate_cols)

    context_df = context_df[cols]

    return context_df

def make_prediction(pipeline, context_df, target_col='小时平均TI', prediction_length=16):
    """使用Chronos-2的predict_df方法进行预测"""

    try:
        # 使用predict_df方法进行预测
        # Chronos-2会自动使用所有其他列作为协变量来预测目标列
        forecast_df = pipeline.predict_df(
            context_df,
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column='item_id',
            timestamp_column='timestamp',
            target=target_col
        )

        print(f"\n预测结果数据框形状: {forecast_df.shape}")
        print(f"预测结果列名: {forecast_df.columns.tolist()}")

        # forecast_df包含: item_id, timestamp, target_name, predictions, 0.1, 0.5, 0.9
        # 重命名列以便使用
        result_df = forecast_df[['timestamp', 'predictions', '0.1', '0.5', '0.9']].copy()
        result_df.columns = ['timestamp', 'median', 'q10', 'q50', 'q90']

        return result_df

    except Exception as e:
        print(f"预测失败: {e}")
        print("详细错误信息:")
        import traceback
        traceback.print_exc()
        return None

# ========== 新增: 滚动回测函数 ==========
def rolling_backtest(pipeline, df_processed, target_col='小时平均TI',
                     context_length=512, prediction_length=16, step_size=4):
    """
    滚动回测
    参数:
        pipeline: Chronos模型
        df_processed: 预处理后的数据
        target_col: 目标列名
        context_length: 历史数据窗口长度 (512)
        prediction_length: 预测长度 (16)
        step_size: 滑动步长 (4)
    返回:
        拼接后的预测结果DataFrame
    """
    print("\n" + "=" * 80)
    print(f"开始滚动回测: 窗口={context_length}, 预测={prediction_length}, 步长={step_size}")
    print("=" * 80)

    all_predictions = []
    total_data_len = len(df_processed)

    # 计算可以进行多少次滚动预测
    max_start_idx = total_data_len - context_length - prediction_length

    if max_start_idx < 0:
        print(f"警告: 数据长度不足以进行滚动回测")
        return None

    # 滚动窗口
    start_idx = 0
    iteration = 0

    while start_idx <= max_start_idx:
        iteration += 1
        end_idx = start_idx + context_length

        print(f"\n迭代 {iteration}: 使用数据 [{start_idx}:{end_idx}] 预测未来 {prediction_length} 步")

        # 提取当前窗口的数据
        window_data = df_processed.iloc[start_idx:end_idx].copy().reset_index(drop=True)

        # 准备预测数据
        context_df = prepare_forecast_data(window_data, target_col=target_col)

        # 进行预测
        forecast = make_prediction(
            pipeline,
            context_df,
            target_col=target_col,
            prediction_length=prediction_length
        )

        if forecast is not None:
            # 添加迭代信息
            forecast['iteration'] = iteration
            forecast['start_idx'] = start_idx
            forecast['end_idx'] = end_idx
            all_predictions.append(forecast)
            print(f"预测完成，中位数范围: [{forecast['median'].min():.2f}, {forecast['median'].max():.2f}]")
        else:
            print(f"迭代 {iteration} 预测失败")

        # 移动窗口
        start_idx += step_size

    if not all_predictions:
        print("没有成功的预测结果")
        return None

    # 拼接所有预测结果
    print("\n" + "=" * 80)
    print("拼接预测结果...")
    print("=" * 80)

    # 取每次预测的前4个数据点（除了最后一次取全部）
    stitched_predictions = []

    for i, pred_df in enumerate(all_predictions):
        if i < len(all_predictions) - 1:
            # 非最后一次迭代：取前4个数据点
            stitched_predictions.append(pred_df.iloc[:step_size].copy())
            print(f"迭代 {i+1}: 取前 {step_size} 个预测点")
        else:
            # 最后一次迭代：取全部数据点
            stitched_predictions.append(pred_df.copy())
            print(f"迭代 {i+1} (最后): 取全部 {len(pred_df)} 个预测点")

    # 拼接
    final_forecast = pd.concat(stitched_predictions, ignore_index=True)

    print(f"\n最终拼接后预测数据形状: {final_forecast.shape}")
    print(f"总预测点数: {len(final_forecast)}")

    return final_forecast

# ========== 5. 方案一：完整预处理 + 异常检测 + 滚动回测 ==========
print("\n" + "=" * 80)
print("方案一：空值插值 + 异常检测 + 滚动回测")
print("=" * 80)

# 插值处理
df_plan1 = interpolate_data(df)
print(f"\n插值后缺失值: {df_plan1.isnull().sum().sum()}")

# 保存原始插值数据用于可视化对比
df_plan1_original = df_plan1.copy()

# 异常检测和去噪
print("\n进行异常检测...")
df_plan1, outliers_dict_plan1 = detect_outliers_per_column(df_plan1, contamination=0.05)
print(f"异常检测完成，共检测到 {sum(len(v) for v in outliers_dict_plan1.values())} 个异常点")

# 可视化所有时序数据（原始+清洗后+异常点标记）
print("\n生成时序数据可视化...")
fig1 = visualize_timeseries_with_outliers(
    df_plan1_original,
    df_plan1,
    outliers_dict_plan1,
    title_prefix="方案一 - "
)
plt.savefig('./visualization/plan1_timeseries_visualization.png',
            dpi=150, bbox_inches='tight')
print("时序可视化已保存")
plt.close()

# 滚动回测预测
forecast_plan1 = rolling_backtest(
    pipeline,
    df_plan1,
    target_col='小时平均TI',
    context_length=512,
    prediction_length=16,
    step_size=1
)

if forecast_plan1 is not None:
    print("\n方案一滚动回测完成")
    print(forecast_plan1.head(20))
else:
    print("方案一滚动回测失败")

# ========== 6. 方案二：简化预处理 + 滚动回测 ==========
print("\n" + "=" * 80)
print("方案二：空值插值（无异常检测）+ 滚动回测")
print("=" * 80)

# 仅插值处理
df_plan2 = interpolate_data(df)
print(f"\n插值后缺失值: {df_plan2.isnull().sum().sum()}")

# 滚动回测预测
forecast_plan2 = rolling_backtest(
    pipeline,
    df_plan2,
    target_col='小时平均TI',
    context_length=512,
    prediction_length=16,
    step_size=1
)

if forecast_plan2 is not None:
    print("\n方案二滚动回测完成")
    print(forecast_plan2.head(20))
else:
    print("方案二滚动回测失败")

# ========== 7. 合并历史数据和预测结果，生成最终可视化 ==========
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if forecast_plan1 is not None and forecast_plan2 is not None:
    print("\n" + "=" * 80)
    print("正在使用 Plotly 生成交互式预测可视化")
    print("=" * 80)

    # 1. 使用完整的插值数据作为历史数据
    historical_data = df_plan1[['timestamp', '小时平均TI']].copy()
    historical_data.columns = ['timestamp', 'value']

    # bf2 数据也进行插值处理
    bf2 = bf2_ori.copy()
    bf2.iloc[:, 0] = pd.to_datetime(bf2.iloc[:, 0])
    bf2 = bf2.rename(columns={bf2.columns[0]: 'timestamp'})
    bf2 = interpolate_data(bf2)





    # 2. 初始化画布
    fig = go.Figure()

    # 3. 绘制完整的插值历史数据
    fig.add_trace(go.Scatter(
        x=historical_data['timestamp'],
        y=historical_data['value'],
        mode='lines',
        name='历史数据 (插值后)',
        line=dict(color='blue', width=1.5),
        opacity=0.7
    ))

    # 4. 绘制方案一：中值曲线及 80% 置信区间 (q10-q90)
    # 绘制置信区间（利用 fill='toself'）
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_plan1['timestamp'], forecast_plan1['timestamp'][::-1]]),
        y=pd.concat([forecast_plan1['q90'], forecast_plan1['q10'][::-1]]),
        fill='toself',
        fillcolor='rgba(255, 0, 0, 0.2)',
        line=dict(color='rgba(255, 255, 255, 0)'),
        hoverinfo="skip",
        showlegend=True,
        name='方案一 80% 置信区间'
    ))

    fig.add_trace(go.Scatter(
        x=forecast_plan1['timestamp'],
        y=forecast_plan1['median'],
        mode='lines+markers',
        name='方案一预测 (含异常检测+滚动回测)',
        line=dict(color='red', width=2),
        marker=dict(size=6, symbol='circle')
    ))



    # 7. 添加预测起始垂直线
    last_timestamp = historical_data['timestamp'].iloc[-1]
    fig.add_vline(x=last_timestamp, line_width=2, line_dash="dash", line_color="gray")

    # 8. 设置布局与样式
    fig.update_layout(
        title={
            'text': "小时平均TI (历史插值数据 + 异常检测 + 滚动预测)",
            'y':0.95, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top',
            'font': dict(size=18)
        },
        xaxis_title="时间戳",
        yaxis_title="小时平均TI",
        hovermode="x unified", # 悬停时显示该时间点所有数据
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        template="plotly_white",
        width=1400,
        height=700
    )

    # 9. 保存与显示
    # 保存为交互式 HTML 文件
    fig.write_html('./visualization/1.html')
    print("最终预测对比交互图已保存为 HTML 文件")

    # 2. 初始化画布
    fig = go.Figure()

    # 5. 绘制方案二：中值曲线及 80% 置信区间
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_plan2['timestamp'], forecast_plan2['timestamp'][::-1]]),
        y=pd.concat([forecast_plan2['q90'], forecast_plan2['q10'][::-1]]),
        fill='toself',
        fillcolor='rgba(0, 128, 0, 0.2)',
        line=dict(color='rgba(255, 255, 255, 0)'),
        hoverinfo="skip",
        showlegend=True,
        name='方案二 80% 置信区间'
    ))

    fig.add_trace(go.Scatter(
        x=forecast_plan2['timestamp'],
        y=forecast_plan2['median'],
        mode='lines+markers',
        name='方案二预测 (仅插值+滚动回测)',
        line=dict(color='green', width=2),
        marker=dict(size=6, symbol='square')
    ))

    # 6. 绘制bf2真实数据（插值后）
    fig.add_trace(go.Scatter(
        x=bf2['timestamp'],
        y=bf2['小时平均TI'],
        mode='lines+markers',
        name='BF2真实数据 (插值后)',
        line=dict(color='orange', width=2, dash='dot'),
        marker=dict(size=5, symbol='diamond')
    ))


    # 7. 添加预测起始垂直线
    last_timestamp = historical_data['timestamp'].iloc[-1]
    fig.add_vline(x=last_timestamp, line_width=2, line_dash="dash", line_color="gray")

    # 8. 设置布局与样式
    fig.update_layout(
        title={
            'text': "小时平均TI (历史插值数据 + 滚动预测)",
            'y':0.95, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top',
            'font': dict(size=18)
        },
        xaxis_title="时间戳",
        yaxis_title="小时平均TI",
        hovermode="x unified", # 悬停时显示该时间点所有数据
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        template="plotly_white",
        width=1400,
        height=700
    )

    # 9. 保存与显示
    # 保存为交互式 HTML 文件
    fig.write_html('./visualization/2.html')
    print("最终预测对比交互图已保存为 HTML 文件")

    # ========== 10. 保存预测结果到CSV ==========
    print("\n保存预测结果...")

    # 保存方案一结果
    forecast_plan1.to_csv('./visualization/forecast_plan1_rolling.csv', index=False)
    print("方案一滚动回测预测结果已保存: forecast_plan1_rolling.csv")

    # 保存方案二结果
    forecast_plan2.to_csv('./visualization/forecast_plan2_rolling.csv', index=False)
    print("方案二滚动回测预测结果已保存: forecast_plan2_rolling.csv")

    # 保存完整历史数据（插值后）
    historical_data.to_csv('./visualization/historical_data_interpolated.csv', index=False)
    print("历史数据（插值后）已保存: historical_data_interpolated.csv")

    # ========== 11. 输出总结 ==========
    print("\n" + "=" * 80)
    print("滚动回测预测任务完成!")
    print("=" * 80)
    print("\n生成的文件:")
    print("1. plan1_timeseries_visualization.png - 方案一所有变量时序可视化（含异常点标记）")
    print("2. final_forecast_comparison.html - 最终滚动回测预测对比图（交互式）")
    print("3. forecast_plan1_rolling.csv - 方案一滚动回测预测结果")
    print("4. forecast_plan2_rolling.csv - 方案二滚动回测预测结果")
    print("5. historical_data_interpolated.csv - 历史数据（插值后）")

    print("\n预测结果对比:")
    print("\n方案一 (含异常检测+滚动回测) - 前20行:")
    print(forecast_plan1[['timestamp', 'median', 'iteration']].head(20).to_string(index=False))

    print("\n方案二 (仅插值+滚动回测) - 前20行:")
    print(forecast_plan2[['timestamp', 'median', 'iteration']].head(20).to_string(index=False))

    print("\nBF2真实数据（插值后）- 前20行:")
    print(bf2[['timestamp', '小时平均TI']].head(20).to_string(index=False))

    print("\n" + "=" * 80)
else:
    print("\n滚动回测预测失败，请检查数据格式和模型配置")