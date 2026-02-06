# 评估与可视化功能使用指南

## 快速开始

### 训练后自动评估

训练脚本会在训练完成后自动运行评估：

```bash
python train_joint.py --batch_size 24 --num_epochs 50
```

评估结果将保存在 `checkpoints/evaluation/` 目录。

### 独立评估

对已训练的模型进行评估：

```bash
# 完整评估（生成所有可视化）
python evaluate_joint.py \
    --checkpoint checkpoints/best_model.pt \
    --generate_all_plots \
    --save_predictions \
    --output_dir results
```

## 评估指标

- **MAE**: 平均绝对误差
- **RMSE**: 均方根误差
- **MAPE**: 平均绝对百分比误差
- **CRPS**: 连续排序概率得分
- **Coverage**: 预测区间覆盖率

## 可视化图表

评估后会生成以下图表：

1. **predictions_plot.png**: 预测样本与不确定性区间
2. **error_distribution.png**: 误差分布分析（4个子图）
3. **quantile_coverage.png**: 分位数覆盖率
4. **metrics_summary.png**: 指标汇总柱状图
5. **residuals_acf.png**: 残差自相关分析

## 详细文档

完整的使用说明和参数解释请参考：[评估流程文档.md](./评估流程文档.md)

## 依赖安装

```bash
pip install torch numpy pandas matplotlib scipy scikit-learn statsmodels tqdm
```
