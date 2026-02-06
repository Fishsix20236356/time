import pandas as pd
import json
import os

# 文件路径
FILE_PATH = './json/ztbf178d4fbd091d783.json'

def check_time_continuity():
    # 1. 检查文件是否存在
    if not os.path.exists(FILE_PATH):
        print(f"❌ 错误: 找不到文件 {FILE_PATH}")
        return

    print(f"正在读取文件: {FILE_PATH} ...")

    try:
        # 2. 读取 JSON 数据
        with open(FILE_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 转换为 DataFrame
        df = pd.DataFrame(data)

        # 确保 time 列是 datetime 类型
        df['time'] = pd.to_datetime(df['time'])

        # 按时间排序（防止原始数据乱序）
        df = df.sort_values('time').reset_index(drop=True)

        # 3. 显示时间范围
        start_time = df['time'].min()
        end_time = df['time'].max()
        total_rows = len(df)

        print("-" * 50)
        print(f"数据统计:")
        print(f"数据总条数: {total_rows}")
        print(f"开始时间: {start_time}")
        print(f"结束时间: {end_time}")
        print(f"总跨度: {end_time - start_time}")
        print("-" * 50)

        # 4. 计算时间差，寻找缺失
        # 计算当前行与上一行的时间差（小时）
        # shift(1) 是向下平移一位，即获取“上一行”的时间
        df['time_diff_hours'] = (df['time'] - df['time'].shift(1)).dt.total_seconds() / 3600

        # 正常情况下，小时级数据的差值应该是 1.0
        # 缺失计算：如果两点间隔 101 小时，说明中间缺了 100 个点 (101 - 1)
        # 阈值设置：如果 (差值 - 1) >= 100，即视为有 100 小时以上的连续空缺
        gap_threshold = 100
        missing_data = df[df['time_diff_hours'] > (gap_threshold + 1)].copy()

        if len(missing_data) > 0:
            print(f"⚠️ 发现 {len(missing_data)} 处连续缺失超过 {gap_threshold} 小时的数据段：")
            print(f"{'缺失开始(断点后)':<25} | {'缺失结束(断点前)':<25} | {'缺失小时数':<10}")
            print("-" * 70)

            for index, row in missing_data.iterrows():
                # 断点结束时间（当前行时间）
                gap_end = row['time']
                # 断点开始时间（上一行时间 + 1小时）
                # 注意：row['time'] 是断层后的第一个点，上一行是断层前的最后一个点
                prev_time = df.loc[index - 1, 'time']

                # 计算实际丢失的小时数
                missing_count = int(row['time_diff_hours'] - 1)

                print(f"{str(prev_time):<25} | {str(gap_end):<25} | {missing_count} 小时")
        else:
            print(f"✅ 数据连续性良好，未发现超过 {gap_threshold} 小时的连续空缺。")

    except Exception as e:
        print(f"处理数据时发生错误: {e}")

if __name__ == "__main__":
    check_time_continuity()