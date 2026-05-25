# GNSS-IR 反演结果与验潮站数据对比绘图

## 概述

`analyze.py` 将 GNSS-IR 反演结果（反射高度 RH）与验潮站实测水位绘制在同一张图上，用于对比分析。

## 数据依赖

### GNSS-IR 反演结果

路径格式：`results/{station}/{year}/{doy}.txt`

### 验潮站 CSV

路径随意，CSV 须包含以下列（列名大小写不敏感）：

| 列名关键词 | 内容 | 单位 |
|---|---|---|
| `date` | 日期 | YYYY/MM/DD |
| `time` | 时间 (GMT) | HH:MM |
| `verified` | 实测水位 | 英尺（自动转米） |
| `predicted` | 天文潮预报 | 英尺（自动转米） |

## 使用方法

### 基本用法

```bash
python analyze.py --station hnlc --year 2025 --tide input/hnlc/tide/208-215.csv
```

### 完整参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--station` | str | `hnlc` | 四字符站名 |
| `--year` | int | `2025` | 年份 |
| `--doy-start` | int | `208` | 起始年积日 |
| `--doy-end` | int | `215` | 结束年积日 |
| `--tide` | str | `input/hnlc/tide/208-215.csv` | 验潮站 CSV 路径 |
| `--output` | str | `None` | 输出 PDF 路径（默认自动生成） |
| `--decenter` | flag | `False` | 去中心化：各自减均值后共用 y 轴 |
| `--no-astro` | flag | `True` | 不绘制天文潮预报曲线（默认绘制） |

### 示例

```bash
# 基础对比（双 y 轴，含天文潮）
python analyze.py --station hnlc --year 2025 --tide input/hnlc/tide/208-215.csv

# 去中心化模式，含天文潮
python analyze.py --station hnlc --year 2025 --tide input/hnlc/tide/208-215.csv --decenter

# 去中心化，隐藏天文潮
python analyze.py --station hnlc --year 2025 --tide input/hnlc/tide/208-215.csv --decenter --no-astro

# 指定 doy 范围和输出路径
python analyze.py --station hnlc --year 2025 --doy-start 208 --doy-end 215 \
    --tide input/hnlc/tide/208-215.csv --output results/hnlc/2025/comparison.pdf
```

## 输出说明

- **默认模式**（不加 `--decenter`）：双 y 轴，左轴为 Reflector Height (m)，右轴为 Water Level (m，反向)，潮位反转后 RH 与水位同向变化
- **去中心化模式**（加 `--decenter`）：各自减去均值后共用 y 轴 Anomaly (m)
- **天文潮曲线**：橙色虚线，与验潮实测同轴显示，观测值偏离预报值的部分即潮位异常
- 散点按卫星系统分色：GPS 蓝、GLONASS 红、Galileo 绿、BDS 紫
