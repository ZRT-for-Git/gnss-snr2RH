# GNSS-IR 反射高度反演算法流程

## 总览

从原始 SNR 文件到反射高度 (Reflector Height, RH) 的完整流程分为 **6 个阶段**：

```
RINEX观测文件  →  [rinex2snr]  →  SNR文件  →  [process/gnssir]  →  LSP结果(RH)
```

`process.py:main()` 是批量处理的入口，核心工作在 `gnssir.py:gnssir()` 中完成。

---

## 阶段 1：配置加载与参数组装

**入口**: `process.py:main()` → `load_station_config()` → `u.gnssir_input()`

1. 从 `input/station_configs.json` 读取测站配置（e1/e2高度角范围、h1/h2反射高度范围、频率列表等）
2. `u.gnssir_input()` 组装完整的 `lsp` 参数字典，包括：
   - 测站坐标（lat/lon/ht）、大地水准面修正
   - 质量控制参数（peak2noise、ampl、ediff、delTmax）
   - 折射模型选择（refr_model: 0-6）
   - 方位角区间（azlist2）、高度角区间（ellist）
   - 频率列表（freqs）及对应的振幅阈值（reqAmp）

---

## 阶段 2：SNR 数据读取与预处理

**入口**: `gnssir.py:gnssir()` → `r.extract_arcs_from_station()` → `r.read_snr()`

### 2.1 读取 SNR 文件

`readsnr.py:read_snr()` 负责加载 SNR 文件（`.snr66` 等格式）：

- SNR 文件格式：每行 `[sat, ele, azi, seconds, edot, S6, S1, S2, S5, S7, S8]`
- S1–S8 对应不同频段的 SNR 观测值（单位：dB-Hz）
- 过滤 `ele > 0` 的数据（仅保留正高度角）
- 可选：若 `buffer_hours > 0`，从相邻天读取跨天弧段数据，时间标签调整（前一天 `< 0`，后一天 `> 86400`）

### 2.2 折射修正（可选）

`readsnr.py:apply_refraction()` → `at_correct.py:correct_elevations()`

若 `lsp['refraction'] = True`，对高度角进行大气折射修正，支持 6 种模型：

| 模型 | 方法 | 时间变化 |
|------|------|----------|
| 0 | 无修正 | - |
| 1 | Bennett 弯曲角模型 | 无 |
| 2 | Bennett 弯曲角模型 | 有 |
| 3 | Ulich 弯曲角模型 | 无 |
| 4 | Ulich 弯曲角模型 | 有 |
| 5 | NITE 等效角模型 (Peng 2023) | 有 |
| 6 | MPF 等效角模型 (Williams 2017) | 有 |

核心修正逻辑（以 Bennett 为例）：

```
corr_el = el + 510/(9/5*T+492) * P/1010.16 * 1/tan(el + 7.31/(el+4.4)) / 60
```

模型 5/6 更复杂，涉及 GPT2.1w 气象网格插值、Saastamoinen 天顶延迟、GMF 映射函数、以及等效高度角变换。

### 2.3 数据抽取（可选）

若 `dec > 1`，按秒数取样间隔保留数据行：`seconds % dec == 0`

---

## 阶段 3：弧段提取

**入口**: `readsnr.py:extract_arcs_from_station()` → `extract_arcs()`

### 3.1 频率-列映射

根据频率代码确定 SNR 列索引：

| 频率码 | 系统/频段 | SNR列 |
|--------|-----------|-------|
| 1 | GPS L1 | S1 (col 7) |
| 2/20 | GPS L2/L2C | S2 (col 8) |
| 5 | GPS L5 | S5 (col 9) |
| 201 | Galileo L1 | S1 (col 7) |
| 205 | Galileo L5 | S5 (col 9) |
| ... | ... | ... |

### 3.2 弧段检测

`readsnr.py:_detect_arc_boundaries()` 对每颗卫星的时间序列进行弧段切分：

1. **时间断点**：相邻观测时间间隔 `> 600s` 视为新弧段
2. **方向断点**：高度角变化方向反转处（由升转降或由降转升）
3. **最小点数**：每个弧段至少 `min_pts=20` 个点

### 3.3 弧段筛选

对每个弧段执行：

- **SNR 有效值过滤**：`snr > 1` 的点数 ≥ `min_pts`
- **高度角约束**：保留 `e1 < ele ≤ e2` 范围内的点，点数 ≥ 15
- **方位角合规**：弧段最低高度角处的方位角须在 `azlist` 指定区间内
- **计算元数据**：弧段类型（上升/下降）、时间戳、edot 因子等

### 3.4 直射信号去除（DC Removal）

`readsnr.py:remove_dc_component()`

核心操作——将 SNR 从 dB-Hz 转为线性单位后，用多项式拟合去除直射信号分量：

```
data_linear = 10^(SNR_dB / 20)          # dB → 线性
model = polyfit(ele, data_linear, polyV) # 多项式拟合（默认4阶）
detrended = data_linear - polyval(model, ele)
```

这一步的目的是分离出地表反射引起的干涉振荡信号。拟合在 `pele` 范围内进行，但对全弧段求值。

### 3.5 输出格式

每个弧段输出为 `(metadata, data)` 元组：

```python
metadata = {
    'sat', 'freq', 'arc_num', 'arc_type',     # 基本标识
    'ele_start', 'ele_end',                     # 高度角范围
    'az_min_ele', 'az_avg',                     # 方位角
    'time_start', 'time_end', 'arc_timestamp',  # 时间信息
    'num_pts', 'delT',                          # 点数与时长
    'edot_factor', 'cf',                        # 频率尺度参数
}

data = {
    'ele':  [...],   # 高度角 (deg)
    'azi':  [...],   # 方位角 (deg)
    'snr':  [...],   # 去趋势后的 SNR (V/V, 线性)
    'seconds': [...], # 天内秒数
}
```

---

## 阶段 4：Lomb-Scargle 周期图计算 (核心)

**入口**: `gnssir.py:retrieve_rh()` → `s.strip_compute()`

### 4.1 频率尺度变换

`sampling.py:get_ofac_hifac()` + `freq_out()`

将高度角转为 LSP 的频率轴（反射高度 RH）：

```
X = sin(ele_rad) / cf          # cf = wavelength/2 (GNSS载波半波长)
```

- `cf` = 波长/2，对 GPS L1 约 0.19m，L2 约 0.24m
- `ofac`（过采样因子）：由期望频率分辨率 `dP` 决定
- `hifac`（高频因子）：由最大反射高度 `maxH` 决定

LSP 频率轴 `px` 覆盖 `[1/W, maxH]`（单位：米，即反射高度 RH）。

### 4.2 Lomb-Scargle 周期图

`sampling.py:strip_compute()` 核心计算：

```python
x = sin(deg2rad(ele)) / cf     # 自变量：归一化 sin(高度角)
y = detrended_snr               # 因变量：去趋势 SNR
px = freq_out(x, ofac, hifac)   # 频率轴 (RH, 米)
LSP = lombscargle(x, y, 2π*px)  # Lomb-Scargle 周期图
pz = 2 * sqrt(LSP / N)          # 振幅谱 (V/V)
```

LSP 的优势在于可以直接处理非均匀采样数据——这正是 GNSS 弧段的特征。

### 4.3 峰值搜索

在 `[minH, maxH]` 范围内用 `scipy.signal.find_peaks` 搜索峰值：

```
peaks = find_peaks(pz, distance=10)   # 找局部峰值
maxF  = px[argmax(pz[peaks])]          # 最高峰的 RH 值
maxAmp = pz[argmax(pz[peaks])]         # 对应振幅
```

`maxF` 即为该弧段的反射高度 RH（单位：米）。

---

## 阶段 5：质量控制 (QC)

**入口**: `utils.py:check_arc_quality()`

对每个弧段的 LSP 结果进行多层过滤：

| 过滤器 | 条件 | 含义 |
|--------|------|------|
| ediff | `ele_start - e1 ≤ ediff` 且 `ele_end - e2 ≥ -ediff` | 弧段须覆盖要求的高度角范围 |
| tooclose | `RH` 不在 `[minH, maxH]` 边界 0.1m 内 | 避免边界效应 |
| noise | `Noise > 0` | 噪声须为正 |
| amp | `maxAmp > reqAmp` | 振幅须超过阈值 |
| pk_noise | `maxAmp/Noise > PkNoise` | 峰值信噪比 |
| delT | `delT ≤ delTmax` | 弧段时长限制 |

未通过 QC 的弧段被移至 `failQC` 目录；通过的弧段结果写入 LSP 结果文件。

---

## 阶段 6：重计算（Recompute，仅 mode=0 雪深模式）

**入口**: `gnssir.py:recompute()`

在初算 RH 基础上，通过寻找共同中心来约束峰值搜索范围，提高精度：

1. **计算中心 RH**：`compute_center()` 用 median+MAD 方法估计所有弧段 RH 的共同中心值
2. **约束重搜索**：`_refresh_one_arc()` 在 `[tv - band, tv + band]` 窗口内重新搜索峰值
3. **输出重算结果**：写入 `re/` 子目录

---

## 数据流示意图

```
input/{station}/snr/{year}/{station}{doy}0.{yy}.snr66
    │
    ▼
[read_snr] 加载 + 可选 buffer_hours 跨天
    │
    ▼
[apply_refraction] 大气折射修正 (可选, 6种模型)
    │
    ▼
[extract_arcs] 弧段检测与直射信号去除
    │  每颗卫星 → 检测弧段 → 高度角/方位角筛选 → 多项式去趋势
    │  输出: (metadata, data) 列表, 按频率分组
    ▼
[strip_compute] Lomb-Scargle 周期图
    │  ele → sin(ele)/cf → LSP → find_peaks → (RH, Amp)
    ▼
[check_arc_quality] 质量过滤
    │  ediff / tooclose / noise / amp / pk_noise / delT
    ▼
[recompute] 中心约束重计算 (可选, mode=0)
    │
    ▼
输出: output/{station}/{year}/results/{doy}.txt
      output/{station}/{year}/recomputed/{doy}_rec.txt (mode=0)
```

## 结果文件格式

LSP 结果文件每行 17 列：

```
year, doy, RH, sat, UTCtime, Azim, Amp, eminO, emaxO, NumbOf, freq, rise, EdotF, PkNoise, DelT, MJD, refr
```

核心字段：
- **RH** (col 3)：反射高度（米），即最终产品
- **Amp** (col 7)：LSP 振幅（V/V）
- **PkNoise** (col 14)：峰值信噪比
- **freq** (col 11)：频率代码
- **rise** (col 12)：1=上升弧段，-1=下降弧段

## 关键物理原理

GNSS-IR 利用的是 **多路径干涉效应**：

1. GNSS 天线同时接收直达信号和地面反射信号
2. 两路信号干涉在 SNR 中产生振荡，振荡频率与天线高度 H 相关
3. 去趋势后的 SNR 可表示为：

   ```
   δSNR = A·cos(4πH·sin(e)/λ + φ)
   ```

4. 以 `sin(e)` 为自变量做 LSP 分析，峰值频率 `f = 2H/λ`，故 `H = f × λ/2`
5. `cf = λ/2` 作为尺度因子，LSP 的 x 轴直接对应反射高度 H（米）
