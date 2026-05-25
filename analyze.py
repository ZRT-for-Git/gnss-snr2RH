# =============================================================================
# GNSS-IR vs Tide Gauge
#
# 功能
# -----------------------------------------------------------------------------
# 读取:
#   results/{station}/{year}/{doy}.txt
#
# 对比:
#   input/{station}/tide/{year}/208-215.csv
#
# 绘制:
#   - GNSS-IR RH 散点
#   - 验潮站水位曲线
#   - 天文潮曲线（可选）
#
# 使用方式
# -----------------------------------------------------------------------------
# 直接修改下面“用户参数区”即可运行:
#
#   station     : 四字符测站名
#   year        : 年份
#   doy_start   : 起始年积日
#   doy_end     : 结束年积日
#   decenter    : 是否去均值
#
# decenter:
#   False -> 原始双 y 轴
#   True  -> 各自减均值，观察变化相关性（推荐）
#
# 输出:
#   results/{station}/{year}/
#
# =============================================================================

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from datetime import datetime, timedelta


CONFIG_FILE = 'input/station_configs.json'


def _get_station_config(site: str) -> dict:
    """读取测站配置文件，返回该站配置字典（不存在返回空 dict）。"""
    if not os.path.isfile(CONFIG_FILE):
        return {}
    with open(CONFIG_FILE) as f:
        all_cfg = json.load(f)
    return all_cfg.get(site[:4].lower(), {})


# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------
FREQ_TO_SYSTEM = {
    1: 'GPS', 2: 'GPS', 5: 'GPS', 20: 'GPS',
    101: 'GLONASS', 102: 'GLONASS', 105: 'GLONASS',
    201: 'Galileo', 205: 'Galileo',
    206: 'Galileo', 207: 'Galileo', 208: 'Galileo',
    301: 'BDS', 302: 'BDS', 305: 'BDS', 306: 'BDS', 307: 'BDS',
    401: 'QZSS', 402: 'QZSS', 405: 'QZSS',
    501: 'NavIC',
}

FREQ_TO_BAND = {
    1: 'L1', 2: 'L2', 20: 'L2C', 5: 'L5',
    101: 'L1', 102: 'L2', 105: 'L5',
    201: 'E1', 205: 'E5a', 206: 'E6', 207: 'E5b', 208: 'E5 AltBOC',
    301: 'B1', 302: 'B1C/B1-2', 305: 'B2a', 306: 'B3', 307: 'B2b',
    401: 'L1', 402: 'L2', 405: 'L5',
    501: 'L5',
}

BAND_COLORS = {
    1: '#E41A1C', 2: '#377EB8', 20: '#4DAF4A', 5: '#FF7F00',
    101: '#1F78B4', 102: '#E31A1C', 105: '#33A02C',
    201: '#E41A1C', 205: '#377EB8', 206: '#4DAF4A', 207: '#984EA3', 208: '#FF7F00',
}

SYSTEM_COLORS = {
    'GPS': '#2166AC',
    'GLONASS': '#D6604D',
    'Galileo': '#4DAF4A',
    'BDS': '#984EA3',
}

SYSTEM_MARKERS = {
    'GPS': 'o',
    'GLONASS': '^',
    'Galileo': 's',
    'BDS': 'D',
}

SYSTEM_ORDER = ['GPS', 'GLONASS', 'Galileo', 'BDS']

TIDE_COLOR = '#7BA4A0'
ASTRO_COLOR = '#E69F00'


# -----------------------------------------------------------------------------
# 工具函数
# -----------------------------------------------------------------------------
def doy_to_datetime(year, doy, utc_hours):

    base = datetime(year, 1, 1) + timedelta(days=doy - 1)

    return base + timedelta(hours=utc_hours)


# -----------------------------------------------------------------------------
# 读取 GNSS-IR
# -----------------------------------------------------------------------------
def read_gnssir(station, year, doys, results_root='results'):

    rows = []

    base = os.path.join(results_root, station, str(year))

    for doy in doys:

        path = os.path.join(base, f'{doy}.txt')

        if not os.path.isfile(path):
            print(f'[warn] missing: {path}')
            continue

        with open(path) as f:

            for line in f:

                if not line.strip() or line.startswith('%'):
                    continue

                parts = line.split()

                if len(parts) < 12:
                    continue

                try:
                    yr = int(parts[0])
                    d = int(parts[1])
                    rh = float(parts[2])
                    sat = int(parts[3])
                    utc = float(parts[4])
                    freq = int(parts[10])

                except:
                    continue

                rows.append({
                    'time': doy_to_datetime(yr, d, utc),
                    'RH': rh,
                    'sat': sat,
                    'freq': freq,
                    'system': FREQ_TO_SYSTEM.get(freq, f'freq{freq}')
                })

    if not rows:
        raise ValueError('No GNSS-IR data loaded')

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 读取验潮站
# -----------------------------------------------------------------------------
def read_tide(tide_file):

    df = pd.read_csv(tide_file)

    date_col = [c for c in df.columns if 'date' in c.lower()][0]
    time_col = [c for c in df.columns if 'time' in c.lower()][0]

    verified_col = [
        c for c in df.columns
        if 'verified' in c.lower()
    ][0]

    predicted_col = [
        c for c in df.columns
        if 'predicted' in c.lower()
    ][0]

    df['time'] = pd.to_datetime(
        df[date_col] + ' ' + df[time_col]
    )

    df['water_level_m'] = (
        pd.to_numeric(df[verified_col], errors='coerce') * 0.3048
    )

    df['astro_m'] = (
        pd.to_numeric(df[predicted_col], errors='coerce') * 0.3048
    )

    return df[['time', 'water_level_m', 'astro_m']].dropna()


# -----------------------------------------------------------------------------
# 绘图
# -----------------------------------------------------------------------------
def plot_comparison(
    gnss,
    tide,
    station,
    year,
    output=None,
    decenter=True,
    station_height=None,
    show_astro=True,
    system_filter=None,
):

    fig, ax = plt.subplots(figsize=(14, 5))

    # GNSS RH → 水位 (= 站高 - RH)
    if decenter:
        gnss_wl = (gnss['RH'].mean() - gnss['RH']).values
        tide_wl = tide['water_level_m'].values - tide['water_level_m'].mean()
        astro_wl = tide['astro_m'].values - tide['astro_m'].mean()
        ylabel = 'Water Level Anomaly (m)'
        suffix = ' (Anomaly)'
    else:
        if station_height is None:
            raise ValueError("decenter=False 时需要提供 station_height")
        gnss_wl = (station_height - gnss['RH']).values
        tide_wl = tide['water_level_m'].values
        astro_wl = tide['astro_m'].values
        ylabel = 'Water Level (m)'
        suffix = ''

    # GNSS scatter
    if system_filter:
        sub = gnss[gnss['system'] == system_filter]
        for freq in sorted(sub['freq'].unique()):
            band = sub[sub['freq'] == freq]
            label = FREQ_TO_BAND.get(freq, str(freq))
            ax.scatter(
                band['time'],
                gnss_wl[band.index],
                c=BAND_COLORS.get(freq, '#333333'),
                s=10,
                alpha=0.65,
                edgecolors='none',
                label=label,
            )
    else:
        for sys_name in SYSTEM_ORDER:
            if sys_name not in gnss['system'].unique():
                continue
            sub = gnss[gnss['system'] == sys_name]
            ax.scatter(
                sub['time'],
                gnss_wl[sub.index],
                c=SYSTEM_COLORS[sys_name],
                marker=SYSTEM_MARKERS[sys_name],
                s=10,
                alpha=0.65,
                edgecolors='none',
                label=sys_name,
            )

    # Tide gauge
    ax.plot(
        tide['time'],
        tide_wl,
        color=TIDE_COLOR,
        linewidth=0.9,
        alpha=0.85,
        label='Tide gauge',
    )

    # Astro tide
    if show_astro:

        ax.plot(
            tide['time'],
            astro_wl,
            color=ASTRO_COLOR,
            linestyle='--',
            linewidth=0.9,
            alpha=0.85,
            label='Astro tide',
        )

    # Labels
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel(ylabel)

    sys_tag = f' — {system_filter}' if system_filter else ''
    ax.set_title(f'{station.upper()} — {year}{sys_tag}{suffix}', fontsize=13, fontweight='bold')

    ax.set_xlim(
        tide['time'].min(),
        tide['time'].max()
    )

    ax.grid(
        True,
        linestyle='--',
        linewidth=0.4,
        alpha=0.4
    )

    locator = mdates.AutoDateLocator(
        minticks=5,
        maxticks=12
    )

    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(locator)
    )

    # Legend
    ax.legend(
        loc='upper right',
        fontsize=9,
        framealpha=0.9,
        ncol=2,
    )

    fig.tight_layout()

    # Save
    if output:

        fig.savefig(
            output,
            dpi=300,
            bbox_inches='tight'
        )

        print(f'[save] {output}')

    plt.show()


# -----------------------------------------------------------------------------
# 主流程
# -----------------------------------------------------------------------------
def main(
    station='hnlc',
    year=2025,
    doy_start=208,
    doy_end=215,
    tide_file=None,
    output=None,
    decenter=True,
    show_astro=True,
):

    doys = list(range(doy_start, doy_end + 1))

    # 自动 tide 路径
    if tide_file is None:

        tide_file = os.path.join(
            'input',
            station,
            'tide',
            str(year),
            f'{doy_start:03d}-{doy_end:03d}.csv'
        )

    # 自动 output 路径
    if output is None:

        out_dir = os.path.join(
            'results',
            station,
            str(year)
        )

        os.makedirs(out_dir, exist_ok=True)

        output = os.path.join(
            out_dir,
            f'{station}_{year}_'
            f'{doy_start:03d}-{doy_end:03d}'
            f'{"_anomaly" if decenter else ""}.png'
        )

    # 绝对水位模式从配置文件读取站高
    station_height = None
    if not decenter:
        cfg = _get_station_config(station)
        station_height = cfg.get('height')
        if station_height is None:
            raise ValueError(
                f"测站 {station} 未设置 height，请配置后再用 decenter=False：\n"
                f"  python station_cfg.py edit {station}"
            )

    print(f'\nStation : {station}')
    print(f'Year    : {year}')
    print(f'DOY     : {doy_start}-{doy_end}')
    print(f'Tide    : {tide_file}')
    if station_height is not None:
        print(f'Station height : {station_height} m')

    gnss = read_gnssir(station, year, doys)
    tide = read_tide(tide_file)

    print(f'GNSS pts: {len(gnss)}')
    print(f'Tide pts: {len(tide)}')

    plot_comparison(
        gnss,
        tide,
        station,
        year,
        output=output,
        decenter=decenter,
        station_height=station_height,
        show_astro=show_astro,
    )

    # 分别画 GPS、GLONASS、Galileo 分波段结果
    for sys_name in ['GPS', 'GLONASS', 'Galileo']:
        if sys_name not in gnss['system'].unique():
            continue
        sys_output = output.replace('.png', f'_{sys_name}.png') if output else None
        plot_comparison(
            gnss,
            tide,
            station,
            year,
            output=sys_output,
            decenter=decenter,
            station_height=station_height,
            show_astro=show_astro,
            system_filter=sys_name,
        )


# =============================================================================
# 用户参数区（直接修改这里）
# =============================================================================
if __name__ == '__main__':

    station = 'hnlc'
    year = 2025

    doy_start = 208
    doy_end = 215

    tide_file = None
    output = None

    decenter = False
    show_astro = True

    main(
        station=station,
        year=year,
        doy_start=doy_start,
        doy_end=doy_end,
        tide_file=tide_file,
        output=output,
        decenter=decenter,
        show_astro=show_astro,
    )