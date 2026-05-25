"""
GNSS-IR 并行批量处理入口（macOS/Python3.12 稳定版）
"""

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import at_correct as a
import gnssir as g
import utils as u
import readsnr as r


# ---------------------------------------------------------------------------
# 单日处理
# ---------------------------------------------------------------------------

def process_one_day(year: int, doy: int, lsp: dict):

    site = lsp['site']

    if len(site) == 9:
        site = site[:4].lower()

    print("\n-------------------------------------------------------")
    print(f"Processing {site} for year {year} doy {doy}")
    print("-------------------------------------------------------")

    # GNSS-IR 核心
    g.gnssir(
        site,
        year,
        doy,
        lsp,
        snr_type=66,
        TrueV=lsp.get('TrueV', None)
    )

    return doy


# ---------------------------------------------------------------------------
# 串行模式（推荐先测试）
# ---------------------------------------------------------------------------

def run_serial(year: int, doys: list[int], lsp: dict):

    print("\nRunning in SERIAL mode\n")

    ok_days = []
    failed_days = []

    for doy in doys:

        try:
            process_one_day(year, doy, lsp)

            ok_days.append(doy)

            print(f"[done] doy={doy}")

        except Exception as e:

            failed_days.append((doy, repr(e)))

            print(f"\n[fail] doy={doy}")

            traceback.print_exc()

    return ok_days, failed_days


# ---------------------------------------------------------------------------
# 并行模式
# ---------------------------------------------------------------------------

def run_parallel(
    year: int,
    doys: list[int],
    lsp: dict,
    max_workers: int | None = None
):

    site = lsp['site']

    if len(site) == 9:
        site = site[:4].lower()

    lat = lsp['lat']
    lon = lsp['lon']

    # ---- 1. 折射文件 ----
    print("\nGenerating GPT correction file ...")

    a.station_gpt(site, lat, lon)

    # ---- 2. worker 数 ----
    if max_workers is None:
        cpu_n = os.cpu_count() or 4

        # macOS 不建议开太大
        max_workers = min(4, max(1, cpu_n - 1))

    print("\n================ CONFIG ================")
    print(f"Site        : {site}")
    print(f"Year        : {year}")
    print(f"DOY range   : {doys[0]} - {doys[-1]}")
    print(f"Workers     : {max_workers}")
    print("========================================")

    ok_days = []
    failed_days = []

    # ---- 3. 并行 ----
    with ProcessPoolExecutor(max_workers=max_workers) as executor:

        future_map = {
            executor.submit(process_one_day, year, doy, lsp): doy
            for doy in doys
        }

        for future in as_completed(future_map):

            doy = future_map[future]

            try:
                future.result()

                ok_days.append(doy)

                print(f"[done] doy={doy}")

            except Exception as e:

                failed_days.append((doy, repr(e)))

                print(f"\n[fail] doy={doy}")

                # 打印完整 traceback
                traceback.print_exc()

    return ok_days, failed_days


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def print_summary(ok_days, failed_days):

    ok_days.sort()

    failed_days.sort(key=lambda x: x[0])

    print("\n================ SUMMARY ================")

    print(f"Success: {len(ok_days)} day(s)")

    if ok_days:
        print("DOYs   :", ok_days)

    print(f"\nFailed : {len(failed_days)} day(s)")

    if failed_days:

        for doy, err in failed_days:

            print(f"\n  doy={doy}")
            print(f"  error={err}")


# ---------------------------------------------------------------------------
# 测站配置加载
# ---------------------------------------------------------------------------

CONFIG_FILE = 'input/station_configs.json'
DEFAULT_PARAMS = {
    'e1': 5.0, 'e2': 25.0,
    'h1': 0.5, 'h2': 8.0,
    'peak2noise': 2.7, 'ampl': 6.0,
    'freq': [1, 2, 20, 5],
    'azlist2': [0, 360],
    'refr_model': '1', 'dec': 1,
    'mode': None, 'useref': False,
}


def load_station_config(site: str) -> dict:
    """读取测站 LSP 参数配置，找不到则提示创建。"""
    site = site[:4].lower()

    if not os.path.isfile(CONFIG_FILE):
        print(f"[config] 文件不存在: {CONFIG_FILE}")
        print(f"[config] 请创建后再运行，或使用: python station_cfg.py create {site}")
        raise FileNotFoundError(f"测站配置文件不存在: {CONFIG_FILE}")

    with open(CONFIG_FILE) as f:
        all_cfg = json.load(f)

    if site in all_cfg:
        return all_cfg[site]

    print(f"\n[config] 未找到测站 {site} 的配置")
    print(f"[config] 可用测站: {', '.join(sorted(all_cfg))}")
    print(f"[config] 请先创建配置:")
    print(f"          python station_cfg.py create {site}")
    raise KeyError(f"测站 {site} 未配置")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main(
    site: str,
    year: int,
    st: int,
    ed: int,
    parallel: bool = False
):

    # 从配置文件加载测站 LSP 参数
    cfg = load_station_config(site)

    lsp = u.gnssir_input(
        site,
        e1=cfg.get('e1', DEFAULT_PARAMS['e1']),
        e2=cfg.get('e2', DEFAULT_PARAMS['e2']),
        h1=cfg.get('h1', DEFAULT_PARAMS['h1']),
        h2=cfg.get('h2', DEFAULT_PARAMS['h2']),
        peak2noise=cfg.get('peak2noise', DEFAULT_PARAMS['peak2noise']),
        ampl=cfg.get('ampl', DEFAULT_PARAMS['ampl']),
        freq=cfg.get('freq', DEFAULT_PARAMS['freq']),
        azlist2=cfg.get('azlist2', DEFAULT_PARAMS['azlist2']),
        refr_model=cfg.get('refr_model', DEFAULT_PARAMS['refr_model']),
        dec=cfg.get('dec', DEFAULT_PARAMS['dec']),
        mode=cfg.get('mode', DEFAULT_PARAMS['mode']),
        useref=cfg.get('useref', DEFAULT_PARAMS['useref']),
    )

    doys = list(range(st, ed + 1))

    # ------------------------------------------------
    # 推荐：
    # 先串行确认稳定
    # 再开 parallel=True
    # ------------------------------------------------

    if parallel:

        ok_days, failed_days = run_parallel(
            year,
            doys,
            lsp,
            max_workers=4
        )

    else:

        ok_days, failed_days = run_serial(
            year,
            doys,
            lsp
        )

    print_summary(ok_days, failed_days)


# ---------------------------------------------------------------------------
# 直接运行
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    main(
        site='hnlc',
        year=2025,
        st=208,
        ed=215,

        # 先 False
        parallel=True
    )