"""Plot SNR data for a specific station, year, day, and satellite."""

import numpy as np
import matplotlib.pyplot as plt
import os
from utils import FileManagement


def plot_snr(station: str, year: int, doy: int, satellite: int,
             snr_type: int = 66, freq: int | None = None, save: bool = False):
    """
    Plot SNR vs elevation angle for a given satellite.

    Parameters
    ----------
    station : str  4-character station name (e.g. 'hnlc')
    year : int     Full year (e.g. 2025)
    doy : int      Day of year (1-366)
    satellite : int  Satellite PRN number
    snr_type : int  SNR file type suffix (default 66)
    freq : int or None  Frequency code to highlight:
                        1 (L1), 2/20 (L2/L2C), 5 (L5), 6 (E6), 7 (E5b), 8 (E5a+b)
                        None plots all available frequencies.
    save : bool     If True, save plot to output/ instead of showing.
    """
    # Use existing FileManagement to resolve the SNR file path (handles .gz too)
    fm = FileManagement(station, 'snr_file', year, doy, snr_type=snr_type)
    fname, snr_exists = fm.find_snr_file()
    if not snr_exists:
        print(f'SNR file not found for {station} {year} DOY {doy:03d}')
        return

    # Load data: columns = [sat, ele, azi, seconds, edot, S6, S1, S2, S5, S7, S8]
    data = np.loadtxt(fname)
    data = data[data[:, 1] > 0]  # positive elevation only

    # Filter satellite
    mask = data[:, 0].astype(int) == satellite
    if not mask.any():
        print(f'Satellite {satellite} not found in {fname}')
        return
    sat_data = data[mask]

    # Define frequency labels and column indices (0-based)
    freqs = [
        (1,  'L1',    6),
        (2,  'L2',    7),   # legacy L2; same col as L2C
        (20, 'L2C',   7),   # L2C shares column with L2
        (5,  'L5',    8),
        (6,  'E6/B3', 5),
        (7,  'E5b/B2', 9),
        (8,  'E5a+b', 10),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'{station.upper()}  {year} DOY {doy:03d}  PRN {satellite}')

    ele = sat_data[:, 1]
    seconds = sat_data[:, 3]

    for f_code, f_label, col_idx in freqs:
        snr = sat_data[:, col_idx]
        non_zero = snr > 1
        if not non_zero.any():
            continue
        if freq is not None and f_code != freq:
            continue

        label = f'{f_label} (freq {f_code})'
        ax1.plot(np.sin(np.radians(ele[non_zero])), snr[non_zero], '.', markersize=2, label=label)
        ax2.plot(seconds[non_zero] / 3600, snr[non_zero], '.', markersize=2, label=label)

    ax1.set_xlabel('sin(Elevation)')
    ax1.set_ylabel('SNR (V/V)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Time (hours UTC)')
    ax2.set_ylabel('SNR (V/V)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        outdir = f'output/{station}/{year}'
        os.makedirs(outdir, exist_ok=True)
        outpath = f'{outdir}/{station}_{year}_{doy:03d}_prn{satellite:02d}.png'
        plt.savefig(outpath, dpi=200)
        print(f'Saved: {outpath}')
    else:
        plt.show()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Plot SNR for a station/satellite')
    parser.add_argument('station', help='4-char station name')
    parser.add_argument('year', type=int, help='year')
    parser.add_argument('doy', type=int, help='day of year')
    parser.add_argument('satellite', type=int, help='satellite PRN number')
    parser.add_argument('--freq', type=int, default=None, help='frequency code to plot')
    parser.add_argument('--snr_type', type=int, default=66, help='SNR file type')
    parser.add_argument('--save', action='store_true', help='save to file instead of showing')
    args = parser.parse_args()
    plot_snr(args.station, args.year, args.doy, args.satellite,
             snr_type=args.snr_type, freq=args.freq, save=args.save)
