from io import BytesIO

import numpy as np
import os
import re
import glob
from datetime import datetime, timedelta
import utils as u
from typing import Optional, Union, List, Dict, Any
import at_correct as a
import sampling as s

# ----------------------------------------------------------------
# Add time-varying processing
# ----------------------------------------------------------------
def parse_snr_filename(obsfile:str):
    """
    Parse the SNR filename to extract the site, year, and day of year,
    snr types.

    Params:
    obsfile: str, the filename of the SNR data

    Returns:
    site: str, the site code
    year: int, the year
    doy: int, the day of year
    snr_type: int, the SNR types (e.g., 66)
    """
    basename = os.path.basename(obsfile) # alby1210.24.snr66
    station = basename[:4] # alby
    doy = int(basename[4:7]) # 121
    yy = int(basename[9:11]) # 24
    year = 2000 + yy if yy < 80 else 1900 + yy # handle Y2K
    snr_type = int(basename.split('.snr')[1]) # 66
    return station, year, doy, snr_type

def get_adjacent_doy(year:int, doy:int, offset:int):
    """
    Get the year/doy for adjacent day.

    Params:
    year: int, the year
    doy: int, the day of year
    offset: int, -1 for previous day, +1 for next day

    Returns:
    new_year: int, the year of the adjacent day
    new_doy: int, the day of year of the adjacent day
    """
    date = datetime(year, 1, 1) + timedelta(days=doy - 1 + offset)
    new_year = date.year
    new_doy = date.timetuple().tm_yday
    return new_year, new_doy

def load_snr_time_filtered(obsfile, sec_min=None, sec_max=None):
    """Load an SNR file, parsing only rows within a seconds-of-day window.

    Decompresses the full file (unavoidable for gzip), but only passes the
    matching rows to np.loadtxt, which is where most of the time is spent.

    Parameters
    ----------
    obsfile : str or Path
        Path to SNR file (plain text or .gz)
    sec_min : float or None
        Keep rows with seconds > sec_min. None means no lower bound.
    sec_max : float or None
        Keep rows with seconds < sec_max. None means no upper bound.

    Returns
    -------
    data : numpy array (N x cols) or None if no matching rows
    """
    obsfile = str(obsfile)

    with open(obsfile, 'rb') as f:
        raw = f.read()

    lines = raw.split(b'\n')
    data_lines = [l for l in lines if l and not l.startswith(b'%')]
    if not data_lines:
        return None

    # SNR files are sorted by time (column 3, 0-indexed).
    # Use binary search to find the start/end row indices.
    n = len(data_lines)

    def get_sec(idx):
        return float(data_lines[idx].split(None, 4)[3])

    start = 0
    end = n

    if sec_min is not None:
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if get_sec(mid) <= sec_min:
                lo = mid + 1
            else:
                hi = mid
        start = lo

    if sec_max is not None:
        lo, hi = start, n
        while lo < hi:
            mid = (lo + hi) // 2
            if get_sec(mid) < sec_max:
                lo = mid + 1
            else:
                hi = mid
        end = lo

    if start >= end:
        return None

    subset = b'\n'.join(data_lines[start:end])
    return np.loadtxt(BytesIO(subset))

def read_snr(obsfile:str, buffer_hours:float=0):
    """
    Read the SNR data for a given site and year.

    Params:
    obsfile: str, the filename of the SNR data
    buffer_hours: float, optional
        hours of data to include from adjacent days. If > 0, reads last
        buffer_hours from previous day and first buffer_hours from next day.
        Time tags are adjusted: prev day uses negative seconds, next day
        uses seconds > 86400. Default is 0 (single day only).
    """
    allGood = 1
    if os.path.isfile(obsfile):
        f = np.loadtxt(obsfile,comments='%')
    else:
        print('No SNR file found')
        allGood = 0
        return allGood, 0, 0, 0
    r,c = f.shape
    
    if (r > 0) & (c > 0):
        i= f[:,1] > 0
        f=f[i,:]
    if r == 0:
        print('No rows in this file!')
        allGood = 0
    if c == 0:
        print('No columns in this file!')
        allGood = 0
    
    if allGood and buffer_hours > 0:
        site, year, doy, snr_type = parse_snr_filename(obsfile)
        buffer_seconds = buffer_hours * 3600
        arrays2stack = []
        main_cols = c
        prev_loaded, next_loaded = False, False

        # Get prevoius day data
        prev_year, prev_doy = get_adjacent_doy(year, doy, -1)
        prev_obsfile, prev_snre = u.FileManagement(site, 'snr_file', prev_year, prev_doy, snr_type=snr_type).find_snr_file()
        if prev_snre:
            threshold = 86400 - buffer_seconds
            prev_data = load_snr_time_filtered(prev_obsfile, sec_min=threshold)
            if prev_data is not None:
                if prev_data.ndim == 1:
                    prev_data = prev_data.reshape(1, -1)
                if prev_data.shape[1] != main_cols:
                    print(f'Warning: Previous day SNR file has different column count ({prev_data.shape[1]} vs {main_cols}). Skipping.')
                else:
                    # Filter positive elevation, adjust time tags to negative seconds
                    mask = prev_data[:, 1] > 0
                    prev_data = prev_data[mask, :]
                    if prev_data.size > 0:
                        prev_data[:, 3] = prev_data[:, 3] - 86400
                        arrays2stack.append(prev_data)
                        prev_loaded = True
        # Add main day data
        arrays2stack.append(f)

        # Get next day data
        next_year, next_doy = get_adjacent_doy(year, doy, 1)
        next_obsfile, next_snre = u.FileManagement(site, 'snr_file', next_year, next_doy, snr_type=snr_type).find_snr_file()
        if next_snre:
            next_data = load_snr_time_filtered(next_obsfile, sec_max=buffer_seconds)
            if next_data is not None:
                if next_data.ndim == 1:
                    next_data = next_data.reshape(1, -1)
                if next_data.shape[1] != main_cols:
                    print(f'Warning: Next day SNR file has different column count ({next_data.shape[1]} vs {main_cols}). Skipping.')
                else:
                    # Filter positive elevation, adjust time tags past 86400
                    mask = next_data[:, 1] > 0
                    next_data = next_data[mask, :]
                    if next_data.size > 0:
                        next_data[:, 3] = next_data[:, 3] + 86400
                        arrays2stack.append(next_data)
                        next_loaded = True
        if len(arrays2stack) > 1:
            f = np.vstack(arrays2stack)
        r, c = f.shape
    return allGood, f, r, c

def decimate_snr(snrD:np.array, allGood:bool, dec:int):
    """
    Decimate the SNR data.

    Params:
    snrD: np.array, the SNR data
    allGood: bool, the SNR existence array
    dec: int, the decimation factor
    """
    if allGood and (dec != 1):
        print('Invoking decimation option')
        rem_arr = np.remainder( snrD[:,3], dec)
        iss =  (rem_arr == 0)
        snrD = snrD[iss,:]

    return snrD

def apply_refraction(snr_array:np.ndarray, lsp:dict, year:int, doy:int):
    """
    Apply refraction correction to the SNR data.

    Params:
    snr_array: np.ndarray, the SNR data array
    lsp: dict, the station analysis parameters
    year: int, the year of the data
    doy: int, the day of year of the data

    Returns:
    np.ndarray, the refraction-corrected SNR data array
    """
    corrected, valid_mask = a.correct_elevations(snr_array[:,1], lsp, year, doy)
    snr_array = snr_array.copy()
    snr_array[:, 1] = corrected
    return snr_array[valid_mask]

def _get_snr_column(freq: int):
    """
    Map frequency code to SNR column index

    SNR file format:
        1: sat, 2: ele, 3: azi, 4: seconds, 5: edot
        6: S6, 7: S1 (L1), 8: S2 (L2/L2C), 9: S5 (L5)
        10: S7 (E5b), 11: S8 (E5a+b)

    Docs: https://gnssrefl.readthedocs.io/en/latest/pages/file_structure.html#the-snr-data-format

    Params:
    freq : int, Frequency code (1, 2, 5, 20, 101, 102, 201, 205, 206, 207, 208, etc.)

    Returns:
    int, Column number (1-based) for the SNR data
    """
    # L1 frequencies -> S1 column (7)
    if freq in [1, 101, 201, 301]:
        return 7
    # L2/L2C frequencies -> S2 column (8)
    elif freq in [2, 20, 102, 302]:
        return 8
    # L5 frequencies -> S5 column (9)
    elif freq in [5, 205, 305]:
        return 9
    # E6/B3 frequencies -> S6 column (6)
    elif freq in [206, 306]:
        return 6
    # E5b/B2 frequencies -> S7 column (10)
    elif freq in [207, 307]:
        return 10
    # E5a+b frequencies -> S8 column (11)
    elif freq in [208, 308]:
        return 11
    else:
        raise ValueError(f"Unrecognized frequency code: {freq}")

def _parse_elevation_list(e1: float, e2: float, ellist: Optional[List[float]]):
    """
    Parse elevation angle parameters into list of (e1, e2) pairs.

    Params:
    e1: float, default minimum elevation angle
    e2: float, default maximum elevation angle
    ellist: list of float or None, elevation pairs as flat list [e1a, e2a, e1b, e2b, ...]

    Returns:
    list of (float, float), list of (min_elev, max_elev) tuples to process
    """
    if ellist is None or len(ellist) == 0:
        return [(e1, e2)]

    if len(ellist) % 2 != 0:
        raise ValueError(
            f"ellist must contain pairs of elevation angles, "
            f"got {len(ellist)} values (odd number)"
        )

    return [(ellist[i], ellist[i + 1]) for i in range(0, len(ellist), 2)]

def _freq_for_column_and_sat(column:int, sat:int, l2c_sats:Optional[set]=None, l5_sats:Optional[set]=None):
    """
    Map (SNR column, sat number) to user-facing freq code. 
    
    Returns None if invalid.
    """
    offset = (sat // 100) * 100
    # GPS special cases: L2C vs legacy L2, and L5 transmit check
    if offset == 0:
        if column == 8:
            return 20 if (l2c_sats is None or sat in l2c_sats) else 2
        if column == 9 and l5_sats is not None and sat not in l5_sats:
            return None
    COL_CONST_TO_FREQ = {
        (6, 200): 206, (6, 300): 306,
        (7, 0): 1, (7, 100): 101, (7, 200): 201, (7, 300): 301,
        (8, 0): 20, (8, 100): 102, (8, 300): 302,
        (9, 0): 5, (9, 200): 205, (9, 300): 305,
        (10, 200): 207, (10, 300): 307,
        (11, 200): 208, (11, 300): 308,
    }
    return COL_CONST_TO_FREQ.get((column, offset))

def _detect_arc_boundaries(ele: np.ndarray, azm: np.ndarray, seconds: np.ndarray,
                           e1: float, e2: float, sat: int, min_pts: int = 20, gap_time: float = 600
):
    """
    Detect arc boundaries based on time gaps and elevation direction changes.

    Params:
    ele : np.ndarray, elevation angles (degrees)
    azm : np.ndarray, azimuth angles (degrees)
    seconds : np.ndarray, seconds of day
    e1 : float, minimum elevation angle (degrees) for analysis
    e2 : float, maximum elevation angle (degrees) for analysis
    sat : int, satellite number
    min_pts : int, minimum points required per arc
    gap_time : float, time gap threshold for splitting arcs (seconds)

    Returns:
    list of tuples, each tuple is (start_idx, end_idx, sat, arc_num) for valid arcs
    """
    if len(ele) < min_pts:
        return []

    # Find breakpoints
    ddate = np.ediff1d(seconds)
    delv = np.ediff1d(ele)

    # Initialize with the last index
    bkpt = np.array([len(ddate)])

    # Add time gap breakpoints
    bkpt = np.append(bkpt, np.where(ddate > gap_time)[0])

    # Add elevation direction change breakpoints
    bkpt = np.append(bkpt, np.where(np.diff(np.sign(delv)))[0])

    # Remove duplicates and sort
    bkpt = np.unique(bkpt)
    bkpt = np.sort(bkpt)

    valid_arcs = []
    iarc = 0

    for ii in range(len(bkpt)):
        if ii == 0:
            sind = 0
        else:
            sind = bkpt[ii - 1] + 1
        eind = bkpt[ii] + 1

        arc_ele = ele[sind:eind]

        if len(arc_ele) == 0:
            continue

        # Check minimum point count
        if (eind - sind) < min_pts:
            continue

        iarc += 1
        valid_arcs.append((sind, eind, sat, iarc))

    return valid_arcs

def _remove_dc_component(ele: np.ndarray, snr: np.ndarray,
                         polyV: int, dbhz: bool, pele: Optional[List[float]] = None,
):
    """
    Remove direct signal component via polynomial fit.

    Params:
    ele : np.ndarray
        Elevation angles (degrees)
    snr : np.ndarray
        Raw SNR values
    polyV : int
        Polynomial order for DC removal
    dbhz : bool
        If True, keep SNR in dB-Hz; if False, convert to linear units first
    pele : list of float, optional
        Elevation angle range [min, max] for polynomial fit.
        If provided, the polynomial is fit on data within this range
        but evaluated (and removed) over the full arc.

    Returns:
    np.ndarray, detrended SNR data
    """
    data = snr.copy()

    # Convert to linear units if needed
    if not dbhz:
        data = np.power(10, (data / 20))

    # Fit polynomial on pele range if provided, otherwise full arc
    if pele is not None:
        pele_mask = (ele >= pele[0]) & (ele <= pele[1])
        if np.sum(pele_mask) > polyV + 1:
            model = np.polyfit(ele[pele_mask], data[pele_mask], polyV)
        else:
            model = np.polyfit(ele, data, polyV)
    else:
        model = np.polyfit(ele, data, polyV)
    fit = np.polyval(model, ele)
    data = data - fit

    return data

def _compute_arc_metadata(
    ele: np.ndarray,
    azi: np.ndarray,
    seconds: np.ndarray,
    sat: int,
    freq: int,
    arc_num: int,
    e1: float,
    e2: float,
    az_avg: Optional[float] = None,
    cf: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute metadata for an arc including edot factor.

    Parameters
    ----------
    ele : np.ndarray
        Elevation angles (degrees)
    azi : np.ndarray
        Azimuth angles (degrees)
    seconds : np.ndarray
        Seconds of day
    sat : int
        Satellite number
    freq : int
        Frequency code
    arc_num : int
        Arc index number
    e1 : float, optional
        Lower elevation angle limit for this arc's bin
    e2 : float, optional
        Upper elevation angle limit for this arc's bin
    az_avg : float, optional
        Pre-computed circular mean azimuth (avoids recomputation)
    cf : float, optional
        Pre-computed arc scale factor (wavelength/2)

    Returns
    -------
    dict
        Metadata dictionary
    """
    # Determine arc type from elevation trend
    if len(ele) >= 2:
        arc_type = 'rising' if ele[-1] > ele[0] else 'setting'
    else:
        arc_type = 'unknown'

    # Get index of minimum elevation angle
    ie = np.argmin(ele)
    az_min_ele = azi[ie]

    # Compute edot factor (from window_new lines 975-987)
    # edot in radians/sec — direct linear regression (replaces np.polyfit degree 1)
    ele_rad = ele * (np.pi / 180)
    n = len(seconds)
    sx = seconds.sum()
    sy = ele_rad.sum()
    avgEdot_fit = (n * (seconds * ele_rad).sum() - sx * sy) / (n * (seconds * seconds).sum() - sx * sx)

    # Average tan(elev)
    cunit = np.tan(ele_rad).mean()

    # edot factor: tan(e)/edot in units of 1/(radians/hour)
    edot_factor = cunit / (avgEdot_fit * 3600) if avgEdot_fit != 0 else 0.0

    # Scale factor (wavelength/2)
    if cf is None:
        cf = s.arc_scaleF(freq, sat)

    # Circular mean azimuth
    if az_avg is None:
        az_avg = circular_mean_deg(azi)

    return {
        'sat': sat,
        'freq': freq,
        'arc_num': arc_num,
        'arc_type': arc_type,
        'ele_start': float(np.min(ele)),
        'ele_end': float(np.max(ele)),
        'az_min_ele': float(az_min_ele),
        'az_avg': float(az_avg),
        'time_start': float(np.min(seconds)),
        'time_end': float(np.max(seconds)),
        'arc_timestamp': float(np.mean(seconds) / 3600),  # hours UTC
        'num_pts': len(ele),
        'delT': float((np.max(seconds) - np.min(seconds)) / 60),  # minutes
        'edot_factor': float(edot_factor),
        'cf': float(cf),
        'e1': float(e1),
        'e2': float(e2),
    }

def circular_mean_deg(angles:np.array):
    """
    Circular mean of angles in degrees, handling the 0/360 wrap correctly.
    """
    rad = np.deg2rad(angles)
    return np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360

def check_azimuth_compliance(az_min_ele: float, azlist: List[float]) -> bool:
    """
    Check if azimuth is within allowed regions.

    Parameters
    ----------
    az_min_ele : float
        Azimuth angle (degrees) at the lowest elevation point of the arc
    azlist : list of float
        Azimuth regions as pairs [az1_start, az1_end, az2_start, az2_end, ...]
        e.g., [0, 90, 180, 270] means 0-90 and 180-270 degrees

    Returns
    -------
    bool
        True if azimuth is within any of the allowed regions
    """
    N = int(len(azlist) / 2)
    for a in range(N):
        azim1 = azlist[2 * a]
        azim2 = azlist[2 * a + 1]
        if (az_min_ele >= azim1) and (az_min_ele <= azim2):
            return True
    return False

def remove_dc_component(
    ele: np.ndarray,
    snr: np.ndarray,
    polyV: int,
    dbhz: bool,
    pele: Optional[List[float]] = None,
) -> np.ndarray:
    """
    Remove direct signal component via polynomial fit.

    Parameters
    ----------
    ele : np.ndarray
        Elevation angles (degrees)
    snr : np.ndarray
        Raw SNR values
    polyV : int
        Polynomial order for DC removal
    dbhz : bool
        If True, keep SNR in dB-Hz; if False, convert to linear units first
    pele : list of float, optional
        Elevation angle range [min, max] for polynomial fit.
        If provided, the polynomial is fit on data within this range
        but evaluated (and removed) over the full arc.

    Returns
    -------
    np.ndarray
        Detrended SNR data
    """
    data = snr.copy()

    # Convert to linear units if needed
    if not dbhz:
        data = np.power(10, (data / 20))

    # Fit polynomial on pele range if provided, otherwise full arc
    if pele is not None:
        pele_mask = (ele >= pele[0]) & (ele <= pele[1])
        if np.sum(pele_mask) > polyV + 1:
            model = np.polyfit(ele[pele_mask], data[pele_mask], polyV)
        else:
            model = np.polyfit(ele, data, polyV)
    else:
        model = np.polyfit(ele, data, polyV)
    fit = np.polyval(model, ele)
    data = data - fit

    return data

def extract_arcs(snr_array: np.ndarray, freq: Optional[Union[int, List[int]]] = None, e1: float = 5.0, e2: float = 25.0,
                 ellist: Optional[List[float]] = None, azlist: Optional[List[float]] = None, sat_list: Optional[List[int]] = None,
                 min_pts: int = 20, polyV: int = 4, pele: Optional[List[float]] = None, dbhz: bool = False, detrend: bool = True,
                 split_arcs: bool = True, filter_to_day: bool = True, year: Optional[int] = None, doy: Optional[int] = None, dec: int = 1
):
    """
    Extract satellite arcs from SNR data array.

    Params:
    snr_array : np.ndarray
        2D array with columns: [sat, ele, azi, seconds, edot, snr1, snr2, ...]
    freq : int, list of int, or None
        Frequency code(s). Default: None (auto-detect)
    e1 : float
        Minimum elevation angle (degrees). Default: 5.0
    e2 : float
        Maximum elevation angle (degrees). Default: 25.0
    ellist : list of floats, optional
        Multiple elevation angle ranges as pairs. Overrides e1/e2.
    azlist : list of floats, optional
        Azimuth regions as pairs. Default: [0, 360]
    sat_list : list of int, optional
        Specific satellites to process. Default: all satellites in data
    min_pts : int
        Minimum points required per arc. Default: 20
    polyV : int
        Polynomial order for DC removal. Default: 4
    pele : list of float, optional
        Elevation angle range [min, max] for polynomial fit. Default: [e1, e2]
    dbhz : bool
        If True, keep SNR in dB-Hz. Default: False
    detrend : bool
        If True (default), remove DC component via polynomial fit.
    split_arcs : bool
        If True (default), split data into separate arcs.
    filter_to_day : bool
        If True (default), only return arcs within the principal day (0-24h).
    year : int, optional
        Year, used for L2C/L5 satellite list lookup.
    doy : int, optional
        Day of year, used with *year*.
    dec : int
        Decimation factor. Default: 1 (no decimation).
    """
    if azlist is None:
        azlist = [0, 360]
    if pele is None:
        pele = [e1, e2]
    
    if dec != 1:
        keep = np.remainder(snr_array[:, 3], dec) == 0
        snr_array = snr_array[keep]
    
    # Pre-filter SNR data to pele range (replicates gnssir's elevation mask)
    pele_mask = (snr_array[:, 1] >= pele[0]) & (snr_array[:, 1] <= pele[1])
    snr_array = snr_array[pele_mask]

    ncols = snr_array.shape[1]

    # Build column list and optional freq filter
    freq_list = [freq] if isinstance(freq, int) else (list(freq) if freq is not None else None)
    freq_set = set(freq_list) if freq_list is not None else None
    if freq_list is not None:
        # Deduplicate columns while preserving order (multiple freqs can share a column)
        seen = set()
        column_list = []
        for f in freq_list:
            c = _get_snr_column(f)
            if c not in seen:
                seen.add(c)
                column_list.append(c)
    else:
        column_list = [c for c in [6, 7, 8, 9, 10, 11] if c <= ncols]
    
    # L2C/L5 satellite sets for GPS freq assignment
    l2c_sats = l5_sats = None
    if year is not None and doy is not None:
        l2c_arr, l5_arr = u.l2c_l5_list(year, doy)
        l2c_sats = set(int(s) for s in l2c_arr)
        l5_sats = set(int(s) for s in l5_arr)
    
    all_arcs = []
    sats = snr_array[:, 0].astype(int)
    ele_all = snr_array[:, 1]
    azi_all = snr_array[:, 2]
    seconds_all = snr_array[:, 3]
    edot_all = snr_array[:, 4] if ncols > 4 else np.zeros_like(seconds_all)
    if sat_list is None:
        unique_sats = np.unique(sats)
    else:
        unique_sats = np.array(sat_list)
    
    elev_pairs = _parse_elevation_list(e1, e2, ellist)

    # Pre-compute arc scale factors (wavelength/2) to avoid repeated lookup
    cf_cache = {}

    # Pre-compute per-satellite masks and index ranges for fast lookup
    sort_idx = np.argsort(sats, kind='stable')
    sorted_sats = sats[sort_idx]
    sat_boundaries = np.searchsorted(sorted_sats, unique_sats, side='left')
    sat_boundaries_r = np.searchsorted(sorted_sats, unique_sats, side='right')
    sat_counts = sat_boundaries_r - sat_boundaries

    for column in column_list:
        icol = column - 1
        if column > ncols:
            continue
        snr_all = snr_array[:, icol]

        for sat_idx, sat in enumerate(unique_sats):
            # Determine freq code for this column + satellite
            sat_freq = _freq_for_column_and_sat(column, sat, l2c_sats, l5_sats)
            if sat_freq is None:
                continue
            if freq_set is not None and sat_freq not in freq_set:
                continue  # user didn't request this freq
            if sat_counts[sat_idx] < min_pts:
                continue

            # Use pre-sorted index for fast satellite data extraction
            sat_indices = sort_idx[sat_boundaries[sat_idx]:sat_boundaries_r[sat_idx]]
            sat_ele = ele_all[sat_indices]
            sat_azi = azi_all[sat_indices]
            sat_seconds = seconds_all[sat_indices]
            sat_edot = edot_all[sat_indices]
            sat_snr = snr_all[sat_indices]

            for pair_e1, pair_e2 in elev_pairs:
                if split_arcs:
                    arc_boundaries = _detect_arc_boundaries(
                        sat_ele, sat_azi, sat_seconds,
                        pair_e1, pair_e2, sat,
                        min_pts=min_pts,
                    )
                else:
                    arc_boundaries = [(0, len(sat_ele), sat, 1)]
                
                for sind, eind, sat_num, arc_num in arc_boundaries:
                    arc_ele = sat_ele[sind:eind].copy()
                    arc_azi = sat_azi[sind:eind].copy()
                    arc_seconds = sat_seconds[sind:eind].copy()
                    arc_edot = sat_edot[sind:eind].copy()
                    arc_snr = sat_snr[sind:eind].copy()

                    nonzero_mask = arc_snr > 1
                    if np.count_nonzero(nonzero_mask) < min_pts:
                        print(f"No useful data on frequency {sat_freq} / sat {sat}: all zeros")
                        continue

                    arc_ele = arc_ele[nonzero_mask]
                    arc_azi = arc_azi[nonzero_mask]
                    arc_seconds = arc_seconds[nonzero_mask]
                    arc_edot = arc_edot[nonzero_mask]
                    arc_snr = arc_snr[nonzero_mask]

                    reqN = 20
                    if len(arc_ele) <= reqN:
                        continue

                    if split_arcs:
                        e_mask = (arc_ele > pair_e1) & (arc_ele <= pair_e2)
                        Nvv = np.count_nonzero(e_mask)

                        if Nvv < 15:
                            continue

                        # Check azimuth compliance using circular mean
                        filtered_azi = arc_azi[e_mask]
                        arc_azim = circular_mean_deg(filtered_azi)

                        if not check_azimuth_compliance(arc_azim, azlist):
                            print(f"Azimuth {arc_azim:.2f} not in requested region")
                            continue

                        final_ele = arc_ele[e_mask]
                        final_azi = filtered_azi
                        final_seconds = arc_seconds[e_mask]
                        final_edot = arc_edot[e_mask]
                        precomputed_az_avg = arc_azim
                    else:
                        e_mask = None
                        final_ele = arc_ele
                        final_azi = arc_azi
                        final_seconds = arc_seconds
                        final_edot = arc_edot
                        precomputed_az_avg = None

                    # Cache arc scale factor (wavelength/2) by (freq, sat)
                    cf_key = (sat_freq, sat)
                    cf = cf_cache.get(cf_key)
                    if cf is None:
                        cf = s.arc_scaleF(sat_freq, sat)
                        cf_cache[cf_key] = cf

                    metadata = _compute_arc_metadata(
                        final_ele, final_azi, final_seconds,
                        sat, sat_freq, arc_num,
                        pair_e1, pair_e2,
                        az_avg=precomputed_az_avg, cf=cf,
                    )

                    # Detrend and apply e_mask in one step
                    if detrend:
                        dt_snr = remove_dc_component(arc_ele, arc_snr, polyV, dbhz, pele)
                    else:
                        dt_snr = arc_snr.copy() if dbhz else np.power(10, arc_snr / 20)
                    final_snr = dt_snr[e_mask] if e_mask is not None else dt_snr
                    
                    all_arcs.append((metadata, {
                        'ele': final_ele, 'azi': final_azi,
                        'snr': final_snr, 'seconds': final_seconds,
                        'edot': final_edot,
                    }))

    if filter_to_day:
        all_arcs = [
            (meta, data) for meta, data in all_arcs
            if 0 <= meta['arc_timestamp'] < 24
        ]

    return all_arcs

def _load_result_file(path):
    """
    Load a gnssir/phase result file into a 2-D numpy array.
    """
    data = np.loadtxt(path, comments='%')
    if data.size == 0:
        return None
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data

def attach_phase_processing_results(arcs, results, time_tolerance=0.17):
    """
    Attach phase processing results to extracted arcs.

    For each arc, finds the matching row in the phase result file based on
    satellite number, frequency, and UTC time proximity.
    Sets ``metadata['phase_processing_results']`` to a dict or ``None``.
    """
    if isinstance(results, str):
        results = _load_result_file(results)

    if results is None:
        for metadata, _data in arcs:
            metadata['phase_processing_results'] = None
        return arcs
    
    PHASE_COLUMNS = [
        'year', 'doy', 'Hour', 'Phase', 'Nv', 'Azimuth', 'Sat', 'Ampl',
        'emin', 'emax', 'DelT', 'aprioriRH', 'freq', 'estRH', 'pk2noise', 'LSPAmp',
    ]

    COL_SAT = PHASE_COLUMNS.index('Sat')
    COL_HOUR = PHASE_COLUMNS.index('Hour')
    COL_FREQ = PHASE_COLUMNS.index('freq')

    lookup = {}
    for i in range(results.shape[0]):
        key = (int(results[i, COL_SAT]), int(results[i, COL_FREQ]))
        lookup.setdefault(key, []).append((i, results[i, COL_HOUR]))

    phase_fields = {
        'Phase': (PHASE_COLUMNS.index('Phase'), float),
        'Nv': (PHASE_COLUMNS.index('Nv'), int),
        'Azimuth': (PHASE_COLUMNS.index('Azimuth'), float),
        'Ampl': (PHASE_COLUMNS.index('Ampl'), float),
        'emin': (PHASE_COLUMNS.index('emin'), float),
        'emax': (PHASE_COLUMNS.index('emax'), float),
        'DelT': (PHASE_COLUMNS.index('DelT'), float),
        'aprioriRH': (PHASE_COLUMNS.index('aprioriRH'), float),
        'estRH': (PHASE_COLUMNS.index('estRH'), float),
        'pk2noise': (PHASE_COLUMNS.index('pk2noise'), float),
        'LSPAmp': (PHASE_COLUMNS.index('LSPAmp'), float),
    }

    for metadata, data in arcs:
        key = (metadata['sat'], metadata['freq'])
        candidates = lookup.get(key, [])
        arc_utc = metadata['arc_timestamp']
        best_idx = None
        best_dt = time_tolerance
        for row_idx, hour in candidates:
            dt = abs(hour - arc_utc)
            if dt < best_dt:
                best_dt = dt
                best_idx = row_idx
        if best_idx is not None:
            row = results[best_idx]
            metadata['phase_processing_results'] = {
                name: typ(row[col]) for name, (col, typ) in phase_fields.items()
            }
        else:
            metadata['phase_processing_results'] = None

    return arcs

def attach_vwc_track_results(arcs, station, year, doy,
                             az_tolerance=5.0, time_tolerance=0.25):
    """
    Attach VWC track results to extracted arcs.

    Matches track file rows to arcs by sat, freq suffix, azimuth, and hour.
    Sets ``metadata['vwc_track_results']`` to a dict or ``None``.
    """
    def _set_all_none():
        for metadata, _data in arcs:
            metadata['vwc_track_results'] = None
        return arcs

    refl_code = os.environ.get('REFL_CODE', '')
    if not refl_code:
        return _set_all_none()

    fm = u.FileManagement(station, "individual_tracks")
    track_dir = str(fm.get_directory_path(ensure_directory=False))
    if not os.path.isdir(track_dir):
        return _set_all_none()

    # {station}_track_sat{NN}_az{NNN}_{year}{freq}.txt
    filename_re = re.compile(r'.*_track_sat(\d{2})_az(\d{3})_')
    sat_lookup = {}
    for fpath in glob.glob(os.path.join(track_dir, '*.txt')):
        m = filename_re.match(os.path.basename(fpath))
        if m:
            sat_lookup.setdefault(int(m.group(1)), []).append((int(m.group(2)), fpath))
    if not sat_lookup:
        return _set_all_none()
    
    VWC_TRACK_COLUMNS = [
        'Year', 'DOY', 'Hour', 'MJD', 'AzMinEle',
        'PhaseOrig', 'AmpLSPOrig', 'AmpLSOrig', 'DeltaRHOrig',
        'AmpLSPSmooth', 'AmpLSSmooth', 'DeltaRHSmooth',
        'PhaseVegCorr', 'SlopeCorr', 'SlopeFinal',
        'PhaseCorrected', 'VWC',
    ]
    
    vwc_fields = {name: (i, float) for i, name in enumerate(VWC_TRACK_COLUMNS)}
    for col in ('Year', 'DOY', 'MJD'):
        vwc_fields[col] = (VWC_TRACK_COLUMNS.index(col), int)

    for metadata, _data in arcs:
        metadata['vwc_track_results'] = None
        candidates = sat_lookup.get(metadata['sat'])
        if not candidates:
            continue
        try:
            freq_suffix = u.get_temporal_suffix(metadata['freq'], include_time=False)
        except Exception:
            continue
        candidates = [(az, fp) for az, fp in candidates if freq_suffix in os.path.basename(fp)]
        if not candidates:
            continue
        az_dists = np.array([u.circular_distance_deg(metadata['az_min_ele'], az) for az, _ in candidates])
        best_i = int(np.argmin(az_dists))
        if az_dists[best_i] > az_tolerance:
            continue
        track_data = _load_result_file(candidates[best_i][1])
        if track_data is None:
            continue
        day_mask = (track_data[:, 0].astype(int) == year) & (track_data[:, 1].astype(int) == doy)
        day_rows = track_data[day_mask]
        if len(day_rows) == 0:
            continue
        raw_diffs = np.abs(day_rows[:, 2] - metadata['arc_timestamp'])
        hour_diffs = np.minimum(raw_diffs, 24 - raw_diffs)
        best_row_i = int(np.argmin(hour_diffs))
        if hour_diffs[best_row_i] > time_tolerance:
            continue
        row = day_rows[best_row_i]
        metadata['vwc_track_results'] = {
            name: typ(row[col]) for name, (col, typ) in vwc_fields.items()
        }

    return arcs

def extract_arcs_from_station(station:str, year:int, doy:int,
                              snr_type:int=66, buffer_hours:float=2,
                              attach_results:bool=False, lsp:Optional[Dict[str, Any]]=None, gzip:bool=None):
    """
    Extract satellite arcs for a station/year/day.

    Resolves the SNR file path, loads SNR data, optionally applies refraction
    correction and decimation, extracts arcs, and optionally saves arc files
    and attaches processing results.

    Params:
    station : str
        Station name (4 characters, e.g. 'mchl')
    year : int
        Full year (e.g. 2025)
    doy : int
        Day of year (1-366)
    freq : int, list of int, or None
        Frequency code(s). Default: None (auto-detect)
    snr_type : int
        SNR file type (66, 77, 88, etc.). Default: 66
    buffer_hours : float
        Hours of data from adjacent days for midnight-crossing arcs. Default: 2
    attach_results : bool
        If True, attach gnssir/phase/vwc results to arc metadata. Default: False
    lsp : dict, optional
        Station analysis parameters. When provided, enables refraction
        correction (if ``lsp['refraction']``) and savearcs (if ``lsp['savearcs']``).
    gzip : bool
        If True, gzip the SNR file after reading. Default: False
    """
    obsfile, snr_exists = u.FileManagement(station, 'snr_file', year, doy, snr_type=snr_type).find_snr_file(gzip=gzip)
    if not snr_exists:
        raise FileNotFoundError(
            f"SNR file not found for station={station}, year={year}, "
            f"doy={doy}, snr_type={snr_type}: {obsfile}"
        )
    allGood, snr_array, _, _ = read_snr(obsfile, buffer_hours=buffer_hours)
    if not allGood:
        raise ValueError(f"Failed to read SNR data from file: {obsfile}")
    if lsp and lsp.get('refraction', False):
        snr_array = apply_refraction(snr_array, lsp, year, doy)
    freq = lsp.get('freqs', None)
    e1=lsp.get('e1', 5.0)
    e2=lsp.get('e2', 25.0)
    ellist=lsp.get('ellist', None)
    azlist=lsp.get('azval2', [0, 360])
    polyV=lsp.get('polyV', 4)
    pele=lsp.get('pele', None)
    dbhz=lsp.get('dbhz', False)
    dec=int(lsp.get('dec', 1) or 1)
    arcs = extract_arcs(snr_array, freq=freq, year=year, doy=doy, e1=e1, e2=e2, 
                        ellist=ellist, azlist=azlist, polyV=polyV, pele=pele, 
                        dbhz=dbhz, detrend=True, split_arcs=True, filter_to_day=True, dec=dec)
    if attach_results:
        try:
            result_path = u.LSPresult_name(station, year, doy)[0]
            if os.path.isfile(result_path):
                u.attach_gnssir_processing_results(arcs, result_path)
            else:
                for metadata, _data in arcs:
                    metadata['gnssir_processing_results'] = None
        except Exception:
            for metadata, _data in arcs:
                metadata['gnssir_processing_results'] = None
        
        # phase results
        phase_path = u.FileManagement(station, 'phase_file', year, doy).get_file_path(ensure_directory=False)
        if phase_path.is_file():
            attach_phase_processing_results(arcs, str(phase_path))
        else:
            for metadata, _data in arcs:
                metadata['phase_processing_results'] = None

        attach_vwc_track_results(arcs, station, year, doy)

    return arcs

def move_arc_to_failqc(meta:dict, station:str, year:int, doy:int):
    """
    Move a saved arc file from arcs/ to arcs/failQC/.
    """
    fm = u.FileManagement(station, "arcs_directory", year, doy)
    sdir = str(fm.get_directory_path()) + '/'