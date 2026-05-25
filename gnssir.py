import subprocess

import numpy as np
import at_correct as a
import readsnr as r
import sampling as s
import zone_divide as z
import utils as u
import os
from collections import defaultdict
import matplotlib.pyplot as plt

def gnssir(site:str, year:int, doy:int, lsp:dict, snr_type:int=1, TrueV:float=None):
    """
    Compute Lomb-Scargle periodogram for a given site, 
    year, day of year, and SNR type.

    Params:
    site: str, the site name
    year: int, the year
    doy: int, the day of year
    lsp: dict, the Lomb-Scargle periodogram inputs
    snr_type: int, the SNR type
    """
    if 'ellist' in lsp.keys():
        ellist = lsp['ellist']
    else:
        ellist = []
    midnite = lsp['midnite']
    
    e1, e2 = lsp['e1'], lsp['e2']
    azvalues = z.azel(lsp['azval2'])
    if not azvalues:
        raise ValueError("Invalid azval2 in lsp dictionary, please check the input.")
    
    pele = lsp['pele']
    freqs, reqAmp = lsp['freqs'], lsp['reqAmp']
    ok = u.is_it_legal
    if not ok:
        raise ValueError("Illegal input parameters, please check the lsp dictionary.")
    
    dec = int(lsp.get('dec', 1))

    fname, resultExist = u.LSPresult_name(site, year, doy)

    irefr = lsp.get('refr_model', 1) if lsp.get('refraction', False) else 0

    mode = lsp.get('mode', None)
    useref = lsp.get('useref', False)

    buffer_hours = 2 if midnite else 0

    try:
        arcs = r.extract_arcs_from_station(site, year, doy, snr_type=snr_type,
                                           buffer_hours=buffer_hours, lsp=lsp)
    except FileNotFoundError as e:
        print(str(e))
        return
    
    retrieve_rh(site=site, year=year, doy=doy, midnite=midnite, lsp=lsp, arcs=arcs, irefr=irefr, useref=useref, TrueV=TrueV)

    
    
def retrieve_rh(site:str, year:int, doy:int, midnite:bool, lsp:dict, arcs:list, irefr:int,
                 useref:bool, TrueV:float=None):
    """
    Retrieve the relative humidity from the SNR data.

    Params:
    site: str, the site name
    year: int, the year
    doy: int, the day of year
    midnite: bool, whether the arc is a midnite arc
    lsp: dict, inputs to LSP analysis
    snrD: np.array, the SNR data
    outD: np.array, the output data
    irefr: int, the refraction model
    mode: int, 0 for snow
               1 for tide
    useref: bool, whether to use the reference value for re-computation
    threshold: list, the threshold for re-computation
    TrueV: float, the true value for re-computation
    """
    mode = lsp.get('mode', None)
    fundy = False
    if site == 'bof3':
        fundy = True

    all_lsp = []
    if mode == 0:
        all_reuse = []
    month, day = u.doy2ymd(year, doy)

    e1, e2 = lsp['e1'], lsp['e2']
    minH, maxH = lsp['minH'], lsp['maxH']
    NReg = lsp['NReg']
    PkNoise = lsp['PkNoise']
    prec = lsp['desiredP']
    freqs = lsp['freqs']
    reqAmp = lsp['reqAmp']
    reqAmp_dict = {f: reqAmp[i] for i, f in enumerate(freqs)}
    threshold = lsp.get('threshold', [0.5, 0.3])

    # Group pre-extracted arcs by frequency
    arcs_by_freq = defaultdict(list)
    for meta, data in arcs:
        arcs_by_freq[meta['freq']].append((meta, data))
    
    qc_lines = []
    # Process each frequency
    for f in freqs:
        rejected_arcs = 0
        good_arcs = 0
        freq_arcs = arcs_by_freq[f]

        # Process each arc
        n_total = len(freq_arcs)
        qc_counts = defaultdict(int)

        for arc_number, (meta, data) in enumerate(freq_arcs):
            arc_passed = False
            try:
                # Map extract_arcs output to expected variables
                satNu = meta['sat']
                x = data['ele']
                y = data['snr']
                seconds = data['seconds']
                cf = meta['cf']
                az_min_ele = meta['az_min_ele']
                Edot2 = meta['edot_factor']
                delT = meta['delT']
                meanTime = meta['arc_timestamp']
                Nvv = meta['num_pts']
                Nv = Nvv
                UTCtime = meanTime

                # LSP computation
                MJD = u.getMJD(year, month, day, UTCtime)
                maxF, maxAmp, eminObs, emaxObs, riseSet, px, pz = s.strip_compute(x, y, cf, maxH, prec, minH=minH)

                if not isinstance(px, np.ndarray):  # Failure
                    qc_counts['bad_ofac'] += 1
                    rejected_arcs += 1
                    continue
                nij = pz[(px > NReg[0]) & (px < NReg[1])]
                Noise = np.mean(nij) if len(nij) > 0 else 0

                iAzim = int(az_min_ele)

                passed, reason = u.check_arc_quality(meta, maxF, maxAmp, Noise, lsp)
                if not passed:
                    print(
                        f"reject f={f} sat={satNu} reason={reason} "
                        f"maxF={maxF:.3f} maxAmp={maxAmp:.3f} "
                        f"noise={Noise:.3f} ratio={(maxAmp/Noise if Noise>0 else np.nan):.3f} "
                        f"delT={delT:.2f}"
                    )
                    qc_counts[reason] += 1
                    rejected_arcs += 1
                    continue
                arc_passed = True
                xyear, xmonth, xday, xhr, xmin, xsec, xdoy = u.simpleTime(MJD)
                betterUTC = xhr + xmin/60.0 + xsec/3600.0

                onelsp = [xyear, xdoy, maxF, satNu, betterUTC,
                          az_min_ele, maxAmp, eminObs, emaxObs,
                          Nv, f, riseSet, Edot2, maxAmp/Noise,
                          delT, MJD, irefr]
                good_arcs += 1
                all_lsp.append(onelsp)
                if mode == 0:
                    one_reuse = {'xyear': xyear, 'xdoy': xdoy, 'maxF': maxF, 'satNu': satNu, 'betterUTC': betterUTC,
                                'az_min_ele': az_min_ele, 'maxAmp': maxAmp, 'eminObs': eminObs, 'emaxObs': emaxObs,
                                'Nv': Nv, 'f': f, 'riseSet': riseSet, 'Edot2': Edot2, 'Noise': Noise,
                                'maxAmp/Noise': maxAmp/Noise if Noise > 0 else 0.0,
                                'delT': delT, 'MJD': MJD, 'irefr': irefr, 'px': px, 'pz': pz}
                    all_reuse.append(one_reuse)

            finally:
                if not arc_passed:
                    r.move_arc_to_failqc(meta, site, year, doy)
        
        qc_line = u.format_qc_summary(f, n_total, qc_counts, good_arcs)
        qc_lines.append(qc_line)

    allL = np.asarray(all_lsp)
    if mode == 0:
        center_method = lsp.get('recompute_center', 'median_mad')
        center_scope = lsp.get('recompute_scope', 'all')
        mad_k = float(lsp.get('recompute_mad_k', 3.5))
        min_inliers = int(lsp.get('recompute_min_inliers', 3))

        allR, tv_by_freq, tv_diag_by_freq = recompute(
            all_reuse, threshold, useref, TrueV,
            center_method=center_method,
            center_scope=center_scope,
            mad_k=mad_k,
            min_inliers=min_inliers,
            noise_region=NReg, lsp=lsp
        )

    if len(allL) > 0:
        head = u.lsp_header(site)
        ii = np.argsort(allL[:,15])
        allL = allL[ii,:]

        f = '%4.0f %3.0f %6.3f %3.0f %6.3f %6.2f %6.2f %6.2f %6.2f %4.0f  %3.0f  %2.0f %8.5f %6.2f %7.2f %12.6f %2.0f'

        testfile = u.FileManagement(site, 'gnssir_result', year, doy).get_file_path()
        np.savetxt(testfile, allL, fmt=f, delimiter=' ', newline='\n', header=head, comments='%')
        if mode == 0:
            re_testfile = u.FileManagement(site, 'gnssir_result', year, doy).get_file_path(re=True)
            tv_line = " tv_by_freq: " + ", ".join(
                [f"{int(freq)}={tv_by_freq[freq]:.4f}" for freq in sorted(tv_by_freq)]
            )

            diag_line = " tv_diag: " + "; ".join(
                [
                    (
                        f"{int(freq)}:"
                        f"method={tv_diag_by_freq[freq]['method']},"
                        f"n={tv_diag_by_freq[freq]['n_total']},"
                        f"nin={tv_diag_by_freq[freq]['n_inliers']},"
                        f"median={tv_diag_by_freq[freq]['median']:.4f},"
                        f"mad={tv_diag_by_freq[freq]['mad']:.4f}"
                    )
                    for freq in sorted(tv_diag_by_freq)
                ]
            )

            re_head = tv_line + "\n" + diag_line + "\n" + head
            np.savetxt(re_testfile, allR, fmt=f, delimiter=' ', newline='\n', header=re_head, comments='%')
    else:
        lspname = u.FileManagement(site, 'gnssir_result', year, doy).get_file_path(ensure_directory=False)
        orgexist = lspname.is_file()
        if orgexist:
            subprocess.run(['rm', '-f', str(lspname)],check=False)

def _safe_ratio(num:float, den:float):
    num = float(num)
    den = float(den)
    if (not np.isfinite(num)) or (not np.isfinite(den)) or den <= 0.0:
        return 0.0
    return num / den

def compute_center(values, method: str = 'median_mad',
                   mad_k: float = 3.5, min_inliers: int = 3):
    """
    Estimate a common RH center from all valid maxF values.

    Parameters
    ----------
    values : array-like
        Candidate reflector heights.
    method : {'mean', 'median_mad'}
        'mean'       : plain mean of all valid values
        'median_mad' : median + MAD constraint, final center = median(inliers)
    mad_k : float
        MAD gate multiplier.
    min_inliers : int
        Minimum inliers required after MAD screening.

    Returns
    -------
    center : float
    diag : dict
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x != 0.0]

    if x.size == 0:
        return 0.0, {
            'method': 'empty',
            'scope': None,
            'n_total': 0,
            'n_inliers': 0,
            'mean': np.nan,
            'median': np.nan,
            'mad': np.nan,
            'sigma_mad': np.nan,
        }

    mean_x = float(np.mean(x))
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sigma_mad = 1.4826 * mad

    if method == 'mean':
        return mean_x, {
            'method': 'mean_all',
            'scope': None,
            'n_total': int(x.size),
            'n_inliers': int(x.size),
            'mean': mean_x,
            'median': med,
            'mad': mad,
            'sigma_mad': sigma_mad,
        }

    if method != 'median_mad':
        raise ValueError(f"Unknown center method: {method}")

    if x.size < min_inliers or mad == 0.0 or not np.isfinite(sigma_mad):
        return med, {
            'method': 'median',
            'scope': None,
            'n_total': int(x.size),
            'n_inliers': int(x.size),
            'mean': mean_x,
            'median': med,
            'mad': mad,
            'sigma_mad': sigma_mad,
        }

    inlier_mask = np.abs(x - med) <= mad_k * sigma_mad
    xin = x[inlier_mask]

    if xin.size < min_inliers:
        return med, {
            'method': 'median_fallback',
            'scope': None,
            'n_total': int(x.size),
            'n_inliers': int(xin.size),
            'mean': mean_x,
            'median': med,
            'mad': mad,
            'sigma_mad': sigma_mad,
        }

    tv = float(np.median(xin))
    return tv, {
        'method': 'median_mad',
        'scope': None,
        'n_total': int(x.size),
        'n_inliers': int(xin.size),
        'mean': mean_x,
        'median': med,
        'mad': mad,
        'sigma_mad': sigma_mad,
    }

def _refresh_one_arc(it: dict, minH: float, maxH: float,
                     noise_region=None, peak_distance: int = 10, lsp: dict = None):
    """
    Refresh maxF, maxAmp, and maxAmp/Noise for one arc under the new RH window.

    Notes
    -----
    eminObs / emaxObs / Edot2 are arc properties, so they do not change when only
    the selected spectral peak changes.
    """
    px = np.asarray(it['px'], dtype=float)
    pz = np.asarray(it['pz'], dtype=float)

    if px.size == 0 or pz.size == 0:
        it['maxF'] = 0.0
        it['maxAmp'] = 0.0
        it['maxAmp/Noise'] = 0.0
        return

    if noise_region is not None:
        nij = pz[(px > noise_region[0]) & (px < noise_region[1])]
        noise = float(np.mean(nij)) if nij.size > 0 else 0.0
    else:
        noise = float(it.get('Noise', 0.0))

    mask = (px >= minH) & (px <= maxH)
    new_px = px[mask]
    new_pz = pz[mask]

    if new_px.size == 0 or new_pz.size == 0:
        it['maxF'] = 0.0
        it['maxAmp'] = 0.0
        it['maxAmp/Noise'] = 0.0
        return

    peaks, _ = s.find_peaks(new_pz, distance=peak_distance)
    if len(peaks) > 0:
        ij = peaks[int(np.argmax(new_pz[peaks]))]
    else:
        ij = int(np.argmax(new_pz))
    
    if (float(new_px[ij])) - it['maxF'] > 1e-3:
        plt.figure(figsize=(10, 6.18))
        plt.plot(px, pz)
        plt.ylabel('SNR (volts/volts)')
        plt.xlabel('reflector height (meters)')
        plt.scatter(it['maxF'], it['maxAmp'], color='red', label='Original Peak', s=30)
        plt.scatter(float(new_px[ij]), new_pz[ij], color='blue', label='New Peak', s=30)
        plt.axvspan(minH, maxH, alpha=0.2, color='green', label=f'Threshold: ±{((maxH-minH)/2):.1f} m')
        plt.axvline(x=((minH+maxH)/2), color='green', linestyle='--', linewidth=2)
        plt.title(f'{it["xyear"]}{it["xdoy"]:03d}\n' +
                f'freq:{it["f"]} satNu:{int(it["satNu"])}' +
                f'eminObs:{it["eminObs"]:.3f} emaxObs:{it["emaxObs"]:.3f} avgAzim:{it["az_min_ele"]:.3f}\n' + 
                f'trueV:{((minH+maxH)/2):.3f}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output = f"output/{lsp['site']}/{it['xyear']}/{it['xdoy']:03d}/{it['satNu']:03d}{it['f']:03d}.png"
        if not os.path.isdir(os.path.dirname(output)):
            os.makedirs(os.path.dirname(output), exist_ok=True)
        plt.savefig(output, dpi=200)
        plt.close()
    it['maxF'] = float(new_px[ij])
    it['maxAmp'] = float(new_pz[ij])
    it['maxAmp/Noise'] = _safe_ratio(it['maxAmp'], noise)

def recompute(all_reuse: list, threshold: list, useref: bool, TrueV: float = None,
              center_method: str = 'median_mad', center_scope: str = 'all', mad_k: float = 3.5,
              min_inliers: int = 3, noise_region=None, peak_distance: int = 10, lsp: dict = None):
    """
    Re-compute RH by constraining the peak search around a common center.

    Parameters
    ----------
    center_method : {'mean', 'median_mad'}
        Common-center estimator.
    center_scope : {'all', 'by_freq'}
        'all'     : use one global center for all frequencies
        'by_freq' : estimate one center per frequency
    """
    reuse_by_freq = defaultdict(list)
    for item in all_reuse:
        reuse_by_freq[item['f']].append(item)

    freqs = sorted(reuse_by_freq)
    tv_by_freq = {}
    tv_diag_by_freq = {}

    band = float(threshold[1] if useref else threshold[0])
    fixed_tv = None if TrueV is None else float(TrueV)

    if fixed_tv is not None:
        global_tv = fixed_tv
        global_diag = {
            'method': 'fixed_truev',
            'scope': center_scope,
            'n_total': len(all_reuse),
            'n_inliers': len(all_reuse),
            'mean': np.nan,
            'median': np.nan,
            'mad': np.nan,
            'sigma_mad': np.nan,
        }
    elif center_scope == 'all':
        valid_maxF = [
            float(it['maxF']) for it in all_reuse
            if np.isfinite(it['maxF']) and float(it['maxF']) != 0.0
        ]
        global_tv, global_diag = compute_center(
            valid_maxF,
            method=center_method,
            mad_k=mad_k,
            min_inliers=min_inliers
        )
        global_diag['scope'] = 'all'
    elif center_scope != 'by_freq':
        raise ValueError("center_scope must be 'all' or 'by_freq'")

    for freq in freqs:
        items = reuse_by_freq[freq]

        if fixed_tv is not None:
            tv = global_tv
            diag = dict(global_diag)
            diag['scope'] = center_scope
        elif center_scope == 'all':
            tv = global_tv
            diag = dict(global_diag)
        else:
            valid_maxF = [
                float(it['maxF']) for it in items
                if np.isfinite(it['maxF']) and float(it['maxF']) != 0.0
            ]
            tv, diag = compute_center(
                valid_maxF,
                method=center_method,
                mad_k=mad_k,
                min_inliers=min_inliers
            )
            diag['scope'] = 'by_freq'

        tv_by_freq[freq] = tv
        tv_diag_by_freq[freq] = diag

        minH = tv - band
        maxH = tv + band
        for it in items:
            _refresh_one_arc(it, minH=minH, maxH=maxH, noise_region=noise_region, peak_distance=peak_distance, lsp=lsp)

    all_lsp = []
    for freq in freqs:
        for it in reuse_by_freq[freq]:
            if it['maxF'] == 0.0 and it['maxAmp'] == 0.0:
                continue
            row = [
                it['xyear'], it['xdoy'], it['maxF'], it['satNu'], it['betterUTC'],
                it['az_min_ele'], it['maxAmp'], it['eminObs'], it['emaxObs'],
                it['Nv'], it['f'], it['riseSet'], it['Edot2'], it['maxAmp/Noise'],
                it['delT'], it['MJD'], it['irefr']
            ]
            all_lsp.append(row)

    allL = np.asarray(all_lsp) if len(all_lsp) > 0 else np.empty((0, 17))
    if len(allL) > 0:
        ii = np.argsort(allL[:, 15])
        allL = allL[ii, :]

    return allL, tv_by_freq, tv_diag_by_freq