import numpy as np
import pandas as pd
import os
from scipy.signal import lombscargle, find_peaks

# CONSTANTS
c = 299_792_458.0 # speed of light in m/s
# GPS L-band frequency
fL1 = 154*10.23 # MHz
fL2 = 120*10.23
fL5 = 115*10.23
# GPS L-band wavelength
wL1 = c/(fL1*1e6)
wL2 = c/(fL2*1e6)
wL5 = c/(fL5*1e6)
# Galileo frequency
gal_L1 = 1575.420
gal_L5 = 1176.450
gal_L6 = 1278.70
gal_L7 = 1207.140
gal_L8 = 1191.795
# Galileo wavelength
wgal_L1 = c/(gal_L1*1e6)
wgal_L5 = c/(gal_L5*1e6)
wgal_L6 = c/(gal_L6*1e6)
wgal_L7 = c/(gal_L7*1e6)
wgal_L8 = c/(gal_L8*1e6)
# BeiDou frequency
bei_L2 = 1561.098 # B1-2
bei_L7 = 1207.140 # B2b, BDS-2
bei_L6 = 1268.520 # B3
bei_L5 = 1176.450 # BDS-3
bei_L1 = 1575.42
bei_L8 = 1191.795
# BeiDou wavelength
wbei_L2 = c/(bei_L2*1e6)
wbei_L7 = c/(bei_L7*1e6)
wbei_L6 = c/(bei_L6*1e6)
wbei_L5 = c/(bei_L5*1e6)
wbei_L1 = c/(bei_L1*1e6)
wbei_L8 = c/(bei_L8*1e6)
# Glonass frequency
glonass_L1 = 1602e6
glonass_L2 = 1246e6
# Glonass wavelength
def glonass_channels(f:int, prn:int):
    """
    Retrieves appropriate wavelength for a given Glonass satellite

    Parameters
    ----------
    f : int, frequency( 101 or 102)
    prn : int, satellite number

    Returns
    -------
    l : float, wavelength for glonass satellite in meters

    logic from Simon Williams 
    """
    if prn > 100:
        prn = prn - 100
    slot = [14,15,10,20,19,13,12,1,6,5,22,23,24,16,4,8,3,7,2,18,21,9,17,11]
    channel = [-7,0,-7,2,3,-2,-1,1,-4,1,-3,3,2,-1,6,6,5,5,-4,-3,4,-2,4,0]
    slot = np.array(slot)
    channel = np.array(channel)

    # main frequencies
    
    # deltas
    dL1 = 0.5625e6
    dL2 = 0.4375e6

    ch = channel[(slot == prn)]
    ch = int(ch.item())

    l = 0.0
    if (f == 101):
        l = c/(glonass_L1 + ch*dL1)
    if (f == 102):
        l = c/(glonass_L2 + ch*dL2)
    return l


def arc_scaleF(f:int, satNu:int):
    """
    calculates LSP scale factor cf , the wavelength divided by 2
    for a given frequency and satellite number

    Params:
    f: int, frequency(1, 2, 5, etc.)
    satNu: int, satellite number(1-400)

    Returns:
    cf: float, GNSS (L-band wavelength/2) in meters
    """
    w = 0
    # GPS
    if (f > 0) and (f < 100):
        if f == 1:
            w = wL1
        elif (f == 2) or (f == 20):
            w = wL2
        elif f == 5:
            w = wL5
    # Glonass
    if (f > 100) and (f < 110):
        if f == 101:
            w = glonass_channels(f, satNu)
        elif f == 102:
            w = glonass_channels(f, satNu)
    # Galileo
    if (f > 200) and (f < 210):
        if f == 201:
            w = wgal_L1
        elif f == 205:
            w = wgal_L5
        elif f == 206:
            w = wgal_L6
        elif f == 207:
            w = wgal_L7
        elif f == 208:
            w = wgal_L8
    # BeiDou
    if (f > 300) and (f < 310):
        if f == 301:
            w = wbei_L1
        elif f == 302:
            w = wbei_L2
        elif f == 305:
            w = wbei_L5
        elif f == 306:
            w = wbei_L6
        elif f == 307:
            w = wbei_L7
        elif f == 308:
            w = wbei_L8
    cf = w/2
    return cf



def get_ofac_hifac(elevAngles:np.array, cf:float, maxH:float, dP: float):
    """
    Computes two factors - ofac and hifac - that are inputs to the
    Lomb-Scargle Periodogram code.

    Params:
    elevAngles: numpy of floats, the elevation angles in degrees
    cf: float, (L-band wavelength/2 ) in meters
    maxH: float, maximum LSP grid frequency in meters
    dP: float, the LSP frequency grid spacing in meters
    """
    X = np.sin(np.deg2rad(elevAngles)) / cf
    N = len(X)
    W = np.max(X) - np.min(X)
    if W == 0:
        print("BAD WINDOW LENGTH, NO SAMPLING")
        return 0, 0
    cpw = 1.0/W
    # oversampling factor
    ofac = cpw/dP
    # Nyquist frequency if the N observed data samples were evenly spaced
    # over the observing window span W, in meters
    fc = N/(2*W)
    # high frequency factor
    hifac = maxH/fc
    return ofac, hifac


def freq_out(x:np.array, ofac:float, hifac:float):
    """
    Compute the frequency spacing

    Params:
    x : numpy array, sine(elevation angle)
    ofac: float, oversamping factor
    hifac : float, how far to calculate RH frequencies  (in meters)
    """
    n = len(x)

    xM = np.max(x)
    xm = np.min(x)

    n_out = int(0.5*ofac*hifac*n)
    xdif = xM - xm

    if xdif == 0 or n_out == 0 or np.isnan(ofac):
        return []
    
    p_now = 1.0/(xdif*ofac)
    p_start = p_now
    p_stop = hifac*n / (2*xdif)

    pd = np.linspace(p_start, p_stop, n_out)
    return pd


def strip_compute(x:np.array, y:np.array, cf:float, maxH:float, dP:float, minH:float):
    """
    Strip snr data

    Params:
    x: numpy array, elevation angles in degrees
    y: numpy array, snr values
    cf: float, (L-band wavelength/2 ) in meters
    maxH: int, maximum LSP grid frequency in meters
    dP: float, the LSP frequency grid spacing in meters
    minH: float, the minimum frequency in meters

    Returns:
    maxF: float, maximum Reflector height (meters)
    maxAmp: float, amplitude of periodogram
    eminObs: float, minimum observed elevation angle in degrees
    emaxObs: float, maximum observed elevation angle in degrees
    riseSet: integer, 1 for rise and -1 for set
    px: numpy array, periodogram, x-axis, RH, meters
    pz: numpy array, periodogram, y-axis, volts/volts 
    """
    ofac, hifac = get_ofac_hifac(x, cf, maxH, dP)
    if np.isnan(ofac) or ofac == 0:
        print("BAD OFAC, NO COMPUTION")
        return 0, 0, 0, 0,0,0,0 
    
    e_minObs, e_maxObs = min(x), max(x)
    if x[0] > x[1]:
        riseset_flag = -1
    else:
        riseset_flag = 1
    
    ij = np.argsort(x)
    x = x[ij]
    y = y[ij]
    
    x = np.sin(np.deg2rad(x))
    x = x/cf
    # frequency spacing
    px = freq_out(x, ofac, hifac)
    LSP = lombscargle(x, y, 2*np.pi*px)
    # get amplitude spectrum
    pz = 2*np.sqrt(LSP/len(x))
    
    new_pz = pz[(px > minH)]
    new_px = px[(px > minH)]
    px = new_px
    pz = new_pz

    if len(pz) == 0:
        print("NO AMPLITUDES ABOVE MINIMUM FREQUENCY")
        maxF, maxAmp = 0, 0
    else:
        # Use find_peaks to identify local peaks, avoiding noise peaks
        # distance parameter ensures peaks are separated by at least this many points
        peaks, properties = find_peaks(pz, distance=10)
        if len(peaks) > 0:
            # Find the peak with maximum amplitude among all detected peaks
            ij_peak = np.argmax(pz[peaks])
            # Get the actual index in px/pz arrays
            ij = peaks[ij_peak]
            maxF = px[ij]
            maxAmp = pz[ij]
        else:
            print("NO PEAKS FOUND")
            maxF, maxAmp = 0, 0
    return maxF, maxAmp, e_minObs, e_maxObs, riseset_flag, px, pz

def recompute(x:np.array, y:np.array, cf:float, maxH:float, dP:float, pfitV:int, trueV:float, threshold:float, bias:list):
    """
    Re-compute the RH based on the constraints of the average RH and the true value.
    Assume the average RH is the true value if TrueV is not provided.
    Set threshold to 0.5 meters for freqs to seek MaxAmp.

    Params:
    x: np.array, elevation angles in degrees
    y: np.array, snr values
    cf: float, (L-band wavelength/2 ) in meters
    maxH: int, maximum LSP grid frequency in meters
    dP: float, the LSP frequency grid spacing in meters
    pfitV: int, the number of points to fit to the polynomial
    minH: float, the minimum frequency in meters
    trueV: float, the true value
    threshold: float, the threshold for the re-computation
    bias: list, the bias of the satellite
    """
    ofac, hifac = get_ofac_hifac(x, cf, maxH, dP)
    if np.isnan(ofac) or ofac == 0:
        print("BAD OFAC, NO COMPUTION")
        return 0, 0, 0, 0,0,0,0, 0
    
    e_minObs, e_maxObs = np.min(x), np.max(x)
    b = 0
    if x[0] > x[1]:
        riseset_flag = -1
        b = bias[0]
        tv = trueV + b
    else:
        riseset_flag = 1
        b = bias[1]
        tv = trueV + b
    
    ij = np.argsort(x)
    x = x[ij]
    y = y[ij]

    x = np.sin(np.deg2rad(x))
    x = x/cf
    # frequency spacing
    px = freq_out(x, ofac, hifac)
    LSP = lombscargle(x, y, 2*np.pi*px)
    # get amplitude spectrum
    pz = 2*np.sqrt(LSP/len(x))
    tolerance = [tv - threshold, tv + threshold]
    tm, tM = tolerance[0], tolerance[1]
    new_pz = pz[(px > tm) & (px < tM)]
    new_px = px[(px > tm) & (px < tM)]
    px = new_px
    pz = new_pz

    if len(pz) == 0:
        print("NO AMPLITUDES WITHIN TOLERANCE")
        return 0, 0, 0, 0,0,0,0 
    else:
        # Use find_peaks to identify local peaks, avoiding noise peaks
        # distance parameter ensures peaks are separated by at least this many points
        peaks, properties = find_peaks(pz, distance=10)
        if len(peaks) > 0:
            # Find the peak with maximum amplitude among all detected peaks
            ij_peak = np.argmax(pz[peaks])
            # Get the actual index in px/pz arrays
            ij = peaks[ij_peak]
            maxF = px[ij]
            maxAmp = pz[ij]
        else:
            # If no peaks found, fall back to global maximum
            #ij = np.argmax(pz)
            #maxF = px[ij]
            #maxAmp = pz[ij]
            maxF, maxAmp = 0, 0
    
    return maxF, maxAmp, e_minObs, e_maxObs, riseset_flag, px, pz, b