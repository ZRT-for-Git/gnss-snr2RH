import numpy as np
import pandas as pd
import pickle
import os
import utils as u

# -------------------------------------------------------------- 
# Data preparation
# --------------------------------------------------------------
def station_gpt(site:str, site_lat:float, site_lon:float):
    """
    Apply the GPT model to the SNR data.
    Function same as the readWrite_gpt2_1w in Larson's.

    Params:
    site: str, the site name
    site_lat: float, the site latitude
    site_lon: float, the site longitude
    """
    output = f"input/{site}/{site}_refr.txt"
    if os.path.exists(output):
        #print(f"Station Specific Refraction File {output} already exists")
        return
    else:    
        os.makedirs(os.path.dirname(output), exist_ok=True)

        # deg2rad
        dlat = np.deg2rad(site_lat)
        dlon = np.deg2rad(site_lon)

        # read VMF gridfile
        f = open("input/gpt_1wA.pickle", "rb")
        [P_grid, T_grid, Q_grid, dT_grid, U, Hs, ah_grid, aw_grid, la_grid, Tm_grid] = pickle.load(f)
        f.close()

        idx = np.zeros(4, dtype=int)
        idx_lat = np.zeros(4, dtype=int)
        idx_lon = np.zeros(4, dtype=int)

        # figure out the index of the gridfile
        if (dlon < 0):
            plon = np.rad2deg(dlon + 2*np.pi)
        else:
            plon = np.rad2deg(dlon)

        # transform to polar distance in degrees
        ppod = np.rad2deg(-dlat+np.pi/2)
        # find the index of the nearest gridpoint
        ipod = np.floor(ppod+1)
        ilon = np.floor(plon+1)

        # normalized differences
        diffpod = (ppod - (ipod-0.5))
        difflon = (plon - (ilon-0.5))
        # changed for 1 deg grid
        if (ipod == 181):
            ipod = 180
        if (ilon == 361):
            ilon = 1
        if (ilon == 0):
            ilon = 360
        # get the number of corresponding line
        idx[0] = (ipod - 1) * 360 + ilon
        idx_lat[0] = 90-ipod+1
        idx_lon[0] = ilon-1

        # bilinear interpolation
        ipod1 = ipod + np.sign(diffpod)
        ilon1 = ilon + np.sign(difflon)
        # changed for 1 deg grid
        if (ilon1 == 361):
            ilon1 = 1
        if (ilon1 == 0):
            ilon1 = 360
        # get the number of corresponding line
        idx[1] = (ipod1 - 1) * 360 + ilon # along same long
        idx[2] = (ipod - 1) * 360 + ilon1 # along same polar dist
        idx[3] = (ipod1 - 1) * 360 + ilon1 # diagonal

        # save the lat lon of the gridpoints
        # lat between [-90, 90] and lon between [0, 360]
        idx_lat[1] = 90 - ipod1 + np.sign(diffpod)
        idx_lon[1] = ilon - 1
        idx_lat[2] = 90 - ipod + 1
        idx_lon[2] = ilon1 - np.sign(difflon)
        idx_lat[3] = 90 - ipod1 + np.sign(diffpod)
        idx_lon[3] = ilon1 - np.sign(difflon)

        idx = idx - 1
        idx_list = idx.tolist()

        w = 0
        fout = open(output, "w+")
        for a in idx_list:
            for k in [0, 1, 2, 3, 4]:
                fout.write(" {0:4.0f} {1:5.0f} {2:13.4f} {3:10.4f} {4:10.6f} {5:10.4f} {6:12.5f} {7:12.5f} {8:10.6f} {9:10.6f} {10:10.6f} {11:10.4f} \n".format(
                    idx_lat[w], idx_lon[w],P_grid[a,k],T_grid[a,k],Q_grid[a,k]*1000,dT_grid[a,k]*1000,U[a,0],Hs[a,0], ah_grid[a,k]*1000, aw_grid[a,k]*1000, la_grid[a,k], Tm_grid[a,k]))
            w += 1
        fout.close()
        #print("Station Specific Refraction File Is Written")

def read_refr(site:str, site_lat:float, site_lon:float):
    """
    read existing station specific refraction file
    Functtion same as the read_4by5 in Larson's.

    Params:
    site: str, the site name
    site_lat: float, the site latitude in degree
    site_lon: float, the site longitude in degree
    """
    input = f"input/{site}/{site}_refr.txt"
    if not os.path.exists(input):
        station_gpt(site, site_lat, site_lon)
    x = np.genfromtxt(input, comments="%")
    max_idx = 4
    p_grid = np.zeros((max_idx, 5))
    T_grid = np.zeros((max_idx, 5))
    Q_grid = np.zeros((max_idx, 5))
    dT_grid = np.zeros((max_idx, 5))
    u = np.zeros(max_idx)
    Hs = np.zeros(max_idx)
    ah_grid = np.zeros((max_idx, 5))
    aw_grid = np.zeros((max_idx, 5))
    la_grid = np.zeros((max_idx, 5))
    Tm_grid = np.zeros((max_idx, 5))

    for n in range(0, max_idx):
        ij = 0
        u[n] = x[n*5, 6]
        Hs[n] = x[n*5, 7]
        for m in range(n*5, (n+1)*5):
            p_grid[n, ij] = x[m, 2]
            T_grid[n, ij] = x[m, 3]
            Q_grid[n, ij] = x[m, 4]/1000
            dT_grid[n, ij] = x[m, 5]/1000
            ah_grid[n, ij] = x[m, 8]/1000
            aw_grid[n, ij] = x[m, 9]/1000
            la_grid[n, ij] = x[m, 10]
            Tm_grid[n, ij] = x[m, 11]
            ij += 1
    return p_grid, T_grid, Q_grid, dT_grid, u, Hs, ah_grid, aw_grid, la_grid, Tm_grid

# ---------------------------------------------------------------
# Atmospheric parameters calculation
# ---------------------------------------------------------------
def gpt2_1w(site:str, dmjd:float, site_lat:float, site_lon:float, hell:float, it:int):
    """
    Apply the GPT2.1w model to the SNR data.

    Params:
    site: str, the site name
    dmjd: float, the modified Julian date
    site_lat: float, the site latitude in degree
    site_lon: float, the site longitude in degree
    hell: float, the ellipsoid height of the station
    it: int
        case 1: no time variation but static quantities
        case 0: with time variation (annual and semiannual terms)
    """
    dlat = np.deg2rad(site_lat)
    dlon = np.deg2rad(site_lon)
    if (dlon < 0):
        plon = np.rad2deg(dlon + 2*np.pi)
    else:
        plon = np.rad2deg(dlon)
    # transform to polar distance in degrees
    ppod = np.rad2deg(-dlat+np.pi/2)
    # find the index of the nearest gridpoint
    ipod = np.floor(ppod+1)
    ilon = np.floor(plon+1)
    # normalized differences
    diffpod = (ppod - (ipod-0.5))
    difflon = (plon - (ilon-0.5))
    # change the reference epoch to 1st Jan 2000
    dmjd1 = dmjd - 51544.5

    pi2 = 2*np.pi
    pi4 = 4*np.pi

    gm = 9.80665 # m/s^2, mean gravity
    dMtr = 28.965e-3 # kg/mol
    Rg = 8.31432 # J/(mol·K)

    if (it == 1):
        cosfy, coshy, sinfy, sinhy = 0, 0, 0, 0
    else:
        cosfy = np.cos(pi2*dmjd1/365.25)
        coshy = np.cos(pi4*dmjd1/365.25)
        sinfy = np.sin(pi2*dmjd1/365.25)
        sinhy = np.sin(pi4*dmjd1/365.25)

    cossin = np.array([1, cosfy, sinfy, coshy, sinhy])
    # initialization of new vectors
    p, T, dT, Tm, e, ah, aw, la, undu = 0,0,0,0,0,0,0,0,0
    undul, Ql, dTl, Tl, pl, ahl, awl, lal, Tml, el = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)

    p_grid, T_grid, Q_grid, dT_grid, u, Hs, ah_grid, aw_grid, la_grid, Tm_grid = read_refr(site, site_lat, site_lon)

    for l in [0, 1, 2, 3]:
        KL = l
        # transform ellipsoidal height to orthometric height
        undul[l] = u[KL]
        hgt = hell - undul[l]
        # pressure, temperature at the height of the grid
        T0 = T_grid[KL, 0] + T_grid[KL, 1]*cosfy + T_grid[KL, 2]*sinfy + T_grid[KL, 3]*coshy + T_grid[KL, 4]*sinhy
        tg = np.dot(T_grid[KL,:], cossin)

        p0 = p_grid[KL, 0] + p_grid[KL, 1]*cosfy + p_grid[KL, 2]*sinfy + p_grid[KL, 3]*coshy + p_grid[KL, 4]*sinhy
        # humidity at the height of the grid
        Ql[l] = Q_grid[KL, 0] + Q_grid[KL, 1]*cosfy + Q_grid[KL, 2]*sinfy + Q_grid[KL, 3]*coshy + Q_grid[KL, 4]*sinhy
        # reduction = station height - grid height
        Hs1 = Hs[KL]
        redh = hgt - Hs1
        # lapse rate at the height of the grid (deg/m)
        dTl[l] = dT_grid[KL, 0] + dT_grid[KL, 1]*cosfy + dT_grid[KL, 2]*sinfy + dT_grid[KL, 3]*coshy + dT_grid[KL, 4]*sinhy
        # temperature at the height of the station (K)
        Tl[l] = T0 + dTl[l]*redh - 273.15
        # virtual temperature at the height of the station (K)
        Tv = T0 * (1 + 0.6077*Ql[l])
        c = gm*dMtr / (Rg*Tv)
        # pressure (hPa)
        pl[l] = p0 * np.exp(-c*redh) / 100.0
        # hydrostatic coefficient ah
        ahl[l] = ah_grid[KL, 0] + ah_grid[KL, 1]*cosfy + ah_grid[KL, 2]*sinfy + ah_grid[KL, 3]*coshy + ah_grid[KL, 4]*sinhy
        # wet coefficient aw
        awl[l] = aw_grid[KL, 0] + aw_grid[KL, 1]*cosfy + aw_grid[KL, 2]*sinfy + aw_grid[KL, 3]*coshy + aw_grid[KL, 4]*sinhy
        # water vapor decrease factor
        lal[l] = la_grid[KL, 0] + la_grid[KL, 1]*cosfy + la_grid[KL, 2]*sinfy + la_grid[KL, 3]*coshy + la_grid[KL, 4]*sinhy
        # mean temperature of the water vapor
        Tml[l] = Tm_grid[KL, 0] + Tm_grid[KL, 1]*cosfy + Tm_grid[KL, 2]*sinfy + Tm_grid[KL, 3]*coshy + Tm_grid[KL, 4]*sinhy
        # water vapor pressure (hPa)
        e0 = Ql[l]*p0 / (0.622+0.378*Ql[l])/100.0
        aa = 100*pl[l]/p0
        bb = lal[l]+1
        el[l] = e0 * np.power(aa, bb)

    dnpod1 = np.abs(diffpod) # dist to nearer point
    dnpod2 = 1 - dnpod1 # dist to distant point
    dnlon1 = np.abs(difflon)
    dnlon2 = 1 - dnlon1

    # pressure
    R1 = dnpod2*pl[0] + dnpod1*pl[1]
    R2 = dnpod2*pl[2] + dnpod1*pl[3]
    p = dnlon2*R1 + dnlon1*R2
    # temperature
    R1 = dnpod2*Tl[0] + dnpod1*Tl[1]
    R2 = dnpod2*Tl[2] + dnpod1*Tl[3]
    T = dnlon2*R1 + dnlon1*R2
    # temperature (deg/km)
    R1 = dnpod2*dTl[0] + dnpod1*dTl[1]
    R2 = dnpod2*dTl[2] + dnpod1*dTl[3]
    dT = (dnlon2*R1 + dnlon1*R2) * 1000
    # water vapor pressure
    R1 = dnpod2*el[0] + dnpod1*el[1]
    R2 = dnpod2*el[2] + dnpod1*el[3]
    e = dnlon2*R1 + dnlon1*R2
    # hydrostatic coefficient
    R1 = dnpod2*ahl[0] + dnpod1*ahl[1]
    R2 = dnpod2*ahl[2] + dnpod1*ahl[3]
    ah = dnlon2*R1 + dnlon1*R2
    # wet coefficient
    R1 = dnpod2*awl[0] + dnpod1*awl[1]
    R2 = dnpod2*awl[2] + dnpod1*awl[3]
    aw = dnlon2*R1 + dnlon1*R2
    # undulation
    R1 = dnpod2*undul[0] + dnpod1*undul[1]
    R2 = dnpod2*undul[2] + dnpod1*undul[3]
    undu = dnlon2*R1 + dnlon1*R2
    # water vapor decrease factor
    R1 = dnpod2*lal[0] + dnpod1*lal[1]
    R2 = dnpod2*lal[2] + dnpod1*lal[3]
    la = dnlon2*R1 + dnlon1*R2
    # mean temperature of the water vapor
    R1 = dnpod2*Tml[0] + dnpod1*Tml[1]
    R2 = dnpod2*Tml[2] + dnpod1*Tml[3]
    Tm = dnlon2*R1 + dnlon1*R2
    return p, T, dT, Tm, e, ah, aw, la, undu

def refrc_Rueger(drypress:float, vpress:float, temp:float):
    """
    calculate the atmospheric refractivity using Rueger's formula

    Rueger, Jean M. "Refractive index formulae for radio waves." Proceedings of the 
    FIG XXII International Congress, Washington, DC, USA. Vol. 113. 2002.

    Params:
    drypress: float, the dry pressure in hPa
    vpress: float, the water vapor pressure in hPa
    temp: float, the temperature in K
    
    Returns:
    ref: list, the refractivity calculated using Rueger's formula, hydrostatic component, and wet component
    """
    # Rueger's best average, for 375 ppm CO2, 77.690 for 392 ppm CO2
    [K1r, K2r, K3r] = [77.689, 71.2952, 375463.0]
    Nrueger = K1r*drypress/temp + K2r*vpress/temp + K3r*vpress/(temp*temp)
    # gas constant (SI exact), molar masses of dry air and water, kg/mol
    [Rgas, Md, Mw] = [8.31446261815324,0.0289644,0.01801528]
    # density, kg/m^3
    drydensity = drypress*100.0*Md / (Rgas*temp)
    vdensity = vpress*100.0*Mw / (Rgas*temp)
    totaldensity = drydensity + vdensity

    Nhydro = K1r*Rgas*totaldensity/Md / 100.0
    K2rr = K2r - K1r * Mw/Md
    Nwet = K2rr*vpress/temp + K3r*vpress/(temp*temp)
    ref = [Nrueger, Nhydro, Nwet]
    return ref

def N_layer(N_ant:float, Hr:float):
    """
    Computes average refractivity of the top (antenna) and bottom (reflecting surface) of this layer
    Peng (2023), DOI: 10.1109/TGRS.2023.3332422

    Params:
    N_ant: float, the refractivity at the antenna height in ppm
    Hr: float, reflector height in meters (height difference between the antenna and the reflecting surface)
    
    Returns:
    Nl: float, the average refractivity of the layer in ppm
    """
    Nl = N_ant * (1+np.exp(Hr/8000.0)) / 2
    return Nl

# ---------------------------------------------------------------
# Zenith delay calculation
# ---------------------------------------------------------------
def saastam2(press:float, lat:float, height:float):
    """
    Computes the Zenith Hydrostatic Delay using the Saastamoinen model 
    with updated refractivity equation from Rueger (2002)

    Saastamoinen, J. (1972). Atmospheric corrections for the troposphere and 
    stratosphere in radio ranging of satellites. The Use of Artificial Satellites for 
    Geodesy, Geophysics Monograph Service, 15, 274-251.

    Feng, P., Li, F., Yan, J., Zhang, F., & Barriot, J. P. (2020). 
    Assessment of the accuracy of the Saastamoinen model and VMF1/VMF3 mapping functions 
    with respect to ray-tracing from radiosonde data in the framework of GNSS meteorology. 
    Remote Sensing, 12(20), 3337.

    Params:
    press: float, the pressure in hPa
    lat: float, the latitude in degrees
    height: float, the ellipsoidal height of the station in meters
    
    Returns:
    zhd: float, the Zenith Hydrostatic Delay in meters
    """
    phi = np.deg2rad(lat)
    hgt_km = height / 1000.0
    f = 1.0- 0.0026*np.cos(2*phi) - 0.00028*hgt_km
    zhd = 2.2794*press/f / 1000 # meters
    return zhd

def asknewet(e:float, Tm:float, lambda_val:float):
    """
    Determines the zenith wet delay based on the equation 22 by Askne and Nordius (1987)

    Askne and Nordius, Estimation of tropospheric delay for microwaves from surface weather data,
    Radio Science, Vol 22(3): 379-386, 1987.

    Params:
    e: float, the water vapor pressure in hPa
    Tm: float, the mean temperature in K
    lambda_val: float, water vapor lapse rate
    
    Returns:
    zwd: float, the Zenith Wet Delay in meters
    """
    # coefficients for the Askne and Nordius (1987) model
    k1 = 77.694 # K/hPa
    k2 = 64.79 # K/hPa
    k2p = k2 - k1*18.0152/28.9644 # K/hPa
    k3 = 377600 # K^2/hPa
    
    gm = 9.80665 # m/s^2, mean gravity
    dMtr = 28.965e-3 # kg/mol
    Rg = 8.31432 # J/(mol·K)
    # specific gas constant for dry consituents
    Rd = Rg / dMtr # J/(kg·K)
    zwd = 1e-6 * (k2p + k3/Tm)*Rd / (lambda_val+1) / gm * e
    return zwd

# ------------------------------------------------
# Mapping function calculation
# ------------------------------------------------
def gmf_deriv(dmjd:float, lat:float, lon:float, dhgt:float, zd:float):
    """
    This subroutine determines the Global Mapping Functions GMF and derivative.

    Params:
    dmjd: float, the modified Julian date
    lat: float, the latitude in degrees
    lon: float, the longitude in degrees
    dhgt: float, height in meters
    zd: float, the zenith distance in degrees

    Returns:
    gmfh(2): float, hydrostatic mapping function and derivative wrt z
    gmfw(2): float, wet mapping function and derivative wrt z
    """
    ah_mean=[+1.2517e+02, +8.503e-01, +6.936e-02, -6.760e+00, +1.771e-01,
             +1.130e-02, +5.963e-01, +1.808e-02, +2.801e-03, -1.414e-03,
             -1.212e+00, +9.300e-02, +3.683e-03, +1.095e-03, +4.671e-05,
             +3.959e-01, -3.867e-02, +5.413e-03, -5.289e-04, +3.229e-04,
             +2.067e-05, +3.000e-01, +2.031e-02, +5.900e-03, +4.573e-04,
             -7.619e-05, +2.327e-06, +3.845e-06, +1.182e-01, +1.158e-02,
             +5.445e-03, +6.219e-05, +4.204e-06, -2.093e-06, +1.540e-07,
             -4.280e-08, -4.751e-01, -3.490e-02, +1.758e-03, +4.019e-04,
             -2.799e-06, -1.287e-06, +5.468e-07, +7.580e-08, -6.300e-09,
             -1.160e-01, +8.301e-03, +8.771e-04, +9.955e-05, -1.718e-06,
             -2.012e-06, +1.170e-08, +1.790e-08, -1.300e-09, +1.000e-10]

    bh_mean=[+0.000e+00, +0.000e+00, +3.249e-02, +0.000e+00, +3.324e-02,
             +1.850e-02, +0.000e+00, -1.115e-01, +2.519e-02, +4.923e-03,
             +0.000e+00, +2.737e-02, +1.595e-02, -7.332e-04, +1.933e-04,
             +0.000e+00, -4.796e-02, +6.381e-03, -1.599e-04, -3.685e-04,
             +1.815e-05, +0.000e+00, +7.033e-02, +2.426e-03, -1.111e-03,
             -1.357e-04, -7.828e-06, +2.547e-06, +0.000e+00, +5.779e-03,
             +3.133e-03, -5.312e-04, -2.028e-05, +2.323e-07, -9.100e-08,
             -1.650e-08, +0.000e+00, +3.688e-02, -8.638e-04, -8.514e-05,
             -2.828e-05, +5.403e-07, +4.390e-07, +1.350e-08, +1.800e-09,
             +0.000e+00, -2.736e-02, -2.977e-04, +8.113e-05, +2.329e-07,
             +8.451e-07, +4.490e-08, -8.100e-09, -1.500e-09, +2.000e-10]

    ah_amp=[ -2.738e-01, -2.837e+00, +1.298e-02, -3.588e-01, +2.413e-02,
            +3.427e-02, -7.624e-01, +7.272e-02, +2.160e-02, -3.385e-03,
            +4.424e-01, +3.722e-02, +2.195e-02, -1.503e-03, +2.426e-04,
            +3.013e-01, +5.762e-02, +1.019e-02, -4.476e-04, +6.790e-05,
            +3.227e-05, +3.123e-01, -3.535e-02, +4.840e-03, +3.025e-06,
            -4.363e-05, +2.854e-07, -1.286e-06, -6.725e-01, -3.730e-02,
            +8.964e-04, +1.399e-04, -3.990e-06, +7.431e-06, -2.796e-07,
            -1.601e-07, +4.068e-02, -1.352e-02, +7.282e-04, +9.594e-05,
            +2.070e-06, -9.620e-08, -2.742e-07, -6.370e-08, -6.300e-09,
            +8.625e-02, -5.971e-03, +4.705e-04, +2.335e-05, +4.226e-06,
            +2.475e-07, -8.850e-08, -3.600e-08, -2.900e-09, +0.000e+00]

    bh_amp=[+0.000e+00, +0.000e+00, -1.136e-01, +0.000e+00, -1.868e-01,
            -1.399e-02, +0.000e+00, -1.043e-01, +1.175e-02, -2.240e-03,
            +0.000e+00, -3.222e-02, +1.333e-02, -2.647e-03, -2.316e-05,
            +0.000e+00, +5.339e-02, +1.107e-02, -3.116e-03, -1.079e-04,
            -1.299e-05, +0.000e+00, +4.861e-03, +8.891e-03, -6.448e-04,
            -1.279e-05, +6.358e-06, -1.417e-07, +0.000e+00, +3.041e-02,
            +1.150e-03, -8.743e-04, -2.781e-05, +6.367e-07, -1.140e-08,
            -4.200e-08, +0.000e+00, -2.982e-02, -3.000e-03, +1.394e-05,
            -3.290e-05, -1.705e-07, +7.440e-08, +2.720e-08, -6.600e-09,
            +0.000e+00, +1.236e-02, -9.981e-04, -3.792e-05, -1.355e-05,
            +1.162e-06, -1.789e-07, +1.470e-08, -2.400e-09, -4.000e-10]

    aw_mean=[+5.640e+01, +1.555e+00, -1.011e+00, -3.975e+00, +3.171e-02,
             +1.065e-01, +6.175e-01, +1.376e-01, +4.229e-02, +3.028e-03,
             +1.688e+00, -1.692e-01, +5.478e-02, +2.473e-02, +6.059e-04,
             +2.278e+00, +6.614e-03, -3.505e-04, -6.697e-03, +8.402e-04,
             +7.033e-04, -3.236e+00, +2.184e-01, -4.611e-02, -1.613e-02,
             -1.604e-03, +5.420e-05, +7.922e-05, -2.711e-01, -4.406e-01,
             -3.376e-02, -2.801e-03, -4.090e-04, -2.056e-05, +6.894e-06,
             +2.317e-06, +1.941e+00, -2.562e-01, +1.598e-02, +5.449e-03,
             +3.544e-04, +1.148e-05, +7.503e-06, -5.667e-07, -3.660e-08,
             +8.683e-01, -5.931e-02, -1.864e-03, -1.277e-04, +2.029e-04,
             +1.269e-05, +1.629e-06, +9.660e-08, -1.015e-07, -5.000e-10]

    bw_mean=[+0.000e+00, +0.000e+00, +2.592e-01, +0.000e+00, +2.974e-02,
             -5.471e-01, +0.000e+00, -5.926e-01, -1.030e-01, -1.567e-02,
             +0.000e+00, +1.710e-01, +9.025e-02, +2.689e-02, +2.243e-03,
             +0.000e+00, +3.439e-01, +2.402e-02, +5.410e-03, +1.601e-03,
             +9.669e-05, +0.000e+00, +9.502e-02, -3.063e-02, -1.055e-03,
             -1.067e-04, -1.130e-04, +2.124e-05, +0.000e+00, -3.129e-01,
             +8.463e-03, +2.253e-04, +7.413e-05, -9.376e-05, -1.606e-06,
             +2.060e-06, +0.000e+00, +2.739e-01, +1.167e-03, -2.246e-05,
             -1.287e-04, -2.438e-05, -7.561e-07, +1.158e-06, +4.950e-08,
             +0.000e+00, -1.344e-01, +5.342e-03, +3.775e-04, -6.756e-05,
             -1.686e-06, -1.184e-06, +2.768e-07, +2.730e-08, +5.700e-09]

    aw_amp=[+1.023e-01, -2.695e+00, +3.417e-01, -1.405e-01, +3.175e-01,
            +2.116e-01, +3.536e+00, -1.505e-01, -1.660e-02, +2.967e-02,
            +3.819e-01, -1.695e-01, -7.444e-02, +7.409e-03, -6.262e-03,
            -1.836e+00, -1.759e-02, -6.256e-02, -2.371e-03, +7.947e-04,
            +1.501e-04, -8.603e-01, -1.360e-01, -3.629e-02, -3.706e-03,
            -2.976e-04, +1.857e-05, +3.021e-05, +2.248e+00, -1.178e-01,
            +1.255e-02, +1.134e-03, -2.161e-04, -5.817e-06, +8.836e-07,
            -1.769e-07, +7.313e-01, -1.188e-01, +1.145e-02, +1.011e-03,
            +1.083e-04, +2.570e-06, -2.140e-06, -5.710e-08, +2.000e-08,
            -1.632e+00, -6.948e-03, -3.893e-03, +8.592e-04, +7.577e-05,
            +4.539e-06, -3.852e-07, -2.213e-07, -1.370e-08, +5.800e-09]

    bw_amp=[+0.000e+00, +0.000e+00, -8.865e-02, +0.000e+00, -4.309e-01,
            +6.340e-02, +0.000e+00, +1.162e-01, +6.176e-02, -4.234e-03,
            +0.000e+00, +2.530e-01, +4.017e-02, -6.204e-03, +4.977e-03,
            +0.000e+00, -1.737e-01, -5.638e-03, +1.488e-04, +4.857e-04,
            -1.809e-04, +0.000e+00, -1.514e-01, -1.685e-02, +5.333e-03,
            -7.611e-05, +2.394e-05, +8.195e-06, +0.000e+00, +9.326e-02,
            -1.275e-02, -3.071e-04, +5.374e-05, -3.391e-05, -7.436e-06,
            +6.747e-07, +0.000e+00, -8.637e-02, -3.807e-03, -6.833e-04,
            -3.861e-05, -2.268e-05, +1.454e-06, +3.860e-07, -1.068e-07,
            +0.000e+00, -2.658e-02, -1.947e-03, +7.131e-04, -3.506e-05,
            +1.885e-07, +5.792e-07, +3.990e-08, +2.000e-08, -5.700e-09]
    
    pi = np.pi

    doy = dmjd-44239.0+1-28
    # degree n and order m
    nmax, mmax = 9, 9
    # degree to radians
    dlat = np.deg2rad(lat)
    dlon = np.deg2rad(lon)
    zd = np.deg2rad(zd)
    # unit vector
    x = np.cos(dlat)*np.cos(dlon)
    y = np.cos(dlat)*np.sin(dlon)
    z = np.sin(dlat)

    # Legendre polynomials
    V=[[0. for j in range(nmax+1) ] for i in range(nmax+1)]
    W = [[0. for j in range(mmax + 1)] for i in range(mmax + 1)]

    V[0][0]=1.0
    W[0][0]=0.0
    V[1][0]=z*V[0][0]
    W[1][0]=0.0

    for n in range(2,nmax+1):
        V[n][0]=((2*n-1) * z * V[n-1][0] - (n-1) * V[n-2][0])  / n
        W[n][0]=0.0


    for m in range(1,nmax+1):
        V[m][m] = (2 * m - 1) * (x * V[m - 1][m - 1] - y * W[m - 1][m - 1])
        W[m][m] = (2 * m - 1) * (x * W[m - 1][m - 1] + y * V[m - 1][m - 1])

        if m<nmax:
            V[m + 1][m] = (2 * m + 1) * z * V[m][m]
            W[m + 1][m] = (2 * m + 1) * z * W[m][m]
        for n in range(m+2,nmax+1):
            V[n][m] = ((2 * n - 1) * z * V[n-1][m] - (n + m - 1) * V[n-2][m]) / (n - m)
            W[n][m] = ((2 * n - 1) * z * W[n-1][m] - (n + m - 1) * W[n-2][m]) / (n - m)
    
    # hydrostatic
    bh = 0.0029
    c0h = 0.062
    if dlat <0.: # southern hemisphere
        phh = pi
        c11h = 0.007
        c10h = 0.002
    else: # northern hemisphere
        phh = 0
        c11h = 0.005
        c10h = 0.001
    
    ch = c0h + ((np.cos(doy/365.25*2*pi+phh) + 1) * c11h/2 + c10h) * (1-np.cos(dlat))
    ahm, aha = 0.0, 0.0
    i = 0
    for n in range(0,nmax+1):
        for m in range(0,n+1):
            ahm = ahm + (ah_mean[i] * V[n][m] + bh_mean[i] * W[n][m])
            aha = aha + (ah_amp[i] * V[n][m] + bh_amp[i] * W[n][m])
            i += 1
    ah=(ahm + aha*np.cos(doy/365.25*2.0*pi))*1e-5

    sine = np.sin(pi / 2 - zd)
    cose = np.cos(pi / 2 - zd)
    beta = bh / (sine + ch)
    gamma = ah / (sine + beta)
    topcon = (1.0 + ah / (1.0 + bh / (1.0 + ch)))
    gmfh=[0.,0.]
    gmfh[0] = topcon / (sine + gamma)
    # derivative
    gmfh[1] = gmfh[0] ** 2 / topcon * cose * (1 - gamma ** 2 / ah * (1 - beta ** 2 / bh))

    # height correction for hydrostatic mapping function from Niell (1996)
    a_ht = 2.53e-5
    b_ht = 5.49e-3
    c_ht = 1.14e-3
    hs_km = dhgt / 1000.0

    beta = b_ht / (sine + c_ht)
    gamma = a_ht / (sine + beta)
    topcon = (1.0 + a_ht / (1.0 + b_ht / (1.0 + c_ht)))
    ht_corr_coef = 1 / sine - topcon / (sine + gamma)
    ht_corr = ht_corr_coef * hs_km
    gmfh[0] = gmfh[0] + ht_corr
    # derivative
    gmfh[1]= gmfh[1] + (cose/sine**2 - topcon*cose/(sine+gamma)**2*(1-gamma**2/a_ht*(1-beta**2/b_ht))) * hs_km

    # wet
    bw = 0.00146
    cw = 0.04391
    awm = 0.0
    awa = 0.0
    i=0
    for n in range(0,nmax+1):
        for m in range(0,n+1):
            awm = awm + (aw_mean[i] * V[n][m] + bw_mean[i] * W[n][m])
            awa = awa + (aw_amp[i] * V[n][m] + bw_amp[i] * W[n][m])
            i=i+1

    aw = (awm + awa * np.cos(doy / 365.250 * 2 * pi))*1e-5
    beta = bw / (sine + cw)
    gamma = aw / (sine + beta)
    topcon = (1.0 + aw / (1.0 + bw / (1.0 + cw)))

    gmfw = [0., 0.]
    gmfw[0] = topcon / (sine + gamma)
    # derivative
    gmfw[1] = gmfw[0] ** 2 / topcon * cose * (1 - gamma ** 2 / aw * (1 - beta ** 2 / bw))

    return [gmfh[0],gmfh[1],gmfw[0],gmfw[1]]

def mpf_tot(gmf_h:float, gmf_w:float, zhd:float, zwd:float):
    """
    Finds the total mapping function by weighting the hydrostatic and wet mapping 
    function with the zenith hydrostatic and wet delay.

    Params:
    gmf_h: float, the hydrostatic mapping function
    gmf_w: float, the wet mapping function
    zhd: float, the zenith hydrostatic delay in meters
    zwd: float, the zenith wet delay in meters

    Returns:
    mpf_tot1: float, the total mapping function
    """
    mpf_tot1 = (zhd*gmf_h + zwd*gmf_w) / (zhd + zwd)
    return mpf_tot1

def dmpf_dh(el:float, dhgt:float):
    """
    Station height correction of the hydrostatic mapping function (Niell, 1996)

    Niell, A. E. (1996). Global mapping functions for the atmosphere delay at
    radio wavelengths. Journal of geophysical research: solid earth, 101(B2), 3227-3246.

    Boehm, J., Werl, B., & Schuh, H. (2006). Troposphere mapping functions for
    GPS and very long baseline interferometry from European Centre for Medium‐Range
    Weather Forecasts operational analysis data. JGR: Solid Earth, 111(B2).

    Params:
    el: float, true elevation angle in degree
    dhgt: float, height difference in meters.

    Returns:
    ht_corr: float, correction to the hydrostatic mapping function (vmf1h= vmf1h + ht_corr)
    """
    sine = np.sin(np.radians(el))
    [a_ht, b_ht, c_ht] = [0.0000253, 0.00549, 0.00114]
    hs_km = dhgt/1000.0
    beta = b_ht / (sine+c_ht)
    topcon = (1.0 + a_ht/(1.0 + b_ht/(1.0 + c_ht)))
    ht_corr_coef = 1.0/sine - topcon/(sine + a_ht/(sine+beta))
    return ht_corr_coef * hs_km

# ---------------------------------------------------------------
# Elevation angle correction model
# ---------------------------------------------------------------

# Bennett Model
def corr_el_angles(el_deg:np.array, press:float, temp:float):
    """
    correct the elevation angles for the atmospheric refraction using simple angle bending model

    Params:
    el_deg: np.array, the elevation angles in degrees
    press: float, the pressure in hPa
    temp: float, the temperature in K
    """
    corr_el_arc_min = 510 / (9/5.0*temp + 492) * press/1010.16 * 1.0/np.tan(np.deg2rad(el_deg + 7.31/(el_deg+4.4)))
    correction = corr_el_arc_min/60.0

    corr_el_deg = el_deg + correction
    return corr_el_deg

# Ulich Model
def Ulich_Bending_Angle(ele:np.array, N0:float):
    """
    This function computes the atmospheric bending angle with the Ulich equation.

    Equation (18) in Ulich, B. L. (1981). Millimeter wave radio telescopes: 
    Gain and pointing characteristics. International Journal of Infrared and Millimeter Waves, 2, 293-310.

    Params:
    ele: np.array, the elevation angles in degrees
    N0: float, the refractivity at the surface in ppm

    Returns:
    De: numpy array of floats, corrected elevation angles in degrees
    """
    ele = np.radians(ele)
    r = N0 / 1_000_000.0
    f = np.cos(ele) / (np.sin(ele) + 0.00175 * np.tan(np.radians(87.5) - ele))
    dE = np.degrees(f*r)
    return ele + dE

# MPF Model
def Equivalent_Angle_Corr_mpf(ele:np.array, mpf_tot:float, N0:float, Hr_apr:float):
    """
    This function computes the equvilent angular correction to apply the 
    tropospheric delay calculated with the mapping function.

    Williams, S. D. P., & Nievinski, F. G. (2017). Tropospheric delays in ground‐based 
    GNSS multipath reflectometry—Experimental evidence from coastal sites. Journal of Geophysical 
    Research: Solid Earth, 122(3), 2310-2327.

    Strandberg, J. (2020). New methods and applications for interferometric GNSS 
    reflectometry. Chalmers Tekniska Hogskola (Sweden).
    
    Params:
    ele: np.array, true elevation angle in degrees
    mpf_tot: float, total mapping function
    N0: float, refractivity at GNSS antenna in part-per-million
    Hr_apr: float, approximate reflector height in meters

    ReturnsL
    dele: float, equvilent angular correction in degrees
    """
    Nl = N_layer(N0, Hr_apr)
    dsin_mpf = Nl * mpf_tot / 1_000_000.0  # correction to the sine value
    ele_eqv = np.degrees(np.arcsin(np.sin(np.radians(ele)) + dsin_mpf))
    dele = ele_eqv -ele
    return dele

# NITE Model
# Before applying, correct the Earth curvature geometry
def sita_Earth(Hr:float, e_A:float):
    """
    This function computes the angular separation of the antenna and the 
    reflection point in earth surface, view from earth center

    See Equation (7) in Peng (2023), DOI: 10.1109/TGRS.2023.3332422

    Params:
    Hr: float, reflector height in meters
    e_A: float, apparent elevation angle at the antenna, in degrees

    Returns:
    sita_E: float, earth center angle in degrees
    """
    # earth center angle between the reflection point and the GNSS antenna
    sita_E = Hr / (6378137 * np.tan(np.radians(e_A)))
    return np.degrees(sita_E)

def sita_Satellite(Hr:float, e_A:float):
    """
    This function computes the angle formed by the antenna-satellite line-of-sight 
    and the reflection point-satellite LoS

    Equation (8) in Peng (2023), DOI: 10.1109/TGRS.2023.3332422

    Params:
    Hr: float, reflector height in meters
    e_A: float, apparent elevation angle at the antenna, in degrees

    Returns:
    sita_S : float, satellite angle in degrees (small for MEO satellites)
    """
    ant2satell = 4.*6378137.0    # assume satellite distance 4 times earth radius
    sita_S = 2 * Hr * np.cos(np.radians(e_A)) / ant2satell
    return np.degrees(sita_S)

def dH_curve(Hr:float, Re:float, e_A:float):
    """
    Computes vertical displacement of the reflection point vs. that of a "planar reflection"

    See Equation (7) in Peng (2023), DOI: 10.1109/TGRS.2023.3332422

    Params:
    Hr: float, reflector height in meters
    Re: float, (Gaussian) radius of the Earth in meters
    e_A: float, apparent elevation angle at the antenna, in degrees

    Returns:
    dH: float, vertial displacement of the reflection point in meters
    """
    dH = Re * (1.0 - np.cos(Hr / np.tan(np.radians(e_A)) / Re))
    return dH

def Hv_Hr_ratio(Hr:float, Re:float, e_A:float):
    """
    This function computes the ratio between the "vertical height difference between
    the antenna and the refection point" and the "reflector height", assuming a 
    sperical reflector (ocean)

    See equation (23) in Peng (2023), DOI: 10.1109/TGRS.2023.3332422

    Params:
    Hr: float, approximate reflector height in meters
    Re: float, (Gaussian) radius of the Earth in meters
    e_A: float, apparent elevation angle at the antenna, in degrees

    Returns:
    ratio: float, always bigger than 1
    """
    dH = Re * (1.0 - np.cos(Hr / np.tan(np.radians(e_A)) / Re))
    ratio = (Hr+dH)/Hr
    return ratio

def Equivalent_Angle_Corr_NITE(Hr_apr:float, e_T:float, N_ant:float, ztd_ant:float, mpf_tot:float, dmpf_de_tot:float):
    """
    This function computes the "equvilent" angular correction to apply the 
    NITE formula on the true elevation angle ele_eqv = e_T + dele

    Equation (24) in Peng (2023), DOI: 10.1109/TGRS.2023.3332422

    The variable substitude method can be found in Strandberg, J. (2020). 
    New methods and applications for interferometric GNSS reflectometry. 
    Chalmers Tekniska Hogskola (Sweden).

    Params:
    Hr_apr : float, approximate a-priori reflector height, in meters
    e_T : float, satellite true elevation angle in degree
    N_ant : float, atmospheric refractivity at the GNSS antenna, in ppm
    ztd_ant : float, zenith total delay at the antenna, in meters
    mpf_tot : float, total mapping function for this elevation angle
    dmpf_de_tot : float, derivative of the mapping function over elevation angle
    
    Returns:
    dele : float, equvilent angular correction in degrees
    """
    e_A = Ulich_Bending_Angle(e_T, N_ant)
    sita_E = sita_Earth(Hr_apr, e_A)
    sita_S = sita_Satellite(Hr_apr, e_A)
    e_A_r = e_A+sita_E+sita_S
    Hv_ratio = Hv_Hr_ratio(Hr_apr, 6378137.0, e_A)
    sin_eqv_geo = 0.5 * Hv_ratio / np.sin(np.radians(e_A_r + sita_E)) * (1.0 - np.cos(np.radians(e_T + e_A_r + sita_E)))
    Nl = N_layer(N_ant, Hr_apr)
    dsin_up = Hv_ratio*(Nl / 1_000_000.0)/np.sin(np.radians(e_A_r + sita_E))
    ddele_T_dh = np.tan(np.radians(e_A))
    dsin_down = Nl / 1_000_000.0*mpf_tot-ztd_ant*(dmpf_de_tot*(1.0 / (6378137.0 *ddele_T_dh ))+dmpf_dh(e_T, dhgt=1.0))
    dsin = 0.5*(dsin_up + dsin_down)
    ele_eqv = np.degrees(np.arcsin(sin_eqv_geo + dsin))
    dele = ele_eqv - e_T
    return dele

# ---------------------------------------------------------------
# Entrance to choose methods to correct elevations
# ---------------------------------------------------------------
def correct_elevations(ele:np.array, lsp:dict, year:int, doy:int):
    """
    Apply refraction correction to elevation angles.

    Params:
    ele: np.array, the elevation angles in degrees
    lsp: dict, the local site parameters, including lat, lon, height, etc.
    year: int, calendar year
    doy: int, day of year
    
    Returns:
    corrected_ele : numpy array of floats, refraction-corrected elevation angles in degrees
    valid_mask : numpy array of bools, true for each element that survived filtering (some models remove low-elevation data).
    """
    year = int(year)
    doy = int(doy)
    valid_mask = np.ones(len(ele), dtype=bool)

    if not lsp.get('refraction', False):
        return ele.copy(), valid_mask
    site = lsp['site']
    lat = lsp['lat']
    lon = lsp['lon']
    ht = lsp['ht']
    refraction_model = lsp.get('refr_model', 1)

    # compute MJD
    month, day = u.doy2ymd(year, doy)
    dmjd, _ = u.mjd(year, month, day, 0, 0, 0)

    # ensure GPT2 grid file exists
    station_gpt(site, lat, lon)

    # Time-varying for models 2, 4, 5, 6
    it = 0 if refraction_model in [2, 4, 5, 6] else 1
    p, T, dT, Tm, humidity, ah, aw, la, undu = gpt2_1w(site, dmjd, lat, lon, ht, it)

    # Bennett (models 1, 2)
    if refraction_model in [1, 2]:
        # 1 for normal, 2 for time-varying
        corrected_ele = corr_el_angles(ele, p, T)
        return corrected_ele, valid_mask
    
    TempK = T + 273.15
    vapor = humidity
    pressure = p
    drypress = pressure - vapor
    N_ant = refrc_Rueger(drypress, vapor, TempK)[0]
    # Ulich (model 3, 4)
    if refraction_model in [3, 4]:
        # 3 for normal, 4 for time-varying
        corrected_ele = Ulich_Bending_Angle(ele, N_ant)
        return corrected_ele, valid_mask
    
    RH_apriori = lsp.get('apriori_rh', 5)
    lat1R = np.radians(lat)
    lon1R = np.radians(lon)

    zhd = saastam2(pressure, lat, ht)
    zwd = asknewet(humidity, Tm, la)

    valid_mask = (ele > 1.5)
    ele_filt = ele[valid_mask]

    zenith_A = 0.5*np.pi - np.radians(ele_filt)
    gmf_h, dgmf_h, gmf_w, dgmf_w = gmf_deriv(dmjd, lat, lon, ht, zenith_A)
    mpf_val = mpf_tot(gmf_h, gmf_w, zhd, zwd)
    dmpf_val = mpf_tot(dgmf_h, dgmf_w, zhd, zwd)
    # NITE (model 5)
    if refraction_model == 5:
        dE = Equivalent_Angle_Corr_NITE(
            RH_apriori, ele_filt, N_ant,
            zhd + zwd, mpf_val, dmpf_val
        )
    # MPF (model 6)
    elif refraction_model == 6:
        dE = Equivalent_Angle_Corr_mpf(
            ele_filt, mpf_val, N_ant, RH_apriori
        )
    
    corrected = ele.copy()
    corrected[valid_mask] = ele_filt + dE
    return corrected, valid_mask