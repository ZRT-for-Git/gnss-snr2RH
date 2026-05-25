# add functions used in retrieve_rh.py but not written in sampling.py
import sqlite3
import sys

from scipy.io import loadmat
from scipy.interpolate import RectBivariateSpline
from datetime import datetime, timedelta, date
from astropy.time import Time
import os
import numpy as np
import math
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import requests
import json
from urllib.parse import urlparse
import pickle
import time
import wget
from ftplib import FTP_TLS
from enum import Enum
from pathlib import Path

def checkEGM():
    """
    Downloads and stores EGM96 file in input/ for use in refl_zones
    
    Returns:
    foundfile: bool, whether the file was found or not
    """
    foundfile = False
    matfile = 'EGM96geoidDATA.mat'
    localdir = 'input'
    if not os.path.isdir(localdir):
        os.makedirs(localdir, exist_ok=True)
    
    localfile = os.path.join(localdir, matfile)
    if os.path.isfile(localfile):
        foundfile = True
    else:
        githubdir = 'https://raw.githubusercontent.com/kristinemlarson/gnssrefl/master/docs/'
        wget.download(githubdir + matfile, localfile)
        if os.path.isfile(localfile):
            foundfile = True
    return foundfile

class EGM96geoid:
    """
    Class for EGM96 geoid corrections
    """
    def __init__(self):
        self.geoid = {}
        egmfile = 'input/EGM96geoidDATA.mat'
        matdata = loadmat(egmfile)
        names = matdata['geoid'].dtype.names

        for name, arr in zip(names, matdata['geoid'].item()):
            self.geoid[name] = arr.astype('float')
        
        self.h = RectBivariateSpline(self.geoid['lons'][0,:],
                                     self.geoid['lats'][0,:],
                                     self.geoid['grid'].T)
    
    def height(self, lat:float, lon:float):
        lon = lon % 360
        newval = self.h(lon, lat).item()
        return round(newval, 2)

# geoid correction
def geoidCorrection(lat:float, lon:float):
    """
    Calculates the EGM96 geoid correction.
    
    Params:
    lat: float, the latitude
    lon: float, the longitude
    """
    foundfile = checkEGM()
    egm = EGM96geoid()
    geoidC = egm.height(lat, lon)
    return geoidC

# Station location queries
# local search
def query_coordinate_file(station:str):
    """
    Returns a priori latitude, longitude, and ellipsoidal height from a local file
    The file should be stored in input/llh_local.txt
    It has a simple structure. Each value is separated by spaces

    station latitude longitude height

    The station name is four characters long and the units of the other
    three are degrees, degrees, and meters. Height is the ellipsoidal
    height. Comments are allowed in this file using a percent sign.

    Params:
    station: str, the geodetic station name 4 chars
    
    Returns:
    lat: float, the latitude in degrees
    lon: float, the longitude in degrees
    ht: float, the height in meters
    """
    foundit = False
    lat,lon, ht = 0, 0, 0
    f = 'input/llh_local.txt'
    if os.path.isfile(f):
        allofit = np.loadtxt(f, usecols=(0,1,2,3), comments='%', dtype='str')
        nx = np.shape(allofit)
        if len(nx) == 2:
            nr, nc = nx[0], nx[1]
            for i in range(nr):
                dbname = allofit[i,0].lower()
                if station.lower() == dbname:
                    lat = float(allofit[i,1])
                    lon = float(allofit[i,2])
                    ht = float(allofit[i,3])
                    foundit = True
        else:
            if allofit[0] == station.lower():
                lat = float(allofit[1])
                lon = float(allofit[2])
                ht = float(allofit[3])
                foundit = True
    return foundit, lat, lon, ht

def unr_database(localfile:str, databasefile:str):
    """
    Checks to see if the database lives in file locations.

    Params:
    localfile: str, the local file location
    databasefile: str, the name of the database file

    Returns:
    exist_now: bool, whether successful in finding the database
    database_location: str, full name of the database you found and want to use going on
    """
    exist_now = True
    exist = os.path.isfile(localfile)
    if not exist:
        url1= 'https://github.com/kristinemlarson/gnssrefl/raw/master/gnssrefl/' + databasefile
        try:
            wget.download(url1, localfile)
            exist_now = True
        except:
            exist_now = False

    return exist_now, localfile

def queryUNR(station:str):
    """
    Queries the UNR database for station coordinates that has been stored in sql. downloads 
    the sql file and stores it locally if necessary

    Also queries a local file if you have defined one.
    It should be located in input/llh_local.txt
    four columns should be 4 character station name lat lon height
    No commas between them and the station name should be four characters
    
    Params:
    station: str, the geodetic station name 4 chars
    
    Returns:
    lat: float, the latitude in degrees
    lon: float, the longitude in degrees
    ht: float, the height in meters
    """
    lat, lon, ht = 0, 0, 0
    if len(station) != 4:
        raise ValueError("Station name must be 4 characters long")
    
    not_in_database = False
    # check local database file
    foundit, lat, lon, ht = query_coordinate_file(station)
    if foundit:
        return lat, lon, ht
    # database locations
    nfile0 = 'input/station_pos_2024.db'
    haveit, usedatabase = unr_database(nfile0, 'station_pos_2024.db')
    if not haveit:
        raise ValueError("Could not find the UNR database file")
    
    conn = sqlite3.connect(usedatabase)
    c = conn.cursor()
    c.execute("SELECT * FROM  stations WHERE station=:station",{'station': station})
    w = c.fetchall()
    if len(w) > 0:
        [(name,lat,lon,ht)] = w
        if lon < -180:
            lon += 360
    else:
        not_in_database = True
    conn.close()
    # some of the Nevada Reno stations have the same names as stations used in GNSS-IR.
    if (station == 'moss'):
        lat= -16.434464800 ;lon = 145.403622520 ; ht = 71.418
    elif (station == 'mnis'):
        lat = -16.667810553; lon  = 139.170597267; ht = 60.367;  
    elif (station == 'boig'):
        lat =  -9.24365375 ; lon  = 142.253961217; ht = 82.5;  
    elif (station == 'glbx'):
        lat = 58.455146633; lon  = -135.888483766 ; ht = 12.559;  
    elif (station == 'ugar'):
        lat = -9.50477824; lon = 143.54686680 ; ht =  81.2
    elif (station == 'whla'):
        lat = -33.01640186 ; lon = 137.59157111 ; ht = 7.856
    elif (station == 'kubn'):
        lat =-10.23608303 ; lon =142.21446068; ht = 78.2
    elif (station == 'smm4'):
        lat =72.57369139 ; lon =-38.470709199 ; ht = 3262
    elif (station == 'pchl'):
        lat = 60.242562899 ; lon = -147.248979547 ; ht = 18.368
    if (not_in_database) and (lat == 0):
        raise ValueError('Did not find station coordinates :', station)

    return lat,lon,ht

# ------------------------------------------------------------
# ----------------- Parameters Transiting --------------------
# ------------------------------------------------------------
def gnssir_input(site:str, lat:float=0, lon:float=0, height:float=0,
                e1:float=5.0, e2:float=25.0, h1:float=0.5, h2:float=8.0, peak2noise:float=2.7,
                ampl:float=6.0, Hortho:list = None, freq:list=[], refraction:bool=True,
                polyV:int=4, azlist2:list=[0,360], ellist:list=[], refr_model:str="1",
                ediff:float=2.0, delTmax:float=75.0, pele: list=[5,30], dbhz:bool=False, trueV:float=None,
                threshold:list=[0.5, 0.3], apriori_rh:float=None, dec:int=None, mode:int=None,
                useref:bool=False, qc_method:str='kde_percentile', keep_percentile:float=0.70,
                bw_method:str='thumb', kernel:str='gaussian', min_bw:float=0.02, loo:bool=True, mad_scale:float=3.5,
                recompute_center:str='median_mad', recompute_scope:str='all', recompute_mad_k:float=3.5, recompute_min_inliers:int=3):
    """
    Returns a dictionary of input parameters for the GNSS-IR pipeline.

    Params:
    site: str, 4 chars station ID
    lat: float, optional, latitude in degrees
    lon: float, optional, longitude in degrees
    height: float, optional, ellipsoidal height in meters
    e1: float, optional, minimum elevation angle in degrees
    e2: float, optional, maximum elevation angle in degrees
    h1: float, optional, lower limit of reflector height in meters
    h2: float, optional, upper limit of reflector height in meters
    peak2noise: float, optional, peak-to-noise ratio for QC
    ampl: float, optional, spectral peak amplitude for QC
    Hortho: list, optional, station orthometric height in meters
    freq: list, frequency bands to process (e.g., [1, 2, 5, 20])
    refraction: bool, set to True to do refraction correction
    polyV: int, optional, polynomial order used in direct signal removal
    azlist2: list of floats
    ellist: list of floats, min and max elevation angles to be used with the azimuth regions you listed, i.e.
        [5 10 6 11 7 12 8 13] would allow overlapping regions - all five degrees long 
        Default is empty list. 
    refr_model: str, refraction model.
        Model 0: no refraction correction
        Model 1: Bennett, non-time-varying
        Model 2: Bennett, time-varying
        Model 3: Ulich, non-time-varying
        Model 4: Ulich, time-varying
        Model 5: NITE, Feng et al. 2023 DOI: 10.1109/TGRS.2023.3332422, time-varying
        Model 6: MPF, Williams and Nievinski, 2017,  DOI: 10.1002/2016JB013612, time-varying
    ediff: float, optional, provide quality control parameter (Degrees)
        Allowed min/max elevation angle diff from requested min/max elev angle
    delTmax: float, optional, maximum allowed arc length (minutes)
        default is 75, which can be a bit long for tides
    pele: list of floats, min and max elevation angles in direct signal removal, i.e. 3 40. Default is 5 30.
    dbhz: bool, whether to process LSP in dbhz mode
    threshold: float, if in snow depth retrival, search for the snow depth
    apriori_rh: float, apriori reflector height (meters). only used in NITE model 
    dec: int, optional, decimation value when creating SNR files
    mode: int, optional, 0 for snow depth retrieval, 1 for tide retrieval. Only used in retrieve_rh.py
    useref: bool, optional, whether to use the reference value for re-computation. Only used in retrieve_rh.py
    qc_method: str, quality control method to use ('kde' or 'mad')
    keep_percentile: float, percentile of data to keep for KDE-based QC
    bw_method: str, bandwidth selection method for KDE ('thumb' or 'silverman')
    kernel: str, kernel type for KDE ('gaussian', 'epanechnikov', etc.)
    min_bw: float, minimum bandwidth for KDE
    loo: bool, whether to use leave-one-out cross-validation for KDE
    mad_scale: float, scale parameter for MAD-based QC
    recompute_center: str, 'mean' or 'median_mad'
    recompute_scope: str, 'all' or 'by_freq'
    """
    ns = len(site)
    if ns != 4:
        raise ValueError("Site name must be 4 characters long")
    if Hortho is None:
        geoidC = geoidCorrection(lat, lon)
        Hortho = height - geoidC
    
    reqA = ampl

    lsp = {}
    lsp['site'] = site.lower()

    lsp['lat'] = lat
    lsp['lon'] = lon
    lsp['ht'] = height
    
    query_unr = False
    if lat+lon <= 1e-6:
        query_unr = True
    
    if query_unr:
        lat, lon, height = queryUNR(site)
        if lat == 0:
            sys.exit("Station not found in local file or UNR database. Please check the station name and try again.")

    lsp['Hortho'] = round(Hortho, 4)
    if Hortho is None:
        geoidC = geoidCorrection(lat,lon)
        lsp['Hortho'] = round(height - geoidC, 4)
    if type(Hortho) == list:
        lsp['Hortho'] = Hortho
    
    lsp['reqA'] = reqA
    lsp['PkNoise'] = peak2noise
    if h1 > h2:
        raise ValueError("h1 must be smaller than h2")
    lsp['minH'] = h1
    lsp['maxH'] = h2

    if e1 > e2:
        raise ValueError("e1 must be smaller than e2")
    lsp['e1'] = e1
    lsp['e2'] = e2

    lsp['pele'] = pele # elevation angles used for DC removal
    default_pele1, default_pele2 = 5, 30
    if (pele[0] == default_pele1) & (pele[1] == default_pele2):
        usethis1, usethis2 = default_pele1, default_pele2
        if (lsp['e1']) < default_pele1:
            usethis1 = lsp['e1']
        if (lsp['e2']) > default_pele2:
            usethis2 = lsp['e2']
        lsp['pele'] = [usethis1, usethis2] 
    else:
        usethis1, usethis2 = pele[0], pele[1]
        if (lsp['e1']) < usethis1:
            usethis1 = lsp['e1']
        if (lsp['e2']) > usethis2:
            usethis2 = lsp['e2']
        lsp['pele'] = [usethis1, usethis2]


    nr1, nr2 = h1, h2
    lsp['NReg'] = [nr1, nr2]
    lsp['freqs'] = freq
    # create a list with all values equal to reqA
    lsp['reqAmp'] = [reqA] * len(lsp['freqs'])
    lsp['refraction'] = refraction
    N2 = len(azlist2)
    if (N2 % 2) == 0:
        lsp['azval2'] = azlist2
    else:
        raise ValueError("azlist2 must have an even number of elements")
    if ((len(ellist)%2) != 0):
        raise ValueError("ellist must have an even number of elements")
    lsp['ellist'] = ellist
    if refr_model[0] == '-':
         print('You selected a negative refraction model. Exiting')
         sys.exit()

    if refr_model.isnumeric():
        # number has been input
        refr_model = int(refr_model)
        if (refr_model > 6) :
            print('We only have six refraction models and you selected ', refr_model, ' Exiting')
            sys.exit()
    else:
        if refr_model.upper() == 'NITE':
            refr_model = 5
        elif refr_model.upper() == 'MPF':
            refr_model = 6
        else:
            print('Your refraction model ', refr_model, ' is illegal. Please use a model supported by gnssrefl. Exiting')
            sys.exit()
    lsp['refr_model'] = refr_model
    lsp['polyV'] = polyV
    lsp['ediff'] = ediff
    lsp['desiredP'] = 0.001
    lsp['delTmax'] = delTmax
    lsp['dbhz'] = dbhz
    lsp['midnite'] = True
    lsp['fundy'] = False
    lsp['threshold'] = threshold
    lsp['dec'] = dec
    lsp['apriori_rh'] = apriori_rh
    lsp['mode'] = mode
    lsp['useref'] = useref

    lsp['qc_method'] = qc_method
    lsp['keep_percentile'] = keep_percentile
    lsp['bw_method'] = bw_method
    lsp['kernel'] = kernel
    lsp['min_bw'] = min_bw
    lsp['loo'] = loo
    lsp['mad_scale'] = mad_scale
    lsp['TrueV'] = trueV
    
    lsp['recompute_center'] = recompute_center
    lsp['recompute_scope'] = recompute_scope
    lsp['recompute_mad_k'] = recompute_mad_k
    lsp['recompute_min_inliers'] = recompute_min_inliers
    return lsp


# time processing
def ydoych(year:int, doy:int):
    """
    Converts a year and day of year to a year, month, day, and hour.
    
    Params:
    year: int, the year
    doy: int, the day of year
    """
    cyyyy = str(year)
    cyy = cyyyy[2:4]
    cdoy = f'{doy:03d}'
    return cyyyy, cyy, cdoy

def doy2ymd(year:int, doy:int):
    """
    Converts a day of year to a year and month and day.
    
    Params:
    year: int, the year
    doy: int, the day of year
    """
    d = datetime(year, 1, 1) + timedelta(days=(doy-1))
    return d.month, d.day

def ymd2doy(year:int, month:int, day:int):
    """
    Converts a year, month, and day to a day of year.
    
    Params:
    year: int, the year
    month: int, the month
    day: int, the day
    """
    today = datetime(year, month, day)
    doy = (today - datetime(today.year, 1, 1)).days + 1
    cyyyy, cyy, cdoy = ydoych(year, doy)
    return doy, cyyyy, cyy, cdoy

def mjd(y:int, m:int, d:int, h:int, minute:int, sec:int):
    """
    Converts a year, month, day, hours, minutes, and seconds to a Modified Julian Date.
    
    Params:
    y: int, the year
    m: int, the month
    d: int, the day
    h: int, the hours
    minute: int, the minutes
    sec: int, the seconds
    """
    if m <= 2:
        y, m = y - 1, m + 12
    if ((y,m,d) >= (1582,10,15)):
        A = int(y/100)
        B = 2 - A + int(A/4)
    else:
        B = 0
    C = int(365.25*y)
    D = int(30.6001*(m+1))
    MJD = B + C + D + d - 679006
    s = h*3600 + minute*60 + sec
    fracDay = s/86400.0
    return MJD, fracDay

def getMJD(year:int, month:int, day:int, fract_hour:float):
    """
    Converts a year, month, day, and fractional hour to a Modified Julian Date.
    
    Params:
    year: int, the year
    month: int, the month
    day: int, the day
    fract_hour: float, the fractional hour
    """
    hours = math.floor(fract_hour)
    leftover = fract_hour - hours
    minutes = math.floor(leftover * 60)
    seconds = math.floor(leftover * 3600 - minutes * 60)
    MJD, fracS = mjd(year,month,day,hours,minutes,seconds)
    MJD = MJD + fracS
    return MJD

def nicerTime(UTCtime:float):
    """
    Converts a UTC time to HH:MM.
    
    Params:
    UTCtime: float, the UTC time
    """
    hour = int(np.floor(UTCtime))
    minute = int(np.floor((UTCtime - hour) * 60))
    second = int(np.floor((UTCtime - hour) * 3600 - minute * 60))
    if second > 30:
        minute = minute + 1
        if minute == 60:
            minute = 0
            hour += 1
    chour = '{:02d}'.format(hour)
    cminute = '{:02d}'.format(minute)
    return f'{chour}:{cminute}'

def simpleTime(mjd:float):
    """
    Converts a Modified Julian Date to a year, month, day, hours, minutes, and seconds.
    
    Params:
    mjd: float, the Modified Julian Date
    """
    dt = Time(mjd, format='mjd').utc.datetime
    doy, cdoy, cyyyy, cyy = ymd2doy(dt.year, dt.month, dt.day)

    return dt.year, dt.month, dt.day, dt.hour, dt.minute, int(dt.second), doy

def mjd2obstime(mjd:float):
    """
    Converts a Modified Julian Date to an astropy Time object.
    
    Params:
    mjd: float, the Modified Julian Date
    """
    dt = Time(mjd, format='mjd').utc.datetime
    return dt

# SNR files search
def define_and_gz_snr(site:str, year:int, doy:int, snr:int):
    """
    Find and check for existence of a SNR file,
    and uncompress if needed.

    Params:
    site: str, the site name
    year: int, full year
    doy: int, day of year
    snr: int, kind of snr file (66, 77, 88, etc.)

    Returns:
    fname: str, full name of the SNR file
    snre: bool, whether the file exists or not
    """
    cyyyy, cyy, cdoy = ydoych(year, doy)
    f = site + cdoy + '0.' + cyy + '.snr' + str(snr)
    fname = 'input/' + site + '/snr/' + cyyyy + '/' + f
    fname1 = 'input/' + site + '/snr/' + cyyyy + '/' + f + '.gz'

    snre = False
    if os.path.isfile(fname):
        snre = True
    else:
        if os.path.isfile(fname1):
            subprocess.call(['gunzip', fname1])
    if os.path.isfile(fname):
        snre = True
    return fname, snre

# sat search
def l2c_l5_list(year:int, doy:int):
    """
    Finds the satellite list for L2C and L5.
    
    Params:
    year: int, the year
    doy: int, the day of year
    """
    l2c = np.array([[1 ,2011 ,290], [3 ,2014 ,347], [4 ,2018 ,357], [5 ,2008 ,240],
        [6 ,2014 ,163], [7 ,2008 ,85], [8 ,2015 ,224], [9 ,2014 ,258], [10 ,2015 ,343],
        [11, 2021, 168],
        [12 ,2006 ,300], [14 ,2020 ,310], [15 ,2007 ,285], [17 ,2005 ,270],
        [18 ,2019 ,234], [23 ,2020 ,182], [24 ,2012 ,319], [25 ,2010 ,240],
        [26 ,2015 ,111], [27 ,2013 ,173], [28,2023,17], [29 ,2007 ,355], 
        [30 ,2014 ,151], [31 ,2006 ,270], [32 ,2016 ,36]])
    ij = (l2c[:,1]+l2c[:,2]/365.25) < (year+doy/365.25)
    l2csatlist = l2c[ij,0]
    firstL5 = 2010 + 148/365.25
    newlist = l2c[ij,:]
    ik = (newlist[:,1]+newlist[:,2]/365.25) >= firstL5
    l5satlist = newlist[ik,0]
    return l2csatlist, l5satlist

def find_mgnss_satlist(f:int, year:int, doy:int):
    """
    Finds the satellite list for a given frequency, year, and day of year.
    
    Params:
    f: int, the frequency
    year: int, the year
    doy: int, the day of year
    """
    l2c_sat, l5_sat = l2c_l5_list(year, doy)
    l1_sat = np.arange(1, 33, 1)
    satlist = []
    if f == 1:
        satlist = l1_sat
    if f == 20:
        satlist = l2c_sat
    if f == 2:
        satlist = l1_sat
    if f == 5:
        satlist = l5_sat
    if (f==101) or (f==102):
        satlist = np.arange(101, 125, 1)
    gfs = int(f-200)
    if (f>200) and (f<210):
        satlist = np.arange(201, 241, 1)
    if f == 202:
        satlist = []
    if f > 300:
        satlist = np.arange(301, 333, 1)
    return satlist


# Waring and Retrait
def is_it_legal(freqs:list):
    """
    Checks if a frequency is legal.

    Params:
    freqs: list, the frequencies
    """
    legal_list = [1,2,20,5,101,102,201,205,206,207,208,302,306,307,301,305,308]
    legal = True
    for f in freqs:
        if f not in legal_list:
            legal = False
            break
    return legal


# dir creation
def result_directories(site:str, year:int):
    """
    Creates the result directories for a given site and year.
    
    Params:
    site: str, the site name
    year: int, the year
    """
    f1 = f"output/{site}/{year}"
    if not os.path.isdir(f1):
        os.makedirs(f1, exist_ok=True)

def lsp_header(site:str):
    """
    Returns the header for the LSP file.
    
    Params:
    site: str, the site name
    """
    tem =  ' station ' + site + '\n'
    line2= ' Phase Center corrections have NOT been applied \n'
    line3= ' year, doy, RH, sat,UTCtime, Azim, Amp,  eminO, emaxO,NumbOf,freq,rise,EdotF, PkNoise  DelT     MJD   refr-model\n'
    line4= '(1)  (2)   (3) (4)  (5)     (6)   (7)    (8)    (9)   (10)  (11) (12) (13)    (14)     (15)    (16)   (17)\n'
    line5= '            m        hrs    deg   v/v    deg    deg  values            hrs             min           0 is none \n'
    all = tem + line2 + line3 + line4 + line5
    return all

def LSPresult_name(site:str, year:int, doy:int):
    """
    Returns the name for the LSP result file.
    
    Params:
    site: str, the site name
    year: int, the year
    doy: int, the day of year
    """
    cdoy = f'{doy:03d}'
    filedir = f"output/{site}/{year}/results/"
    if not os.path.isdir(filedir):
        os.makedirs(filedir, exist_ok=True)
    filepath1 =  filedir + '/' + cdoy  + '.txt'
    if os.path.exists(filepath1):
        file_exists = True
    else:
        file_exists = False
    return filepath1, file_exists

def LSPresult_name_recompute(site:str, year:int, doy:int):
    """
    Returns the name for the recomputed LSP result file.
    
    Params:
    site: str, the site name
    year: int, the year
    doy: int, the day of year
    """
    cyear = str(year)
    cdoy = f'{doy:03d}'
    filedir = f"output/{site}/{year}/recomputed/"
    if not os.path.isdir(filedir):
        os.makedirs(filedir, exist_ok=True)
    filepath1 =  filedir + '/' + cdoy  + '_rec.txt'
    if os.path.exists(filepath1):
        file_exists = True
    else:
        file_exists = False
    return filepath1, file_exists

def _load_result_file(path:str):
    """
    Load a gnssir/phase result file into a 2-D numpy array.
    """
    data = np.loadtxt(path, comments='%')
    if data.size == 0:
        return None
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data

def attach_gnssir_processing_results(arcs:list, results:str, time_tolerance:float=0.17):
    """
    Attach gnssir processing results to extracted arcs.

    Params:
    arcs: list of arcs extracted from SNR data
    results: str, path to the results file
    time_tolerance: float, tolerance for time matching

    Returns:
    arcs: list of arcs with attached results
    """
    if isinstance(results, str):
        results = _load_result_file(results)

    if results is None:
        for metadata, _data in arcs:
            metadata['gnssir_processing_results'] = None
        return arcs
    
    RESULT_COLUMNS = [
        'year', 'doy', 'RH', 'sat', 'UTCtime', 'Azim', 'Amp',
        'eminO', 'emaxO', 'NumbOf', 'freq', 'rise', 'EdotF',
        'PkNoise', 'DelT', 'MJD', 'refr'
    ]
    
    COL_SAT = RESULT_COLUMNS.index('sat')
    COL_UTC = RESULT_COLUMNS.index('UTCtime')
    COL_FREQ = RESULT_COLUMNS.index('freq')
    COL_RISE = RESULT_COLUMNS.index('rise')

    lookup = {}
    for i in range(results.shape[0]):
        key = (int(results[i, COL_SAT]), int(results[i, COL_FREQ]), int(results[i, COL_RISE]))
        lookup.setdefault(key, []).append((i, results[i, COL_UTC]))

    result_fields = {
        'RH': (RESULT_COLUMNS.index('RH'), float),
        'Amp': (RESULT_COLUMNS.index('Amp'), float),
        'PkNoise': (RESULT_COLUMNS.index('PkNoise'), float),
        'MJD': (RESULT_COLUMNS.index('MJD'), float),
        'UTCtime': (COL_UTC, float),
        'Azim': (RESULT_COLUMNS.index('Azim'), float),
        'eminO': (RESULT_COLUMNS.index('eminO'), float),
        'emaxO': (RESULT_COLUMNS.index('emaxO'), float),
        'NumbOf': (RESULT_COLUMNS.index('NumbOf'), int),
        'DelT': (RESULT_COLUMNS.index('DelT'), float),
        'EdotF': (RESULT_COLUMNS.index('EdotF'), float),
        'refr': (RESULT_COLUMNS.index('refr'), int),
        'rise': (COL_RISE, int),
    }

    for metadata, data in arcs:
        arc_rise = 1 if metadata['arc_type'] == 'rising' else -1
        key = (metadata['sat'], metadata['freq'], arc_rise)
        candidates = lookup.get(key, [])
        arc_utc = metadata['arc_timestamp']
        best_idx = None
        best_dt = time_tolerance
        for row_idx, utctime in candidates:
            dt = abs(utctime - arc_utc)
            if dt < best_dt:
                best_dt = dt
                best_idx = row_idx
        if best_idx is not None:
            row = results[best_idx]
            metadata['gnssir_processing_results'] = {
                name: typ(row[col]) for name, (col, typ) in result_fields.items()
            }
        else:
            metadata['gnssir_processing_results'] = None

    return arcs

# nav
def dec31(year:int):
    """
    Calculates the day of year for December 31.
    
    Params:
    year: int, the year
    """
    today = datetime(year, 12, 31)
    doy = (today - datetime(today.year, 1, 1)).days + 1
    return doy

def hatanaka_version():
    """
    Finds the Hatanaka decompression executable

    Returns
    -------
    hatanakav : str 
        name/location of hatanaka executable

    """
    hatanakav = './CRX2RNX'
    return hatanakav

def gfz_version():
    """
    Finds location of the gfzrnx executable

    Returns
    -------
    gfzv : str
        name/location of gfzrnx executable

    """
    gfzv = './gfzrnx'
    return gfzv


def ga_stuff_highrate(site9ch:str, year:int, doy:int, rinexv:int=3):
    """
    Finds the query parameters and headers for the GA highrate RINEX 3 files

    Params:
    site9ch: str, the site name with 9 characters
    year: int, the year
    doy: int, the day of year
    rinexv: int, the RINEX version
    """
    d = datetime.datetime(year, 1, 1) + datetime.timedelta(days=(doy-1))
    month, day = int(d.month), int(d.day)
    cmonth, cday = f'{month:02d}', f'{day:02d}'

    QUERY_PARAMS = {}
    QUERY_PARAMS['stationId'] = site9ch[0:4].upper()
    QUERY_PARAMS['fileType'] = 'obs'
    QUERY_PARAMS['filePeriod'] = '15M'

    QUERY_PARAMS['rinexVersion'] = str(rinexv) 
    QUERY_PARAMS['startDate'] = str(year) + '-' + cmonth + '-' + cday + 'T00:00:00Z'
    QUERY_PARAMS['endDate'] =   str(year) + '-' + cmonth + '-' + cday + 'T23:59:30Z'

    headers = {}
    headers['Accept-Encoding'] = 'gzip'

    return QUERY_PARAMS, headers

def myfavoriteobs():
    """
    returns list of SNR obs needed for gfzrnx.
    """
    gobblygook = 'G:S1C,S1X,S2X,S2L,S2S,S2X,S5I,S5Q,S5X+R:S1P,S1C,S2P,S2C+E:S1,S5,S6,S7,S8+C:S2C,S6C,S7C,S2I,S6I,S7I,S1X,S2X,S5X,S6X,S7X,S8X,S1P,S5P'
    return gobblygook

def replace_wget(url:str, f:str):
    """
    use requests instead of wget to download files
    this cannot be used for ftp addresses.

    added optional input parameter timeout

    Params:
    url: str, the URL of the file to download
    f: str, the filename
    """
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(f, 'wb') as file:
                file.write(response.content)
            return True
        else:
            return False
    except:
        print("No file found")
        return False


def ga_highrate(site9ch:str, year:int, doy:int, dec:int, deleteOld:bool=True):
    """
    Attempts to download and merge highrate RINEX 3 files from GA

    Params:
    site9ch: str, the site name with 9 characters
    year: int, the year
    doy: int, the day of year
    dec: int, decimation value.  1 or 0 means no decimation
    deleteOld: bool, whether to delete old files
    """
    site = site9ch[0:4].lower()
    cyyyy = str(year)
    cyy = cyyyy[2:4]
    cdoy = f'{doy:03d}'
    crnxpath = hatanaka_version()
    gexe = gfz_version()
    QUERY_PARAMS, headers = ga_stuff_highrate(site9ch, year, doy)
    API_URL = 'https://data.gnss.ga.gov.au/api/rinexFiles/'
    req = requests.get(API_URL, headers=headers, params=QUERY_PARAMS)

    gobblygook = myfavoriteobs()
    v = 0
    crate = str(dec)
    rinex2 = site + cdoy + '0.' + cyy + 'o'
    if len(json.loads(req.content)) >= 1:
        for query_response_item in json.loads(req.content):
            fileurl = query_response_item['fileLocation']
            filename = urlparse(fileurl).path.rsplit('/', 1)[1]
            newname = filename[:-3]
            rinexname = newname[:-3] + 'rnx'
            v += 1
            cv = f'{v:02d}'
            tmpname = site + cdoy + cv + '0.' + cyy + 'o' + 'tmp' + cv
            if (os.path.exists(rinexname)):
                if (dec>1):
                    subprocess.call([gexe,'-finp', rinexname, '-fout', tmpname, '-vo','2','-ot', gobblygook, '-smp', crate, '-f','-q'])
                else:
                    subprocess.call([gexe,'-finp', rinexname, '-fout', tmpname, '-vo','2','-ot', gobblygook, '-f','-q'])
            else:
                if (os.path.exists(filename)):
                    subprocess.call(['gunzip', filename])
                else:
                    replace_wget(fileurl, filename)
                    subprocess.call(['gunzip', filename])
                
                if os.path.exists(newname):
                    subprocess.call([crnxpath, newname])
                if os.path.exists(rinexname):
                    if (dec>1):
                        subprocess.call([gexe,'-finp', rinexname, '-fout', tmpname, '-vo','2','-ot', gobblygook, '-smp', crate, '-f','-q'])
                    else:
                        subprocess.call([gexe,'-finp', rinexname, '-fout', tmpname, '-vo','2','-ot', gobblygook, '-f','-q'])
    searchpath = site + cdoy + '0.' + cyy + 'o' + 'tmp*'
    subprocess.call([gexe,'-finp', searchpath, '-fout', rinex2, '-vo','2','-f'])
    fexist = False
    if os.path.exists(rinex2):
        fexist = True
    searchpath =  site + cdoy + '0.'  + cyy + 'otmp*' 
    cm ='rm -f ' + searchpath
    subprocess.call(cm,shell=True)
    if deleteOld:
        searchpath = site9ch.upper()  + '*' + cyyyy + cdoy + '*rnx'
        cm ='rm -f ' + searchpath
        subprocess.call(cm,shell=True)
        searchpath = site9ch.upper()  + '*' + cyyyy + cdoy + '*crx'
        cm ='rm -f ' + searchpath
        subprocess.call(cm,shell=True)
    return rinex2, fexist

def greenland_rinex3(site9ch:str, year:int, doy:int, stream:str, srate:int):
    """
    downloads RINEX3 files from GNET. Returns hatanaka and gzipped file.
    Could uncompress and convert, but downstream code expects *crx.gz

    It requires you have a GNET password. The first time you call this 
    function it will ask for the username and password and it will store 
    it locally.  

    You must have installed lftp on your own.

    stream and samplerate parameters REQUIRED

    Only allows one day files

    Params:
    site9ch: str, the site name with 9 characters
    year: int, the year
    doy: int, the day of year
    stream: str, naming parameter for RINEX 3 files (R or S)
    srate: int, sample rate in Hz
    """
    crnxpath = hatanaka_version()
    found = False
    cdoy = f'{doy:03d}'
    cyyyy = str(year)
    filename = ''
    checking = subprocess.call(['which', 'lftp'])
    if (checking == 1):
        raise ValueError("lftp is not installed")
    archive = 'gnet'
    fdir = f'{archive}'
    csrate = f'{srate:02d}'
    ch = '0000_01D_' + csrate + 'S_MO'

    usrinfo_file = fdir + '/Files/passwords/' + archive + '.pickle'
    streamID = '_' + stream + '_'

    serve = '@ftp.dataforsyningen.dk; cd /GNSS/RINEX3/GRL/'

    gfilename = site9ch.upper() + streamID + cyyyy + cdoy + ch + '.crx.gz'
    filename = site9ch.upper() + streamID + cyyyy + cdoy + ch + '.crx'
    rfilename = site9ch.upper() + streamID + cyyyy + cdoy + ch + '.rnx'

    if os.path.exists(gfilename):
        found = True
        return gfilename, found
    if os.path.exists(usrinfo_file):
        with open(usrinfo_file, 'rb') as client_info:
            login_info = pickle.load(client_info)
            user_id, passport = login_info[0], login_info[1]
            cd1 = 'lftp -c "open ftps://' + user_id + ':' + passport + serve + cyyyy + '/' + cdoy + '; get ' + gfilename + '"'
            try:
                subprocess.call(cd1, shell=True)
            except:
                print('something went wrong with access to GNET files')
    if os.path.exists(gfilename):
        found = True
        return gfilename, found

def new_rinex3_rinex2(r3_filename:str, r2:str, dec:int, quiet:bool):
    """
    This code translates a RINEX 3 file into a RINEX 2.11 file.
    It is assumed that the gfzrnx exists and that the RINEX 3 file is 
    Hatanaka uncompressed or compressed. (ending in rnx or crx)

    Params:
    r3_filename: str, the name of the RINEX 3 file
    r2: str, the name of the RINEX 2 file
    dec: int, the decimation rate
    quiet: bool, whether to print progress messages
    """
    if quiet:
        q = '-q'
    else:
        q = ''
    
    fexists = False
    gexe = gfz_version()
    crnxpath = hatanaka_version()
    lastbit = r3_filename[-3:]
    gobblygook = myfavoriteobs()

    if lastbit == 'rnx':
        r3_filename_new = r3_filename
    elif lastbit == 'crx':
        r3_filename_new = r3_filename[0:-3] + 'rnx'
        s1 = time.time()
        subprocess.call([crnxpath, r3_filename])
        s2=time.time()
        print(f"Time taken to uncompress {r3_filename} : {s2-s1} seconds")
        subprocess.call(['rm', '-f', r3_filename ])

    else:
        print('Found neither a rnx or crx RINEX 3 file and those are the only ones allowed.')
        return fexists
    
    s1 = time.time()
    if os.path.exists(r3_filename_new):
        if (dec == 1) or (dec == 0):
            subprocess.call([gexe,'-finp', r3_filename_new, '-fout', r2, '-vo','2','-ot', gobblygook, '-f',q])
        else:
            crate = str(dec)
            subprocess.call([gexe,'-finp', r3_filename_new, '-fout', r2, '-vo','2','-ot', gobblygook, '-sei','out','-smp', crate, '-f',q])
    s2 = time.time()
    if os.path.exists(r2):
        fexists = True
    subprocess.call(['rm', '-f', r3_filename_new])
    return fexists

def kadaster_highrate(site9ch:str, year:int, doy:int, stream:str, dec:int):
    """
    picks up a highrate RINEX 3 file from Dutch archive, merges and decimates it.
    requires gfzrnx.

    Params:
    site9ch: str, the site name with 9 characters
    year: int, the year
    doy: int, the day of year
    stream: str, naming parameter for RINEX 3 files (R or S)
    dec: int, the decimation rate
    """
    timeout = 0
    fexist  = False
    version = 3
    crnxpath = hatanaka_version()
    gexe = gfz_version()

    d = doy2ymd(year, doy)
    month, day = int(d.month), int(d.day)
    doy, cdoy, cyyyy, cyy = ymd2doy(year, month, day)

    gns = 'https://gnss-data.kadaster.nl/data/highrate/'
    gns += cyyyy + '/' + cdoy + '/'
    fileF = 0
    streamID  = '_' + stream + '_'
    for h in range(0,24):
        ch = f'{h:02d}'
        for e in ['00', '15', '30', '45']:
            file_name = site9ch.upper() + streamID + cyyyy + cdoy + ch + e + '_15M_01S_MO.crx.gz'
            dirname = gns
            crnx_name = file_name[:-3]
            oname = file_name[:-6] + 'rnx'

            if os.path.isfile(oname):
                fileF += 1
            else:
                try:
                    if not os.path.isfile(file_name):
                        wget.download(dirname+file_name,file_name)
                    if os.path.isfile(file_name):
                        subprocess.call(['gunzip',file_name]) # unzip
                        subprocess.call([crnxpath, crnx_name]) # hatanaka
                        subprocess.call(['rm',crnx_name]) # remove old file
                except:
                    okok = 1
                if os.path.isfile(oname):
                    fileF += 1
                else:
                    print('no file found ', oname)
    searchP = site9ch.upper() + streamID + cyyyy + cdoy + '*15M*MO.rnx'
    outfile = site9ch.upper() + streamID + cyyyy + cdoy + '.tmp'
    crate = f'{dec:02d}'
    filename24 = ''

    if (fileF > 0):
        subprocess.call([gexe,'-finp', searchP, '-fout', outfile, '-vo','3', '-smp', crate, '-f','-q'])
        file_name24 = site9ch.upper() + streamID + cyyyy + cdoy + '0000_01D_' + crate + 'S_MO.rnx'
        subprocess.call(['mv',outfile, file_name24]) # remove old file
        fexist = True
    
    # remove 15 minute files
    cm = 'rm ' + site9ch.upper() + streamID + cyyyy + cdoy + '*15M_01S_MO.rnx'
    if fexist:
        subprocess.call(cm,shell=True)
    return file_name24, fexist

def cddis_restriction(iyear:int, idoy:int, archive:str):
    """
    CDDIS has announced a restructuring of their archive.
    After 6 months files are tarred. It would be ok for the code
    to accommodate this change, but it will have to come from the community.
    If six months has passed since you ran the code, a warning will come to the 
    screen and the code will exit.

    Params:
    iyear: int, the year
    idoy: int, the day of year
    archive: str, the archive name
    """
    year = int(date.today().strftime("%Y"))
    month = int(date.today().strftime("%m"))
    day = int(date.today().strftime("%d"))
    today = datetime(year,month,day)
    doy = (today - datetime(today.year, 1, 1)).days + 1
    tdate = year + doy/365.25
    idate = iyear + idoy/365.25
    if (tdate - idate) > 0.5:
        bad_day = True
        print(archive.upper() + ' does not allow direct access to their high-rate data for this day and year. ')
        print('They now tar files six months after the data archived - but force you to merge them.')
        print('I have installed a solution for this problem for CDDIS and BKG.')
    else:
        bad_day = False
    return bad_day

def variableArchives(station:str,year:int,doy:int,cyyyy:str,cyy:str, cdoy:str,chh:str,cmm:str):
    """
    creates rinex3 compliant file names and finds executables needed
    to manipulate those files

    Params:
    station: str, the site name with 9 characters
    year: int, the year
    doy: int, the day of year
    cyyyy: str, the year in 4 digits
    cyy: str, the year in 2 digits
    cdoy: str, the day of year in 3 digits
    chh: str, the hour in 2 digits
    cmm: str, the minute in 2 digits
    """
    T0 = 2020 + 335/365.25
    if ((year+doy/365.25) <= T0):
        file_name = station + cdoy + chh + cmm + '.' + cyy + 'd.Z'
        crnx_name = file_name[:-2]
        file_name2 = station + cdoy + chh + cmm + '.' + cyy + 'd.gz'
        crnx_name2 = file_name2[:-3]
        exe1 = 'uncompress'
        exe2 = 'gunzip'
    else:
        file_name = station + cdoy +  chh + cmm + '.' + cyy + 'd.gz'
        crnx_name = file_name[:-3]
        file_name2 = station + cdoy + chh + cmm + '.' + cyy + 'd.Z'
        crnx_name2 = file_name2[:-2]
        exe2 = 'uncompress'
        exe1 = 'gunzip'
    
    return file_name, crnx_name, file_name2, crnx_name2, exe1, exe2

def cddis_download_2022B(filename:str, dir:str):
    """
    Nth iteration of download code for CDDIS
    
    Params:
    filename: str, the name of the file to download
    dir: str, the directory to download the file to
    """
    ftps = FTP_TLS(host = 'gdc.cddis.eosdis.nasa.gov')
    email = 'kristine.larson@colorado.edu'
    ftps.login(user='anonymous', passwd=email)
    ftps.prot_p()
    ftps.cwd(dir)
    ftps.retrbinary("RETR " + filename, open(filename, 'wb').write)
    ftps.close()
    siz = os.path.getsize(filename)
    if siz == 0:
        print('No file found')
        subprocess.call(['rm',filename])

def cddis_highrate(site9ch:str, year:int, month:int, day:int, stream:str, dec:int):
    """
    picks up a highrate RINEX 3 file from CDDIS, merges and decimates it.
    requires gfzrnx.
    
    Params:
    site9ch: str, the site name with 9 characters
    year: int, the year
    month: int, the month
    day: int, the day
    stream: str, naming parameter for RINEX 3 files (R or S)
    dec: int, the decimation rate
    """
    fexist = False
    version = 3
    crnxpath = hatanaka_version()
    gfzpath = gfz_version()

    alpha = 'abcdefghijklmnopqrstuvwxyz'
    if day==0:
        doy = month
        d = doy2ymd(year, doy)
        m, da = d.month, d.day
    doy, cdoy, cyyyy, cyy = ymd2doy(year, m, da)

    gns = 'https://cddis.nasa.gov/archive/gnss/data/highrate/'
    gns += cyyyy + '/' + cdoy + '/' + cyy + 'd/'
    
    s1=time.time()
    fileF = 0
    streamID  = '_' + stream + '_'
    s1 = time.time()
    for h in range(0,24):
        ch = f'{h:02d}'
        for e in ['00', '15', '30', '45']:
            if version == 2:
                oname = site9ch + cdoy + alpha[h] + e + '.' + cyy + 'o'; 
                file_name, crnx_name, file_name2, crnx_name2, exe1, exe2 = variableArchives(site9ch,year,doy,cyyyy,cyy,cdoy,alpha[h],e)
            else:
                file_name = site9ch.upper() + streamID + cyyyy + cdoy + ch + e + '_15M_01S_MO.crx.gz'
                crnx_name = file_name[:-3] 
                oname = site9ch.upper() + streamID + cyyyy + cdoy + ch + e + '_15M_01S_MO.rnx'
            
            new_way_dir = '/gnss/data/highrate/' + cyyyy + '/' + cdoy + '/' + cyy + 'd/' + ch + '/'
            if os.path.isfile(oname):
                print('Found it:', new_way_dir,file_name)
                fileF += 1
            elif os.path.isfile(file_name):
                print('Found gzip/hatanaka file:', new_way_dir,file_name)
                subprocess.call(['gunzip',file_name])
                subprocess.call([crnxpath, crnx_name])
                subprocess.call(['rm',crnx_name])
                fileF += 1
            else:
                print('Looking for:', new_way_dir,file_name)
                try:
                    cddis_download_2022B(file_name,new_way_dir)
                    if (version == 3):
                        if os.path.isfile(file_name): 
                            subprocess.call(['gunzip',file_name])
                            subprocess.call([crnxpath, crnx_name])
                            subprocess.call(['rm',crnx_name])
                    if (version == 2):
                        if os.path.isfile(file_name):
                            subprocess.call([exe1,file_name])
                            subprocess.call([crnxpath, crnx_name])
                            subprocess.call(['rm',crnx_name])
                        else:
                            cddis_download_2022B(file_name2,new_way_dir)
                            subprocess.call([exe2,file_name2])
                            subprocess.call([crnxpath, crnx_name2])
                            subprocess.call(['rm',crnx_name2])
                except:
                    subprocess.call(['rm','-f',file_name])
                if os.path.isfile(oname):
                    fileF = fileF + 1
                    print(' >>>  and found it')
    searchpath = site9ch.upper() + streamID + cyyyy + cdoy + '*.rnx'
    rinexname = site9ch.upper() + streamID + cyyyy + cdoy + '0000_01D_01S_MO.rnx'
    tmpname = rinexname + 'tmp'

    s2 = time.time()
    print(f"Time taken to find files: {s2-s1} seconds")
    if (fileF > 0):
        if (dec == 1):
            subprocess.call([gfzpath,'-finp', searchpath, '-fout', tmpname, '-vo',str(version),'-f','-q'])
        else:
            s3=time.time()
            crate = str(dec)
            subprocess.call([gfzpath,'-finp', searchpath, '-fout', tmpname, '-vo',str(version),'-sei','out','-smp',crate,'-f','-q'])
            s4=time.time()
        cm = 'rm ' + searchpath
        if os.path.isfile(tmpname): # clean up
            ok = 1
            subprocess.call(cm,shell=True)
            subprocess.call(['mv',tmpname,rinexname])
            print('File created ', rinexname)
            fexist = True
    s2 = time.time()
    print(f"Time taken to merge files: {s2-s3} seconds")
    return rinexname, fexist

def cddis_highrate_tar(site9ch:str, year:int, month:int, day:int, stream:str, dec:int):
    """
    picks up a highrate RINEX 3 file from CDDIS, merges and decimates it.
    requires gfzrnx.
    
    Params:
    site9ch: str, the site name with 9 characters
    year: int, the year
    month: int, the month
    day: int, the day
    stream: str, naming parameter for RINEX 3 files (R or S)
    dec: int, the decimation rate
    """
    s1=time.time()
    fexist  = False
    version = 3 # only version 3
    crnxpath = hatanaka_version()
    gfzpath = gfz_version()
    alpha='abcdefghijklmnopqrstuvwxyz'
    # if doy is input
    if day == 0:
        doy=month
        d = doy2ymd(year,doy);
        m, da = d.month, d.day
    doy,cdoy,cyyyy,cyy = ymd2doy(year,m,da);

    gns = 'https://cddis.nasa.gov/archive/gnss/data/highrate/' 
    gns = gns + cyyyy + '/'+ cdoy + '/' +cyy + 'd/'

    streamID  = '_' + stream + '_'

    new_way_dir = 'gnss/data/highrate/' + cyyyy + '/' + cdoy + '/'
    file_name = site9ch.upper() + streamID + cyyyy + cdoy + '0000_01D_01S_MO.crx.tar'

    if os.path.isfile(file_name):
        print('already have the tar file - so it has probably been un tarred')
    else:
        try:
            cddis_download_2022B(file_name,new_way_dir)
        except:
            print('Problem downloading', file_name)
        
        if os.path.isfile(file_name):
            siz = os.path.getsize(file_name)
            if (siz == 0):
                print('No tar file available at CDDIS')
                subprocess.call(['rm', file_name])
                fexist = False
                rinexname = site9ch.upper() + streamID + cyyyy + cdoy + '0000_01D_01S_MO.rnx'
                return rinexname,  fexist
            else:
                subprocess.call(['tar','-xf', file_name])
                print('File exists ; remove the tar file')
                subprocess.call(['rm', file_name])
        else:
            print('File does not exist')
            fexist = False
            rinexname = site9ch.upper() + streamID + cyyyy + cdoy + '0000_01D_01S_MO.rnx'
            return rinexname, fexist

    fileF = 0
    for h in range(0,24):
        # subdirectory
        ch = f'{h:02d}'
        new_way_dir = 'gnss/data/highrate/' + cyyyy + '/' + cdoy + '/' + cyy + 'd/' + ch + '/'
        for e in ['00', '15', '30', '45']:
            file_name = site9ch.upper() + streamID + cyyyy + cdoy + ch + e + '_15M_01S_MO.crx.gz'
            crnx_name = file_name[:-3] 
            oname = site9ch.upper() + streamID + cyyyy + cdoy + ch + e + '_15M_01S_MO.rnx' # do we need this?
            if os.path.isfile(new_way_dir + oname):
                subprocess.call(['mv',new_way_dir + oname, 'gnss/data'])
                fileF = fileF + 1
            elif os.path.isfile(new_way_dir + file_name):
                subprocess.call(['gunzip',new_way_dir + file_name])
                subprocess.call([crnxpath, new_way_dir + crnx_name])
                subprocess.call(['rm',new_way_dir + crnx_name])
                subprocess.call(['mv',new_way_dir + oname, 'gnss/data'])
                if os.path.isfile('gnss/data/' + oname):
                    fileF = fileF + 1
            else:
                print('did not find  file:', new_way_dir,file_name)
    # moved the files to 'gnss/data/'
    searchpath = 'gnss/data/' + site9ch.upper() + streamID + cyyyy + cdoy + '*.rnx'
    rinexname = site9ch.upper() + streamID + cyyyy + cdoy + '0000_01D_01S_MO.rnx'
    tmpname = rinexname + 'tmp'

    print('Attempt to merge the 15 minute files using gfzrnx and move to ', rinexname)
    if (fileF > 0): # files exist
        if (dec == 1):
            subprocess.call([gfzpath,'-finp', searchpath, '-fout', tmpname, '-vo',str(version),'-f','-q'])
        else:
            print('Am decimating with gfzrnx')
            crate = str(dec)
            subprocess.call([gfzpath,'-finp', searchpath, '-fout', tmpname, '-vo',str(version),'-sei','out','-smp',crate,'-f','-q'])

        cm = 'rm ' + searchpath 
        if os.path.isfile(tmpname): # clean up
            ok = 1
            subprocess.call(cm,shell=True)
            subprocess.call(['mv',tmpname,rinexname])
            print('File created ', rinexname)
            fexist = True

        # remove unneeded 15 minute files
        new_dir =      'gnss/data/highrate/' + cyyyy + '/' + cdoy + '/' + cyy + 'd/*'
        print('remove compressed 15 minute files')
        cm = 'rm -rf ' + new_dir
        subprocess.call(cm,shell=True)

        print('remove converted 15 minute files')
        searchpath = 'gnss/data/' + site9ch.upper() + streamID + cyyyy + cdoy + '*.rnx'
        cm = 'rm -rf ' + searchpath
        subprocess.call(cm,shell=True)

        # remove junk from CDDIS
        searchpath = site9ch.upper() + streamID + cyyyy + cdoy + '*.md5.txt'
        cm = 'rm -rf ' + searchpath
        subprocess.call(cm,shell=True)

        searchpath = site9ch.upper() + streamID + cyyyy + cdoy + '*.sha512.txt'
        cm = 'rm -rf ' + searchpath
        subprocess.call(cm,shell=True)

    s2=time.time()
    print('That download/merge experience took ', int(s2-s1), ' seconds.')
    return rinexname,  fexist

def bkg_highrate(station:str, year:int, month:int, day:int, stream:str, dec:int, bkg:str):
    """
    picks up a highrate RINEX 3 file from BKG, merges and decimates it.
    requires gfzrnx.
    
    Params:
    station: str, the site name with 9 characters
    year: int, the year
    month: int, the month
    day: int, the day
    stream: str, naming parameter for RINEX 3 files (R or S)
    dec: int, the decimation rate
    bkg : str, file directory at BKG (igs or euref)
    """
    fexist = False
    version = 3
    crnxpath = hatanaka_version()
    gexe = gfz_version()
    alpha='abcdefghijklmnopqrstuvwxyz'
    if day == 0:
        doy=month
        d = doy2ymd(year,doy)
        m, da = d.month, d.day
    doy,cdoy,cyyyy,cyy = ymd2doy(year,m,da)
    gns = 'https://igs.bkg.bund.de/root_ftp/' + bkg + '/highrate/'
    gns += cyyyy + '/'+ cdoy + '/'

    s1 = time.time()
    fileF = 0
    streamID  = '_' + stream + '_'
    s1 = time.time()
    for h in range(0,24):
        ch = f'{h:02d}'
        for e in ['00', '15', '30', '45']:
            file_name = station.upper() + streamID + cyyyy + cdoy + ch + e + '_15M_01S_MO.crx.gz'
            dirname = gns + '/' + alpha[h] + '/'
            crnx_name = file_name[:-3] 
            oname = file_name[:-6] + 'rnx'

            if os.path.isfile(oname):
                fileF += 1
            else:
                try:
                    s = replace_wget(dirname+file_name, file_name)
                    if os.path.isfile(file_name):
                        subprocess.call(['gunzip',file_name]) # unzip
                        subprocess.call([crnxpath, crnx_name]) # hatanaka
                        subprocess.call(['rm',crnx_name]) # remove old file
                except:
                    okok = 1
                if os.path.isfile(oname):
                    fileF = fileF + 1
                else:
                    print('Unsuccessful download ', oname)
    searchP = station.upper() + streamID + cyyyy + cdoy + '*15M*MO.rnx'
    print('Found ', fileF,' 15 minute files')

    outfile = station.upper() + cyyyy + cdoy + '.tmp'
    crate = f'{dec:02d}'
    file_name24 = ''

    if (fileF > 0):
        subprocess.call([gexe,'-finp', searchP, '-fout', outfile, '-vo','3', '-smp', crate, '-f','-q'])
        file_name24 = station.upper() + streamID + cyyyy + cdoy + '0000_01D_' + crate + 'S_MO.rnx'
        subprocess.call(['mv',outfile, file_name24]) # remove old file
        fexist = True

    s2=time.time()
    print('That download and merging experience took ', int(s2-s1), ' seconds.') 

    cm = 'rm ' + station.upper() + streamID + cyyyy + cdoy + '*15M_01S_MO.rnx'
    if fexist:
        subprocess.call(cm,shell=True)

    return file_name24,  fexist   

class FileTypes(str, Enum):
    """
    Files to either read from or save to.
    """
    apriori_rh_file = "apriori_rh_file"
    daily_avg_phase_results = "daily_avg_phase_results"
    make_json = "make_json"
    phase_file = "phase_file"
    volumetric_water_content = "volumetric_water_content"
    gnssir_result = "gnssir_result"
    arcs_directory = "arcs_directory"
    individual_tracks = "individual_tracks"
    snr_file = "snr_file"
    directory = "directory"

# file structuring
class FileManagement:
    """
    FileManagement is designed to easily read the files that this package relies on.
    Required parameters include station and file_type from FileTypes class.
    Optional parameters are year, doy, and file_not_found_ok.
    """
    def __init__(self, station:str, file_type:str, year:int=None, doy:int=None,
                 file_not_found_ok:bool=False, frequency:int=None, snr_type:int=None):
        self.station = station
        # Convert string to FileTypes enum if needed for better usability
        if isinstance(file_type, str):
            if not hasattr(FileTypes, file_type):
                valid_types = [attr for attr in dir(FileTypes) if not attr.startswith('_')]
                raise ValueError(f"Unknown file type: '{file_type}'. Valid types: {valid_types}")
            self.file_type = getattr(FileTypes, file_type)
        else:
            self.file_type = file_type
        self.year = year
        self.doy = doy
        self.file_not_found_ok = file_not_found_ok
        # Validate frequency parameter
        if frequency is not None:
            VALID_FREQUENCIES = [1, 5, 20]
            if frequency not in VALID_FREQUENCIES:
                raise ValueError(f"Invalid frequency {frequency}. Valid frequencies: {VALID_FREQUENCIES}")
        
        self.frequency = frequency
        self.snr_type = snr_type
    
    def find_snr_file(self, gzip:bool|None=None):
        """
        Find an SNR file, optionally converting to match the desired storage format.

        Params:
        gzip : bool or None
            If None (default): find whatever exists, no conversion.
            If True: prefer .gz. Compress uncompressed files.
            If False: prefer uncompressed. Decompress .gz files.
        
        Returns:
        tuple:(Path, bool) - (file_path, found)
        """
        for uppercase in [False, True]:
            base = self._get_snr_path(uppercase=uppercase)
            gz_path = Path(str(base) + '.gz')

            if gzip is None:
                # Read-only: return whatever exists, prefer .gz
                if gz_path.exists():
                    return gz_path, True
                if base.exists():
                    return base, True
            elif gzip:
                if gz_path.exists():
                    return gz_path, True
                if base.exists():
                    subprocess.call(['gzip', str(base)])
                    if gz_path.exists():
                        return gz_path, True
            else:
                if base.exists():
                    return base, True
                if gz_path.exists():
                    subprocess.call(['gunzip', str(gz_path)])
                    if base.exists():
                        return base, True

        return self._get_snr_path(), False
    
    def _get_snr_path(self, uppercase:bool=False):
        """
        Construct the base (uncompressed) SNR file path.

        Path pattern: input/{station}/snr/{cyyyy}/{station}{doy}0.{yy}.snr{type}
        """
        if not self.year or not self.doy or self.snr_type is None:
            raise ValueError("Year, doy, and snr_type required for SNR files")
        cyyyy = str(self.year)
        cyy = cyyyy[2:]
        cdoy = f'{self.doy:03d}'
        sta = self.station.upper() if uppercase else self.station
        filename = f'{sta}{cdoy}0.{cyy}.snr{self.snr_type}'
        return Path('input') / self.station / 'snr' / cyyyy / filename
    
    def _get_apriori_rh_path(self):
            """
            Generate apriori RH file paths with station/extension directory structure.
            
            Directory structure:
            - No extension: input/{station}/{station}_phaseRH_L{freq}.txt
            - With extension: input/{station}/{extension}/{station}_phaseRH_L{freq}.txt
            
            Fallback for legacy files in input/ root directory.
            """
            # Determine base directory with station/extension structure
            base_dir = Path("input") / self.station
            
            # Generate clean filename (extension handled by directory structure)
            if self.frequency is None:
                # Default to L2 if no frequency specified
                freq_suffix = "L2"
            elif self.frequency == 20:
                freq_suffix = "L2"  # Map L2C (20) to clean L2 naming
            else:
                freq_suffix = f"L{self.frequency}"
            
            filename = f"{self.station}_phaseRH_{freq_suffix}.txt"
            
            return base_dir / filename
    
    def _get_daily_avg_phase_path(self):
        """
        Generate phase file paths with station/extension directory structure.
        
        New directory structure:
        - No extension: Files/{station}/{station}_phase.txt
        - With extension: Files/{station}/{extension}/{station}_phase.txt
        """
        phase_dir = Path('output') / self.station
        return phase_dir / f"{self.station}_phase.txt"
    
    def _get_json_path(self):
        """
        Generate JSON file paths with station/extension directory structure.
        
        New directory structure:
        - No extension: input/{station}/{station}.json
        - With extension: input/{station}/{extension}/{station}.json
        """
        
        json_dir = Path('output') / self.station
        return json_dir / f"{self.station}.json"
    
    def _get_volumetric_water_content_path(self):
        """
        Generate volumetric water content file paths with station/extension directory structure.
        
        New directory structure:
        - No extension: Files/{station}/{station}_vwc.txt
        - With extension: Files/{station}/{extension}/{station}_vwc.txt
        """
        
        vwc_dir = Path('output') / self.station
        return vwc_dir / f"{self.station}_vwc.txt"

    def get_file_path(self, ensure_directory:bool=True, re:bool=False):
        """
        Get the path of a specific file from the FileTypes class.

        Params:
        ensure_directory : bool, if True (default), ensure the directory exists, creating it if necessary.

        Returns:
        Path, File path requested as a Path object
        """
        if isinstance(self.file_type, FileTypes):
            files = {FileTypes.apriori_rh_file: self._get_apriori_rh_path(),
                     FileTypes.daily_avg_phase_results: self._get_daily_avg_phase_path(),
                     FileTypes.make_json: self._get_json_path(),
                     FileTypes.volumetric_water_content: self._get_volumetric_water_content_path()
                     }

            if self.year and self.doy:
                phase_path = Path('input') / self.station / 'phase' / str(self.year)
                files[FileTypes.phase_file] = phase_path / f'{self.doy:03d}.txt'

                result_path = Path('results') / self.station / str(self.year)
                files[FileTypes.gnssir_result] = result_path / f'{self.doy:03d}.txt'

                if re:
                    result_path = Path('results') / self.station / str(self.year) / 're'
                    files[FileTypes.gnssir_result] = result_path / f'{self.doy:03d}_re.txt'

            file_path = files[self.file_type]
            
            # Create directory if requested
            if ensure_directory:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                
            return file_path
        else:
            raise ValueError("The file type you requested does not exist")
        
    def _get_arcs_directory_path(self):
        """
        Generate arcs directory path.
        
        Directory structure:
        - results/{station}/arcs/{year}/{doy}/
        """
        if not self.year or not self.doy:
            raise ValueError("Year and day of year required for arcs directory")
        
        cdoy = f'{self.doy:03d}'
        return Path('results') / self.station / 'arcs' / str(self.year) / cdoy
    
    def _get_individual_tracks_path(self):
        """
        Generate individual tracks directory path.

        Directory structure:
        - results/{station}/individual_tracks/
        """
        return Path('results') / self.station / 'individual_tracks'
    
    def get_directory_path(self, ensure_directory:bool=True):
        """
        Get the path of a specific directory from the FileTypes class.
        
        Params:
        ensure_directory : bool, optional, if True, creates the directory if it doesn't exist. Default is True.
            
        Returns:
        Path, directory path requested as a Path object
        """
        if isinstance(self.file_type, FileTypes):
            if self.file_type == FileTypes.arcs_directory:
                directory_path = self._get_arcs_directory_path()
            elif self.file_type == FileTypes.individual_tracks:
                directory_path = self._get_individual_tracks_path()
            else:
                raise ValueError(f"File type {self.file_type} is not a directory type")

            # Create directory if requested
            if ensure_directory:
                directory_path.mkdir(parents=True, exist_ok=True)

            return directory_path
        else:
            raise ValueError("The file type you requested does not exist")


def get_temporal_suffix(fr:int, bin_hours:int=24, bin_offset:int=0, include_time:bool=True):
    """
    Generate consistent suffix for all output files with temporal resolution and offset

    Parameters
    ----------
    fr : int
        Frequency (1, 5, 20, etc.)
    bin_hours : int, optional
        Time bin size in hours. Default is 24 (daily)
    bin_offset : int, optional
        Bin timing offset in hours. Default is 0
    include_time : bool, optional
        Whether to include bin timing suffix (e.g. _24hr+0). Default is True.
        Set to False for track files which contain per-observation data.

    Returns
    -------
    str
        Suffix string like "_L1_6hr+0", "_L2_24hr+1", etc.
        Or just "_L1", "_L2" if include_time=False.
    """
    # Generate frequency suffix
    if fr == 1:
        freq_suffix = "_L1"
    elif fr == 2 or fr == 20:
        freq_suffix = "_L2"  # Both L2 (fr=2) and L2C (fr=20) use L2 
    elif fr == 5:
        freq_suffix = "_L5"  
    else:
        freq_suffix = f"_freq{fr}"
    
    if include_time:
        # Generate temporal suffix with offset
        time_suffix = f"_{bin_hours}hr+{bin_offset}"
        return freq_suffix + time_suffix
    else:
        return freq_suffix

def circular_distance_deg(a, b):
    """
    Shortest angular distance between two azimuths in degrees.

    Works with scalars and numpy arrays (via broadcasting).
    """
    d = np.abs(a - b) % 360
    return np.minimum(d, 360 - d)

def check_arc_quality(meta:dict, peak_rh:float, maxAmp:float, noise:float, lsp:dict):
    """
    Apply QC filters to a single arc.
    
    Returns (passed, fail_reason).
    """
    e1, e2 = meta['e1'], meta['e2']
    ediff = lsp['ediff']
    minH, maxH = lsp['minH'], lsp['maxH']
    pk_noise = lsp['PkNoise']
    delTmax = lsp['delTmax']

    try:
        reqAmp = lsp['reqAmp'][lsp['freqs'].index(meta['freq'])]
    except (ValueError, IndexError):
        reqAmp = lsp['reqAmp'][0]

    if (meta['ele_start'] - e1) > ediff:
        return False, 'ediff'
    if (meta['ele_end'] - e2) < -ediff:
        return False, 'ediff'
    
    if (peak_rh == 0) and (maxAmp == 0):
        return False, 'tooclose'
    if abs(peak_rh - minH) < 0.10:
        return False, 'tooclose'
    if abs(peak_rh - maxH) < 0.10:
        return False, 'tooclose'
    
    if noise <= 0:
        return False, 'noise'
    if maxAmp <= reqAmp:
        return False, 'amp'
    if (maxAmp / noise) <= pk_noise:
        return False, 'pk_noise'
    if meta['delT'] > delTmax:
        return False, 'delT'
    return True, None

def format_qc_summary(freq:int, n_total:int, qc_counts:int, n_saved:int):
    """
    Build condensed QC summary showing only filters that rejected arcs.
    """
    parts = [f'Freq {freq} quality control: {n_total} arcs']
    running = n_total
    QC_FILTER_ORDER = ['track', 'ediff', 'L2C/L5', 'tooclose', 'noise', 'amp', 'pk2noise', 'delT']
    for name in QC_FILTER_ORDER:
        n_rejected = qc_counts.get(name, 0)
        if n_rejected > 0:
            running -= n_rejected
            parts.append(f'{name} {running}')
    parts.append(f'{n_saved} saved')
    return ' -> '.join(parts)

