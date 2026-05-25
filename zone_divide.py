import numpy as np
import pandas as pd
import os
from sampling import arc_scaleF
from utils import getMJD
import pickle


def rise_set(el_deg:np.array, az_deg:np.array, dates:np.array, e1:float, e2:float,
             ediff:float, sat:str, midnite:bool):
    """
    A list of rising and setting arcs for a given satellite
    in a SNR file. Based on changes in elevation angle.

    Params:
    el_deg: np.array, the elevation angles in degrees
    az_deg: np.array, the azimuth angles in degrees
    dates: np.array, seconds of the day from SNR file
    e1: float, the starting elevation angle
    e2: float, the ending elevation angle
    ediff: float, the difference in elevation angle
    sat: str, the satellite name
    midnite: bool, whether the arc is a midnite arc
    """
    flag_midnite = False
    # requires arcs to be this length in elev angle
    min_deg = (e2 - ediff) - (e1 + ediff)
    # time limit in seconds
    gap_tlim = 10*60 # short, but works
    iarc = 0
    ddate = np.ediff1d(dates)
    delv = np.ediff1d(el_deg)
    bkpt = len(ddate)
    aa = np.where(ddate > gap_tlim)[0]
    bb = np.where(np.diff(np.sign(delv)))[0]
    bkpt = np.append(bkpt, aa)
    bkpt = np.append(bkpt, bb)
    
    bkpt = np.unique(bkpt)
    bkpt = np.sort(bkpt)

    N = len(bkpt)
    tv = np.empty(shape=[0, 6])

    flag_midnite = False
    for ii in range(N):
        if ii == 0:
            s_idx = 0
        else:
            s_idx = bkpt[ii-1] + 1
        e_idx = bkpt[ii] + 1

        n_el = np.array(el_deg[s_idx:e_idx], dtype=float)
        n_az = np.array(az_deg[s_idx:e_idx], dtype=float)
        n_t = np.array(dates[s_idx:e_idx], dtype=float)

        minObs_e = min(n_el)
        maxObs_e = max(n_el)
        minA = min(n_az)
        maxA = max(n_az)

        nogood = False
        veryshort = False
        ediff_violation = False
        if (minObs_e - e1) > ediff:
            nogood = True
            ediff_violation = True
        if (maxObs_e - e2) < -ediff:
            nogood = True
            ediff_violation = True
        if (e_idx - s_idx) < 20:
            nogood = True
            veryshort = True
        if ((maxObs_e - minObs_e) < min_deg):
            nogood = True
        midniteF = ''
        if (dates[s_idx] < 60 and dates[s_idx] >= 0) and midnite:
            nogood = True
            flag_midnite = True
            midniteF = ' midnite '
        ddt = np.max(n_t) - np.min(n_t)
        """if nogood:
            add = ''
            if ediff_violation:
                add = ' violates ediff '
            add = add + str(e1) + ' ' + str(e2) + midniteF
            if not veryshort:
                print('Failed sat/arc {0:3.0f} {1:3.0f}/indices {2:7.0f}-{3:7.0f} min/max elev: {4:7.3f} {5:7.3f} Azims: {6:6.2f} {7:6.2f} {8:6.0f} sec {9:15s}  \n'.format(sat,iarc+1, s_idx,e_idx, minObs_e, maxObs_e, minA,maxA,ddt, add))
        else:
            print('Keep sat/arc {0:3.0f} {1:3.0f}/indices {2:7.0f}-{3:7.0f} min/max obs elev: {4:7.3f} {5:7.3f} Azims: {6:6.2f} {7:6.2f} {8:6.0f} sec \n'.format(sat,iarc+1, s_idx,e_idx,minObs_e, maxObs_e, minA,maxA,ddt))"""
        if not nogood:
            iarc += 1
            newl = [s_idx, e_idx, int(sat), iarc, e1, e2]
            tv = np.append(tv, [newl], axis=0)
            if midnite:
                if len(dates) == e_idx:
                    e_idx = e_idx - 1
    return tv, flag_midnite


def azel(azval2):
    """
    allow region crossing zero deg azimuth to be continuous

    Params:
    azval2: list of floats, input azimuth regions
    """
    # if no changes
    azelout = azval2
    # check for negative beginning azimuth
    N2 = len(azval2)
    a1, a2 = int(azval2[0]), int(azval2[1])

    if (N2%2) != 0:
        raise ValueError('azel: odd number of azimuth regions')
    if (N2 == 2) and (a1 < 0):
        azelout = [a1+360, 360, 0, a2]
    if (N2 == 4) and (a1 < 0):
        azelout = [a1+360, 360, 0, a2,
            int(azval2[2]), int(azval2[3])]
    if (N2 == 6) and (a1 < 0):
        azelout = [a1+360, 360, 0, a2,
            int(azval2[2]), int(azval2[3]),
            int(azval2[4]), int(azval2[5])]
    if (N2 == 8) and (a1 < 0):
        azelout = [a1+360, 360, 0, a2,
            int(azval2[2]), int(azval2[3]),
            int(azval2[4]), int(azval2[5]),
            int(azval2[6]), int(azval2[7])]
    if N2 > 8:
        raise ValueError('Not going to allow more than four azimuth regions')
    return azelout


def check_azim_compliance(initA:float, azlist:list[float]):
    """
    Check if the initial azimuth is within the azimuth list.

    Params:
    initA: float, the initial azimuth
    azlist: list[float], the azimuth list
    """
    keeparc = False
    N = int(len(azlist)/2)
    for a in range(0, N):
        azim1, azim2 = azlist[2*a], azlist[2*a+1]
        if (initA >= azim1) & (initA <= azim2):
            keeparc = True
    return keeparc

def window_new(snrD: np.array, f:int, satNu:int, ncols:int, pfitV:int,
        e1:float, e2:float, azlist:list, dbhz:bool=False, fundy:bool=False):
    """
    Window the SNR data for a given satellite and frequency.

    Params:
    snrD: np.array, the SNR data
    f: int, the frequency
    satNu: int, the satellite number
    ncols: int, the number of columns in the SNR data
    pfitV: int, the order of the polynomial fit
    e1: float, the starting elevation angle
    e2: float, the ending elevation angle
    azlist: list, the azimuth list
    dbhz: bool, whether to use dbhz
    """
    x, y, azi, seconds, edot, sat = [], [], [], [], [], []
    Nvv, meanTime, avgAzim, outFact2, delT, initA = 0, 0, 0, 0, 0, 0
    cf = arc_scaleF(f, satNu)
    outFact1 = 0
    good = True
    if f in [1, 101, 201, 301]:
        col = 7
    elif f in [2, 20, 102, 302]:
        col = 8
    elif f in [5, 205, 105, 305]:
        col = 9
    elif f in [206,306]:
        col= 6
    elif f in [207,307]:
        col = 10
    elif f in [208,308]:
        col = 11
    else:
        col = 0
        good = False
    icol = col - 1
    if (col <= ncols):
        datatest = snrD[:,icol]
        ijk = (datatest == 0)
        nzero = len(datatest[ijk])
        if np.sum(datatest) < 1:
            good = False
        else:
            if nzero > 0:
                nn = (datatest>0)
                snrD = snrD[nn,:]
        sat = snrD[:,0]
        el = snrD[:,1]
        az = snrD[:,2]
        sec = snrD[:,3]
        edot = snrD[:,4]
        data = snrD[:,icol]
        if good:
            if not dbhz:
                data = np.power(10, (data/20))
            reqN = 20
            if fundy:
                reqN = 50
            if len(el) > reqN:
                model = np.polyfit(el, data, pfitV)
                fit = np.polyval(model, el)
                data = data - fit
                # elevation angle constraint
                i = (el>e1) & (el<=e2)
                Nvv = len(el[i])

                if Nvv > 15:
                    # get idx of minimum elevation angle
                    ie = np.argmin(el[i])
                    # find the azimuth of that first elevation angle
                    initA = az[i][ie]
                    keeparc = check_azim_compliance(initA, azlist)
                    if keeparc:
                        x, y = el[i], data[i]
                        edot = edot[i]
                        sat = sat[i]
                        azi = az[i]
                        seconds = sec[i]
                        if False:
                            print(f, initA, len(snrD),Nvv)
                    else:
                        good = False
        else:
            good = False
    
    if good:
        if len(x) > 0:
            model = np.polyfit(seconds, np.deg2rad(x), 1)
            avgEdot_fit = model[0]
            avgAzim = np.mean(azi)
            meanTime = np.mean(seconds)/3600
            delT = (np.max(seconds) - np.min(seconds))/60
            cunit = np.mean(np.tan(np.deg2rad(x)))
            outFact2 = cunit/(avgEdot_fit*3600)

    return x, y, Nvv, cf, meanTime, initA, outFact1, outFact2, delT, seconds

def arc_name(sdir:str, satNu:int, f:int, arcNu:int, avgAzim:float):
    """
    Create the name of the arc file.

    Params:
    sdir: str, the directory name
    satNu: int, the satellite number
    f: int, the frequency
    arcNu: int, the arc number
    avgAzim: float, the average azimuth
    """
    cazim = '_az' + '{:03d}'.format(round(avgAzim))
    csat = '{:03d}'.format(satNu)
    cf = ''
    if f<100:
        constell = 'G'
        fout = f
    elif (f > 100) & (f < 200):
        constell = 'R'
        fout = f - 100
    elif (f > 200) & (f < 300):
        fout = f - 200
        constell = 'E'
    else: 
        fout = f - 300
        constell = 'C'

    if (f == 20):
        cf = '_L2_'
    else:
        cf = '_L' + str(fout)  + '_'
    
    cf = cf + constell + cazim

    if len(cf) > 0:
        newffile = sdir + '/' + csat + cf + '.txt'
    else:
        newffile = ''
    return newffile


def write_out_arcs(newffile:str, e_angles:np.array, dsnrData:np.array, sec:np.array,
    file_info:list, savearcs_format:str="txt"):
    """
    Writes out files of rising and setting arcs analyzed in gnssir.  Saved 
    data are elevation angles, and SNR data with direct signal remoevd.
    The file location is the first input. 

    Params:
    newffile: str, the filename of the arc file
    e_angles: np.array, the elevation angles
    dsnrData: np.array, the SNR data
    sec: np.array, the seconds
    file_info: list, the file information: station,satNu,f,avgAzim,year,month,day,doy,meanTime,docstring
    savearcs_format: str, the format of the arc file
    """
    headerline = ' elev-angle (deg), dSNR (volts/volts), sec of day'
    [station, satNu, f, avgAzim, year, month, day, doy, meanTime, docstring] = file_info
    MJD = getMJD(year, 1, 1, meanTime)

    fm = '%12.7f  %12.7f  %10.0f'
    xyz = np.vstack((e_angles, dsnrData, sec)).T
    if savearcs_format == 'txt':
        np.savetxt(newffile, xyz, fmt=fm, delimiter=' ', newline='\n',comments='%',header=headerline)
    else:
        pname = newffile[:-4] + '.pickle'
        fff = open(pname, 'wb')
        pickle.dump([station, e_angles, dsnrData, sec, satNu, f, avgAzim, year, doy, meanTime, MJD, docstring], fff)
        fff.close()

