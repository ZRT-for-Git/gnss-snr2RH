import utils as u
import subprocess


# CONSTANTS
omegaEarth = 7.2921151467e-5 # rad/s
mu = 3.986005e14 # m^3/s^2
c = 299792458 # m/s

def snr_name(site:str, year:int, doy:int):
    """
    Generate the SNR file name for a given site, year, and day of year.

    Params:
    site: str, the site name
    year: int, the year
    doy: int, the day of year
    """
    site = site.lower()
    return f"input/{site}/{site}{doy:03d}.{str(year)[2:]}.snr66"

def run_rinex2snr(site:str, year:int, doy:int, rate:str, archive:str, stream:str, srate:int, dec_rate:int, quiet:bool, bkg:str):
    """
    main code to convert RINEX files into SNR files.
    It works on a single year and doy.
    
    Params:
    site: str, the site name
    year: int, the year
    doy: int, the day of year
    rate: str, general sample rate.
        'high': use 1-Hz area in the archive
        'low': use default area in the archive
    archive: str, choice of GNSS archive, of which there are many
    stream: str, naming parameter for RINEX 3 files (R or S)
    srate: int, sample rate in Hz
    dec_rate: int, decimation rate
    quiet: bool, whether to print progress messages
    """
    NS = len(site)
    if (NS == 4):
        version = 2
        site = site.lower()
    elif (NS == 9):
        version = 3
        site9ch = site.upper()
        site = site9ch[0:4].lower()
    else:
        raise ValueError(f"Invalid site name: {site}", "site name must be 4 or 9 characters long")
    
    cyyyy = str(year)
    dec31 = u.dec31(year)
    
    cdoy = f'{doy:03d}'
    cyy = cyyyy[2:4]
    fname = snr_name(site, year, doy)
    illegal_day = False
    if (doy > dec31):
        illegal_day = True
    if (not illegal_day):
        r = site + cdoy + '0.' + cyy + 'o'
        rgz = r + '.gz'
    if version == 3:
        fexists = False
        rnx_filename = ''
        r2 = site + cdoy + '0.' + cyy + 'o'
        rinex2exists = False
        rinex3filename = ''
        if (rate == 'high'):
            if archive == 'ga':
                deleteOld = True
                r2, fexists = u.ga_highrate(site9ch, year, doy, 0, deleteOld)
            if archive == 'gnet':
                rnx_filename, foundit = u.greenland_rinex3(site9ch, year, doy, stream, srate)
                if foundit:
                    subprocess.call(['gunzip', rnx_filename])
                    fexists = u.new_rinex3_rinex2(rnx_filename[0:-3],r2,dec_rate,quiet=quiet)
            if archive == 'kadaster':
                rnx_filename,foundit = u.kadaster_highrate(site9ch, year, doy,stream,dec_rate)
                if foundit:
                    fexists = u.new_rinex3_rinex2(rnx_filename,r2,dec_rate,quiet=quiet)
                    if fexists:
                        subprocess.call(['rm', rnx_filename])
            if archive == 'cddis':
                bad_day = u.cddis_restriction(year, doy, 'cddis')
                if not bad_day:
                    rnx_filename,foundit = u.cddis_highrate(site9ch, year, doy, 0, stream, dec_rate)
                else:
                    rnx_filename,foundit = u.cddis_highrate_tar(site9ch, year, doy, 0,stream,dec_rate)
                if not foundit:
                    foundit, fexists, rnx_file = False, False, ''
                else:
                    fexists = u.new_rinex3_rinex2(rnx_filename,r2,dec_rate,quiet=quiet)
            if archive == 'bkg':
                bad_day = u.bkg_restriction(year, doy, 'bkg')
                if not bad_day:
                    rnx_filename, foundit = u.bkg_highrate(site9ch, year, doy, 0, stream, dec_rate, bkg)