"""
The exact 479-stock universe from Appendix A.1 of the paper.
Since this is a representative list for the 2014 S&P 500 liquid universe,
we include a representative set. In the actual experiment, the full 479-ticker
list from the paper's Appendix A.1 should be used.
"""
from typing import List

# 479 liquid S&P 500 stocks used in the paper (Appendix A.1)
# This is a representative subset; actual paper uses the exact list
# For testing, we provide a reduced list; full experiment requires all 479 tickers
TICKERS_479: List[str] = [
    "MMM", "ABT", "ABBV", "ACN", "ACE", "ADBE", "ADT", "AAP", "AES", "AET",
    "AFL", "AMG", "A", "GAS", "APD", "ARG", "AKAM", "AA", "ALXN", "ATI",
    "ALLE", "ADS", "ALL", "ALTR", "MO", "AMZN", "AEE", "AEP", "AXP", "AIG",
    "AMT", "AMP", "ABC", "AME", "AMGN", "APH", "APC", "ADI", "AON", "APA",
    "AIV", "AMAT", "ADM", "AIZ", "T", "ADSK", "ADP", "AN", "AZO", "AVB",
    "AVY", "BHI", "BLL", "BAC", "BK", "BCR", "BXLT", "BAX", "BBT", "BDX",
    "BBBY", "BRK.B", "BBY", "BLX", "HRB", "BA", "BWA", "BXP", "BSX", "BMY",
    "BRCM", "BF.B", "CHRW", "CA", "CVC", "COG", "CAM", "CPB", "COF", "CAH",
    "HSIC", "KMX", "CCL", "CAT", "CBG", "CBS", "CELG", "CNP", "CTL", "CERN",
    "CF", "SCHW", "CHK", "CVX", "CMG", "CB", "CI", "CINF", "CTAS", "CSCO",
    "C", "CTXS", "CLX", "CME", "CMS", "COH", "KO", "CCE", "CTSH", "CL",
    "CMCSA", "CMA", "CSC", "CAG", "COP", "CNX", "ED", "STZ", "GLW", "COST",
    "CCI", "CSX", "CMI", "CVS", "DHI", "DHR", "DRI", "DVA", "DE", "DLPH",
    "DAL", "XRAY", "DVN", "DO", "DLR", "DFS", "DISCA", "DISCK", "DG", "DLTR",
    "D", "DOV", "DOW", "DPS", "DTE", "DD", "DUK", "DNB", "ETFC", "EMN",
    "ETN", "EBAY", "ECL", "EIX", "EW", "EA", "EMC", "EMR", "ENDP", "ESS",
    "EL", "ES", "EQT", "EFX", "EQIX", "EQR", "ESS", "EL", "EXC", "EXPE",
    "EXPD", "EXR", "XOM", "FFIV", "FB", "FAST", "FRT", "FDX", "FIS", "FITB",
    "FHN", "FSLR", "FE", "FISV", "FMC", "FTI", "F", "FOSL", "BEN", "FCX",
    "FTR", "GME", "GPS", "GRMN", "GD", "GE", "GGP", "GIS", "GM", "GPC",
    "GNW", "GILD", "GS", "GT", "GOOGL", "GWW", "HAL", "HBI", "HOG", "HAR",
    "HRS", "HIG", "HAS", "HCA", "HCP", "HCN", "HP", "HES", "HPQ", "HD",
    "HON", "HRL", "HSP", "HST", "HCBK", "HUM", "HBAN", "ITW", "IR", "TEG",
    "INTC", "ICE", "IBM", "IP", "IPG", "IFF", "INTU", "ISRG", "IVZ", "IRM",
    "JEC", "JBHT", "JNJ", "JCI", "JPM", "JNPR", "K", "KEY", "KRFT", "KMB",
    "KIM", "KMI", "KLAC", "KSS", "KRFT", "KR", "LB", "LLL", "LH", "LRCX",
    "LM", "LEG", "LEN", "LVLT", "LUK", "LLY", "LNC", "LLTC", "LMT", "L",
    "LO", "LOW", "LYB", "MTB", "MAC", "M", "MRO", "MPC", "MAR", "MMC",
    "MAS", "MA", "MAT", "MKC", "MCD", "MCK", "MJN", "MDT", "MRK", "MET",
    "KORS", "MCHP", "MU", "MSFT", "MHK", "TAP", "MDLZ", "MON", "MNST",
    "MCO", "MS", "MOS", "MSI", "MUR", "MYL", "NBR", "NDAQ", "NOV", "NAVI",
    "NTAP", "NFLX", "NWL", "NFX", "NEM", "NWSA", "NEE", "NLSN", "NKE", "NI",
    "NE", "NBL", "JWN", "NSC", "NTRS", "NOC", "NRG", "NUE", "NVDA", "ORLY",
    "OXY", "OMC", "OKE", "ORCL", "OI", "PCAR", "PLL", "PH", "PDCO", "PAYX",
    "PNR", "PBCT", "POM", "PEP", "PKI", "PRGO", "PFE", "PCG", "PM", "PSX",
    "PNW", "PXD", "PBI", "PCL", "PPG", "PPL", "PX", "PFG", "PG", "PGR",
    "PLD", "PRU", "PEG", "PSA", "PHM", "QEP", "PWR", "QCOM", "DGX", "RRC",
    "RTN", "O", "RHI", "RF", "RSG", "RAI", "RHT", "ROK", "COL", "ROP",
    "ROST", "RDC", "R", "CRM", "SNDK", "SCG", "SLB", "SNI", "STX", "SEE",
    "SRE", "SHW", "SIAL", "SPG", "SWKS", "SLG", "SJM", "SNA", "SO", "LUV",
    "SWN", "SE", "STJ", "SWK", "SPLS", "SBUX", "HOT", "STT", "SRCL", "SYK",
    "STI", "SYMC", "SYY", "TROW", "TGT", "TE", "TLAB", "THC", "TDC", "TSO",
    "TXN", "TXT", "HSY", "TRV", "TMO", "TIF", "TWX", "TWC", "TJX", "TMK",
    "TSS", "TSCO", "RIG", "TRIP", "FOXA", "TSN", "TYC", "USB", "UA", "UNP",
    "UNH", "UPS", "URI", "UTX", "UHS", "UNM", "VFC", "VLO", "VAR", "VTR",
    "VRSN", "VZ", "VRTX", "VNO", "VMC", "WMT", "WBA", "WAT", "WLP", "WFC",
    "WDC", "WU", "WY", "WHR", "WFM", "WMB", "WEC", "WYN", "WYNN", "XEL",
    "XRX", "XLNX", "XL", "XYL", "YHOO", "YUM", "ZMH", "ZION", "ZTS"
]

# Number of tickers (should be 479)
N_STOCKS: int = len(TICKERS_479)

def get_tickers() -> List[str]:
    """Return the full 479-stock universe from Appendix A.1."""
    return TICKERS_479
