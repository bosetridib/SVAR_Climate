import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Data import macro_df, climate_df, fred_macro_variables


lr_cols = [
    'co2',                        # Global radiative forcing (take ln(co2); check deseasonalized)
    'global_land_ocean_anomaly',  # Global warming trend (ocean + land)
    'us_tavg_anomaly_long_std',   # Local U.S. temp anomaly (long baseline, standardized)
    'pdsi',                       # Local U.S. cumulative drought (non-seasonal)
    'W875RX1',                    # U.S. real personal income ex-transfers (take ln)
    'PCEPILFE',                   # U.S. secular core price level (take ln)
    'ACMRNY10',                   # NY Fed 10Y risk-neutral expected short rate (proxy for r* + pi*)
    'ACMTP10',                    # NY Fed 10Y term premium (duration/climate risk wedge)
]

# Create a container DataFrame for the transformed Long-Run System
meta_data = pd.read_csv('macro_climate_data.csv', index_col=0, parse_dates=True).asfreq('MS')

def valid_slice(df):
    return df.loc[df.dropna().index.min():][df.loc[df.dropna().index.min():].isna().any(axis=1).cumsum() == 0]

# Obtain the required columns
yl = meta_data[lr_cols]

