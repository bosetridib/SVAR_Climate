import datetime
import numpy as np
import pandas as pd
import pandas_datareader.data as web
import matplotlib.pyplot as plt

# ==============================================================================
# 1. FETCH ALL MACROECONOMIC SERIES FROM FRED AND INDEPENDENT SOURCES
# ==============================================================================
start_date = datetime.datetime(1900, 1, 1)
end_date = datetime.datetime(2026, 12, 31)

# Combined list of FRED tickers for Idea 1 and Idea 2
fred_macro_variables = {
    # --- Output & Capacity ---
    "INDPRO": {
        "name": "Industrial Production Index",
        "definition": "Total real output across U.S. manufacturing, mining, and electric/gas utilities.",
        "examples": ["Auto assembly plants", "Crude oil extraction", "Electric power generation"],
    },
    "TCU": {
        "name": "Capacity Utilization: Total Index",
        "definition": "Percentage of total sustainable industrial production capacity currently in active use.",
        "examples": ["80 percent utilization during tight supply", "65 percent utilization during deep recessions"],
    },
    "IPMANSICS": {
        "name": "Industrial Production: Manufacturing (SIC)",
        "definition": "Real physical output specifically within the U.S. manufacturing sector.",
        "examples": ["Steel milling", "Chemical refining", "Machinery fabrication"],
    },
    "IPFINAL": {
        "name": "Industrial Production: Final Products",
        "definition": "Real output of finished goods ready for household consumption or business investment.",
        "examples": ["Packaged consumer electronics", "Commercial delivery trucks"],
    },
    "IPCONGD": {
        "name": "Industrial Production: Consumer Goods",
        "definition": "Real output of finished goods produced primarily for household purchase.",
        "examples": ["Apparel", "Packaged groceries", "Passenger cars"],
    },
    "IPDCONGD": {
        "name": "Industrial Production: Durable Consumer Goods",
        "definition": "Real output of long-lasting household goods with an expected lifespan of 3+ years.",
        "examples": ["Refrigerators and washing machines", "Home furniture", "SUVs"],
    },
    "IPBUSEQ": {
        "name": "Industrial Production: Business Equipment",
        "definition": "Real output of capital goods purchased by firms to produce other goods and services.",
        "examples": ["Industrial CNC machines", "Commercial aircraft", "Enterprise servers"],
    },
    "IPMAT": {
        "name": "Industrial Production: Materials",
        "definition": "Real output of raw and intermediate inputs requiring further processing.",
        "examples": ["Rolled sheet steel", "Industrial chemicals", "Semiconductor wafers"],
    },
    "IPUTIL": {
        "name": "Industrial Production: Electric and Gas Utilities",
        "definition": "Real output of electricity generation and natural gas distribution.",
        "examples": ["Residential grid electricity", "Commercial natural gas heating"],
    },
    "IPG2211S": {
        "name": "Industrial Production: Electric Power Generation, Transmission, and Distribution",
        "definition": "Real output strictly for the electric power industry (NAICS 2211), excluding gas.",
        "examples": ["Peak summer air-conditioning load", "Industrial kilowatt-hours supplied"],
    },

    # --- Energy & Producer Prices ---
    "WTISPLC": {
        "name": "Spot Crude Oil Price: West Texas Intermediate (WTI)",
        "definition": "Benchmark U.S. crude oil spot price in dollars per barrel.",
        "examples": ["$75/bbl Cushing, Oklahoma delivery price", "2022 energy shock price spikes"],
    },
    "PPIENG": {
        "name": "Producer Price Index: Fuels and Related Products and Power",
        "definition": "Wholesale price index for energy commodities sold by domestic producers.",
        "examples": ["Refined diesel fuel", "Wholesale natural gas", "Commercial electricity tariffs"],
    },
    "WPSID61": {
        "name": "Producer Price Index: Processed Goods for Intermediate Demand",
        "definition": "Wholesale price changes for processed inputs used in subsequent manufacturing or construction.",
        "examples": ["Lumber for homebuilders", "Bulk plastics", "Industrial lubricants"],
    },
    "WPSFD49207": {
        "name": "Producer Price Index: Finished Goods",
        "definition": "Wholesale prices received by producers for completed goods ready for final sale.",
        "examples": ["Factory-gate pricing for appliances", "Wholesale pharmaceuticals"],
    },
    "WPSFD4111": {
        "name": "Producer Price Index: Finished Consumer Foods",
        "definition": "Wholesale price changes for processed foods ready for retail distribution.",
        "examples": ["Packaged meat products", "Dairy products", "Baked goods at wholesale"],
    },

    # --- Consumer Prices & Inflation Expectations ---
    "CPIAUCSL": {
        "name": "Consumer Price Index: All Items (Headline CPI)",
        "definition": "Average retail price change of a fixed basket of goods and services bought by urban consumers.",
        "examples": ["Retail gasoline", "Grocery bills", "Apartment rent", "Medical visits"],
    },
    "CPILFESL": {
        "name": "Consumer Price Index: All Items Less Food and Energy (Core CPI)",
        "definition": "Headline CPI excluding volatile food and energy components to capture underlying inflation.",
        "examples": ["Housing rent", "Auto insurance", "Apparel", "Airline fares"],
    },
    "CUSR0000SA0L2": {
        "name": "Consumer Price Index: All Items Less Shelter",
        "definition": "Urban consumer inflation excluding housing rent and owners' equivalent rent.",
        "examples": ["Groceries", "Motor fuel", "Healthcare", "Household furnishings"],
    },
    "PCEPI": {
        "name": "Personal Consumption Expenditures: Chain-Type Price Index (Headline PCE)",
        "definition": "Broad consumption price index accounting for consumer substitution across goods.",
        "examples": ["Shifting from beef to chicken when beef prices spike", "Healthcare paid via insurance"],
    },
    "PCEPILFE": {
        "name": "PCE Excluding Food and Energy (Core PCE)",
        "definition": "Underlying consumption inflation excluding food and energy; the Federal Reserve's main target.",
        "examples": ["Financial services", "Outpatient hospital care", "Software subscriptions"],
    },
    "MICH": {
        "name": "University of Michigan: Inflation Expectation",
        "definition": "Median expected percentage price change over the next 12 months from household surveys.",
        "examples": ["Households expecting 3.2 percent inflation next year", "Expectation surges during gas spikes"],
    },

    # --- Labor Market ---
    "PAYEMS": {
        "name": "All Employees, Total Nonfarm",
        "definition": "Total U.S. payroll jobs across non-agricultural establishments (Establishment Survey).",
        "examples": ["Full-time factory workers", "Part-time retail cashiers", "Public school teachers"],
    },
    "CE16OV": {
        "name": "Employment Level (Household Survey)",
        "definition": "Total employed civilians aged 16+, including self-employed and agricultural workers.",
        "examples": ["Freelance consultants", "Small business owners", "Salaried employees"],
    },
    "UNRATE": {
        "name": "Unemployment Rate",
        "definition": "Percentage of the civilian labor force without a job and actively seeking work.",
        "examples": ["Laid-off workers applying for jobs", "Recent graduates interviewing"],
    },
    "MANEMP": {
        "name": "All Employees, Manufacturing",
        "definition": "Total nonfarm payroll jobs in durable and nondurable goods manufacturing.",
        "examples": ["Assembly line technicians", "Food processing plant staff"],
    },
    "DMANEMP": {
        "name": "All Employees, Durable Goods",
        "definition": "Nonfarm payroll jobs specifically in industries producing long-lasting goods.",
        "examples": ["Aerospace machinists", "Semiconductor fab workers", "Auto plant employees"],
    },
    "USCONS": {
        "name": "All Employees, Construction",
        "definition": "Total nonfarm payroll jobs in residential, commercial, and infrastructure building.",
        "examples": ["Electricians on commercial sites", "Highway paving crews", "Home framers"],
    },
    "AWHMAN": {
        "name": "Average Weekly Hours: Manufacturing",
        "definition": "Mean weekly hours worked (including overtime) by production and nonsupervisory factory staff.",
        "examples": ["41.5 hours/week during order backlogs", "38.0 hours/week when shifts are cut"],
    },
    "AHETPI": {
        "name": "Average Hourly Earnings: Total Private",
        "definition": "Mean nominal hourly wage paid to production and nonsupervisory private-sector workers.",
        "examples": ["$30.50/hour average wage across retail, hospitality, and manufacturing"],
    },

    # --- Income & Consumption ---
    "RPI": {
        "name": "Real Personal Income",
        "definition": "Total inflation-adjusted income received by individuals from all sources.",
        "examples": ["Wages and salaries", "Stock dividends", "Social Security checks"],
    },
    "W875RX1": {
        "name": "Real Personal Income Excluding Current Transfer Receipts",
        "definition": "Inflation-adjusted market income earned from production, excluding government aid.",
        "examples": ["Private wages", "Proprietors' business income", "Rental income (excludes stimulus/UI)"],
    },
    "DPCERA3M086SBEA": {
        "name": "Real Personal Consumption Expenditures (Quantity Index)",
        "definition": "Inflation-adjusted volume of goods and services purchased by U.S. households.",
        "examples": ["Real restaurant meals", "Units of electronics bought", "Medical procedures"],
    },

    # --- Interest Rates & Credit Spreads ---
    "FEDFUNDS": {
        "name": "Federal Funds Effective Rate",
        "definition": "Volume-weighted average overnight interest rate at which banks lend reserves to each other.",
        "examples": ["5.33 percent overnight rate during restrictive Fed policy", "0.08 percent near the zero lower bound"],
    },
    "GS1": {
        "name": "1-Year Treasury Constant Maturity Rate",
        "definition": "Annualized yield on 1-year U.S. government debt, reflecting near-term Fed rate expectations.",
        "examples": ["Pricing benchmark for short-term corporate notes and adjustable loans"],
    },
    "GS10": {
        "name": "10-Year Treasury Constant Maturity Rate",
        "definition": "Benchmark long-term risk-free U.S. government bond yield.",
        "examples": ["Anchor rate for 30-year fixed mortgages and equity valuation discount rates"],
    },
    "AAA": {
        "name": "Moody's Seasoned Aaa Corporate Bond Yield",
        "definition": "Yield on top-rated U.S. corporate bonds with minimal default risk.",
        "examples": ["Long-term bonds issued by Microsoft or Johnson & Johnson"],
    },
    "BAA": {
        "name": "Moody's Seasoned Baa Corporate Bond Yield",
        "definition": "Yield on lower-investment-grade corporate bonds carrying moderate credit risk.",
        "examples": ["Long-term debt issued by cyclical airlines or mid-tier manufacturers"],
    },
    "BAA10YM": {
        "name": "Moody's Baa Corporate Bond Yield Relative to 10-Year Treasury",
        "definition": "Corporate credit spread (BAA minus GS10) measuring market default risk aversion.",
        "examples": ["1.5 percent spread in calm expansions", "5.0 percent+ spike during financial stress"],
    },
}

# Fetch Monthly U.S. Macroeconomic Series from FRED
macro = web.DataReader(list(fred_macro_variables), "fred", start=start_date, end=end_date)
macro.index = macro.index.to_period('M').to_timestamp()

# Obtain Kilian (2009) Monthly Global Real Economic Activity Index (1968-2026)
igrea = pd.read_csv("https://kvasilopoulos.github.io/econdata/data/k2009.csv").set_index("date")
igrea.index = pd.to_datetime(igrea.index).to_period('M').to_timestamp()
igrea = igrea.loc[start_date:end_date]

# Obtain Baker, Bloom, & Davis (2016) Monthly U.S. Economic Policy Uncertainty Index (1900-2026)
epu = pd.read_csv("https://kvasilopoulos.github.io/econdata/data/bbd2016.csv").set_index("date").loc[:,'epu_news']
epu.index = pd.to_datetime(epu.index).to_period('M').to_timestamp()
epu = epu.loc[start_date:end_date]

# Obtain Gilchrist & Zakrajsek (2012) Monthly Excess Bond Premium & Credit Spread (1973-2026)
gz = pd.read_csv("https://kvasilopoulos.github.io/econdata/data/gz2012.csv").set_index('date')
gz.index = pd.to_datetime(gz.index).to_period('M').to_timestamp()
gz = gz.loc[start_date:end_date]

# Obtain Jurado, Ludvigson, & Ng (2015) Monthly Macro, Financial, and Real Uncertainty (1960-2026)
jln = pd.read_csv("https://kvasilopoulos.github.io/econdata/data/jln2015.csv").set_index('date')
jln.index = pd.to_datetime(jln.index).to_period('M').to_timestamp()
jln = jln.loc[start_date:end_date]

# Obtain Adrian, Crump, & Moench (2013) Monthly Term Premiums (1961-2026)
acm = pd.read_excel(
    "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls",
    sheet_name="ACM Monthly", usecols=["DATE", "ACMTP10", "ACMRNY10"], index_col="DATE"
)
acm.index = pd.to_datetime(acm.index).to_period('M').to_timestamp()
acm = acm.loc[start_date:end_date]

# Shiller's excess CAPE yield (monthly, 1881-2026) "https://eco3min.fr/dataset/excess-cape-yield.csv"
excess_cape = pd.read_excel('ie_data.xls', sheet_name='Data', skiprows=7, usecols=[0,16], index_col=0).dropna()
excess_cape.index = pd.to_datetime((excess_cape.index*10000 + 1).astype(int).astype(str), format="%Y%m%d").to_period('M').to_timestamp()
excess_cape = excess_cape.loc[start_date:end_date]

macro_df = pd.concat([macro, igrea, epu, gz[['gz_spread','ebp']], jln, acm, excess_cape], axis=1, sort=True)

# Separetely adding the manually calculated labor productivity and credit spread columns
macro_df["labor_productivity"] = macro_df["IPMANSICS"] / (macro_df["MANEMP"] * macro_df["AWHMAN"])
macro_df["credit_spread"] = macro_df["BAA"] - macro_df["AAA"]

# Set the index frequency to month beginning
macro_df.index = macro_df.index.to_period("M").to_timestamp()









# ==============================================================================
# 2. FETCH CLIMATE DATA FROM NOAA AND ACTUARIES CLIMATE INDEX (ACI)
# ==============================================================================

# PMDI, PHDI, PDSI, ZNDX and the Temperature Anomalies of US. Mean (tavg) & Max (tmax) and Global Land-Ocean & Ocean (nClimGrid)
ncei_base = "https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/national/time-series/110/"
ncei_params = "/1/0/1895-2026/data.csv"

climate_df = pd.DataFrame({
    _ : pd.read_csv(
        f"{ncei_base}{_}{ncei_params}",
        comment="#", index_col='Date',
        na_values=[-99, -99.9, -99.99]
    )['Value'] for _ in ['pmdi', 'phdi', 'pdsi', 'zndx', 'tavg', 'tmax']
})
# Convert the index to datetime
climate_df.index = pd.to_datetime(climate_df.index.astype(str), format="%Y%m").to_period("M").to_timestamp()

# Obtaining the temperature in Celsius
anomaly_df = (climate_df[['tavg', 'tmax']] - 32) * (5/9)

# Defining the baseline years for short and long term anomaly calculations
base_short = anomaly_df.loc['1961' : '1990']
base_long = anomaly_df.loc['1951' : '1980']

# Generate the temperature anomaly for short and long term and rolling z-score only for short term
month_mean_short = base_short.groupby(base_short.index.month).mean()
month_sd_short = base_short.groupby(base_short.index.month).std(ddof=1)

# Map month to month for obtaining the standardized temperature anomaly.
month_mean_short = month_mean_short.reindex(anomaly_df.index.month).set_index(anomaly_df.index)
month_sd_short = month_sd_short.reindex(anomaly_df.index.month).set_index(anomaly_df.index)
temp_anomaly_short = (anomaly_df - month_mean_short)
temp_anomaly_short_std = (anomaly_df - month_mean_short)/month_sd_short

# Repeat the same for long term
month_mean_long = base_long.groupby(base_long.index.month).mean()
month_sd_long = base_long.groupby(base_long.index.month).std(ddof=1)

# Map month to month for obtaining the standardized temperature anomaly.
month_mean_long = month_mean_long.reindex(anomaly_df.index.month).set_index(anomaly_df.index)
month_sd_long = month_sd_long.reindex(anomaly_df.index.month).set_index(anomaly_df.index)
temp_anomaly_long = (anomaly_df - month_mean_long)
temp_anomaly_long_std = (anomaly_df - month_mean_long)/month_sd_long


# Rolling 30 year baseline for short term
shifted = anomaly_df.groupby(anomaly_df.index.month).shift(1)
roll_mu = shifted.groupby(anomaly_df.index.month).transform(lambda s: s.rolling(30, min_periods=30).mean())
roll_sd = shifted.groupby(anomaly_df.index.month).transform(lambda s: s.rolling(30, min_periods=30).std(ddof=1))
rolling_z30 = (anomaly_df - roll_mu)/roll_sd

# Discard the old anomaly df and update it and rename respectively
anomaly_df = pd.concat([temp_anomaly_short, temp_anomaly_short_std, temp_anomaly_long, temp_anomaly_long_std, rolling_z30], axis=1, sort=True)
anomaly_df.columns = [
    'us_tavg_anomaly_short', 'us_tmax_anomaly_short', 'us_tavg_anomaly_short_std', 'us_tmax_anomaly_short_std',
    'us_tavg_anomaly_long', 'us_tmax_anomaly_long', 'us_tavg_anomaly_long_std', 'us_tmax_anomaly_long_std',
    'us_tavg_anomaly_rollingz30', 'us_tmax_anomaly_rollingz30'
]

# The following dataframe combines the US climate data
climate_df = pd.concat([climate_df, anomaly_df], axis=1, sort=True)

# Obtain NOAA GML Monthly Deseasonalized Atmospheric CO2 (Mauna Loa, 1958-2026)
co2 = pd.read_csv("https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv", comment="#", usecols=["year", "month", "deseasonalized"])
co2 = pd.DataFrame(co2["deseasonalized"].values, index=pd.to_datetime(co2[["year", "month"]].assign(day=1)), columns=["co2"])

# Fetch Actuaries Climate Index (ACI) from local Excel file (due to no API access without terms of use agreement)
aci = {_: pd.read_excel('ACI.xlsx', sheet_name=_, engine='calamine') for _ in [
    'Rx5Day Monthly',
    'T90 Monthly',
    'WP90 Monthly',
    'ACI Combined Monthly'
]}
aci = pd.concat(
    [
        pd.DataFrame(
            {_.split()[0] : aci[_].iloc[22,2:].values},
            index=pd.to_datetime({'year': aci[_].iloc[5,2:], 'month': aci[_].iloc[6,2:], 'day': 1})
        ) for _ in aci
    ],
    axis = 1, sort=True
)

# Obtain the NOAA Global climate data
global_land_ocean = pd.read_csv(
    "https://www.ncei.noaa.gov/data/noaa-global-surface-temperature/v6.1/access/timeseries/aravg.mon.land_ocean.90S.90N.v6.1.0.202610.asc",
    sep=r"\s+", header=None, usecols=[0, 1, 2], names=["year", "month", "global_land_ocean_anomaly"]
)
global_land_ocean = pd.DataFrame(
    global_land_ocean["global_land_ocean_anomaly"].values,
    index=pd.to_datetime(global_land_ocean[["year", "month"]].assign(day=1)), columns=["global_land_ocean_anomaly"]
)
global_ocean = pd.read_csv(
    "https://www.ncei.noaa.gov/data/noaa-global-surface-temperature/v6.1/access/timeseries/aravg.mon.ocean.90S.90N.v6.1.0.202610.asc",
    sep=r"\s+", header=None, usecols=[0, 1, 2], names=["year", "month", "global_ocean_anomaly"]
)
global_ocean = pd.DataFrame(
    global_ocean["global_ocean_anomaly"].values,
    index=pd.to_datetime(global_ocean[["year", "month"]].assign(day=1)), columns=["global_ocean_anomaly"]
)

nasa_global_temp_anomaly = pd.read_csv(
    "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv",
    skiprows=1, index_col=0, na_values=['***', '****'], usecols=range(12+1)
).stack().rename('nasa_global_temp_anomaly')
nasa_global_temp_anomaly.index = pd.to_datetime([f"{y}-{m}-01" for y, m in nasa_global_temp_anomaly.index])

climate_df = pd.concat([climate_df, co2, aci, global_land_ocean, global_ocean, nasa_global_temp_anomaly], axis=1, sort=True)
# Set the index frequency to month beginning
climate_df.index = climate_df.index.to_period("M").to_timestamp()

#pd.concat([macro_df, climate_df], axis=1, sort=True).to_csv("macro_climate_data.csv", index=True)
#.to_period("M").to_timestamp()
#df_tavg_anomaly.plot(subplots=True); plt.show()