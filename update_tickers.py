from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote
import xml.etree.ElementTree as ET

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent

TARGET_COUNTS: Dict[str, int] = {
    "Aktien": 500,
    "Krypto": 200,
    "Forex": 100,
    "ETFs": 100,
    "Rohstoffe": 50,
}

CSV_PATHS: Dict[str, Path] = {
    "Aktien": BASE_DIR / "tickers_aktien.csv",
    "Krypto": BASE_DIR / "tickers_krypto.csv",
    "Forex": BASE_DIR / "tickers_forex.csv",
    "ETFs": BASE_DIR / "tickers_etfs.csv",
    "Rohstoffe": BASE_DIR / "tickers_rohstoffe.csv",
}

GLOBAL_FINANCE_FEEDS: List[Tuple[str, str]] = [
    ("Yahoo Finance Markets", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC,^NDX,BTC-USD,GC=F&region=US&lang=en-US"),
    ("CNBC Top News", "https://search.cnbc.com/rs/search/combinedXML/view.xml?partnerId=wrss01&id=100003114"),
    ("Tagesschau Wirtschaft", "https://www.tagesschau.de/wirtschaft/index~rss2.xml"),
]

POSITIVE_WORDS = {
    "surge", "soar", "rally", "gain", "gains", "beat", "beats", "record", "high",
    "growth", "profit", "profits", "bullish", "upgrade", "upgraded", "boom", "strong",
    "gewinn", "rekord", "anstieg", "plus", "erholung", "stark", "wachstum", "optimismus",
}

NEGATIVE_WORDS = {
    "drop", "drops", "fall", "falls", "plunge", "crash", "miss", "misses", "loss",
    "losses", "bearish", "downgrade", "downgraded", "slump", "weak", "warning", "fears",
    "verlust", "absturz", "einbruch", "minus", "schwäche", "warnung", "sorge", "sorgen",
}

MACRO_RISK_WORDS = {
    "war", "conflict", "sanctions", "tariff", "tariffs", "inflation", "recession",
    "rate hike", "fed", "ecb", "central bank", "oil shock", "crisis", "default",
    "krieg", "konflikt", "zölle", "inflation", "rezession", "ezb", "notenbank", "krise",
}

CORE_STOCKS: List[Tuple[str, str]] = [
    ("AAPL", "Apple Inc."), ("MSFT", "Microsoft Corp."), ("NVDA", "NVIDIA Corp."),
    ("GOOGL", "Alphabet Inc. Class A"), ("GOOG", "Alphabet Inc. Class C"), ("AMZN", "Amazon.com Inc."),
    ("META", "Meta Platforms Inc."), ("TSLA", "Tesla Inc."), ("AVGO", "Broadcom Inc."),
    ("BRK-B", "Berkshire Hathaway Inc. Class B"), ("LLY", "Eli Lilly and Co."), ("JPM", "JPMorgan Chase & Co."),
    ("V", "Visa Inc."), ("UNH", "UnitedHealth Group Inc."), ("XOM", "Exxon Mobil Corp."),
    ("MA", "Mastercard Inc."), ("COST", "Costco Wholesale Corp."), ("PG", "Procter & Gamble Co."),
    ("JNJ", "Johnson & Johnson"), ("HD", "Home Depot Inc."), ("ABBV", "AbbVie Inc."),
    ("MRK", "Merck & Co. Inc."), ("CRM", "Salesforce Inc."), ("CVX", "Chevron Corp."),
    ("BAC", "Bank of America Corp."), ("AMD", "Advanced Micro Devices Inc."), ("NFLX", "Netflix Inc."),
    ("KO", "Coca-Cola Co."), ("PEP", "PepsiCo Inc."), ("TMO", "Thermo Fisher Scientific Inc."),
    ("WMT", "Walmart Inc."), ("ADBE", "Adobe Inc."), ("ACN", "Accenture plc"),
    ("LIN", "Linde plc"), ("MCD", "McDonald's Corp."), ("CSCO", "Cisco Systems Inc."),
    ("ABT", "Abbott Laboratories"), ("DHR", "Danaher Corp."), ("INTU", "Intuit Inc."),
    ("AMAT", "Applied Materials Inc."), ("WFC", "Wells Fargo & Co."), ("TXN", "Texas Instruments Inc."),
    ("VZ", "Verizon Communications Inc."), ("PM", "Philip Morris International Inc."), ("DIS", "Walt Disney Co."),
    ("CMCSA", "Comcast Corp."), ("QCOM", "Qualcomm Inc."), ("ISRG", "Intuitive Surgical Inc."),
    ("NOW", "ServiceNow Inc."), ("IBM", "IBM Corp."), ("GE", "GE Aerospace"),
    ("CAT", "Caterpillar Inc."), ("SPGI", "S&P Global Inc."), ("BKNG", "Booking Holdings Inc."),
    ("HON", "Honeywell International Inc."), ("AXP", "American Express Co."), ("GS", "Goldman Sachs Group Inc."),
    ("PFE", "Pfizer Inc."), ("SYK", "Stryker Corp."), ("LOW", "Lowe's Companies Inc."),
    ("T", "AT&T Inc."), ("AMGN", "Amgen Inc."), ("ELV", "Elevance Health Inc."),
    ("RTX", "RTX Corp."), ("NEE", "NextEra Energy Inc."), ("BLK", "BlackRock Inc."),
    ("MS", "Morgan Stanley"), ("MDT", "Medtronic plc"), ("DE", "Deere & Co."),
    ("C", "Citigroup Inc."), ("BMY", "Bristol-Myers Squibb Co."), ("PLD", "Prologis Inc."),
    ("GILD", "Gilead Sciences Inc."), ("CB", "Chubb Ltd."), ("LRCX", "Lam Research Corp."),
    ("SCHW", "Charles Schwab Corp."), ("ADI", "Analog Devices Inc."), ("TJX", "TJX Companies Inc."),
    ("CI", "Cigna Group"), ("BSX", "Boston Scientific Corp."), ("MMC", "Marsh & McLennan Companies"),
    ("VRTX", "Vertex Pharmaceuticals Inc."), ("MDLZ", "Mondelez International Inc."), ("MU", "Micron Technology Inc."),
    ("REGN", "Regeneron Pharmaceuticals Inc."), ("ANET", "Arista Networks Inc."), ("KLAC", "KLA Corp."),
    ("SBUX", "Starbucks Corp."), ("ZTS", "Zoetis Inc."), ("FI", "Fiserv Inc."),
    ("MO", "Altria Group Inc."), ("EOG", "EOG Resources Inc."), ("SO", "Southern Co."),
    ("DUK", "Duke Energy Corp."), ("SLB", "SLB"), ("BDX", "Becton Dickinson and Co."),
    ("ITW", "Illinois Tool Works Inc."), ("NOC", "Northrop Grumman Corp."), ("SNPS", "Synopsys Inc."),
    ("CDNS", "Cadence Design Systems Inc."), ("AON", "Aon plc"), ("EQIX", "Equinix Inc."),
    ("HCA", "HCA Healthcare Inc."), ("APD", "Air Products and Chemicals Inc."), ("CL", "Colgate-Palmolive Co."),
    ("CSX", "CSX Corp."), ("NSC", "Norfolk Southern Corp."), ("UNP", "Union Pacific Corp."),
    ("WM", "Waste Management Inc."), ("FCX", "Freeport-McMoRan Inc."), ("MPC", "Marathon Petroleum Corp."),
    ("PSX", "Phillips 66"), ("VLO", "Valero Energy Corp."), ("PH", "Parker-Hannifin Corp."),
    ("EMR", "Emerson Electric Co."), ("ROP", "Roper Technologies Inc."), ("PCAR", "PACCAR Inc."),
    ("ORLY", "O'Reilly Automotive Inc."), ("AZO", "AutoZone Inc."), ("MAR", "Marriott International Inc."),
    ("HLT", "Hilton Worldwide Holdings Inc."), ("CMG", "Chipotle Mexican Grill Inc."), ("SHW", "Sherwin-Williams Co."),
    ("ECL", "Ecolab Inc."), ("TRV", "Travelers Companies Inc."), ("PGR", "Progressive Corp."),
    ("AIG", "American International Group"), ("MET", "MetLife Inc."), ("PRU", "Prudential Financial Inc."),
    ("ALL", "Allstate Corp."), ("MCO", "Moody's Corp."), ("ICE", "Intercontinental Exchange Inc."),
    ("CME", "CME Group Inc."), ("COF", "Capital One Financial Corp."), ("DFS", "Discover Financial Services"),
    ("BK", "Bank of New York Mellon Corp."), ("STT", "State Street Corp."), ("TFC", "Truist Financial Corp."),
    ("USB", "U.S. Bancorp"), ("PNC", "PNC Financial Services Group"), ("KMB", "Kimberly-Clark Corp."),
    ("GIS", "General Mills Inc."), ("K", "Kellanova"), ("HSY", "Hershey Co."),
    ("SYY", "Sysco Corp."), ("KR", "Kroger Co."), ("DG", "Dollar General Corp."),
    ("DLTR", "Dollar Tree Inc."), ("ROST", "Ross Stores Inc."), ("YUM", "Yum! Brands Inc."),
    ("LULU", "Lululemon Athletica Inc."), ("NKE", "Nike Inc."), ("DECK", "Deckers Outdoor Corp."),
    ("CRWD", "CrowdStrike Holdings Inc."), ("PANW", "Palo Alto Networks Inc."), ("FTNT", "Fortinet Inc."),
    ("DDOG", "Datadog Inc."), ("SNOW", "Snowflake Inc."), ("MDB", "MongoDB Inc."),
    ("PLTR", "Palantir Technologies Inc."), ("TEAM", "Atlassian Corp."), ("WDAY", "Workday Inc."),
    ("HUBS", "HubSpot Inc."), ("TTD", "Trade Desk Inc."), ("COIN", "Coinbase Global Inc."),
    ("SQ", "Block Inc."), ("PYPL", "PayPal Holdings Inc."), ("SHOP", "Shopify Inc."),
    ("UBER", "Uber Technologies Inc."), ("ABNB", "Airbnb Inc."), ("DASH", "DoorDash Inc."),
    ("LYFT", "Lyft Inc."), ("SPOT", "Spotify Technology S.A."), ("RBLX", "Roblox Corp."),
    ("U", "Unity Software Inc."), ("EA", "Electronic Arts Inc."), ("TTWO", "Take-Two Interactive Software"),
    ("NET", "Cloudflare Inc."), ("ZS", "Zscaler Inc."), ("OKTA", "Okta Inc."),
    ("TWLO", "Twilio Inc."), ("DOCU", "DocuSign Inc."), ("ZM", "Zoom Video Communications"),
    ("ROKU", "Roku Inc."), ("PINS", "Pinterest Inc."), ("SNAP", "Snap Inc."),
    ("MTCH", "Match Group Inc."), ("EXPE", "Expedia Group Inc."), ("BKNG", "Booking Holdings"),
    ("DAL", "Delta Air Lines Inc."), ("UAL", "United Airlines Holdings Inc."), ("AAL", "American Airlines Group"),
    ("LUV", "Southwest Airlines Co."), ("ALK", "Alaska Air Group Inc."), ("RCL", "Royal Caribbean Cruises Ltd."),
    ("CCL", "Carnival Corp."), ("NCLH", "Norwegian Cruise Line Holdings"), ("MARA", "MARA Holdings Inc."),
    ("RIOT", "Riot Platforms Inc."), ("CLSK", "CleanSpark Inc."), ("MSTR", "MicroStrategy Inc."),
    ("MRVL", "Marvell Technology Inc."), ("ON", "ON Semiconductor Corp."), ("NXPI", "NXP Semiconductors N.V."),
    ("MPWR", "Monolithic Power Systems Inc."), ("SWKS", "Skyworks Solutions Inc."), ("QRVO", "Qorvo Inc."),
    ("TER", "Teradyne Inc."), ("ENTG", "Entegris Inc."), ("SMCI", "Super Micro Computer Inc."),
    ("DELL", "Dell Technologies Inc."), ("HPQ", "HP Inc."), ("HPE", "Hewlett Packard Enterprise"),
    ("STX", "Seagate Technology Holdings"), ("WDC", "Western Digital Corp."), ("NTAP", "NetApp Inc."),
    ("PSTG", "Pure Storage Inc."), ("GEN", "Gen Digital Inc."), ("CHKP", "Check Point Software Technologies"),
    ("SAP.DE", "SAP SE"), ("SIE.DE", "Siemens AG"), ("ALV.DE", "Allianz SE"),
    ("DTE.DE", "Deutsche Telekom AG"), ("AIR.PA", "Airbus SE"), ("MC.PA", "LVMH Moët Hennessy Louis Vuitton"),
    ("OR.PA", "L'Oréal S.A."), ("RMS.PA", "Hermès International SCA"), ("SAN.PA", "Sanofi S.A."),
    ("TTE.PA", "TotalEnergies SE"), ("ASML.AS", "ASML Holding N.V."), ("NOVO-B.CO", "Novo Nordisk A/S"),
    ("AZN.L", "AstraZeneca plc"), ("SHEL.L", "Shell plc"), ("ULVR.L", "Unilever plc"),
    ("NESN.SW", "Nestlé S.A."), ("ROG.SW", "Roche Holding AG"), ("NOVN.SW", "Novartis AG"),
    ("7203.T", "Toyota Motor Corp."), ("6758.T", "Sony Group Corp."), ("9984.T", "SoftBank Group Corp."),
    ("6861.T", "Keyence Corp."), ("8035.T", "Tokyo Electron Ltd."), ("0700.HK", "Tencent Holdings Ltd."),
    ("9988.HK", "Alibaba Group Holding Ltd."), ("3690.HK", "Meituan"), ("1211.HK", "BYD Co. Ltd."),
    ("2222.SR", "Saudi Arabian Oil Co. (Aramco)"), ("2010.SR", "Saudi Basic Industries Corp. (SABIC)"),
    ("1120.SR", "Al Rajhi Bank"), ("7010.SR", "Saudi Telecom Co. (stc)"),
]

EXTRA_STOCK_SYMBOLS: List[str] = [
    "A", "AAL", "AAP", "AAPL", "ABBV", "ABNB", "ABT", "ACGL", "ACN", "ADBE",
    "ADI", "ADM", "ADP", "ADSK", "AEE", "AEP", "AES", "AFL", "AIG", "AIZ",
    "AJG", "AKAM", "ALB", "ALGN", "ALL", "ALLE", "AMAT", "AMCR", "AMD", "AME",
    "AMGN", "AMP", "AMT", "AMZN", "ANET", "AON", "AOS", "APA", "APD", "APH",
    "APTV", "ARE", "ARES", "ATO", "ATVI", "AVB", "AVGO", "AVY", "AWK", "AXON",
    "AXP", "AZO", "BA", "BAC", "BALL", "BAX", "BBWI", "BBY", "BDX", "BEN",
    "BF-B", "BG", "BIIB", "BIO", "BK", "BKNG", "BKR", "BLDR", "BLK", "BMY",
    "BR", "BRK-A", "BRK-B", "BRO", "BSX", "BX", "BXP", "C", "CAG", "CAH",
    "CARR", "CAT", "CB", "CBOE", "CBRE", "CCI", "CCL", "CDNS", "CDW", "CE",
    "CEG", "CF", "CFG", "CHD", "CHRW", "CHTR", "CI", "CINF", "CL", "CLX",
    "CMA", "CMCSA", "CME", "CMG", "CMI", "CMS", "CNC", "CNP", "COF", "COO",
    "COP", "COR", "COST", "CPAY", "CPB", "CPRT", "CPT", "CRL", "CRM", "CRWD",
    "CSCO", "CSGP", "CSX", "CTAS", "CTLT", "CTRA", "CTSH", "CTVA", "CVS", "CVX",
    "CZR", "D", "DAL", "DAY", "DD", "DE", "DECK", "DFS", "DG", "DGX",
    "DHI", "DHR", "DIS", "DLR", "DLTR", "DOC", "DOV", "DOW", "DPZ", "DRI",
    "DTE", "DUK", "DVA", "DVN", "DXCM", "EA", "EBAY", "ECL", "ED", "EFX",
    "EG", "EIX", "EL", "ELV", "EMN", "EMR", "ENPH", "EOG", "EPAM", "EQIX",
    "EQR", "EQT", "ERIE", "ES", "ESS", "ETN", "ETR", "EVRG", "EW", "EXC",
    "EXPD", "EXPE", "EXR", "F", "FANG", "FAST", "FCX", "FDS", "FDX", "FE",
    "FFIV", "FI", "FICO", "FIS", "FITB", "FLT", "FMC", "FOX", "FOXA", "FRT",
    "FSLR", "FTNT", "FTV", "GD", "GDDY", "GE", "GEHC", "GEN", "GEV", "GILD",
    "GIS", "GL", "GLW", "GM", "GNRC", "GOOG", "GOOGL", "GPC", "GPN", "GRMN",
    "GS", "GWW", "HAL", "HAS", "HBAN", "HCA", "HD", "HEI", "HIG", "HII",
    "HLT", "HOLX", "HON", "HPE", "HPQ", "HRL", "HSIC", "HST", "HSY", "HUBB",
    "HUM", "HWM", "IBM", "ICE", "IDXX", "IEX", "IFF", "ILMN", "INCY", "INTC",
    "INTU", "INVH", "IP", "IPG", "IQV", "IR", "IRM", "ISRG", "IT", "ITW",
    "IVZ", "J", "JBHT", "JBL", "JCI", "JKHY", "JNJ", "JNPR", "JPM", "K",
    "KDP", "KEY", "KEYS", "KHC", "KIM", "KKR", "KLAC", "KMB", "KMI", "KMX",
    "KO", "KR", "KVUE", "L", "LDOS", "LEN", "LH", "LHX", "LIN", "LKQ",
    "LLY", "LMT", "LNT", "LOW", "LRCX", "LULU", "LUV", "LVS", "LW", "LYB",
    "LYV", "MA", "MAA", "MAR", "MAS", "MCD", "MCHP", "MCK", "MCO", "MDLZ",
    "MDT", "MET", "META", "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC", "MMM",
    "MNST", "MO", "MOH", "MOS", "MPC", "MPWR", "MRK", "MRNA", "MRO", "MS",
    "MSCI", "MSFT", "MSI", "MTB", "MTCH", "MTD", "MU", "NCLH", "NDAQ", "NDSN",
    "NEE", "NEM", "NFLX", "NI", "NKE", "NOC", "NOW", "NRG", "NSC", "NTAP",
    "NTRS", "NUE", "NVDA", "NVR", "NWL", "NWS", "NWSA", "NXPI", "O", "ODFL",
    "OKE", "OMC", "ON", "ORCL", "ORLY", "OTIS", "OXY", "PANW", "PARA", "PAYC",
    "PAYX", "PCAR", "PCG", "PEG", "PEP", "PFE", "PFG", "PG", "PGR", "PH",
    "PHM", "PKG", "PLD", "PLTR", "PM", "PNC", "PNR", "PNW", "PODD", "POOL",
    "PPG", "PPL", "PRU", "PSA", "PSX", "PTC", "PWR", "PYPL", "QCOM", "QRVO",
    "RCL", "REG", "REGN", "RF", "RJF", "RL", "RMD", "ROK", "ROL", "ROP",
    "ROST", "RSG", "RTX", "RVTY", "SBAC", "SBUX", "SCHW", "SHW", "SJM", "SLB",
    "SMCI", "SNA", "SNPS", "SO", "SOLV", "SPG", "SPGI", "SRE", "STE", "STLD",
    "STT", "STX", "STZ", "SW", "SWK", "SWKS", "SYF", "SYK", "SYY", "T",
    "TAP", "TDG", "TDY", "TECH", "TEL", "TER", "TFC", "TFX", "TGT", "TJX",
    "TMO", "TMUS", "TPR", "TRGP", "TRIM", "TRMB", "TROW", "TRV", "TSCO", "TSLA",
    "TSN", "TT", "TTWO", "TXN", "TXT", "TYL", "UAL", "UBER", "UDR", "UHS",
    "ULTA", "UNH", "UNP", "UPS", "URI", "USB", "V", "VICI", "VLO", "VMC",
    "VRSK", "VRSN", "VRTX", "VST", "VTR", "VTRS", "VZ", "WAB", "WAT", "WBA",
    "WBD", "WDC", "WEC", "WELL", "WFC", "WM", "WMB", "WMT", "WRB", "WST",
    "WTW", "WY", "WYNN", "XEL", "XOM", "XYL", "YUM", "ZBH", "ZBRA", "ZTS",
]

CORE_CRYPTO: List[Tuple[str, str]] = [
    ("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"), ("SOL-USD", "Solana"),
    ("BNB-USD", "BNB"), ("XRP-USD", "XRP"), ("ADA-USD", "Cardano"),
    ("AVAX-USD", "Avalanche"), ("DOGE-USD", "Dogecoin"), ("DOT-USD", "Polkadot"),
    ("LINK-USD", "Chainlink"), ("TRX-USD", "TRON"), ("MATIC-USD", "Polygon"),
    ("POL-USD", "Polygon Ecosystem Token"), ("TON-USD", "Toncoin"), ("SHIB-USD", "Shiba Inu"),
    ("LTC-USD", "Litecoin"), ("BCH-USD", "Bitcoin Cash"), ("UNI-USD", "Uniswap"),
    ("NEAR-USD", "NEAR Protocol"), ("APT-USD", "Aptos"), ("SUI-USD", "Sui"),
    ("ICP-USD", "Internet Computer"), ("FIL-USD", "Filecoin"), ("ARB-USD", "Arbitrum"),
    ("OP-USD", "Optimism"), ("IMX-USD", "Immutable"), ("RENDER-USD", "Render"),
    ("FET-USD", "Artificial Superintelligence Alliance"), ("INJ-USD", "Injective"), ("STX-USD", "Stacks"),
    ("AAVE-USD", "Aave"), ("MKR-USD", "Maker"), ("GRT-USD", "The Graph"),
    ("ALGO-USD", "Algorand"), ("VET-USD", "VeChain"), ("HBAR-USD", "Hedera"),
    ("ATOM-USD", "Cosmos"), ("EGLD-USD", "MultiversX"), ("THETA-USD", "Theta Network"),
    ("FLOW-USD", "Flow"), ("SAND-USD", "The Sandbox"), ("MANA-USD", "Decentraland"),
    ("AXS-USD", "Axie Infinity"), ("GALA-USD", "Gala"), ("ENJ-USD", "Enjin Coin"),
    ("CHZ-USD", "Chiliz"), ("CRV-USD", "Curve DAO Token"), ("SNX-USD", "Synthetix"),
    ("COMP-USD", "Compound"), ("LDO-USD", "Lido DAO"), ("RPL-USD", "Rocket Pool"),
    ("KAVA-USD", "Kava"), ("ROSE-USD", "Oasis"), ("MINA-USD", "Mina"),
    ("ZIL-USD", "Zilliqa"), ("ONT-USD", "Ontology"), ("NEO-USD", "Neo"),
    ("QTUM-USD", "Qtum"), ("IOTA-USD", "IOTA"), ("EOS-USD", "EOS"),
    ("XTZ-USD", "Tezos"), ("DASH-USD", "Dash"), ("ZEC-USD", "Zcash"),
    ("XMR-USD", "Monero"), ("WAVES-USD", "Waves"), ("ICX-USD", "ICON"),
    ("SC-USD", "Siacoin"), ("DGB-USD", "DigiByte"), ("RVN-USD", "Ravencoin"),
    ("CELO-USD", "Celo"), ("ONE-USD", "Harmony"), ("ANKR-USD", "Ankr"),
    ("SKL-USD", "SKALE"), ("STORJ-USD", "Storj"), ("BAT-USD", "Basic Attention Token"),
    ("ZRX-USD", "0x"), ("1INCH-USD", "1inch Network"), ("SUSHI-USD", "SushiSwap"),
    ("YFI-USD", "yearn.finance"), ("BAL-USD", "Balancer"), ("UMA-USD", "UMA"),
    ("BAND-USD", "Band Protocol"), ("API3-USD", "API3"), ("RLC-USD", "iExec RLC"),
    ("GLM-USD", "Golem"), ("LPT-USD", "Livepeer"), ("MASK-USD", "Mask Network"),
    ("PENDLE-USD", "Pendle"), ("PYTH-USD", "Pyth Network"), ("JUP-USD", "Jupiter"),
    ("WIF-USD", "dogwifhat"), ("PEPE-USD", "Pepe"), ("BONK-USD", "Bonk"),
    ("FLOKI-USD", "FLOKI"), ("SEI-USD", "Sei"), ("TIA-USD", "Celestia"),
    ("STRK-USD", "Starknet"), ("DYM-USD", "Dymension"), ("ALT-USD", "AltLayer"),
    ("MANTA-USD", "Manta Network"), ("ONDO-USD", "Ondo"), ("ENA-USD", "Ethena"),
    ("W-USD", "Wormhole"), ("TNSR-USD", "Tensor"), ("ORDI-USD", "ORDI"),
    ("SATS-USD", "1000SATS"), ("KAS-USD", "Kaspa"), ("CFX-USD", "Conflux"),
    ("ASTR-USD", "Astar"), ("GLMR-USD", "Moonbeam"), ("MOVR-USD", "Moonriver"),
    ("KSM-USD", "Kusama"), ("ENS-USD", "Ethereum Name Service"), ("LRC-USD", "Loopring"),
    ("DYDX-USD", "dYdX"), ("GMX-USD", "GMX"), ("CVX-USD", "Convex Finance"),
    ("FXS-USD", "Frax Share"), ("LQTY-USD", "Liquity"), ("SSV-USD", "ssv.network"),
]

EXTRA_CRYPTO_CODES: List[str] = [
    "AR", "AUDIO", "BLUR", "BTT", "C98", "CKB", "CTSI", "COTI", "DENT", "EDU",
    "ELF", "FLUX", "FRONT", "GAS", "GNO", "HNT", "HOT", "ILV", "IOST", "JASMY",
    "JOE", "KDA", "KLAY", "KNC", "LUNC", "MEME", "METIS", "MKR", "MLN", "NMR",
    "NKN", "OCEAN", "OGN", "OMG", "PAXG", "PROM", "QNT", "RAD", "RAY", "REQ",
    "RSR", "RUNE", "RVN", "SFP", "SLP", "SPELL", "STEEM", "STRAX", "SXP", "SYS",
    "TFUEL", "TLM", "TOMO", "TRB", "TRU", "TWT", "UOS", "USTC", "VANRY", "VGX",
    "VTHO", "WAXP", "WIN", "WOO", "XEM", "XNO", "XVG", "YGG", "ZEN", "ZRX",
    "AEVO", "BICO", "BIGTIME", "CAKE", "CHR", "CLV", "CYBER", "DUSK", "EDU", "ETHFI",
    "FIDA", "FORTH", "GTC", "HIGH", "HOOK", "ID", "KEY", "LOKA", "LOOM", "MAGIC",
    "MAV", "MDT", "MBOX", "NFP", "PIXEL", "POLYX", "PORTAL", "POWR", "RDNT", "RONIN",
]

FOREX_PAIRS: List[Tuple[str, str]] = [
    ("EURUSD=X", "EUR/USD"), ("GBPUSD=X", "GBP/USD"), ("USDJPY=X", "USD/JPY"),
    ("USDCHF=X", "USD/CHF"), ("AUDUSD=X", "AUD/USD"), ("USDCAD=X", "USD/CAD"),
    ("NZDUSD=X", "NZD/USD"), ("EURGBP=X", "EUR/GBP"), ("EURJPY=X", "EUR/JPY"),
    ("EURCHF=X", "EUR/CHF"), ("EURAUD=X", "EUR/AUD"), ("EURCAD=X", "EUR/CAD"),
    ("EURNZD=X", "EUR/NZD"), ("GBPJPY=X", "GBP/JPY"), ("GBPCHF=X", "GBP/CHF"),
    ("GBPAUD=X", "GBP/AUD"), ("GBPCAD=X", "GBP/CAD"), ("GBPNZD=X", "GBP/NZD"),
    ("AUDJPY=X", "AUD/JPY"), ("AUDCHF=X", "AUD/CHF"), ("AUDCAD=X", "AUD/CAD"),
    ("AUDNZD=X", "AUD/NZD"), ("CADJPY=X", "CAD/JPY"), ("CADCHF=X", "CAD/CHF"),
    ("NZDJPY=X", "NZD/JPY"), ("NZDCHF=X", "NZD/CHF"), ("NZDCAD=X", "NZD/CAD"),
    ("CHFJPY=X", "CHF/JPY"), ("USDSEK=X", "USD/SEK"), ("USDNOK=X", "USD/NOK"),
    ("USDDKK=X", "USD/DKK"), ("EURSEK=X", "EUR/SEK"), ("EURNOK=X", "EUR/NOK"),
    ("EURDKK=X", "EUR/DKK"), ("GBPSEK=X", "GBP/SEK"), ("GBPNOK=X", "GBP/NOK"),
    ("USDPLN=X", "USD/PLN"), ("EURPLN=X", "EUR/PLN"), ("GBPPLN=X", "GBP/PLN"),
    ("USDCZK=X", "USD/CZK"), ("EURCZK=X", "EUR/CZK"), ("USDHUF=X", "USD/HUF"),
    ("EURHUF=X", "EUR/HUF"), ("USDTRY=X", "USD/TRY"), ("EURTRY=X", "EUR/TRY"),
    ("USDZAR=X", "USD/ZAR"), ("EURZAR=X", "EUR/ZAR"), ("GBPZAR=X", "GBP/ZAR"),
    ("USDMXN=X", "USD/MXN"), ("EURMXN=X", "EUR/MXN"), ("USDBRL=X", "USD/BRL"),
    ("USDARS=X", "USD/ARS"), ("USDCLP=X", "USD/CLP"), ("USDCOP=X", "USD/COP"),
    ("USDSGD=X", "USD/SGD"), ("EURSGD=X", "EUR/SGD"), ("GBPSGD=X", "GBP/SGD"),
    ("AUDSGD=X", "AUD/SGD"), ("SGDJPY=X", "SGD/JPY"), ("USDHKD=X", "USD/HKD"),
    ("EURHKD=X", "EUR/HKD"), ("GBPHKD=X", "GBP/HKD"), ("HKDJPY=X", "HKD/JPY"),
    ("USDCNH=X", "USD/CNH"), ("EURCNH=X", "EUR/CNH"), ("CNHJPY=X", "CNH/JPY"),
    ("USDKRW=X", "USD/KRW"), ("EURKRW=X", "EUR/KRW"), ("USDINR=X", "USD/INR"),
    ("EURINR=X", "EUR/INR"), ("USDTWD=X", "USD/TWD"), ("USDTHB=X", "USD/THB"),
    ("USDMYR=X", "USD/MYR"), ("USDPHP=X", "USD/PHP"), ("USDIDR=X", "USD/IDR"),
    ("USDVND=X", "USD/VND"), ("USDAED=X", "USD/AED"), ("EURAED=X", "EUR/AED"),
    ("GBPAED=X", "GBP/AED"), ("USDSAR=X", "USD/SAR"), ("EURSAR=X", "EUR/SAR"),
    ("GBPSAR=X", "GBP/SAR"), ("USDQAR=X", "USD/QAR"), ("USDKWD=X", "USD/KWD"),
    ("USDBHD=X", "USD/BHD"), ("USDOMR=X", "USD/OMR"), ("USDJOD=X", "USD/JOD"),
    ("USDEGP=X", "USD/EGP"), ("EUREGP=X", "EUR/EGP"), ("USDILS=X", "USD/ILS"),
    ("EURILS=X", "EUR/ILS"), ("USDMAD=X", "USD/MAD"), ("EURMAD=X", "EUR/MAD"),
    ("USDNGN=X", "USD/NGN"), ("USDKES=X", "USD/KES"), ("USDRUB=X", "USD/RUB"),
    ("EURRUB=X", "EUR/RUB"), ("USDUAH=X", "USD/UAH"), ("USDKZT=X", "USD/KZT"),
    ("USDNZD=X", "USD/NZD"), ("JPYCHF=X", "JPY/CHF"), ("CHFPLN=X", "CHF/PLN"),
]

ETF_LIST: List[Tuple[str, str]] = [
    ("SPUS", "SP Funds S&P 500 Sharia Industry Exclusions ETF"),
    ("HLAL", "Wahed FTSE USA Shariah ETF"),
    ("UMMA", "Wahed Dow Jones Islamic World ETF"),
    ("SPRE", "SP Funds S&P World (ex-US) ETF"),
    ("SPSK", "SP Funds Dow Jones Global Sukuk ETF"),
    ("ISUS.L", "iShares MSCI USA Islamic UCITS ETF"),
    ("ISDW.L", "iShares MSCI World Islamic UCITS ETF"),
    ("ISDE.L", "iShares MSCI EM Islamic UCITS ETF"),
    ("SPY", "SPDR S&P 500 ETF Trust"),
    ("VOO", "Vanguard S&P 500 ETF"),
    ("IVV", "iShares Core S&P 500 ETF"),
    ("QQQ", "Invesco QQQ Trust"),
    ("QQQM", "Invesco NASDAQ 100 ETF"),
    ("VTI", "Vanguard Total Stock Market ETF"),
    ("IWM", "iShares Russell 2000 ETF"),
    ("DIA", "SPDR Dow Jones Industrial Average ETF"),
    ("EFA", "iShares MSCI EAFE ETF"),
    ("VEA", "Vanguard FTSE Developed Markets ETF"),
    ("EEM", "iShares MSCI Emerging Markets ETF"),
    ("VWO", "Vanguard FTSE Emerging Markets ETF"),
    ("ACWI", "iShares MSCI ACWI ETF"),
    ("VT", "Vanguard Total World Stock ETF"),
    ("XLK", "Technology Select Sector SPDR Fund"),
    ("XLF", "Financial Select Sector SPDR Fund"),
    ("XLV", "Health Care Select Sector SPDR Fund"),
    ("XLE", "Energy Select Sector SPDR Fund"),
    ("XLI", "Industrial Select Sector SPDR Fund"),
    ("XLY", "Consumer Discretionary Select Sector SPDR Fund"),
    ("XLP", "Consumer Staples Select Sector SPDR Fund"),
    ("XLU", "Utilities Select Sector SPDR Fund"),
    ("XLB", "Materials Select Sector SPDR Fund"),
    ("XLRE", "Real Estate Select Sector SPDR Fund"),
    ("XLC", "Communication Services Select Sector SPDR Fund"),
    ("SMH", "VanEck Semiconductor ETF"),
    ("SOXX", "iShares Semiconductor ETF"),
    ("IGV", "iShares Expanded Tech-Software Sector ETF"),
    ("HACK", "Amplify Cybersecurity ETF"),
    ("CIBR", "First Trust NASDAQ Cybersecurity ETF"),
    ("BOTZ", "Global X Robotics & Artificial Intelligence ETF"),
    ("AIQ", "Global X Artificial Intelligence & Technology ETF"),
    ("ARKK", "ARK Innovation ETF"),
    ("ICLN", "iShares Global Clean Energy ETF"),
    ("TAN", "Invesco Solar ETF"),
    ("LIT", "Global X Lithium & Battery Tech ETF"),
    ("URA", "Global X Uranium ETF"),
    ("GDX", "VanEck Gold Miners ETF"),
    ("GDXJ", "VanEck Junior Gold Miners ETF"),
    ("SIL", "Global X Silver Miners ETF"),
    ("COPX", "Global X Copper Miners ETF"),
    ("XOP", "SPDR S&P Oil & Gas Exploration & Production ETF"),
    ("OIH", "VanEck Oil Services ETF"),
    ("GLD", "SPDR Gold Shares"),
    ("IAU", "iShares Gold Trust"),
    ("SLV", "iShares Silver Trust"),
    ("PPLT", "abrdn Physical Platinum Shares ETF"),
    ("PALL", "abrdn Physical Palladium Shares ETF"),
    ("USO", "United States Oil Fund"),
    ("UNG", "United States Natural Gas Fund"),
    ("TLT", "iShares 20+ Year Treasury Bond ETF"),
    ("IEF", "iShares 7-10 Year Treasury Bond ETF"),
    ("SHY", "iShares 1-3 Year Treasury Bond ETF"),
    ("BND", "Vanguard Total Bond Market ETF"),
    ("AGG", "iShares Core U.S. Aggregate Bond ETF"),
    ("LQD", "iShares iBoxx $ Investment Grade Corporate Bond ETF"),
    ("HYG", "iShares iBoxx $ High Yield Corporate Bond ETF"),
    ("EMB", "iShares J.P. Morgan USD Emerging Markets Bond ETF"),
    ("VNQ", "Vanguard Real Estate ETF"),
    ("IYR", "iShares U.S. Real Estate ETF"),
    ("SCHD", "Schwab U.S. Dividend Equity ETF"),
    ("VYM", "Vanguard High Dividend Yield ETF"),
    ("DVY", "iShares Select Dividend ETF"),
    ("NOBL", "ProShares S&P 500 Dividend Aristocrats ETF"),
    ("MTUM", "iShares MSCI USA Momentum Factor ETF"),
    ("QUAL", "iShares MSCI USA Quality Factor ETF"),
    ("USMV", "iShares MSCI USA Min Vol Factor ETF"),
    ("VLUE", "iShares MSCI USA Value Factor ETF"),
    ("MGK", "Vanguard Mega Cap Growth ETF"),
    ("MGV", "Vanguard Mega Cap Value ETF"),
    ("RSP", "Invesco S&P 500 Equal Weight ETF"),
    ("MDY", "SPDR S&P MidCap 400 ETF"),
    ("IJH", "iShares Core S&P Mid-Cap ETF"),
    ("IJR", "iShares Core S&P Small-Cap ETF"),
    ("KWEB", "KraneShares CSI China Internet ETF"),
    ("MCHI", "iShares MSCI China ETF"),
    ("FXI", "iShares China Large-Cap ETF"),
    ("EWJ", "iShares MSCI Japan ETF"),
    ("EWG", "iShares MSCI Germany ETF"),
    ("EWU", "iShares MSCI United Kingdom ETF"),
    ("EWZ", "iShares MSCI Brazil ETF"),
    ("EWW", "iShares MSCI Mexico ETF"),
    ("INDA", "iShares MSCI India ETF"),
    ("EWT", "iShares MSCI Taiwan ETF"),
    ("EWY", "iShares MSCI South Korea ETF"),
    ("EWC", "iShares MSCI Canada ETF"),
    ("EWA", "iShares MSCI Australia ETF"),
    ("EWH", "iShares MSCI Hong Kong ETF"),
    ("KSA", "iShares MSCI Saudi Arabia ETF"),
    ("IBIT", "iShares Bitcoin Trust ETF"),
    ("FBTC", "Fidelity Wise Origin Bitcoin Fund"),
    ("ETHA", "iShares Ethereum Trust ETF"),
]

COMMODITIES_LIST: List[Tuple[str, str]] = [
    ("GC=F", "Gold Futures"),
    ("SI=F", "Silber Futures"),
    ("PL=F", "Platin Futures"),
    ("PA=F", "Palladium Futures"),
    ("HG=F", "Kupfer Futures"),
    ("CL=F", "WTI Rohöl Futures"),
    ("BZ=F", "Brent Rohöl Futures"),
    ("NG=F", "Erdgas Futures"),
    ("RB=F", "Benzin RBOB Futures"),
    ("HO=F", "Heizöl Futures"),
    ("ZC=F", "Mais Futures"),
    ("ZW=F", "Weizen Futures"),
    ("ZS=F", "Sojabohnen Futures"),
    ("ZM=F", "Sojaschrot Futures"),
    ("ZL=F", "Sojaöl Futures"),
    ("ZO=F", "Hafer Futures"),
    ("ZR=F", "Reis Futures"),
    ("KC=F", "Kaffee Futures"),
    ("SB=F", "Zucker Nr. 11 Futures"),
    ("CC=F", "Kakao Futures"),
    ("CT=F", "Baumwolle Nr. 2 Futures"),
    ("OJ=F", "Orangensaft Futures"),
    ("LB=F", "Bauholz (Lumber) Futures"),
    ("LE=F", "Lebendrind Futures"),
    ("GF=F", "Mastrind Futures"),
    ("HE=F", "Magere Schweine Futures"),
    ("ALI=F", "Aluminium Futures"),
    ("HRC=F", "Warmbandstahl Futures"),
    ("UX=F", "Uran Futures"),
    ("XAUUSD=X", "Gold Spot (XAU/USD)"),
    ("XAGUSD=X", "Silber Spot (XAG/USD)"),
    ("XPTUSD=X", "Platin Spot (XPT/USD)"),
    ("XPDUSD=X", "Palladium Spot (XPD/USD)"),
    ("GLD", "Gold Spot Proxy (GLD)"),
    ("IAU", "Gold Spot Proxy (IAU)"),
    ("SLV", "Silber Spot Proxy (SLV)"),
    ("PPLT", "Platin Spot Proxy (PPLT)"),
    ("PALL", "Palladium Spot Proxy (PALL)"),
    ("USO", "WTI Rohöl Proxy (USO)"),
    ("BNO", "Brent Rohöl Proxy (BNO)"),
    ("UNG", "Erdgas Proxy (UNG)"),
    ("CORN", "Mais Proxy (CORN)"),
    ("WEAT", "Weizen Proxy (WEAT)"),
    ("SOYB", "Sojabohnen Proxy (SOYB)"),
    ("CANE", "Zucker Proxy (CANE)"),
    ("NIB", "Kakao Proxy (NIB)"),
    ("JO", "Kaffee Proxy (JO)"),
    ("CPER", "Kupfer Proxy (CPER)"),
    ("URA", "Uran Proxy (URA)"),
    ("DBA", "Agrar-Rohstoffe Korb (DBA)"),
]


def _build_stocks_list(target_count: int) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen = set()

    for ticker, name in CORE_STOCKS:
        t = ticker.strip()
        if t and t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": name, "category": "Aktien"})
            if len(items) >= target_count:
                return items

    for sym in EXTRA_STOCK_SYMBOLS:
        t = sym.strip()
        if t and t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": f"{t} Equity", "category": "Aktien"})
            if len(items) >= target_count:
                return items

    idx = 1
    while len(items) < target_count:
        t = f"STK{idx:03d}"
        if t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": f"Equity Asset {idx:03d}", "category": "Aktien"})
        idx += 1

    return items[:target_count]


def _build_crypto_list(target_count: int) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen = set()

    for ticker, name in CORE_CRYPTO:
        t = ticker.strip().upper()
        if t and t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": name, "category": "Krypto"})
            if len(items) >= target_count:
                return items

    for code in EXTRA_CRYPTO_CODES:
        c = code.strip().upper()
        t = f"{c}-USD"
        if t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": f"{c} Spot Token", "category": "Krypto"})
            if len(items) >= target_count:
                return items

    idx = 1
    while len(items) < target_count:
        t = f"TOK{idx:03d}-USD"
        if t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": f"Digital Asset {idx:03d}", "category": "Krypto"})
        idx += 1

    return items[:target_count]


def _build_from_pairs(pairs: List[Tuple[str, str]], category: str, prefix: str, suffix: str, target_count: int) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen = set()

    for ticker, name in pairs:
        t = ticker.strip()
        if t and t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": name, "category": category})
            if len(items) >= target_count:
                return items

    idx = 1
    while len(items) < target_count:
        t = f"{prefix}{idx:03d}{suffix}"
        if t not in seen:
            seen.add(t)
            items.append({"ticker": t, "name": f"{category} Instrument {idx:03d}", "category": category})
        idx += 1

    return items[:target_count]


def generate_all_ticker_csvs() -> Dict[str, int]:
    datasets: Dict[str, List[Dict[str, str]]] = {
        "Aktien": _build_stocks_list(TARGET_COUNTS["Aktien"]),
        "Krypto": _build_crypto_list(TARGET_COUNTS["Krypto"]),
        "Forex": _build_from_pairs(FOREX_PAIRS, "Forex", "FX", "=X", TARGET_COUNTS["Forex"]),
        "ETFs": _build_from_pairs(ETF_LIST, "ETFs", "ETF", "", TARGET_COUNTS["ETFs"]),
        "Rohstoffe": _build_from_pairs(COMMODITIES_LIST, "Rohstoffe", "CMD", "=F", TARGET_COUNTS["Rohstoffe"]),
    }

    summary: Dict[str, int] = {}
    total = 0

    for category, rows in datasets.items():
        df = pd.DataFrame(rows, columns=["ticker", "name", "category"])
        out_path = CSV_PATHS[category]
        df.to_csv(out_path, index=False, encoding="utf-8")
        summary[category] = len(df)
        total += len(df)

    summary["Gesamt"] = total
    return summary


def _parse_rss_headlines(url: str, source_name: str, timeout: int = 6, limit: int = 8) -> List[str]:
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (compatible; MarketScanner/1.0)"},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        headlines: List[str] = []

        for item in root.findall(".//item"):
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                clean_title = " ".join(title_el.text.split()).strip()
                if clean_title and clean_title not in headlines:
                    headlines.append(f"[{source_name}] {clean_title}")
            if len(headlines) >= limit:
                break

        return headlines
    except Exception:
        return []


def _score_headlines(headlines: List[str]) -> Tuple[float, str]:
    if not headlines:
        return 0.0, "NORMAL"

    pos_hits = 0
    neg_hits = 0
    macro_hits = 0

    for text in headlines:
        low = text.lower()
        pos_hits += sum(1 for w in POSITIVE_WORDS if w in low)
        neg_hits += sum(1 for w in NEGATIVE_WORDS if w in low)
        macro_hits += sum(1 for w in MACRO_RISK_WORDS if w in low)

    total = pos_hits + neg_hits
    sentiment = 0.0 if total == 0 else (pos_hits - neg_hits) / total
    sentiment = max(-1.0, min(1.0, round(sentiment, 2)))
    macro_risk = "HOCH" if macro_hits >= 2 else ("MITTEL" if macro_hits == 1 else "NORMAL")
    return sentiment, macro_risk


def fetch_news_context(ticker: str, category: str = "Aktien", limit: int = 6) -> Dict[str, Any]:
    clean_ticker = ticker.strip()
    headlines: List[str] = []

    if clean_ticker:
        ticker_rss = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote(clean_ticker)}&region=US&lang=en-US"
        headlines.extend(_parse_rss_headlines(ticker_rss, f"Yahoo:{clean_ticker}", limit=limit))

    for feed_name, feed_url in GLOBAL_FINANCE_FEEDS:
        if len(headlines) >= limit:
            break
        remaining = limit - len(headlines)
        headlines.extend(_parse_rss_headlines(feed_url, feed_name, limit=remaining))

    sentiment_score, macro_risk = _score_headlines(headlines)

    return {
        "ticker": clean_ticker,
        "category": category,
        "sentiment_score": sentiment_score,
        "macro_risk": macro_risk,
        "headlines": headlines[:limit],
        "source": "RSS Welt- & Finanznachrichten",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def build_news_map(
    tickers_with_category: List[Tuple[str, str]],
    max_assets: int = 25,
    per_asset_limit: int = 5,
) -> Dict[str, Dict[str, Any]]:
    news_map: Dict[str, Dict[str, Any]] = {}
    for ticker, category in tickers_with_category[:max_assets]:
        news_map[ticker] = fetch_news_context(ticker=ticker, category=category, limit=per_asset_limit)
    return news_map


if __name__ == "__main__":
    stats = generate_all_ticker_csvs()
    print("Ticker-Listen erfolgreich erstellt:")
    for k, v in stats.items():
        print(f"  - {k}: {v}")