# Turn the SDC and Bloomberg exports into data/deals.csv: cash deals, labels, splits, and features.
# Author(s): Daniel
# Last Revised: 2026-11-13


from difflib import SequenceMatcher
from pathlib import Path
import re
import pandas as pd
import numpy as np

RAW = Path("data/raw/SDC Platinum")

# raw data from sdc platinum split by year -> find all files
# column names are on excel row 3 (header = 2, index start at 0)
# drop blank rows from the excel export
files = sorted(RAW.glob("*.xlsx"))
df = pd.concat([pd.read_excel(f, header=2) for f in files], ignore_index=True)
df = df.dropna(subset=["SDC Deal No"])
assert df["SDC Deal No"].duplicated().sum() == 0, "Duplicate deal IDs"

# take columns that should be numeric
NUM = [
    "Percentage of Cash",
    "Initial Offer Price (USD)",
    "Target Share Price 4 Weeks Prior to Announcement (USD)",
    "Target Stock Price 1 Day After Announcement (USD)",
    "Deal Value (USD Millions)",
]
# text that can't be read as a number becomes NaN instead of crashing the script
df[NUM] = df[NUM].apply(pd.to_numeric, errors="coerce")

# run the check to make sure the data is clean
# run: .venv\Scripts\python.exe build_table.py
# expected output: 10 files, 2567 rows, 0 duplicate deal numbers
print(len(files), "files,", len(df), "rows,", df["SDC Deal No"].duplicated().sum(), "duplicate deal numbers")


# clean raw data

# Each print is the row count after that filter, so a bad cut shows up as the wrong number.
# isolate on 100% cash deals
# expected output: 10 files, 1153 rows, 0 duplicate deal numbers
df = df[df["Percentage of Cash"] == 100]
print(len(files), "files,", len(df), "rows,", df["SDC Deal No"].duplicated().sum(), "duplicate deal numbers")

# keep only deals where outcome is known
# expected output: 10 files, 1142 rows, 0 duplicate deal numbers
df = df[df["Deal Status"].isin(["Completed", "Withdrawn"])]
print(len(files), "files,", len(df), "rows,", df["SDC Deal No"].duplicated().sum(), "duplicate deal numbers")


# Drop penny stocks. ~(price < 1) keeps a missing price, because NaN < 1 is False.
# A filter of price >= 1 would throw those rows out. Exactly $1 stays in.
# expected output: 10 files, 1100 rows, 0 duplicate deal numbers
df = df[~(df["Target Share Price 4 Weeks Prior to Announcement (USD)"] < 1)]
print(len(files), "files,", len(df), "rows,", df["SDC Deal No"].duplicated().sum(), "duplicate deal numbers")

# label column where completed = 1 and withdrawn = 0
df["completion"] = (df["Deal Status"] == "Completed").astype(int)


# split column from announcement year

year = df["Date Announced"].dt.year
assert df.groupby(year)["completion"].min().eq(0).all(), "Every year must have a failure"
df["split"] = "train"                                  # 2015-2019; the next two lines overwrite val and test
df.loc[year.between(2020, 2021), "split"] = "val"      # 2020-2021 -> validation
df.loc[year.between(2022, 2024), "split"] = "test"     # 2022-2024 -> test

# print split distribution
print(df["split"].value_counts())
# print split distribution for withdrawn deals
print(df[df["completion"] == 0]["split"].value_counts())


# Market implied probability (MIP)

offer = df["Initial Offer Price (USD)"]
prior_4_weeks = df["Target Share Price 4 Weeks Prior to Announcement (USD)"]
after_1_day = df["Target Stock Price 1 Day After Announcement (USD)"]

# Share of the gap (pre-deal price to the offer) that the day-after price has closed.
# The denominator gets tiny when the offer is only a few cents above the 4-week price, which is why
# mip_valid below requires the gap to be more than 2% of the offer.
df["mip"] = (after_1_day - prior_4_weeks) / (offer - prior_4_weeks)

# Gap between offer and 4-week prior price must exceed 2% of the offer.
# Mark rows with missing day-1 prices as invalid.
df["mip_valid"] = (offer - prior_4_weeks > 0.02 * offer) & (df["mip"].notna())
# remove invalid MIP values
df.loc[~df["mip_valid"], "mip"] = float("nan")

# print number of valid MIP values
# Expected output: 978
print(df["mip_valid"].sum())

# Clip valid MIP to [0, 1] for Brier, retaining extreme deals and the original mip.
# Above-offer prices can reflect rival bids, so clipping is not probability calibration.
df["mip_prob"] = df["mip"].clip(0, 1)
for split in ["train", "val"]:
    split_mip = df.loc[df["split"].eq(split) & df["mip_valid"], "mip"]
    print(f"{split} valid MIP: above 1 = {(split_mip > 1).sum()}, below 0 = {(split_mip < 0).sum()}")

train_rate = df.loc[df["split"].eq("train"), "completion"].mean()
val = df.loc[df["split"].eq("val")]
print(f"Train completion rate: {train_rate:.4f}; base-rate Brier on all {len(val)} val deals: {((train_rate - val['completion']) ** 2).mean():.4f}")
# Compare both baselines only on valid-MIP val rows; exclude missing MIP from both.
val_mip = val.loc[val["mip_valid"]]
base_brier = ((train_rate - val_mip["completion"]) ** 2).mean()
mip_brier = ((val_mip["mip_prob"] - val_mip["completion"]) ** 2).mean()
assert 0 <= mip_brier <= 1
print(f"Validation Brier ({len(val_mip)} valid-MIP deals): base rate = {base_brier:.4f}, clipped MIP = {mip_brier:.4f}; lower is better")


# Feature flags

# label hostilities (and unsolicited) at announcement
# SDC "Deal Attitude" is the final attitude: a bid that starts unsolicited and is later agreed shows as Friendly,
# which leaks the outcome. Bloomberg "Nature of Bid" keeps the history ("Unsolicited to Friendly"),
# so take its first part where the deal matches, and fall back to SDC otherwise.
bb = pd.read_excel("data/raw/Bloomberg/Bloomberg Export.xlsx")
bb["cusip6"] = bb["Target cusip"].astype(str).str.upper().str[:6]
bb["initial_attitude"] = bb["Nature of Bid"].str.split(" to ").str[0]

# strip punctuation and legal suffixes so "Merck & Co Inc" and "Merck Sharp & Dohme LLC" can be compared
NAME_SUFFIX = r"\b(inc|corp|corporation|co|company|llc|lp|ltd|plc|holdings?|group|the|sa|nv|ag|se|limited|partners|i|ii|iii|acquisition|merger|sub)\b"
def clean_name(name):
    name = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    return re.sub(r"\s+", " ", re.sub(NAME_SUFFIX, "", name)).strip()

# candidate matches: same target 6-digit CUSIP, announced within 30 days
deals = df.reset_index()[["index", "Target 6-digit CUSIP", "Date Announced", "Acquiror Full Name"]]
# Excel stores some CUSIPs as numbers and drops a leading zero. zfill puts it back
# so the merge hits Bloomberg's 6-character ids.
deals["cusip6"] = deals["Target 6-digit CUSIP"].astype(str).str.upper().str.zfill(6)
cand = deals.merge(bb[["cusip6", "Announce Date", "Acquirer Name", "initial_attitude"]], on="cusip6")
cand = cand[(cand["Announce Date"] - cand["Date Announced"]).dt.days.abs() <= 30].copy()

# a target can have several bidders in the window (Twitter, Geeknet), so the acquirer has to match too:
# similar names, or the same first word ("Blackstone Real Estate Advisors" vs "Blackstone Inc")
sdc_acq = cand["Acquiror Full Name"].map(clean_name)
bb_acq = cand["Acquirer Name"].map(clean_name)
cand["name_sim"] = [SequenceMatcher(None, a, b).ratio() for a, b in zip(sdc_acq, bb_acq)]
cand["same_first_word"] = [a.split()[:1] == b.split()[:1] and a != "" for a, b in zip(sdc_acq, bb_acq)]
cand = cand[(cand["name_sim"] >= 0.5) | cand["same_first_word"]]
cand = cand.sort_values("name_sim", ascending=False).drop_duplicates("index").set_index("index")

# Expect 606 deals matched to Bloomberg
print(len(cand), "deals matched to Bloomberg")
df["initial_attitude"] = cand["initial_attitude"].reindex(df.index).fillna(df["Deal Attitude"])

# Expect 22 deals where the attitude at announcement differs from SDC's final attitude
sdc_hostile = df["Deal Attitude"].isin(["Hostile", "Unsolicited"])
df["hostile"] = df["initial_attitude"].isin(["Hostile", "Unsolicited"]).astype(int)
print((df["hostile"] != sdc_hostile.astype(int)).sum(), "attitudes corrected,", df["hostile"].sum(), "hostile/unsolicited at announcement")

# The SDC column name really does end with a space. Trimming it silently matches nothing.
# Expect 195 tender offers
df["tender"] = (df["Tender Offer Flag "] == True).astype(int)
print(df["tender"].sum())

# go-shop clause allows the target a time window to actively look for a better offer
# Expect 129 go-shop deals
df["go_shop"] = (df["Go Shop Flag"] == True).astype(int)
print(df["go_shop"].sum())

# label private equity acquisitions
# Expect 419 financial buyer deals
df["financial_buyer"] = ((df["Acquiror Firm Type"] == "FINANCIAL BUYER")).astype(int)
print(df["financial_buyer"].sum())

# label foreign acquirer acquisitions
# Expect 211 foreign acquirer deals
df["foreign_acquirer"] = (~(df["Acquiror Nation"] == "United States")).astype(int)
print(df["foreign_acquirer"].sum())

# Share the acquirer already owns. A blank is treated as no stake.
df["toehold"] = df["Percentage of Shares Held at Announcement"].fillna(0) / 100
print(df["toehold"].sum())

# "Not recorded" is a separate flag from a filled-in 0. Filling first would make the missing flag useless.
# These four fee columns stay in the CSV for the leakage check only. The main models drop them (see common.py).
# Expect 402 missing target termination fees
df["target_fee_missing"] = df["Target Termination Fee (USD Millions)"].isna().astype(int)
print(df["target_fee_missing"].sum())

# label target termination fee as a percentage of the deal value
# Expect median termination fee percentage 0.029583589227764093
df["target_fee_pct"] = df["Target Termination Fee (USD Millions)"].fillna(0) / df["Deal Value (USD Millions)"]
print(df["target_fee_pct"].median())

# label missing acquiror termination fees
# Expect 722 missing acquiror termination fees
df["acquiror_fee_missing"] = df["Acquiror Termination Fee (USD Millions)"].isna().astype(int)
print(df["acquiror_fee_missing"].sum())

# label acquiror termination fee as a percentage of the deal value
# Expect median termination fee percentage 0.0
df["acquiror_fee_pct"] = df["Acquiror Termination Fee (USD Millions)"].fillna(0) / df["Deal Value (USD Millions)"]
print(df["acquiror_fee_pct"].median())

# premium = offer / price 4 weeks before - 1.
# Clip to the training 1st and 99th percentile so one odd ratio doesn't set the scale,
# and so validation and test don't choose the bounds. Clip leaves real NaNs as NaN.
df["premium"] = df["Initial Offer Price (USD)"] / df["Target Share Price 4 Weeks Prior to Announcement (USD)"] - 1
train_premium = df.loc[df["split"] == "train", "premium"]
low, high = train_premium.quantile(0.01), train_premium.quantile(0.99)
df["premium"] = df["premium"].clip(lower=low, upper=high)

# Flag the NaNs before the fill below. After the fill, premium_missing would be all zeros.
# Expect 66 missing premiums
df["premium_missing"] = df["premium"].isna().astype(int)
print(df["premium_missing"].sum())
# Training median only. A median over the whole file would use validation and test.
df["premium"] = df["premium"].fillna(train_premium.median())

# Log of deal value in $ millions. The +1 keeps a zero-value deal from becoming -inf.
df["log_deal_value"] = np.log(df["Deal Value (USD Millions)"] + 1)

# Exact primary SIC match. Two banks with different 4-digit codes are not the same industry here.
# Expect 266 same industry takeovers
df["same_industry"] = (df["Target Primary SIC"] == df["Acquiror Primary SIC"]).astype(int)
print(df["same_industry"].sum())


# SIC flags
sic = pd.read_csv("data/sic1987_all.csv")
sic = sic.loc[sic["Level"] == 4].copy()   # 4 digit industry codes
assert len(sic) == 1005

# code as an int, title lowercased and stripped, for the name lookup below
sic["code_int"] = sic["code"].astype(int)
sic["title_clean"] = sic["title"].str.lower().str.strip()
target_sic_clean = df["Target Primary SIC"].str.lower().str.strip()

# two duplicate titles have alternative codes, both outside the regulated ranges
sic_lookup = dict(zip(sic["title_clean"], sic["code_int"]))
target_sic = target_sic_clean.map(sic_lookup)
print(f"Exact SIC matches: {target_sic_clean[target_sic.notna()].nunique()} names, {target_sic.notna().sum()} deals")

# Hand-mapped regulated-looking names; some turned out to fall outside the ranges.
sic_overrides = {
    "Accidental and health insurance": 6321,
    "Communications services, nec": 4899,
    "Health and allied services, nec": 8099,
    "Specialty outpatient facilities, nec": 8093,
    "State banks, member fed reserve": 6022,
    "Search, detection, and navigation equipment": 3812,
    "Cogeneration, alternative energy sources": 4911,
    "Aircraft parts, equipment": 3728,
    "Functions related to depository banking, nec": 6099,
    "Radio & TV broadcasting & communications equipment": 3663,
    "Telephone & telegraph apparatus": 3661,
    "Medical, dental, and hospital equipment & supplies": 5047,
    "Orthopedic, prosthetic, and surgical supplies": 3842,
    "X-Ray apparatus & tubes & other irradiation equip.": 3844,
    "Water, sewer, pipeline & utility line construction": 1623,
}
assert set(sic_overrides.values()).issubset(set(sic["code_int"]))
target_sic = target_sic.fillna(df["Target Primary SIC"].map(sic_overrides))
assert target_sic[df["Target Primary SIC"].isin(sic_overrides)].notna().all()

# SIC ranges where a regulator can block a cash deal.
# banks: commercial and savings banks, plus bank holding companies (6712).
# insurance: carriers through agents (6310-6411). utilities: electric, gas, water (49xx).
# telecom_media: phone, radio, TV, cable (48xx). pharma_health: drug makers (2834-2836) and health services (80xx).
# defense: missiles (376x) and search/navigation (3812). airlines: scheduled air transport (4512).
df["banks"] = (target_sic.between(6020, 6036) | (target_sic == 6712)).astype(int)
df["insurance"] = target_sic.between(6310, 6411).astype(int)
df["utilities"] = target_sic.between(4900, 4991).astype(int)
df["telecom_media"] = target_sic.between(4800, 4899).astype(int)
df["pharma_health"] = (target_sic.between(2834, 2836) | target_sic.between(8000, 8099)).astype(int)
df["defense"] = (target_sic.between(3760, 3769) | (target_sic == 3812)).astype(int)
df["airlines"] = (target_sic == 4512).astype(int)
SECTOR_FLAGS = ["banks", "insurance", "utilities", "telecom_media", "pharma_health", "defense", "airlines"]
print("Regulated-sector totals:")
print(df[SECTOR_FLAGS].sum())






# Kept out of deals.csv: status and dates, the rival-bid columns, the final price change, and the synopsis.
# The synopsis can name the result. bidding_war.py reads the rival-bid flag from the raw SDC files on its own.

# print(list(df.columns))

KEEP = [
    'SDC Deal No',
    'Date Announced',
    'Target Full Name',
    'Target 6-digit CUSIP',
    'Target PermID',
    'Target Primary Ticker Symbol',
    'Acquiror Full Name',
    'Acquiror PermID',
    'Acquiror Nation',
    'Acquiror Public Status',
    'Form of the Deal',
    'Percentage of Shares Acquiror is Seeking to Own after Transaction',
    'Percentage of Shares Acquiror is Seeking to Purchase in Transaction',
    'Percentage of Shares Held at Announcement',
    'Consideration Structure',
    'Percentage of Cash',
    'Initial Offer Price (USD)',
    'Target Share Price 4 Weeks Prior to Announcement (USD)',
    'Target Stock Price 1 Day After Announcement (USD)',
    'Deal Value (USD Millions)',
    'Target Primary SIC',
    'Acquiror Primary SIC',
    'Deal Attitude',
    'initial_attitude',
    'Sources of Funds',
    'Tender Offer Flag ',
    'Target Termination Fee (USD Millions)',
    'Acquiror Termination Fee (USD Millions)',
    'Acquiror Firm Type',
    'Go Shop Flag',
    'Rumored Deal Flag',
    'completion',
    'split',
    'mip',
    'mip_valid',
    'mip_prob',
    'hostile',
    'tender',
    'go_shop',
    'financial_buyer',
    'foreign_acquirer',
    'toehold',
    'target_fee_missing',
    'target_fee_pct',
    'acquiror_fee_missing',
    'acquiror_fee_pct',
    'premium',
    'premium_missing',
    'log_deal_value',
    'same_industry',

    ] + SECTOR_FLAGS

BANNED = [
    'Deal Status',
    'Date Effective',
    'Date Withdrawn',
    'Competing Offer Flag',
    'Competing Offer Acquiror Name',
    'Competing Offer SDC Deal Number',
    'Competing Offer Target Name',
    'Date Deal is Expected to be Effective',
    'Percentage Change Final Offer Price to Initial Offer Price',
    'Deal Synopsis'
]

# Fail if a banned column is also on the keep list, before it can be written to deals.csv.
leaked = set(BANNED) & set(KEEP)
assert not leaked, f"Leakage columns in output: {leaked}"


# save to CSV
Path("data").mkdir(exist_ok=True)
df = df[KEEP].copy()
# Everything from "hostile" down is a model input. Columns above it are ids and raw fields for matching.
# A text column appended after hostile would fail the finite check below.
FEATURES = KEEP[KEEP.index("hostile"):]
assert df[FEATURES].notna().all().all(), "Missing feature values"
assert np.isfinite(df[FEATURES].to_numpy(dtype=float)).all(), "Nonfinite feature values"
df.to_csv("data/deals.csv", index=False)
