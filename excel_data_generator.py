import pandas as pd
import random
from datetime import datetime

# List of Bihar districts
bihar_districts = [
    "Patna", "Gaya", "Bhagalpur", "Muzaffarpur", "Purnia", "Darbhanga", "Siwan",
    "Begusarai", "Saran", "Nalanda", "Aurangabad", "Bhojpur", "Rohtas", "Jehanabad",
    "Arwal", "Buxar", "Vaishali", "Samastipur", "Sitamarhi", "Madhubani", "Supaul",
    "Saharsa", "Madhepura", "Araria", "Kishanganj", "Katihar", "Khagaria", "Munger",
    "Lakhisarai", "Sheikhpura", "Jamui", "Navada", "Gopalganj", "West Champaran",
    "East Champaran", "Sheohar", "Kaimur", "Banka"
]

years = [2023, 2024, 2025]
months = [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December'
 ]

yes_no = [0,1,2,3,4,5,6,7,8,9,10]  # 0 for No, 1 for Yes

weighted_districts = random.choices(bihar_districts, k=100, weights=[2 if d in ["Patna", "Muzaffarpur", "Gaya", "Bhagalpur"] else 1 for d in bihar_districts])

def generate_case_number(prefix, idx): return f"{prefix}{str(idx+1).zfill(3)}"
def random_age(): return random.randint(18, 70)
def crime_counts(max_count): return random.randint(0, max_count)
def seasonal_variation(month, base): return base + random.randint(10, 30) if month in ['November', 'December','January', 'February'] else base

def generate_murder_data(prefix, num):
    reasons = ["Personal Enmity", "Property Dispute", "Revenge", "Dowry", "Political", "Robbery"]
    modus = ["Stabbing", "Shooting", "Beating", "Poisoning"]
    weapons = ["Knife", "Gun", "Rod", "Poison", "Axe"]
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": random.choice(years),
        "Month": random.choice(months),
        "Reason for Murder": random.choice(reasons),
        "Modus Operandi": random.choice(modus),
        "Weapon Used": random.choice(weapons),
        "Male Deceased": crime_counts(3),
        "Female Deceased": crime_counts(3),
        "Transgender Deceased": crime_counts(1),
        "Average Victim Age": random_age(),
        "Accused Arrested": random.choice(yes_no)
    } for i in range(num)])

def generate_homicide_attempt_data(prefix, num):
    weapons = ["Knife", "Gun", "Rod", "Poison", "Axe"]
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": random.choice(years),
        "Month": random.choice(months),
        "Weapon Used": random.choice(weapons),
        "Male Deceased": crime_counts(2),
        "Female Deceased": crime_counts(2),
        "Transgender Deceased": crime_counts(1),
        "Average Victim Age": random_age(),
        "Accused Arrested": random.choice(yes_no)
    } for i in range(num)])

def generate_property_crime_data(prefix, num, type_):
    scenes = ["Home", "Market", "Street", "Highway", "Bank", "Office"]
    modus = ["Break-in", "Force", "Deception", "Threat"]
    types = {
        "Property": ["Dispute", "Illegal Acquisition", "Damage"],
        "Loot": ["Highway Robbery", "Bank Loot", "Home Invasion"],
        "Extortion": ["Money Demand", "Threat", "Blackmail"],
        "Housebreaking": ["Daytime", "Nighttime"],
        "Snatching": ["Mobile", "Chain", "Purse"]
    }
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": random.choice(years),
        "Month": (m := random.choice(months)),
        "Scene of Incident": random.choice(scenes),
        "Modus Operandi": random.choice(modus),
        "Classification": random.choice(types[type_]),
        "Lost/Looted Item": random.choice(["Cash", "Jewellery", "Electronics", "Documents"]),
        "Exposure (₹ value)": (ex := seasonal_variation(m, random.randint(5000, 50000))),
        "Recovery (₹ value)": int(ex * random.uniform(0.1, 0.8)),
        "Accused Arrested": random.choice(yes_no)
    } for i in range(num)])

def generate_theft_data(prefix, num, vehicle=False):
    scenes = ["Home", "Street", "Parking Lot", "Market", "Highway"]
    modus = ["Unattended Theft", "Forced Entry", "Duplicate Key"]
    items = ["Mobile", "Jewellery", "Electronics"] if not vehicle else ["Bike", "Car", "Scooter", "Auto-rickshaw"]
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": random.choice(years),
        "Month": (m := random.choice(months)),
        "Scene of Incident": random.choice(scenes),
        "Modus Operandi": random.choice(modus),
        "Type of Theft/Vehicle": random.choice(items),
        "Exposure": (ex := seasonal_variation(m, random.randint(3000, 70000))),
        "Recovery": int(ex * random.uniform(0.1, 0.8)),
        "Accused Arrested": random.choice(yes_no)
    } for i in range(num)])

def generate_stolen_property_data(prefix, num):
    props = ["Jewellery", "Electronics", "Vehicles", "Documents", "Cash"]
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": random.choice(years),
        "Month": random.choice(months),
        "Type of Property": random.choice(props),
        "Number of Cases": random.randint(1, 5),
        "Value of Lost Property": (vl := random.randint(10000, 100000)),
        "Recovered Property Value": int(vl * random.uniform(0.1, 0.8)),
        "Accused Arrested": random.choice(yes_no)
    } for i in range(num)])

crime_data = {
    "Murder": generate_murder_data("M", 580),
    "Contract Killing": generate_murder_data("CK", 860),
    "Mob Lynching": generate_murder_data("ML", 650),
    "Culpable Homicide": generate_homicide_attempt_data("CH", 870),
    "Attempt to Murder": generate_homicide_attempt_data("AM", 990),
    "Property": generate_property_crime_data("P", 875, "Property"),
    "Loot": generate_property_crime_data("L", 760, "Loot"),
    "Extortion": generate_property_crime_data("E", 850, "Extortion"),
    "Housebreaking": generate_property_crime_data("HB", 865, "Housebreaking"),
    "Snatching": generate_property_crime_data("SN", 555, "Snatching"),
    "Normal Theft": generate_theft_data("NT", 380),
    "Vehicle Theft": generate_theft_data("VT", 370, vehicle=True),
    "Stolen Property": generate_stolen_property_data("SP", 860)
}

with pd.ExcelWriter("2_bihar_crime_data.xlsx", engine='xlsxwriter') as writer:
    for name, df in crime_data.items():
        df.to_excel(writer, sheet_name=name, index=False)

print("Excel file 'latest_bihar_crime_data.xlsx' created successfully.")
