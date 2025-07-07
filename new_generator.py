import pandas as pd
import random
from datetime import datetime, timedelta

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

# Updated to use proper binary values
accused_arrested_options = [0, 1]  # 0 for No, 1 for Yes
accused_arrested_string_options = ['No', 'Yes']

weighted_districts = random.choices(bihar_districts, k=100, weights=[2 if d in ["Patna", "Muzaffarpur", "Gaya", "Bhagalpur"] else 1 for d in bihar_districts])

def generate_case_number(prefix, idx): return f"{prefix}{str(idx+1).zfill(3)}"
def random_age(): return random.randint(18, 70)
def crime_counts(max_count): return random.randint(0, max_count)
def seasonal_variation(month, base): return base + random.randint(10, 30) if month in ['November', 'December','January', 'February'] else base
def random_date(year): return datetime(year, random.randint(1, 12), random.randint(1, 28)).strftime('%d-%m-%Y')

def generate_murder_data(prefix, num, contract_killing=False):
    reasons = ["Personal Enmity", "Property Dispute", "Revenge", "Dowry", "Political", "Robbery"]
    modus = ["Stabbing", "Shooting", "Beating", "Poisoning"]
    weapons = ["Knife", "Gun", "Rod", "Poison", "Axe"]
    
    data = []
    for i in range(num):
        year = random.choice(years)
        month = random.choice(months)
        row = {
            "Case Number": generate_case_number(prefix, i),
            "District": random.choice(weighted_districts),
            "Year": year,
            "Month": month,
            "Date": random_date(year),
            "Reason for Murder": random.choice(reasons),
            "Modus Operandi": random.choice(modus),
            "Weapon Used": random.choice(weapons),
            "Male Deceased": crime_counts(3),
            "Female Deceased": crime_counts(3),
            "Transgender Deceased": crime_counts(1),
            "Accused Arrested": random.choice(accused_arrested_options)
        }
        if contract_killing:
            row["Contract Value"] = f"₹{random.randint(50000, 500000)}"
        data.append(row)
    return pd.DataFrame(data)

def generate_homicide_attempt_data(prefix, num):
    weapons = ["Knife", "Gun", "Rod", "Poison", "Axe"]
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": (year := random.choice(years)),
        "Month": random.choice(months),
        "Date": random_date(year),
        "Weapon Used": random.choice(weapons),
        "Male Deceased": crime_counts(2),
        "Female Deceased": crime_counts(2),
        "Transgender Deceased": crime_counts(1),
        "Accused Arrested": random.choice(accused_arrested_options)
    } for i in range(num)])

def generate_property_crime_data(prefix, num, crime_type):
    scenes = ["Home", "Market", "Street", "Highway", "Bank", "Office"]
    modus = ["Break-in", "Force", "Deception", "Threat"]
    classifications = {
        "Robbery": ["Dispute", "Illegal Acquisition", "Damage"],
        "Loot": ["Highway Robbery", "Bank Loot", "Home Invasion"],
        "Extortion": ["Money Demand", "Threat", "Blackmail"],
        "Housebreaking": ["Daytime", "Nighttime"],
        "Snatching": ["Mobile", "Chain", "Purse"],
        "Normal Theft": ["Petty", "Grand", "Organized"],
        "Vehicle Theft": ["Two-wheeler", "Four-wheeler", "Commercial"]
    }
    
    data = []
    for i in range(num):
        year = random.choice(years)
        month = random.choice(months)
        exposure = seasonal_variation(month, random.randint(5000, 50000))
        row = {
            "Case Number": generate_case_number(prefix, i),
            "District": random.choice(weighted_districts),
            "Year": year,
            "Month": month,
            "Date": random_date(year),
            "Scene of Incident": random.choice(scenes),
            "Modus Operandi": random.choice(modus),
            "Exposure": f"₹{exposure}",
            "Recovery": f"₹{int(exposure * random.uniform(0.1, 0.8))}",
            "Accused Arrested": random.choice(accused_arrested_options)
        }
        
        if crime_type in ["Robbery", "Loot"]:
            row[f"Classification of {crime_type}"] = random.choice(classifications[crime_type])
        elif crime_type == "Normal Theft":
            row["Type of Theft"] = random.choice(classifications["Normal Theft"])
        elif crime_type == "Vehicle Theft":
            row["Type of Vehicle Lost"] = random.choice(classifications["Vehicle Theft"])
            row["Recovered Vehicle Value"] = f"₹{int(exposure * random.uniform(0.1, 0.8))}"
        
        data.append(row)
    return pd.DataFrame(data)

def generate_stolen_property_data(prefix, num):
    props = ["Jewellery", "Electronics", "Vehicles", "Documents", "Cash"]
    return pd.DataFrame([{
        "Case Number": generate_case_number(prefix, i),
        "District": random.choice(weighted_districts),
        "Year": (year := random.choice(years)),
        "Month": random.choice(months),
        "Date": random_date(year),
        "Type of Property": random.choice(props),
        "Value of Lost Property": f"₹{random.randint(10000, 100000)}",
        "Recovered Property Value": f"₹{random.randint(1000, 80000)}",
        "Accused Arrested": random.choice(accused_arrested_options)
    } for i in range(num)])

crime_data = {
    "Murder": generate_murder_data("M", 580),
    "Contract Killing": generate_murder_data("CK", 860, contract_killing=True),
    "Mob Lynching": generate_murder_data("ML", 650),
    "Culpable Homicide": generate_homicide_attempt_data("CH", 870),
    "Attempt to Murder": generate_homicide_attempt_data("AM", 990),
    "Robbery": generate_property_crime_data("P", 875, "Robbery"),
    "Loot": generate_property_crime_data("L", 760, "Loot"),
    "Extortion": generate_property_crime_data("E", 850, "Extortion"),
    "Housebreaking": generate_property_crime_data("HB", 865, "Housebreaking"),
    "Snatching": generate_property_crime_data("SN", 555, "Snatching"),
    "Normal Theft": generate_property_crime_data("NT", 380, "Normal Theft"),
    "Vehicle Theft": generate_property_crime_data("VT", 370, "Vehicle Theft"),
    "Stolen Property": generate_stolen_property_data("SP", 860)
}

with pd.ExcelWriter("2_latest_bihar_crime_data.xlsx", engine='xlsxwriter') as writer:
    for name, df in crime_data.items():
        # Reorder columns to put required fields first
        cols = df.columns.tolist()
        required_first = ['District', 'Year', 'Month', 'Date', 'Accused Arrested']
        for field in required_first:
            if field in cols:
                cols.remove(field)
                cols.insert(0, field)
        df = df[cols]
        df.to_excel(writer, sheet_name=name, index=False)

print("Excel file '2_latest_bihar_crime_data.xlsx' created successfully with all required fields.")