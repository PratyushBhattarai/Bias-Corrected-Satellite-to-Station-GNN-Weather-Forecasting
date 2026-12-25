import csv
import os
import random
from collections import Counter

source = r"data\raw\supervisor\additional\merged_df.csv"
output = r"_claude_handover\data_samples"
os.makedirs(output, exist_ok=True)

rng = random.Random(42)
sample = []
missing = Counter()
total = 0
locations = set()
first_date = None
last_date = None

with open(source, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    columns = reader.fieldnames

    for row in reader:
        total += 1

        if total <= 500:
            sample.append(row)
        else:
            j = rng.randrange(total)
            if j < 500:
                sample[j] = row

        for col in columns:
            if not (row.get(col) or "").strip():
                missing[col] += 1

        if row.get("Location"):
            locations.add(row["Location"].strip())

        date = row.get("Date")
        if date:
            if first_date is None:
                first_date = date
            last_date = date

sample_path = os.path.join(output, "merged_df_representative_500.csv")
schema_path = os.path.join(output, "merged_df_full_report.txt")

with open(sample_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(sample)

with open(schema_path, "w", encoding="utf-8") as f:
    f.write("FULL DATASET REPORT\n")
    f.write("==================\n")
    f.write(f"Rows: {total:,}\n")
    f.write(f"Columns: {len(columns)}\n")
    f.write(f"Size: {os.path.getsize(source)/1024**3:.2f} GB\n")
    f.write(f"Locations: {len(locations)}\n")
    f.write(f"First encountered date: {first_date}\n")
    f.write(f"Last encountered date: {last_date}\n\n")
    f.write("MISSING VALUES:\n")
    for col in columns:
        f.write(f"{col}: {missing[col]:,}\n")
    f.write("\nCOLUMNS:\n")
    for col in columns:
        f.write(col + "\n")

print("FULL SCAN COMPLETE")
print("Total rows:", f"{total:,}")
print("Total columns:", len(columns))
print("Unique locations:", len(locations))
print("Sample:", sample_path)
print("Report:", schema_path)
