import csv
import os

source = r"data\raw\supervisor\additional\merged_df.csv"
output_dir = r"_claude_handover\data_samples"

os.makedirs(output_dir, exist_ok=True)

sample_path = os.path.join(output_dir, "merged_df_sample_200.csv")
schema_path = os.path.join(output_dir, "merged_df_schema.txt")

with open(source, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    columns = reader.fieldnames

    rows = []
    for i, row in enumerate(reader):
        if i >= 200:
            break
        rows.append(row)

with open(sample_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

with open(schema_path, "w", encoding="utf-8") as f:
    f.write("DATASET: merged_df.csv\n")
    f.write(f"Original size: {os.path.getsize(source)/1024**3:.2f} GB\n")
    f.write(f"Total columns: {len(columns)}\n")
    f.write(f"Sample rows: {len(rows)}\n\n")
    f.write("COLUMNS:\n")
    for col in columns:
        f.write(f"\n{col}\n")
        for row in rows[:5]:
            f.write(f"  Example: {str(row[col])[:150]}\n")

print("Inspection complete!")
print("Total columns:", len(columns))
print("Column names:")
for col in columns:
    print("-", col)
print("Sample created:", sample_path)
print("Schema created:", schema_path)
