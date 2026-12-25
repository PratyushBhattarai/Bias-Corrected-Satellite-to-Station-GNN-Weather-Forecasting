import os
import shutil
import zipfile
from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()
HANDOVER = ROOT / "_claude_handover"
PACKAGE = HANDOVER / "package"
ZIP_PATH = HANDOVER / "MLAI_PROJECT_CLAUDE_HANDOVER.zip"

# Only rebuild our generated package, never the original project.
if PACKAGE.exists():
    shutil.rmtree(PACKAGE)

PACKAGE.mkdir(parents=True)

SKIP_DIRS = {
    ".git", "__pycache__", ".ipynb_checkpoints",
    ".venv", "venv", "env", "site-packages",
    ".pytest_cache", ".mypy_cache"
}

SKIP_FILES = {
    "inspect_merged.py",
    "inspect_full_dataset.py"
}

EXCLUDED = []
INCLUDED = []

LARGE_FILE = Path(
    "data/raw/supervisor/additional/merged_df.csv"
)

print("Copying project files...")

for current, dirs, files in os.walk(ROOT):
    current_path = Path(current)
    relative_dir = current_path.relative_to(ROOT)

    dirs[:] = [
        d for d in dirs
        if d not in SKIP_DIRS and d != "_claude_handover"
    ]

    for filename in files:
        source = current_path / filename
        relative = source.relative_to(ROOT)

        if relative == LARGE_FILE:
            EXCLUDED.append(
                f"{relative} ({source.stat().st_size / 1024**3:.2f} GB)"
            )
            continue

        if filename in SKIP_FILES:
            EXCLUDED.append(str(relative))
            continue

        if filename.endswith((".pyc", ".pyo", ".log")):
            EXCLUDED.append(str(relative))
            continue

        destination = PACKAGE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source, destination)
        INCLUDED.append(str(relative))

# Include the previously generated samples and inspection reports.
sample_source = HANDOVER / "data_samples"
if sample_source.exists():
    shutil.copytree(
        sample_source,
        PACKAGE / "data_samples",
        dirs_exist_ok=True
    )

# Write a detailed handover guide.
documentation = """# MLAI PROJECT - CLAUDE HANDOVER

## Purpose
This package contains the project files needed to inspect,
understand, and continue development of the Python/ML project.

## Main dataset information

Original dataset:
data/raw/supervisor/additional/merged_df.csv

Original file size: approximately 2.57 GB
Total rows: 21,506,175
Columns: 22
Unique locations: 1,350

The original large CSV is intentionally excluded from this ZIP.
It remains untouched on the user's computer.

## Dataset columns

- Date
- Location
- Latitude
- Longitude
- T2M
- T2MWET
- TS
- T2M_RANGE
- T2M_MAX
- T2M_MIN
- QV2M
- RH2M
- PRECTOTCORR
- PS
- WS10M
- WS10M_MAX
- WS10M_MIN
- WS10M_RANGE
- WS50M
- WS50M_MAX
- WS50M_MIN
- WS50M_RANGE

## Included dataset documentation

See:
- data_samples/merged_df_representative_500.csv
- data_samples/merged_df_schema.txt
- data_samples/merged_df_full_report.txt

The 500-row sample is representative, but is not a
replacement for the complete original dataset.

## Important instructions for Claude

1. Inspect README.md first.
2. Inspect requirements.txt and identify dependencies.
3. Explore every notebook and source-code directory.
4. Explain the project architecture and execution workflow.
5. Identify data preprocessing, feature engineering,
   training, validation and testing procedures.
6. Inspect model files and explain their architecture.
7. Identify dependencies between datasets and scripts.
8. Do not assume that a model or experiment works
   without verifying its implementation.
9. Do not invent missing project details.
10. Clearly identify anything that requires the original
    merged_df.csv to reproduce.

## Excluded files

The original large CSV and temporary/cache files are
not included. All other project files are copied unless
listed in the generated manifest.

## Important

Do not overwrite or modify the original project files.
"""

(PACKAGE / "CLAUDE_HANDOVER.md").write_text(
    documentation, encoding="utf-8"
)

# Create a manifest of all included files.
manifest = PACKAGE / "FILE_MANIFEST.txt"

with manifest.open("w", encoding="utf-8") as f:
    f.write("PROJECT FILE MANIFEST\n")
    f.write("=====================\n\n")

    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and path != manifest:
            size = path.stat().st_size
            f.write(f"{path.relative_to(PACKAGE)} | {size:,} bytes\n")

    f.write("\nEXCLUDED FILES\n")
    f.write("==============\n")
    for item in EXCLUDED:
        f.write(item + "\n")

# Compress the package.
print("\nCreating ZIP. This may take some time...")

if ZIP_PATH.exists():
    ZIP_PATH.unlink()

with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as archive:
    for path in PACKAGE.rglob("*"):
        if path.is_file():
            archive.write(
                path,
                path.relative_to(PACKAGE)
            )

original_size = sum(
    p.stat().st_size for p in PACKAGE.rglob("*") if p.is_file()
)

zip_size = ZIP_PATH.stat().st_size

print("\n================================")
print("CLAUDE HANDOVER CREATED!")
print("================================")
print("Files included:", len(INCLUDED))
print("Uncompressed package: %.2f MB" % (original_size / 1024**2))
print("Compressed ZIP: %.2f MB" % (zip_size / 1024**2))
print("ZIP location:", ZIP_PATH)
print("Original project untouched.")
print("================================")
