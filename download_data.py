"""
download_data.py — Download all 4 nflverse data sources as local parquet files.

Sources:
  1. play-by-play (pbp) — the plays themselves
  2. injuries — weekly injury designations
  3. participation — who was on the field per play
  4. snap counts — actual snap percentages per game

Usage:
  python download_data.py

Output:
  data/pbp_{year}.parquet         (one per season)
  data/injuries_{year}.parquet    (one per season)
  data/participation_{year}.parquet (one per season)
  data/snap_counts_{year}.parquet (one per season)
  data/rosters_{year}.parquet     (one per season — for ID-to-name mapping)
"""
import os
import gc
import psutil
import urllib.request
import importlib

# --- CONFIGURATION ---
SEASONS = list(range(2019, 2024))
DATA_DIR = "data"

# nflverse GitHub release URLs (fallback if nflreadpy doesn't have a loader)
NFLVERSE_URLS = {
    "pbp": "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet",
    "injuries": "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.parquet",
    "participation": "https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{year}.parquet",
    "snap_counts": "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{year}.parquet",
    "rosters": "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{year}.parquet",
}


def check_memory():
    """Print current memory usage."""
    mem = psutil.virtual_memory()
    print(f"  Memory: {mem.percent}% used ({mem.available / (1024**3):.1f} GB free)")
    if mem.percent > 90:
        print("  WARNING: Memory critically high. Stopping.")
        return False
    return True


def download_from_url(url, filepath):
    """Download a file from a URL to a local path."""
    print(f"  Downloading from {url}...")
    try:
        urllib.request.urlretrieve(url, filepath)
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"  Saved: {filepath} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def download_with_nflreadpy(loader_func, year, filepath):
    """Try to download using an nflreadpy loader function."""
    try:
        print(f"  Loading via nflreadpy...", end=" ", flush=True)
        data = loader_func([year])
        df = data.to_pandas()
        df.to_parquet(filepath)
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"OK — {len(df):,} rows, {len(df.columns)} cols ({size_mb:.1f} MB)")
        del data, df
        gc.collect()
        return True
    except Exception as e:
        print(f"Failed: {e}")
        return False


def download_source(source_name, year, nflreadpy_func=None):
    """Download a single data source for a single year.
    Tries nflreadpy first, falls back to direct URL download."""
    filepath = os.path.join(DATA_DIR, f"{source_name}_{year}.parquet")

    # Skip if already downloaded
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"  Already exists: {filepath} ({size_mb:.1f} MB) — skipping")
        return True

    # Try nflreadpy first
    if nflreadpy_func is not None:
        if download_with_nflreadpy(nflreadpy_func, year, filepath):
            return True

    # Fall back to direct URL download
    if source_name in NFLVERSE_URLS:
        url = NFLVERSE_URLS[source_name].format(year=year)
        return download_from_url(url, filepath)

    print(f"  No download method available for {source_name}")
    return False


def main():
    # Memory check
    mem = psutil.virtual_memory()
    print(f"System Memory: {mem.percent}% used ({mem.available / (1024**3):.1f} GB free)")
    if mem.percent > 85:
        print("WARNING: Memory usage above 85%. Close other apps first.")
        print("Continuing anyway — downloads are streamed to disk.\n")

    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)

    # Try to import nflreadpy
    nfl = None
    try:
        import nflreadpy as _nfl
        nfl = _nfl
        print("nflreadpy available — will use for downloads where possible.\n")
    except ImportError:
        print("nflreadpy not installed — will download parquet files directly.\n")

    # Map source names to nflreadpy loader functions (if available)
    loaders = {}
    if nfl:
        loaders["pbp"] = nfl.load_pbp
        # Try to find other loaders — nflreadpy may or may not have them
        for func_name, source in [
            ("load_injuries", "injuries"),
            ("load_participation", "participation"),
            ("load_pbp_participation", "participation"),
            ("load_snap_counts", "snap_counts"),
            ("load_rosters", "rosters"),
            ("load_weekly_rosters", "rosters"),
        ]:
            if hasattr(nfl, func_name):
                loaders[source] = getattr(nfl, func_name)

    # Download each source
    sources = ["pbp", "injuries", "participation", "snap_counts", "rosters"]
    results = {}

    for source in sources:
        print(f"\n{'='*60}")
        print(f"  {source.upper()}")
        print(f"{'='*60}")
        results[source] = {"success": 0, "fail": 0}

        for year in SEASONS:
            print(f"\n  [{year}]", end=" ")
            if not check_memory():
                break

            loader = loaders.get(source)
            if download_source(source, year, nflreadpy_func=loader):
                results[source]["success"] += 1
            else:
                results[source]["fail"] += 1

            gc.collect()

    # Summary
    print(f"\n\n{'='*60}")
    print("  DOWNLOAD SUMMARY")
    print(f"{'='*60}")
    for source, counts in results.items():
        status = "OK" if counts["fail"] == 0 and counts["success"] > 0 else "PARTIAL" if counts["success"] > 0 else "MISSING"
        print(f"  {source:<20} {counts['success']}/{len(SEASONS)} seasons  [{status}]")

    # Check what's available
    print(f"\nFiles in {DATA_DIR}/:")
    total_size = 0
    for f in sorted(os.listdir(DATA_DIR)):
        size = os.path.getsize(os.path.join(DATA_DIR, f)) / (1024 * 1024)
        total_size += size
        print(f"  {f:<50} {size:>8.1f} MB")
    print(f"  {'TOTAL':<50} {total_size:>8.1f} MB")

    print("\nDone! Next step: python build_graph.py")


if __name__ == "__main__":
    main()
