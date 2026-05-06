import argparse
from pathlib import Path

import h5py
import numpy as np


DEFAULT_MAT_PATH = (
    r"F:\DASshiyan\theta_final_multiframe_dataset_0428_AC_47files_1s"
    r"\DAS_theta_final_multiframe_12x1024_dataset.mat"
)
DEFAULT_CSV_PATH = (
    r"F:\DASshiyan\theta_final_multiframe_dataset_0428_AC_47files_1s"
    r"\DAS_theta_final_multiframe_sample_index.csv"
)

REQUIRED_DATASETS = (
    "X",
    "Y_theta_label_rel",
    "Y_theta_final_rel",
    "Y_theta_space_rel",
    "freq_all",
    "split_id_all",
)

SPLIT_NAMES = {
    1: "train",
    2: "val",
    3: "test_seen",
    4: "test_unseen",
}


def dataset_preview(ds, max_items=8):
    """Read a tiny preview without assuming the dataset is small."""
    arr = np.asarray(ds)
    flat = arr.reshape(-1)
    if flat.size == 0:
        return "[]"
    return np.array2string(flat[:max_items], precision=4, separator=", ")


def read_vector(handle, name):
    if name not in handle:
        return None
    values = np.asarray(handle[name]).squeeze()
    return values.reshape(-1)


def infer_sample_axis(shape, n_from_split=None):
    if not shape:
        return None
    if n_from_split is not None:
        matching_axes = [axis for axis, size in enumerate(shape) if size == n_from_split]
        if len(matching_axes) == 1:
            return matching_axes[0]
    return int(np.argmax(shape))


def infer_layout(handle):
    split = read_vector(handle, "split_id_all")
    n_from_split = None if split is None else int(split.size)

    layout = {}
    for name in ("X", "Y_theta_label_rel", "Y_theta_final_rel", "Y_theta_space_rel"):
        if name not in handle:
            continue
        shape = tuple(handle[name].shape)
        sample_axis = infer_sample_axis(shape, n_from_split)
        layout[name] = {
            "raw_shape": shape,
            "sample_axis": sample_axis,
            "n_samples": None if sample_axis is None else shape[sample_axis],
        }
    return layout


def print_hdf5_tree(handle):
    print("\nHDF5 variables:")

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            dtype = obj.dtype
            print(f"  {name}: shape={tuple(obj.shape)}, dtype={dtype}")
        elif isinstance(obj, h5py.Group):
            print(f"  {name}/")

    handle.visititems(visitor)


def print_required_summary(handle):
    print("\nRequired dataset check:")
    for name in REQUIRED_DATASETS:
        if name not in handle:
            print(f"  [MISSING] {name}")
            continue
        ds = handle[name]
        print(
            f"  [OK] {name}: shape={tuple(ds.shape)}, dtype={ds.dtype}, "
            f"preview={dataset_preview(ds)}"
        )


def print_layout_summary(handle):
    print("\nInferred layout:")
    layout = infer_layout(handle)
    for name, info in layout.items():
        print(
            f"  {name}: raw_shape={info['raw_shape']}, "
            f"sample_axis={info['sample_axis']}, n_samples={info['n_samples']}"
        )
    print("  Expected training tensor layout after loading: X -> [B, 12, 1024]")
    print("  Expected label tensor layout after loading: Y -> [B, 1, 1024]")


def print_split_counts(handle):
    split = read_vector(handle, "split_id_all")
    if split is None:
        print("\nSplit counts: split_id_all not found.")
        return

    split = split.astype(np.int64)
    print("\nSplit counts:")
    for split_id in sorted(np.unique(split)):
        name = SPLIT_NAMES.get(int(split_id), "unknown")
        count = int(np.sum(split == split_id))
        print(f"  {split_id} ({name}): {count}")


def print_frequency_counts(handle):
    freq = read_vector(handle, "freq_all")
    split = read_vector(handle, "split_id_all")
    if freq is None:
        print("\nFrequency counts: freq_all not found.")
        return

    print("\nOverall frequency counts:")
    unique_freqs, counts = np.unique(freq, return_counts=True)
    for value, count in zip(unique_freqs, counts):
        print(f"  {format_number(value)} Hz: {int(count)}")

    if split is None or split.size != freq.size:
        print("\nFrequency counts by split skipped: split/frequency lengths differ.")
        return

    split = split.astype(np.int64)
    print("\nFrequency counts by split:")
    for split_id in sorted(np.unique(split)):
        split_name = SPLIT_NAMES.get(int(split_id), "unknown")
        mask = split == split_id
        split_freqs, split_counts = np.unique(freq[mask], return_counts=True)
        print(f"  Split {split_id} ({split_name}):")
        for value, count in zip(split_freqs, split_counts):
            print(f"    {format_number(value)} Hz: {int(count)}")


def print_csv_summary(csv_path):
    path = Path(csv_path)
    print("\nCSV metadata:")
    if not path.exists():
        print(f"  Not found: {path}")
        return

    try:
        import pandas as pd
    except ImportError:
        print(f"  Found: {path}")
        print("  pandas is not installed, so only file existence was checked.")
        return

    df = pd.read_csv(path)
    print(f"  Found: {path}")
    print(f"  rows={len(df)}, columns={len(df.columns)}")
    print(f"  columns={list(df.columns)}")
    if len(df) > 0:
        print("  first row:")
        print(df.head(1).to_string(index=False))


def format_number(value):
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect DAS theta multiframe MATLAB v7.3 dataset with h5py."
    )
    parser.add_argument("--mat", default=DEFAULT_MAT_PATH, help="Path to .mat v7.3 file.")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to metadata CSV.")
    parser.add_argument(
        "--tree",
        action="store_true",
        help="Print the full HDF5 variable tree, including non-training metadata.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    mat_path = Path(args.mat)

    print("DAS theta dataset inspection")
    print(f"MAT path: {mat_path}")
    print(f"CSV path: {Path(args.csv)}")

    if not mat_path.exists():
        raise FileNotFoundError(f"MAT file not found: {mat_path}")

    with h5py.File(mat_path, "r") as handle:
        if args.tree:
            print_hdf5_tree(handle)
        else:
            print("\nTop-level variables:")
            for key in sorted(handle.keys()):
                obj = handle[key]
                if isinstance(obj, h5py.Dataset):
                    print(f"  {key}: shape={tuple(obj.shape)}, dtype={obj.dtype}")
                else:
                    print(f"  {key}/")

        print_required_summary(handle)
        print_layout_summary(handle)
        print_split_counts(handle)
        print_frequency_counts(handle)

    print_csv_summary(args.csv)
    print("\nDone.")


if __name__ == "__main__":
    main()
