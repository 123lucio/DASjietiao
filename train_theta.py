import argparse
import csv
import random
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


DEFAULT_MAT_PATH = (
    r"F:\DASshiyan\theta_final_multiframe_dataset_0428_AC_47files_1s"
    r"\DAS_theta_final_multiframe_12x1024_dataset.mat"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

SPLIT_TRAIN = 1
SPLIT_VAL = 2
SPLIT_TEST_SEEN = 3


class DasThetaDataset(Dataset):
    """Lazy h5py dataset for MATLAB v7.3 DAS theta samples."""

    def __init__(self, mat_path, indices, x_mean=None, x_std=None, y_mean=None, y_std=None):
        self.mat_path = str(mat_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.x_mean = None if x_mean is None else np.asarray(x_mean, dtype=np.float32)
        self.x_std = None if x_std is None else np.asarray(x_std, dtype=np.float32)
        self.y_mean = None if y_mean is None else np.float32(y_mean)
        self.y_std = None if y_std is None else np.float32(y_std)
        self._h5 = None
        self._x = None
        self._y = None
        self._freq = None

    def __len__(self):
        return int(self.indices.size)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_x"] = None
        state["_y"] = None
        state["_freq"] = None
        return state

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.mat_path, "r")
            self._x = self._h5["X"]
            self._y = self._h5["Y_theta_label_rel"]
            self._freq = np.asarray(self._h5["freq_all"]).squeeze().reshape(-1)

    def __getitem__(self, item):
        self._ensure_open()
        sample_idx = int(self.indices[item])

        x = read_x_sample(self._x, sample_idx)
        y = read_y_sample(self._y, sample_idx)

        if self.x_mean is not None and self.x_std is not None:
            x = (x - self.x_mean[:, None]) / self.x_std[:, None]
        if self.y_mean is not None and self.y_std is not None:
            y = (y - self.y_mean) / self.y_std

        freq = np.float32(self._freq[sample_idx])
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.tensor(freq, dtype=torch.float32),
            torch.tensor(sample_idx, dtype=torch.long),
        )

    def close(self):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None


def read_x_sample(dataset, sample_idx):
    shape = dataset.shape
    if len(shape) != 3:
        raise ValueError(f"X must be 3D, got shape={shape}")

    if shape[0] == 1024 and shape[1] == 12:
        x = np.asarray(dataset[:, :, sample_idx], dtype=np.float32).T
    elif shape[1] == 12 and shape[2] == 1024:
        x = np.asarray(dataset[sample_idx, :, :], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported X layout: {shape}")

    return np.ascontiguousarray(x)


def read_y_sample(dataset, sample_idx):
    shape = dataset.shape
    if len(shape) != 3:
        raise ValueError(f"Y must be 3D, got shape={shape}")

    if shape[0] == 1024 and shape[1] == 1:
        y = np.asarray(dataset[:, :, sample_idx], dtype=np.float32).T
    elif shape[1] == 1 and shape[2] == 1024:
        y = np.asarray(dataset[sample_idx, :, :], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported Y layout: {shape}")

    return np.ascontiguousarray(y)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Conv1DEncoderDecoder(nn.Module):
    """Small 1D U-Net style encoder-decoder for [B, 12, 1024] -> [B, 1, 1024]."""

    def __init__(self, in_channels=12, out_channels=1, base_channels=32):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.down1 = nn.MaxPool1d(2)
        self.enc2 = ConvBlock(c, c * 2)
        self.down2 = nn.MaxPool1d(2)
        self.bottleneck = ConvBlock(c * 2, c * 4)

        self.up2 = nn.ConvTranspose1d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose1d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv1d(c, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return self.head(d1)


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        padding = 2 * dilation
        groups = min(8, channels)
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=5,
                padding=padding,
                dilation=dilation,
            ),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=5,
                padding=padding,
                dilation=dilation,
            ),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return x + self.net(x)


class TCNThetaNet(nn.Module):
    """Dilated residual Conv1D network with a large spatial receptive field."""

    def __init__(self, in_channels=12, out_channels=1, base_channels=64, dropout=0.05):
        super().__init__()
        dilations = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8]
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=5, padding=2),
            nn.GroupNorm(min(8, base_channels), base_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                ResidualDilatedBlock(base_channels, dilation=d, dropout=dropout)
                for d in dilations
            ]
        )
        self.head = nn.Sequential(
            nn.Conv1d(base_channels, base_channels, kernel_size=5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(base_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits(mat_path):
    with h5py.File(mat_path, "r") as handle:
        split = np.asarray(handle["split_id_all"]).squeeze().reshape(-1).astype(np.int64)
        freq = np.asarray(handle["freq_all"]).squeeze().reshape(-1).astype(np.float32)

    train_idx = np.where(split == SPLIT_TRAIN)[0]
    val_idx = np.where(split == SPLIT_VAL)[0]
    test_idx = np.where(split == SPLIT_TEST_SEEN)[0]
    return train_idx, val_idx, test_idx, freq


def compute_x_normalization(mat_path, train_indices, max_samples):
    if max_samples <= 0:
        return None, None

    rng = np.random.default_rng(1234)
    chosen = np.asarray(train_indices)
    if chosen.size > max_samples:
        chosen = rng.choice(chosen, size=max_samples, replace=False)

    total_sum = np.zeros(12, dtype=np.float64)
    total_sq_sum = np.zeros(12, dtype=np.float64)
    total_count = 0

    with h5py.File(mat_path, "r") as handle:
        x_ds = handle["X"]
        for sample_idx in chosen:
            x = read_x_sample(x_ds, int(sample_idx)).astype(np.float64)
            total_sum += x.sum(axis=1)
            total_sq_sum += np.square(x).sum(axis=1)
            total_count += x.shape[1]

    mean = total_sum / total_count
    var = np.maximum(total_sq_sum / total_count - np.square(mean), 1e-8)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def compute_y_normalization(mat_path, train_indices):
    total_sum = 0.0
    total_sq_sum = 0.0
    total_abs_sum = 0.0
    total_count = 0

    with h5py.File(mat_path, "r") as handle:
        y_ds = handle["Y_theta_label_rel"]
        for start in range(0, len(train_indices), 512):
            sample_ids = train_indices[start : start + 512]
            if y_ds.shape[0] == 1024 and y_ds.shape[1] == 1:
                y = np.asarray(y_ds[:, :, sample_ids], dtype=np.float64)
            else:
                y = np.asarray(y_ds[sample_ids, :, :], dtype=np.float64)
            total_sum += y.sum()
            total_sq_sum += np.square(y).sum()
            total_abs_sum += np.abs(y).sum()
            total_count += y.size

    mean = total_sum / total_count
    second_moment = total_sq_sum / total_count
    var = max(second_moment - mean * mean, 1e-8)
    std = float(np.sqrt(var))
    zero_mse = float(second_moment)
    zero_mae = float(total_abs_sum / total_count)
    return np.float32(mean), np.float32(std), zero_mse, zero_mae


def make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip):
    model.train()
    total_loss = 0.0
    total_count = 0

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = x.size(0)
        total_loss += float(loss.item()) * batch_size
        total_count += batch_size

    return total_loss / max(total_count, 1)


def denormalize_y(tensor, y_mean, y_std):
    if y_mean is None or y_std is None:
        return tensor
    return tensor * y_std + y_mean


@torch.no_grad()
def evaluate(model, loader, criterion, device, y_mean=None, y_std=None, collect_predictions=False):
    model.eval()
    total_loss_norm = 0.0
    total_loss_theta = 0.0
    total_mae_theta = 0.0
    total_count = 0
    records = []

    for x, y, freq, sample_idx in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x)
        loss = criterion(pred, y)
        pred_theta = denormalize_y(pred, y_mean, y_std)
        y_theta = denormalize_y(y, y_mean, y_std)
        per_sample_mse_theta = torch.mean(torch.square(pred_theta - y_theta), dim=(1, 2))
        per_sample_mae_theta = torch.mean(torch.abs(pred_theta - y_theta), dim=(1, 2))

        batch_size = x.size(0)
        total_loss_norm += float(loss.item()) * batch_size
        total_loss_theta += float(per_sample_mse_theta.sum().item())
        total_mae_theta += float(per_sample_mae_theta.sum().item())
        total_count += batch_size

        if collect_predictions:
            records.append(
                {
                    "pred": pred_theta.detach().cpu().numpy(),
                    "label": y_theta.detach().cpu().numpy(),
                    "freq": freq.numpy(),
                    "sample_idx": sample_idx.numpy(),
                    "mae": per_sample_mae_theta.detach().cpu().numpy(),
                }
            )

    metrics = {
        "loss": total_loss_norm / max(total_count, 1),
        "theta_loss": total_loss_theta / max(total_count, 1),
        "theta_mae": total_mae_theta / max(total_count, 1),
    }
    return metrics, records


def save_prediction_plots(records, output_dir, num_plots, seed):
    output_dir.mkdir(parents=True, exist_ok=True)
    pred = np.concatenate([item["pred"] for item in records], axis=0)
    label = np.concatenate([item["label"] for item in records], axis=0)
    freq = np.concatenate([item["freq"] for item in records], axis=0)
    sample_idx = np.concatenate([item["sample_idx"] for item in records], axis=0)
    mae = np.concatenate([item["mae"] for item in records], axis=0)

    rng = np.random.default_rng(seed)
    count = min(num_plots, pred.shape[0])
    chosen = rng.choice(np.arange(pred.shape[0]), size=count, replace=False)
    x_axis = np.arange(pred.shape[-1])

    for plot_id, idx in enumerate(chosen, start=1):
        plt.figure(figsize=(10, 4))
        plt.plot(x_axis, label[idx, 0], label="label", linewidth=1.6)
        plt.plot(x_axis, pred[idx, 0], label="pred", linewidth=1.2)
        plt.xlabel("space index")
        plt.ylabel("relative theta")
        plt.title(
            f"sample={int(sample_idx[idx])}, freq={freq[idx]:g} Hz, "
            f"MAE={mae[idx]:.6f}"
        )
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"label_vs_pred_{plot_id:02d}.png", dpi=160)
        plt.close()

    return pred, label, freq, sample_idx, mae


def save_frequency_metrics(freq, mae, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for value in sorted(np.unique(freq)):
        mask = freq == value
        rows.append(
            {
                "freq_Hz": float(value),
                "num_samples": int(np.sum(mask)),
                "mae_mean": float(np.mean(mae[mask])),
                "mae_std": float(np.std(mae[mask])),
                "mae_median": float(np.median(mae[mask])),
            }
        )

    csv_path = output_dir / "test_mae_by_freq.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["freq_Hz", "num_samples", "mae_mean", "mae_std", "mae_median"],
        )
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(8, 4))
    plt.bar([row["freq_Hz"] for row in rows], [row["mae_mean"] for row in rows], width=45)
    plt.xlabel("frequency (Hz)")
    plt.ylabel("test MAE")
    plt.title("test_seen MAE by frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "test_mae_by_freq.png", dpi=160)
    plt.close()

    return rows


def save_checkpoint(
    path, model, optimizer, epoch, val_metrics, args, x_mean, x_std, y_mean, y_std
):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "args": vars(args),
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
        },
        path,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train DAS theta Conv1D encoder-decoder.")
    parser.add_argument("--mat", default=DEFAULT_MAT_PATH, help="Path to MATLAB v7.3 .mat file.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--model", choices=["tcn", "unet"], default="tcn")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--norm-samples",
        type=int,
        default=4096,
        help="Number of train samples used to estimate X channel mean/std. Set 0 to disable.",
    )
    parser.add_argument("--plot-samples", type=int, default=12)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    mat_path = Path(args.mat)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not mat_path.exists():
        raise FileNotFoundError(f"MAT file not found: {mat_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_idx, val_idx, test_idx, _ = load_splits(mat_path)
    print(
        f"Split sizes: train={len(train_idx)}, val={len(val_idx)}, "
        f"test_seen={len(test_idx)}"
    )

    x_mean, x_std = compute_x_normalization(mat_path, train_idx, args.norm_samples)
    if x_mean is None:
        print("Input normalization: disabled")
    else:
        print(f"Input normalization: estimated from {min(args.norm_samples, len(train_idx))} samples")
        print(f"  mean={np.array2string(x_mean, precision=4, separator=', ')}")
        print(f"  std ={np.array2string(x_std, precision=4, separator=', ')}")

    y_mean, y_std, train_zero_mse, train_zero_mae = compute_y_normalization(
        mat_path, train_idx
    )
    _, _, val_zero_mse, val_zero_mae = compute_y_normalization(mat_path, val_idx)
    _, _, test_zero_mse, test_zero_mae = compute_y_normalization(mat_path, test_idx)
    print("Label normalization: enabled from train split")
    print(f"  y_mean={float(y_mean):.6f}, y_std={float(y_std):.6f}")
    print(
        f"  train zero baseline: MSE={train_zero_mse:.6f}, "
        f"MAE={train_zero_mae:.6f}"
    )
    print(f"  val zero baseline: MSE={val_zero_mse:.6f}, MAE={val_zero_mae:.6f}")
    print(f"  test zero baseline: MSE={test_zero_mse:.6f}, MAE={test_zero_mae:.6f}")

    train_set = DasThetaDataset(
        mat_path,
        train_idx,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )
    val_set = DasThetaDataset(
        mat_path,
        val_idx,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )
    test_set = DasThetaDataset(
        mat_path,
        test_idx,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )

    train_loader = make_loader(train_set, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = make_loader(val_set, args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = make_loader(test_set, args.batch_size, shuffle=False, num_workers=args.num_workers)

    if args.model == "tcn":
        model = TCNThetaNet(
            base_channels=args.base_channels,
            dropout=args.dropout,
        ).to(device)
    else:
        model = Conv1DEncoderDecoder(
            base_channels=args.base_channels,
        ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: {args.model}, base_channels={args.base_channels}, "
        f"params={num_params / 1e6:.2f}M"
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_val_loss = float("inf")
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.grad_clip
        )
        val_metrics, _ = evaluate(
            model, val_loader, criterion, device, y_mean=y_mean, y_std=y_std
        )

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                val_metrics,
                args,
                x_mean,
                x_std,
                y_mean,
                y_std,
            )

        mark = "*" if improved else " "
        val_vs_zero = val_metrics["theta_loss"] / max(val_zero_mse, 1e-8)
        print(
            f"Epoch {epoch:03d}/{args.epochs} {mark} "
            f"train_loss_norm={train_loss:.6f} "
            f"val_loss_norm={val_metrics['loss']:.6f} "
            f"val_theta_MSE={val_metrics['theta_loss']:.6f} "
            f"val_theta_MAE={val_metrics['theta_mae']:.6f} "
            f"val_vs_zero={val_vs_zero:.3f}"
        )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best model from epoch {checkpoint['epoch']}")

    test_metrics, records = evaluate(
        model,
        test_loader,
        criterion,
        device,
        y_mean=y_mean,
        y_std=y_std,
        collect_predictions=True,
    )
    print(
        f"test_seen_loss_norm={test_metrics['loss']:.6f} "
        f"test_seen_theta_MSE={test_metrics['theta_loss']:.6f} "
        f"test_seen_theta_MAE={test_metrics['theta_mae']:.6f} "
        f"test_vs_zero={test_metrics['theta_loss'] / max(test_zero_mse, 1e-8):.3f}"
    )

    pred_dir = output_dir / "test_predictions"
    _, _, freq, _, mae = save_prediction_plots(
        records, pred_dir, args.plot_samples, args.seed
    )
    rows = save_frequency_metrics(freq, mae, output_dir)

    print("test_seen MAE by frequency:")
    for row in rows:
        print(
            f"  {row['freq_Hz']:g} Hz: n={row['num_samples']}, "
            f"MAE={row['mae_mean']:.6f} +/- {row['mae_std']:.6f}, "
            f"median={row['mae_median']:.6f}"
        )

    train_set.close()
    val_set.close()
    test_set.close()


if __name__ == "__main__":
    main()
