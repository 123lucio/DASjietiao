# DAS Theta Demodulation Network

PyTorch training code for DAS distributed acoustic sensing theta demodulation.

The current first-stage task trains a 1D network to recover the traditional IQ demodulation pseudo-label `Y_theta_label_rel` from multi-frame IQ input `X`.

## Files

- `inspect_dataset.py`: inspect MATLAB v7.3 `.mat` dataset variables, shapes, split counts, and frequency counts.
- `train_theta.py`: train and evaluate a Conv1D/TCN theta recovery model.

## Dataset

The dataset is not stored in this repository. The default local path used by the scripts is:

```text
F:\DASshiyan\theta_final_multiframe_dataset_0428_AC_47files_1s\DAS_theta_final_multiframe_12x1024_dataset.mat
```

Main fields:

- `X`: multi-frame IQ input.
- `Y_theta_label_rel`: primary theta label.
- `freq_all`: sample frequency metadata.
- `split_id_all`: split id, where 1=train, 2=val, 3=test_seen, 4=test_unseen.

## Environment

The current conda environment is `das_theta`.

Core packages:

- Python 3.10
- PyTorch
- h5py
- numpy
- matplotlib
- pandas

## Usage

Inspect the dataset:

```powershell
python inspect_dataset.py
```

Train:

```powershell
python train_theta.py --epochs 40 --base-channels 64
```

Training outputs are written to `outputs/`, including `best_model.pt`, prediction plots, and frequency-grouped MAE statistics.
