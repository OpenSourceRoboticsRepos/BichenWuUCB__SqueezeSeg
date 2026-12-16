# CLAUDE.md

## What this is

TensorFlow implementation of **SqueezeSeg** (Wu, Wan, Yue, Keutzer, ICRA 2018): a SqueezeNet-based
CNN with a recurrent CRF layer that segments cars, pedestrians and cyclists in a 3D LiDAR scan
projected onto a 64 x 512 spherical image (forward 90 degrees of a Velodyne HDL-64E, KITTI raw).
Released: the trained checkpoint `data/SqueezeSeg/model.ckpt-23000`, ImageNet SqueezeNet v1.1
weights `data/SqueezeNet/squeezenet_v1.1.pkl`, 4 sample scans `data/samples/*.npy`, the train/val
split `data/ImageSet/{train,val}.txt` (8057/2791 scans). The converted dataset `lidar_2d`
(3.9 GB, each scan a `64x512x6` npy: x, y, z, intensity, range, label) is downloaded separately.

## Build / run (original instructions)

Python 2.7, TensorFlow 1.0 (`requirements.txt`). `python src/demo.py` (checkpoint on the samples),
`scripts/train.sh -gpu 0 -image_set train -log_dir ./log/` (25k steps, batch 32, SGD momentum, lr
0.01 halved every 10k steps), `scripts/eval.sh -gpu 0 -image_set val -log_dir ./log/` (polls the
training dir; `--run_once=True --checkpoint_path=<ckpt>` evaluates a single checkpoint).

## Architecture

- `src/nets/squeezeSeg.py`: fire/fire-deconv encoder-decoder, then `_recurrent_crf_layer`
  (3 iterations, bilateral + angular Gaussian filters as locally connected layers).
- `src/nn_skeleton.py`: layer builders, FIFO input queue, loss (class-weighted softmax CE masked
  by valid points), momentum optimiser with gradient clipping.
- `src/config/`: `kitti_squeezeSeg_config.py` holds all hyper-parameters (classes, CRF thetas,
  loss weights, input mean/std).
- `src/imdb/`: npy batch reader with random horizontal flipping.
- `src/train.py`, `src/eval.py` (class-level P/R/IoU per class), `src/demo.py`.

## Docker (replication)

- `Dockerfile`: `nvcr.io/nvidia/tensorflow:23.03-tf1-py3` (TF 1.15.5, CUDA 12, runs on Ampere).
  `docker/py3_patch.sh` ports the copy of `src/` inside the image to Python 3 (`except X, e`,
  implicit relative imports, `np.float`, `str.strip('.npy')` in demo). Non-root user `sqsg`.
- `docker/run_demo.sh` (default CMD): demo on the 4 samples, `docker/benchmark.py` runtime
  (batch 1 with CRF), and with the dataset mounted at `data/lidar_2d` the val IoU of the released
  checkpoint, compared with Table I by `docker/check_iou.py`; prints `[demo] RESULT: PASS|FAIL`.
- `docker/train_eval.sh [steps]`: trains with the repo recipe into `$SQSG_LOG_DIR` and evaluates
  the last checkpoint on val.

```
docker build -t osrr/bichenwuucb__squeezeseg:demo .
docker run --rm --gpus all osrr/bichenwuucb__squeezeseg:demo
docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro osrr/bichenwuucb__squeezeseg:demo
```
