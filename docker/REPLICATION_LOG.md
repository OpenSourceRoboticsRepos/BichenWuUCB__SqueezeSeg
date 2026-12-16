---
venue: ICRA
year: 2018
repo: BichenWuUCB__SqueezeSeg
url: https://github.com/BichenWuUCB/SqueezeSeg
commit: 6dc53c8
paper: "SqueezeSeg: Convolutional Neural Nets with Recurrent CRF for Real-Time Road-Object Segmentation from 3D LiDAR Point Cloud"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/py3_patch.sh, docker/run_demo.sh, docker/benchmark.py, docker/check_iou.py, docker/train_eval.sh
base_image: nvcr.io/nvidia/tensorflow:23.03-tf1-py3
gpu_required: optional
data: bundled checkpoint, SqueezeNet weights and 4 sample scans; downloaded lidar_2d KITTI-derived dataset (Dropbox, 4.2 GB tgz, 8 GB unpacked, 10848 scans)
demo: released checkpoint segments the 4 bundled scans, batch-1 runtime benchmark, and with the dataset mounted class-level P/R/IoU on the 2791-scan val split compared with Table I; docker/train_eval.sh trains with the repo recipe and evaluates
run_command: docker build -t osrr/bichenwuucb__squeezeseg:demo . && docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro osrr/bichenwuucb__squeezeseg:demo
result: success
result_detail: "val IoU car/ped/cyclist: released checkpoint 64.1/18.2/26.2, retrained with the paper schedule (25k steps, batch 32, 2.0 GPU-h on RTX 3080 Laptop) 63.0/20.4/21.1, paper 64.6/21.8/25.1; 4.6 ms per scan with CRF (paper 13.5 ms on TITAN X)"
fixes: Python 2 to 3 port applied at build time (except syntax, xrange, implicit relative imports, np.float, str.strip('.npy')); CRF angular kernel kept with Python 2 floor division (-diff/2), without which the released model gives car IoU 36.8; TF 1.0 replaced by TF 1.15 (NVIDIA container) for Ampere GPUs
image_size: 16.4 GB
build_minutes: 12
work_minutes: 160
date: "2026-12-16"
---

## Summary

SqueezeSeg projects a Velodyne HDL-64E scan (front 90 degrees) onto a 64 x 512 spherical image and
segments cars, pedestrians and cyclists with a SqueezeNet-style encoder-decoder followed by a
recurrent CRF (3 mean-field iterations). The repository ships a trained checkpoint
(`model.ckpt-23000`), ImageNet SqueezeNet weights, 4 sample scans, the train/val split and the
TensorFlow 1.0 / Python 2.7 training and evaluation scripts. The converted KITTI dataset (`lidar_2d`)
is still downloadable from the README's Dropbox link.

Both parts of the main claim were reproduced on an RTX 3080 Laptop:

- **Accuracy.** The released checkpoint gives class-level IoU 64.1 / 18.2 / 26.2 (car / pedestrian /
  cyclist) on the 2791-scan val split, paper Table I 64.6 / 21.8 / 25.1. These numbers are identical
  to the ones another user reported for the released model in upstream issue #46. Retraining from
  the ImageNet SqueezeNet weights with the repository's script and the paper schedule (25k steps,
  batch 32, no reduction) gives 63.0 / 20.4 / 21.1.
- **Speed.** 4.6 ms per scan with the CRF at batch 1 (about 215 Hz), against 13.5 ms on a TITAN X in
  the paper, far above the 10-20 Hz rate of the LiDAR.

## Repository

- `src/nets/squeezeSeg.py` (network), `src/nn_skeleton.py` (layers, recurrent CRF, loss, optimiser),
  `src/config/kitti_squeezeSeg_config.py` (hyper-parameters), `src/imdb/` (npy batch reader with
  flipping), `src/train.py`, `src/eval.py`, `src/demo.py`, `scripts/train.sh`, `scripts/eval.sh`.
- `data/SqueezeSeg/model.ckpt-23000` (released weights), `data/SqueezeNet/squeezenet_v1.1.pkl`,
  `data/samples/*.npy`, `data/ImageSet/{train,val,all}.txt` (8057 / 2791 / 10848 scans).
- No Dockerfile, Python 2.7 and `tensorflow-gpu==1.0.0` pinned in `requirements.txt`.

## Steps

1. Read the code and the paper (arXiv 1710.07368). Table I: car 64.6, pedestrian 21.8, cyclist
   25.1 class-level IoU with CRF; Table II: 13.5 ms per frame with CRF on a TITAN X.
2. Downloaded `lidar_2d.tgz` (4.17 GB) from the README's Dropbox link; 10848 scans of 64x512x6.
3. TF 1.0 has no Ampere kernels, so the base image is NVIDIA's `tensorflow:23.03-tf1-py3`
   (TF 1.15.5, Python 3.8, CUDA 12). The upstream sources are Python 2, so `docker/py3_patch.sh`
   ports the copy inside the image at build time: `except Exception, e`, `xrange` (several files
   use it without importing it from `six`), implicit relative imports in the package `__init__`
   files and in `imdb/kitti.py` / `config/kitti_squeezeSeg_config.py`, `np.float` in `eval.py`, and
   `f.strip('.npy')` in `demo.py`, which strips characters rather than the suffix.
4. First full run: the demo worked, but the val IoU of the released checkpoint was
   36.8 / 1.1 / 10.2, with salt-and-pepper pedestrian labels all over the overlay images. The result
   was the same on CPU and with TF32 disabled. I then ran the unmodified code in a throw-away
   `python:2.7` + `tensorflow==1.0.0` CPU container as a reference: 68.4 / 31.2 car / cyclist IoU on
   the first 100 val scans, against 40.9 / 10.3 for the port. The difference comes from
   `utils/util.py::angular_filter_kernel`, which computes the CRF's Gaussian angular kernel as
   `np.exp(-diff/2/theta)` with `diff` a numpy integer. In Python 2 this is floor division
   (e.g. `-1/2 == -1`), and `utils/util.py` has no `from __future__ import division`. The released
   CRF compatibility weights were trained with that kernel. The patch now writes
   `np.exp(((-diff)//2)/theta)` to keep the Python 2 semantics. After it, the port matches the
   Python 2 reference to the decimal (68.4 / 31.2) and the full val split gives the issue-#46 numbers.
5. Training probe (200 steps): about 0.25 s per step at batch 32 (8 enqueue threads feeding a GPU
   FIFO queue), about 14 GB GPU memory (TF reserves most of the card), fire2 to fire9 initialised
   from SqueezeNet (conv1 has 5 input channels and is trained from scratch, as upstream).
6. Full training with `docker/train_eval.sh 25000`, which runs `src/train.py` with the same flags as
   `scripts/train.sh` (paper schedule: 25k steps, batch 32, lr 0.01 halved every 10k steps). It took
   2.0 h (0.29 s per step with summaries), the loss went from about 2.2 to 0.3, and the script then
   ran `src/eval.py --run_once` on the last checkpoint (`model.ckpt-24999`). Peak RAM was about 9 GB
   and free disk stayed above 140 GB.

## Result

Released checkpoint, `docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro osrr/bichenwuucb__squeezeseg:demo`:

```
[demo] 1/3 segmenting the bundled scans with ./data/SqueezeSeg/model.ckpt-23000
[demo]   pred_2011_09_26_0001_0000000010.npy: car 2358 ped 0 cyclist 0 points
[demo]   pred_2011_09_26_0001_0000000030.npy: car 1951 ped 0 cyclist 5 points
[demo]   pred_2011_09_26_0001_0000000040.npy: car 1547 ped 17 cyclist 66 points
[demo]   pred_2011_09_26_0001_0000000050.npy: car 1336 ped 0 cyclist 116 points
[demo]   4 label maps, 4 overlays
[demo] 2/3 runtime benchmark
[bench] SqueezeSeg (with CRF), batch 1, 200 runs: mean 4.6 ms, std 0.1 ms, 216 Hz (paper: 13.5 ms on TITAN X)
[demo] 3/3 validation IoU (2791 scans)
    car:
	Pixel-seg: P: 0.656, R: 0.965, IoU: 0.641
    pedestrian:
	Pixel-seg: P: 0.328, R: 0.290, IoU: 0.182
    cyclist:
	Pixel-seg: P: 0.314, R: 0.610, IoU: 0.262
[iou] car        IoU  64.1 (paper 64.6) ok
[iou] pedestrian IoU  18.2 (paper 21.8) ok
[iou] cyclist    IoU  26.2 (paper 25.1) ok
[demo] RESULT: PASS
```

Retrained (25k steps, batch 32, 2.0 h on the RTX 3080 Laptop), `docker/train_eval.sh 25000`:

```
step 24990, loss = 0.35 (110.5 images/sec; 0.290 sec/batch)
    car:
	Pixel-seg: P: 0.642, R: 0.971, IoU: 0.630
    pedestrian:
	Pixel-seg: P: 0.354, R: 0.325, IoU: 0.204
    cyclist:
	Pixel-seg: P: 0.245, R: 0.607, IoU: 0.211
[iou] car        IoU  63.0 (paper 64.6) ok
[iou] pedestrian IoU  20.4 (paper 21.8) ok
[iou] cyclist    IoU  21.1 (paper 25.1) ok
[train] RESULT: PASS
```

| class-level IoU (val) | car | pedestrian | cyclist |
|---|---|---|---|
| paper, Table I (w/ CRF) | 64.6 | 21.8 | 25.1 |
| released checkpoint | 64.1 | 18.2 | 26.2 |
| retrained here, 25k steps | 63.0 | 20.4 | 21.1 |

`docker/check_iou.py` passes when every class is within 5 IoU points of the paper.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BichenWuUCB__SqueezeSeg.git
cd BichenWuUCB__SqueezeSeg
docker build -t osrr/bichenwuucb__squeezeseg:demo .
# demo on the bundled scans + runtime (no download needed)
docker run --rm --gpus all osrr/bichenwuucb__squeezeseg:demo
# dataset (4.2 GB)
mkdir -p <data> && cd <data> && wget -O lidar_2d.tgz "https://www.dropbox.com/s/pnzgcitvppmwfuf/lidar_2d.tgz?dl=1" && tar -xzf lidar_2d.tgz && cd -
# val IoU of the released checkpoint
docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro osrr/bichenwuucb__squeezeseg:demo
# training with the paper schedule + evaluation (about 2 h on an RTX 3080 Laptop); <logs> must be writable by uid 1000
docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro -v <logs>:/logs -e SQSG_LOG_DIR=/logs \
  osrr/bichenwuucb__squeezeseg:demo docker/train_eval.sh 25000
```

The demo also runs on CPU (drop `--gpus all`), and so does `docker run ... python src/eval.py`, though evaluation is slower there.

## Limitations / notes

- The paper's numbers were matched with one training run; pedestrian and cyclist IoU vary by a few
  points between runs and checkpoints (the released checkpoint and the retrained one differ by 2 to
  5 points on these classes), as other users also report in upstream issue #46.
- Only class-level metrics are evaluated: the repository has no instance-level evaluation (the
  right half of Table I), and no GTA-V synthetic data or code (Table III).
- The runtime is the `sess.run` time at batch 1, including host-to-device copy of the input. The
  no-CRF runtime (8.7 ms in the paper) was not timed separately.
- The Python 2 to 3 port is done by `docker/py3_patch.sh` inside the image, and the tracked files
  are unchanged. Note for other ports of this code: without the floor-division fix in
  `angular_filter_kernel`, the released model loses almost half of its car IoU under Python 3.
- The base image is large (16.4 GB, NVIDIA's TF1 container, which is the only maintained TF 1.15
  build with Ampere/CUDA 12 support). Training used the full 16 GB card at batch 32 (TF's
  default allocator reserves most of it). The paper batch size was kept.
