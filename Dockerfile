# SqueezeSeg (ICRA 2018) in Docker: TensorFlow 1.15 on CUDA 12 (Ampere/Ada GPUs supported).
#
# Build:
#   docker build -t osrr/bichenwuucb__squeezeseg:demo .
# Demo (released checkpoint on the 4 bundled KITTI scans + runtime benchmark):
#   docker run --rm --gpus all osrr/bichenwuucb__squeezeseg:demo
# Validation IoU of the released checkpoint (needs the converted lidar_2d dataset, 3.9 GB,
# https://www.dropbox.com/s/pnzgcitvppmwfuf/lidar_2d.tgz):
#   docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro \
#     osrr/bichenwuucb__squeezeseg:demo docker/run_demo.sh --eval
# Training (paper recipe, 25k steps, batch 32) + validation of the last checkpoint:
#   docker run --rm --gpus all -v <data>/lidar_2d:/opt/SqueezeSeg/data/lidar_2d:ro \
#     -v <logs>:/logs -e SQSG_LOG_DIR=/logs osrr/bichenwuucb__squeezeseg:demo docker/train_eval.sh 25000
# The upstream code is Python 2 / TF 1.0; docker/py3_patch.sh ports the copy inside the
# image to Python 3 / TF 1.15 at build time (tracked files in the repository stay untouched).
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3

ENV PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=1

RUN python -m pip install --no-cache-dir easydict==1.10 "joblib<1.3"

WORKDIR /opt/SqueezeSeg
COPY . /opt/SqueezeSeg
RUN bash docker/py3_patch.sh /opt/SqueezeSeg/src \
    && mkdir -p /opt/SqueezeSeg/data/lidar_2d \
    && useradd -m -u 1000 sqsg \
    && chown -R sqsg:sqsg /opt/SqueezeSeg

USER sqsg
CMD ["bash", "docker/run_demo.sh"]
