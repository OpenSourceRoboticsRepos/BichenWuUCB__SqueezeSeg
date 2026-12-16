"""Time SqueezeSeg inference (batch 1, with recurrent CRF) on the bundled KITTI scans."""

import glob
import os
import sys
import time

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from config import kitti_squeezeSeg_config  # noqa: E402
from nets import SqueezeSeg  # noqa: E402


def main():
    ckpt = os.environ.get('SQSG_CHECKPOINT', './data/SqueezeSeg/model.ckpt-23000')
    runs = int(os.environ.get('SQSG_BENCH_RUNS', '200'))
    mc = kitti_squeezeSeg_config()
    mc.LOAD_PRETRAINED_MODEL = False
    mc.BATCH_SIZE = 1
    with tf.Graph().as_default():
        model = SqueezeSeg(mc)
        saver = tf.train.Saver(model.model_params)
        with tf.Session(config=tf.ConfigProto(allow_soft_placement=True)) as sess:
            saver.restore(sess, ckpt)
            feeds = []
            for path in sorted(glob.glob('./data/samples/*.npy')):
                lidar = np.load(path).astype(np.float32)[:, :, :5]
                mask = (lidar[:, :, 4] > 0).reshape(mc.ZENITH_LEVEL, mc.AZIMUTH_LEVEL, 1)
                lidar = (lidar - mc.INPUT_MEAN) / mc.INPUT_STD
                feeds.append({model.lidar_input: [lidar], model.keep_prob: 1.0,
                              model.lidar_mask: [mask]})
            for i in range(20):
                sess.run(model.pred_cls, feed_dict=feeds[i % len(feeds)])
            times = []
            for i in range(runs):
                t0 = time.perf_counter()
                sess.run(model.pred_cls, feed_dict=feeds[i % len(feeds)])
                times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)
    print('[bench] SqueezeSeg (with CRF), batch 1, {} runs: mean {:.1f} ms, std {:.1f} ms, '
          '{:.0f} Hz (paper: 13.5 ms on TITAN X)'.format(runs, times.mean(), times.std(),
                                                           1000.0 / times.mean()))


if __name__ == '__main__':
    main()
