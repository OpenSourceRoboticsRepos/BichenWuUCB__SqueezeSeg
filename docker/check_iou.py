"""Parse src/eval.py output and compare class-level IoU with Table I of the paper."""

import re
import sys

PAPER = {'car': 64.6, 'pedestrian': 21.8, 'cyclist': 25.1}
TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0


def main():
    text = open(sys.argv[1]).read()
    found = dict(re.findall(r'(car|pedestrian|cyclist):\s*\n\s*Pixel-seg: P: [\d.]+, R: [\d.]+, IoU: ([\d.]+)', text))
    if len(found) != 3:
        print('[iou] could not parse the evaluation output')
        return 1
    ok = True
    for cls, ref in PAPER.items():
        iou = 100.0 * float(found[cls])
        flag = abs(iou - ref) <= TOL
        ok = ok and flag
        print('[iou] {:10s} IoU {:5.1f} (paper {:4.1f}) {}'.format(cls, iou, ref, 'ok' if flag else 'off'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
