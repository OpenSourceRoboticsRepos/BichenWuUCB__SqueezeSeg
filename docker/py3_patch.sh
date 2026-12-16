#!/bin/bash
# Port the SqueezeSeg sources (Python 2.7, TF 1.0) to Python 3 / TF 1.15 in place.
# Run only on the copy inside the Docker image.
set -euo pipefail
SRC="${1:?usage: py3_patch.sh <src dir>}"
sed -i 's/except Exception, e:/except Exception as e:/' "$SRC/train.py"
sed -i -r "s/\bxrange\(/range(/g" "$SRC"/*.py "$SRC"/*/*.py
sed -i 's/astype(np\.float)/astype(np.float64)/g' "$SRC/eval.py"
# demo.py: str.strip('.npy') strips characters, not the suffix
sed -i "s/file_name = f.strip('.npy').split('\/')\[-1\]/file_name = os.path.splitext(os.path.basename(f))[0]/" "$SRC/demo.py"
# utils/util.py angular_filter_kernel: `-diff/2` on a numpy int was floor division in Python 2;
# the released checkpoint's CRF was trained with that kernel, so keep the Python 2 semantics.
sed -i 's|kernel_2d\[i, j\] = np.exp(-diff/2/theta_sqs\[k\])|kernel_2d[i, j] = np.exp(((-diff)//2)/theta_sqs[k])|' "$SRC/utils/util.py"
grep -q '((-diff)//2)' "$SRC/utils/util.py"
# implicit relative imports (Python 2) -> explicit relative imports
sed -i 's/^from kitti_squeezeSeg_config import/from .kitti_squeezeSeg_config import/' "$SRC/config/__init__.py"
sed -i 's/^from config import base_model_config/from .config import base_model_config/' "$SRC/config/kitti_squeezeSeg_config.py"
sed -i 's/^from kitti import kitti/from .kitti import kitti/' "$SRC/imdb/__init__.py"
sed -i 's/^from imdb import imdb/from .imdb import imdb/' "$SRC/imdb/kitti.py"
sed -i 's/^from squeezeSeg import SqueezeSeg/from .squeezeSeg import SqueezeSeg/' "$SRC/nets/__init__.py"
python -c "import ast, pathlib, sys; [ast.parse(p.read_text(), str(p)) for p in pathlib.Path(sys.argv[1]).rglob('*.py')]" "$SRC"
echo "[py3_patch] done"
