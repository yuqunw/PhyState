# DROID evaluation

Reproduces the PhyState and no-motion rows of the paper's DROID table: the 3D error (cm) of the manipulated object's
points over 10 predicted frames, on 6,966 test clips of PointWorld-DROID (MoRE object points). Moving / Static: points
that move more / less than 2 cm.

| | All | Static | Moving |
|---|---|---|---|
| No motion | 3.110 | 0.501 | 4.166 |
| PhyState | 1.296 | 0.882 | 1.912 |

## Data

We do not redistribute DROID data, only our list of the evaluated clips with their point masks
(`droid_eval_list.npz`, 34 MB). `prepare.py` builds the evaluation inputs from it and three sources:

1. [PointWorld-DROID](https://huggingface.co/datasets/nvidia/PointWorld-DROID): download and restore
   `droid/flows-fs-optimized` (2.67 TB).
2. The [PointWorld](https://github.com/NVlabs/PointWorld) code, for its gripper point sampler.
3. The DROID videos: `prepare.py` downloads the 6,524 videos it needs (83.5 GB) into `--videos`.

```bash
huggingface-cli download yuqun/PhyState-Eval droid_eval_list.npz --repo-type dataset --local-dir data
python droid/prepare.py --list data/droid_eval_list.npz --pointworld /data/PointWorld-DROID/droid \
    --pointworld-code /code/PointWorld --videos data/droid_videos --ckpt checkpoints/droid --out data/droid_eval
```

After the downloads this takes about 20 minutes (16 CPU processes and one GPU).

## Evaluation

```bash
python droid/eval.py --pack data/droid_eval --ckpt checkpoints/droid --out results/droid          # PhyState, ~1.1 h on one H200
python droid/eval.py --pack data/droid_eval --static --out results/droid_static                   # no motion, CPU
```

`--seed-offset 1` draws another sample per clip, `--limit N` evaluates the first N clips.

## Visualization

```bash
python droid/visualize.py --pack data/droid_eval --pointworld /data/PointWorld-DROID/droid --ckpt checkpoints/droid \
    --out droid_cloth.html
```

Writes a 4D viewer of the clip "Cloth lifted" (`--clip <key>` for another clip of the pack): PointWorld's ground-truth
tracks next to PhyState's prediction of the same points, with the gripper points and the generated RGB frames.

## Data licences

DROID is released under CC BY 4.0 and PointWorld-DROID under the NVIDIA License (non-commercial research and
evaluation only). Our clip list is computed from PointWorld-DROID and is for non-commercial research and evaluation
only. The object points follow [MoRE](https://alwaysleepy.github.io/MoRE-WM-site/).
