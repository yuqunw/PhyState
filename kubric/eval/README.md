# Kubric evaluation

Reproduces the PhyState rows of the paper's Kubric tables on 1,500 held-out Kubric MOVi-F scenes with a moving camera
(`scenes.txt`). The model sees frames 0-3 and predicts frames 4-23; the tokenizer row reads the real video.

| | APD^s ↑ | Dir. (°) ↓ | \|a−g\| (m/s²) ↓ | ±1 (%) ↑ | Rig23 (%) ↑ | Merge (%) ↓ | FID23 ↓ |
|---|---|---|---|---|---|---|---|
| Tokenizer | 66.0 | 5.3 | 1.18 | 92.4 | 61.0 | 0.79 | 43.1 |
| World model | 47.2 ± 0.03 | 13.0 ± 0.11 | 2.57 ± 0.09 | 72.2 ± 0.38 | 58.4 ± 0.56 | 1.64 ± 0.13 | 69.2 ± 0.1 |

World model: the first sample (`gen_0`); ± is the standard deviation over three samples (`gen_0`, `gen_1`, `gen_2`).
The metrics are defined in the docstrings of `score.py` and `aggregate.py`; FID23 is the mean of the FIDs of the three
blocks of 500 scenes in `scenes.txt`, as in the paper.

## Evaluation

```bash
huggingface-cli download yuqun/PhyState-Eval --repo-type dataset --include "kubric_eval/*" --local-dir data   # 7.6 GB

python kubric/eval/infer.py --pack data/kubric_eval --ckpt checkpoints/kubric --scenes kubric/eval/scenes.txt \
    --out results/kubric --rows perc,gen_0,gen_1,gen_2 --rgb                        # GPU
python kubric/eval/score.py --pack data/kubric_eval --run results/kubric --scenes kubric/eval/scenes.txt     # CPU
python kubric/eval/aggregate.py --run results/kubric --scenes kubric/eval/scenes.txt
python kubric/eval/fid.py --pack data/kubric_eval --run results/kubric --scenes kubric/eval/scenes.txt
python kubric/eval/table.py --run results/kubric
```

`infer.py` takes about 80 s per scene and world-model sample on one H200; `--rows perc,gen_0` skips the extra samples
(no ± column), and `--shard i --nshards n` splits the scenes over n GPUs writing into the same `--out`.

## Visualization

```bash
python kubric/eval/visualize.py --pack data/kubric_eval --ckpt checkpoints/kubric --scene 000736 --out kubric_000736.html
```

Writes a 4D viewer of one scene (default: scene 1 of the supplementary material): every 2nd pixel of frame 3 tracked
through all 24 frames, for PhyState's prediction and for the tokenizer's read-out of the real video, with velocity
arrows, predicted collisions and the RGB frames.

## Data licence

The evaluation pack is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It was rendered
with a modified version of [Kubric](https://github.com/google-research/kubric)'s MOVi-F worker; the objects are Google
Scanned Objects (as packaged by Kubric) and the backgrounds Poly Haven HDRIs (CC0).
