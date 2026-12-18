# PhyState: From RGB to Physics-Grounded 4D Latent World Models

[Yuqun Wu](http://yuqunw.github.io)<sup>1,2</sup>,
[Vikram Voleti](https://voletiv.github.io/)<sup>1</sup>,
[Mallikarjun B R](https://scholar.google.com/citations?user=NlAB4EsAAAAJ)<sup>1</sup>,
[Henry Che](https://hungdche.github.io)<sup>2</sup>,
[Wei Cao](https://vveicao.github.io/)<sup>1,2</sup>,
[Derek Hoiem](http://dhoiem.cs.illinois.edu)<sup>2</sup>,
[Shenlong Wang](https://shenlong.web.illinois.edu)<sup>2</sup>,
[Shimon Vainer](https://www.linkedin.com/in/sv3d/)<sup>1</sup>,
[Mark Boss](https://markboss.me/)<sup>1</sup>

<sup>1</sup>Stability AI, <sup>2</sup>University of Illinois at Urbana-Champaign

[Project page](https://phystate.github.io) · [arXiv](https://arxiv.org/abs/2612.28870) · [Models](https://huggingface.co/yuqun/PhyState)

| folder | contents |
|---|---|
| `phystate/` | the model: tokenizer, world model, samplers, RGB decoder, `PhyState` loader, 4D viewer |
| `demo/` | run the Kubric model on a real video (example clip included) |
| `kubric/eval/` | Kubric evaluation and visualization — see [kubric/eval/README.md](kubric/eval/README.md) |
| `droid/` | DROID evaluation and visualization — see [droid/README.md](droid/README.md) |

## Installation

Python ≥ 3.11 and a CUDA GPU with bfloat16 support (tested on NVIDIA H200, PyTorch 2.7.1, CUDA 12.8).

```bash
git clone https://github.com/yuqunw/PhyState && cd PhyState
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[demo,eval]"
```

The demo also needs `ffmpeg` on the PATH.

## Models

| model | trained on | world model | used for |
|---|---|---|---|
| `kubric` | Kubric MOVi-F, moving camera (29.5k scenes) | camera-motion-conditioned, autoregressive (6-frame window) | Kubric evaluation, real-world demo |
| `droid` | DROID + PGND robot manipulation | conditioned on the gripper motion, generates 10 frames jointly from one frame, 1–4 cameras | DROID evaluation |

Each model is a directory with `tokenizer.pt` (DINOv3 ViT-L/16 encoder, 32-channel bottleneck, 4D decoder),
`dynamics.pt` (world model) and `rgb_decoder.pt` (latent → RGB, for viewing and FID):

```bash
huggingface-cli download yuqun/PhyState --local-dir checkpoints     # -> checkpoints/kubric/, checkpoints/droid/
```

## Quick start

Run the Kubric model on the real-world example of the paper (a box pushed into a bottle with a can on top):

```bash
python demo/run_video.py --ckpt checkpoints/kubric --video demo/example_box_bottle.mp4 --crop-x0 280 --pad-first 1 \
    --out outputs/example
```

PhyState sees the first 6 frames and imagines the next 18 in 4D. In `outputs/example/`, the `.mp4` shows the real
video next to the predicted frames with tracks, and the `.html` opens the 4D viewer in a browser. For your own
video, use `--video my_clip.mp4` (center crop; `--samples 0,1,2` for several samples). The model was trained on
synthetic scenes and works best on short tabletop clips of rigid objects, filmed from a fixed viewpoint.

In Python:

```python
import torch
from phystate import PhyState

model = PhyState.from_pretrained("checkpoints/kubric")
z = model.encode(frames)                      # (T,256,256,3) uint8 -> latents (T,32,16,16)
z_future = model.rollout(z[:6], num_frames=24, seed=0)   # static camera; poses=rel9(cam2world) for a moving one
z_all = torch.cat([z[:6], z_future])
out = model.tracks(z_all, [[128, 96], [40, 200]], t_src=5)   # pixels of frame 5 -> 3D tracks, velocity, visibility, collision
rgb = model.rgb(z_all)                        # (24,256,256,3) uint8
```

## Evaluation

Download the evaluation data from [yuqun/PhyState-Eval](https://huggingface.co/datasets/yuqun/PhyState-Eval), then:

```bash
# Kubric (1,500 scenes): predictions (GPU), metrics (CPU), table
python kubric/eval/infer.py --pack data/kubric_eval --ckpt checkpoints/kubric --scenes kubric/eval/scenes.txt --out results/kubric \
    --rows perc,gen_0,gen_1,gen_2 --rgb
python kubric/eval/score.py --pack data/kubric_eval --run results/kubric --scenes kubric/eval/scenes.txt
python kubric/eval/aggregate.py --run results/kubric --scenes kubric/eval/scenes.txt
python kubric/eval/fid.py --pack data/kubric_eval --run results/kubric --scenes kubric/eval/scenes.txt
python kubric/eval/table.py --run results/kubric

# DROID (6,966 clips): build the inputs from PointWorld-DROID (see droid/README.md), then evaluate
python droid/prepare.py --list data/droid_eval_list.npz --pointworld <PointWorld-DROID>/droid \
    --pointworld-code <PointWorld checkout> --videos data/droid_videos --ckpt checkpoints/droid --out data/droid_eval
python droid/eval.py --pack data/droid_eval --ckpt checkpoints/droid --out results/droid
```

## Visualization

One example per dataset, written as a 4D viewer (HTML):

```bash
# Kubric: scene 1 of the supplementary material, PhyState next to the tokenizer's read-out of the real video
python kubric/eval/visualize.py --pack data/kubric_eval --ckpt checkpoints/kubric --scene 000736 --out kubric_000736.html
# DROID: "Cloth lifted", ground truth next to PhyState, with the gripper
python droid/visualize.py --pack data/droid_eval --pointworld <PointWorld-DROID>/droid --ckpt checkpoints/droid \
    --out droid_cloth.html
```

## License and Attribution

The code and the world-model weights (`dynamics.pt`) are released under the
[Stability AI Community License](LICENSE.md): free for research, non-commercial, and commercial use by organizations
and individuals with annual revenue up to US $1,000,000. Above that, commercial use needs an
[Enterprise License](https://stability.ai/enterprise) from Stability AI. See the
[Hugging Face model card](https://huggingface.co/yuqun/PhyState) for details.

The other two checkpoint files keep the licenses of the weights they were finetuned from:
- `tokenizer.pt` contains finetuned DINOv3 weights and is distributed under the
  [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). A copy is included with the
  checkpoints.
- `rgb_decoder.pt` is finetuned from the RAEv2 decoder and inherits its license,
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which allows research and other non-commercial use
  only. The 4D outputs and the DROID evaluation do not need it (`PhyState.from_pretrained(path, rgb_decoder=False)`
  skips it); the demo's decoded frames and the Kubric FID do.

Parts of the code follow Open-D4RT and MIRA (Apache License 2.0);
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them. The Kubric evaluation pack contains material derived from
Google Scanned Objects and is released under CC BY-SA 4.0. For DROID we distribute only the clip list; the DROID and
PointWorld-DROID data keep their own terms. THIRD_PARTY_NOTICES.md and the evaluation READMEs list the sources and
their terms.

## Citation

```bibtex
@misc{wu2026phystate,
  title={PhyState: From RGB to Physics-Grounded 4D Latent World Models},
  author={Yuqun Wu and Vikram Voleti and Mallikarjun B R and Henry Che and Wei Cao and Derek Hoiem and Shenlong Wang and Shimon Vainer and Mark Boss},
  year={2026},
  eprint={2612.28870},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.28870},
}
```

## Acknowledgements

PhyState builds on [DINOv3](https://github.com/facebookresearch/dinov3) (encoder), [D4RT](https://d4rt-paper.github.io/)
as re-implemented by [Open-D4RT](https://github.com/Lijiaxin0111/Open-d4rt) (4D decoder),
[MIRA](https://github.com/mira-wm/mira) (world-model architecture), [RAEv2](https://github.com/nanovisionx/RAEv2) (RGB
decoder initialization), [Kubric](https://github.com/google-research/kubric) (synthetic data), and
[DROID](https://droid-dataset.github.io), [PointWorld](https://github.com/NVlabs/PointWorld),
[MoRE](https://alwaysleepy.github.io/MoRE-WM-site/) and [PGND](https://kywind.github.io/pgnd) (robot data, object
annotations and evaluation protocol).
