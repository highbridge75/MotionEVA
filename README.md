# MotionEVA: Real-Time Streaming Text-to-Motion Synthesis with Empirical Variational Autoencoders

<p align="center">
  <a href="https://arxiv.org/abs/2612.07664"><img src="https://img.shields.io/badge/arXiv-2612.07664-555555?logo=arxiv&logoColor=B31B1B" alt="arXiv"></a>
  <a href="https://highbridge75.github.io/MotionEVAPage/"><img src="https://img.shields.io/badge/Project%20Page-MotionEVA-555555?logo=googlechrome&logoColor=4285F4" alt="Project Page"></a>
  <a href="https://huggingface.co/highbridge75/MotionEVA"><img src="https://img.shields.io/badge/Hugging%20Face-Models-555555?logo=huggingface&logoColor=FFD21E" alt="Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/overview.svg" alt="Overview of MotionEVA" width="100%">
</p>

This repository is the official implementation of **MotionEVA**, containing the pretrained models for the BABEL and SnapMoGen datasets and an interactive demo.

## TODO List

- [x] Release the inference code.
- [x] Release the pretrained models.
- [x] Release the interactive demo.
- [ ] Release the data preprocessing code.
- [ ] Release the training code.
- [ ] Release the evaluation code.

## Setup

### Environment

```bash
conda env create -f environment.yaml
conda activate motioneva
```

The environment uses Python 3.10 and PyTorch 2.5 (CUDA 12.1).

### Pretrained Models

The pretrained models are available on [Hugging Face](https://huggingface.co/highbridge75/MotionEVA):

```bash
hf download highbridge75/MotionEVA --local-dir checkpoints --exclude ".gitattributes"
```

The directory structure after the download is as follows:

```
checkpoints/
├── motioneva_babel.pt           # MotionEVA (BABEL)
├── motioneva_snapmogen.pt       # MotionEVA (SnapMoGen)
├── babel_mean.npy               # feature statistics (BABEL)
├── babel_std.npy
├── snapmogen_mean.npy           # feature statistics (SnapMoGen)
└── snapmogen_std.npy
```

## Demo

### Online Generation

https://github.com/user-attachments/assets/2e5f440c-fbb0-4a38-b6e5-0d409f1b7f6c

This demo runs interactive motion generation in your browser with the model trained on SnapMoGen.

```bash
python demo/app.py --port 8080
```

Open `http://localhost:8080` and press **Play**. Pick a prompt from **Prompt List** or type one in **Text Prompt**.

### Offline Generation

This demo generates motions for the prompts in `demo/offline_prompts.csv` with the model trained on SnapMoGen.

```bash
python demo/offline.py --num-samples 5 --out demo_vis
```

The motions and videos are saved as `demo_vis/prompt<id>/sample_<k>.npz` and `demo_vis/prompt<id>/sample_<k>.mp4`.

To generate motion from arbitrary prompts, list the prompts in order after `--prompts` and their durations in seconds after
`--seconds`. If only one duration is given, it is applied to all prompts.

```bash
python generate.py --config configs/snapmogen.yaml \
  --prompts "The person jumps." "The person walks forward." "The person sits down." "The person stands up." "The person kicks." \
  --seconds 3 --out demo_vis/sample.npz
```

The motion and its video are saved as `demo_vis/sample.npz` and `demo_vis/sample.mp4`.

## Acknowledgement

The implementation of the MotionEVA encoder and decoder is based on [MLD](https://github.com/ChenFengYe/motion-latent-diffusion),
[CMDM](https://github.com/YU1ut/CMDM), and [EVA](https://github.com/mapooon/EVA).

## License

Our code is released under the [MIT License](LICENSE), except for the code listed in
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). The datasets and pretrained models are subject to their respective
licenses and terms.

## Citation

```bibtex
@article{takahashi2026motioneva,
  title={{MotionEVA}: Real-Time Streaming Text-to-Motion Synthesis with Empirical Variational Autoencoders},
  author={Riku Takahashi and Ryugo Morita and Stanislav Frolov and Brian Bernhard Moser and Ko Watanabe and Andreas Dengel and Jinjia Zhou and Kaede Shiohara},
  journal={arXiv:2612.07664},
  year={2026}
}
```
