<div align="center">

  # 🅾️ OneFont &middot; A Unified Agent for End-to-End Font Creation
  ### <em>AAAI 2026</em>

  <a href="https://ojs.aaai.org/index.php/AAAI/article/view/37019"><img src="https://img.shields.io/badge/AAAI-2026-b31b1b.svg" alt="Paper"></a>
  <a href="https://github.com/laiyingxin2/OneFont"><img src="https://img.shields.io/badge/GitHub-Code-black?logo=github" alt="Code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a>
  <a href="https://github.com/laiyingxin2/OneFont"><img src="https://img.shields.io/github/stars/laiyingxin2/OneFont?style=social" alt="GitHub Stars"></a>

</div>

<div align="center">
  <p>
    <a href="https://github.com/laiyingxin2">Yingxin Lai</a><sup>1,3*</sup>,
    Yufei Liu<sup>1</sup>,
    Guoqing Yang<sup>1</sup>,
    Jiaxing Chai<sup>1</sup>,
    <a href="https://scholar.google.com">Zhiming Luo</a><sup>1,2†</sup>,
    Shaozi Li<sup>1,2</sup>
  </p>
</div>

<div align="center">
  <p>
    <sup>1</sup>Department of Artificial Intelligence, Xiamen University &nbsp;
    <sup>2</sup>Key Lab of Multimedia Trusted Perception and Efficient Computing, MoE, Xiamen University &nbsp;
    <sup>3</sup>Graph Origin
  </p>
  <p>
    <sub><sup>*</sup>First author &nbsp; <sup>†</sup>Corresponding author</sub>
  </p>
  <p>
    📧 <code>laiyingxin2@gmail.com</code> &nbsp; · &nbsp; <code>zhiming.luo@xmu.edu.cn</code>
  </p>
</div>

---

## ✨ Highlights

- **Free-form chat → finished glyph.** Describe what you want in plain language; OneFont picks the right font tool, generates, verifies, and self-corrects.
- **Graph-Based Planner with backtracking.** A DAG state machine drives Aggregate → Generate → Verify → (seed-retry / local-refine) so only failing glyphs get re-rendered.
- **Twelve tools under one roof.** Diffusion text painters, few-shot font models, font retrieval, vector-font models — selected per-request rather than per-pipeline.
- **Two-stage training.** Supervised fine-tuning to instil the reasoning format, then GRPO with a four-component hybrid reward to refine policy quality.
- **Multilingual scripts.** Latin / CJK / Korean handled in a single agent.

<!-- Place a teaser image at assets/teaser.png to enable the picture below.
<div align="center">
  <img src="assets/teaser.png" alt="OneFont teaser" width="850"/>
  <br>
  <em>From a single natural-language request to a fully-rendered, OCR-clean glyph image.</em>
</div>
-->

---

## 📰 News

- **[2026.XX]** 🎉 OneFont accepted by **AAAI 2026**.
- **[2026.XX]** Training code (SFT + GRPO) released.
- **[2026.XX]** Inference code, Gradio demo and tool registry released.
- **[2026.XX]** Repository created.

---

## 🧭 Navigation

- [Overview](#-overview)
- [Tool Library](#-tool-library)
- [Getting Started](#-getting-started)
  - [Installation](#installation)
  - [Inference](#inference)
  - [Gradio Demo](#gradio-demo)
- [Two-Stage Training](#-two-stage-training)
  - [Stage 1: Supervised Fine-Tuning](#stage-1-supervised-fine-tuning)
  - [Stage 2: GRPO Alignment](#stage-2-grpo-alignment)
- [Dataset Construction](#-dataset-construction)
- [Evaluation](#-evaluation)
- [Checklist](#-checklist)
- [Citation](#-citation)
- [License](#-license)

---

## 📝 Overview

Designing a typeface — especially a full-coverage Chinese face — traditionally takes weeks of expert labour and a stitched-together pipeline of specialised models. OneFont reframes the workflow as **a single conversation with an agent**.

A multimodal policy reads the user's free-form request, emits a four-stage reasoning trace, and issues a structured tool call into a registry of twelve specialist font models. A graph-based planner executes the call, verifies the result against coverage, OCR, and aesthetic gates, and triggers targeted re-rendering on any glyph that failed — without regenerating the entire string.

The policy is trained in two stages: a supervised stage that locks the reasoning format using a teacher-generated CoT corpus, followed by a Group-Relative Policy Optimisation stage that refines tool selection and parameter quality under a four-component hybrid reward (structural, tool-compliance, style-alignment, aesthetic).

<!-- Place an architecture diagram at assets/architecture.png to enable.
<div align="center">
  <img src="assets/architecture.png" alt="OneFont architecture" width="850"/>
  <br>
  <em>OneFont architecture: a VL policy emits a reasoning trace + tool call, the planner dispatches it to a tool, verifies the rendered glyphs and selectively re-renders failures.</em>
</div>
-->

---

## 🧰 Tool Library

| Tool                   | Task             | Languages          | Strengths                                                |
|------------------------|------------------|--------------------|----------------------------------------------------------|
| `anytext`              | text-to-font     | EN / ZH / JA / KO  | Multilingual visual-text generation, strong fidelity     |
| `textdiffuser`         | text-to-font     | EN                 | Diffusion text-painter for ornate typography             |
| `textdiffuser2`        | text-to-font     | EN                 | Multi-line layout, stroke precision                      |
| `fontdiffuser`         | few-shot-font    | ZH / JA / KO       | Per-glyph diffusion, robust on complex CJK               |
| `dgfont`               | few-shot-font    | ZH                 | Deformable-conv backbone, balanced cost                  |
| `lffont`               | few-shot-font    | ZH                 | Radical-level localised styles                           |
| `attribute2font`       | font-retrieval   | EN                 | Match a typeface from attribute vector                   |
| `svgformer`            | vector-font      | EN                 | Continuous SVG path generation                           |
| `deepvecfontv2`        | vector-font      | EN                 | High-quality vector synthesis                            |
| `dualvector`           | vector-font      | EN / ZH            | Unsupervised dual-encoder vector synthesis               |
| `wordart_designer`     | text-to-font     | EN / ZH            | LLM-driven artistic wordart, best for posters            |
| `metadesigner`         | text-to-font     | EN / ZH            | Multilingual artistic typography                         |
| `local_refiner`        | font-edit        | EN / ZH / JA / KO  | Per-glyph correction triggered by verifier backtracking  |

Each tool lives in `src/tools/<name>.py`. When the upstream model isn't available, the wrapper degrades to a TTF baseline so the planner / verifier loop is always exercisable end-to-end.

---

## 💻 Getting Started

### Installation

```bash
git clone git@github.com:laiyingxin2/OneFont.git
cd OneFont
pip install -r requirements.txt
```

Optional environment variables (all empty by default):

| Variable                | Purpose                                                          |
|-------------------------|------------------------------------------------------------------|
| `ONEFONT_POLICY_MODEL`  | Local checkpoint dir or HF id; default `Qwen/Qwen2.5-VL-7B-Instruct` |
| `FONTDIFFUSER_REPO`     | Local clone of the FontDiffuser repo                             |
| `ANYTEXT_REPO`          | Local clone of the AnyText repo                                  |
| `ONEFONT_FONT_BUNDLE`   | Extra TTF directory for the fallback renderer                    |
| `ONEFONT_STYLE_AGG`     | `geom` / `mean` / `min` — how to combine CLIP and OCR in the style-alignment reward |
| `ONEFONT_THINK_REWARD_MODE` | `4step` (default) / `binary` — granularity of the structural reward |

### Inference

```bash
python inference.py \
    --prompt "Generate a calligraphy-style Chinese font for '辰龙', baby-blue."
```

The output JSON (default `outputs/result.json`) contains the policy's reasoning trace, the planner DAG with verification scores, and the path to the final rendered glyph image.

### Gradio Demo

```bash
python demo.py
# -> http://localhost:7860
```

The demo loads the policy once and reuses it across requests. Type a prompt; the right panel shows the raw `<think>/<answer>` output alongside the planner trace, while the left panel renders the final image.

<!-- Place a demo GIF at assets/demo.gif to enable.
<div align="center">
  <img src="assets/demo.gif" alt="OneFont Gradio demo" width="850"/>
</div>
-->

---

## 🏋️ Two-Stage Training

### Stage 1: Supervised Fine-Tuning

Configuration in [`src/sft/qwen_vl_sft.yaml`](src/sft/qwen_vl_sft.yaml). The SFT stage is run via LLaMA-Factory; we provide a ready-to-use full-finetune config for Qwen2.5-VL-7B-Instruct on FontBench.

```bash
llamafactory-cli train src/sft/qwen_vl_sft.yaml
```

### Stage 2: GRPO Alignment

Configuration in [`configs/training_args.yaml`](configs/training_args.yaml). Requires `trl>=0.17`.

```bash
pip install -U "trl>=0.17"
torchrun --nproc_per_node=8 -m src.grpo.trainer --config configs/training_args.yaml
```

Hybrid reward composition (default weights):

| Reward     | Weight | Signal                                                            |
|------------|--------|-------------------------------------------------------------------|
| structural | 1.0    | reasoning trace well-formedness (stage tags + tool_call JSON)     |
| tool       | 1.0    | tool name / required-input / output-path schema compliance        |
| style      | 0.8    | CLIP(style prompt) × OCR(target text), geometric mean by default  |
| aesthetic  | 0.5    | HPSv2 score on the rendered image                                 |

The PPO-style clipped surrogate is used with a KL penalty (`β=0.04`, `ε=0.2`). All four rewards are exposed in `src/grpo/rewards/` and can be enabled / re-weighted independently via the yaml.

---

## 📦 Dataset Construction

A four-stage pipeline lives under [`data_scripts/`](data_scripts/):

```
data_scripts/
├── font_collection/         # 1. collect TTF/OTF assets, emit (prompt, expert call) pairs
├── reasoning_generation/    # 2. distil reasoning traces via a teacher LLM
├── data_filter/             # 3. dedup + consistency + format normativity filtering
└── format_conversion/       # 4. split into SFT-JSONL + GRPO-JSONL (8:1:1)
```

Each stage is a single script with its own CLI; see [data_scripts/README.md](data_scripts/README.md). The pipeline produces the train / val / test splits expected by the trainer configs.

---

## 📊 Evaluation

| Protocol                          | Metrics                                                                     |
|-----------------------------------|-----------------------------------------------------------------------------|
| Model-selection + Visual Fidelity | Model ACC, Config ACC, FID, CLIP Score, Font ACC (EasyOCR)                  |
| Structural / Perceptual Quality   | SSIM, LPIPS (paired vs. ground-truth)                                       |
| User Study                        | 0–100 ratings on Accuracy / Aesthetics / Creativity (70 raters)             |

Evaluation scripts are forthcoming (see [Checklist](#-checklist)). For now the planner-level metrics (coverage / OCR / style) are emitted inside the inference JSON per request.

---

## ✅ Checklist

- [x] Inference code
- [x] Gradio demo
- [x] SFT training config (LLaMA-Factory)
- [x] GRPO training pipeline (TRL ≥ 0.17)
- [x] Four reward functions + tool registry
- [x] FontBench construction scripts
- [ ] Model weights (release after final cleanup)
- [ ] FontBench full release
- [ ] FontBench-Bench evaluation harness
- [ ] HuggingFace online demo

---

## 📚 Citation

If you find OneFont useful in your research, please cite:

```bibtex
@inproceedings{lai2026onefont,
  title     = {OneFont: A Unified Agent for End-to-End Font Creation},
  author    = {Lai, Yingxin and Liu, Yufei and Yang, Guoqing and
               Chai, Jiaxing and Luo, Zhiming and Li, Shaozi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2026},
  url       = {https://ojs.aaai.org/index.php/AAAI/article/view/37019}
}
```

---

## 📜 License

Released under the [MIT License](LICENSE). Individual font-tool wrappers route to upstream models; users are responsible for complying with each upstream's license and any associated dataset terms.

---

## 📮 Contact

Questions, ideas, collaborations — open a [GitHub Issue](https://github.com/laiyingxin2/OneFont/issues) or reach the first author at `laiyingxin2@gmail.com`.

<p align="center">
  <a href="https://star-history.com/#laiyingxin2/OneFont&Date">
    <img src="https://api.star-history.com/svg?repos=laiyingxin2/OneFont&type=Date" alt="Star History Chart">
  </a>
</p>
