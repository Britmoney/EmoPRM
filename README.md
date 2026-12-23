<h1 align="center">EmoPRM</h1>

<p align="center"><strong>Learning to Verify Perceptual Claims in Audio-Visual Emotion Explanations<br>from Weak Behavioral Measurements</strong></p>

<p align="center">
  <a href="#abstract">Abstract</a> · <a href="#framework">Framework</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#implementation">Implementation</a> · <a href="#datasets">Datasets</a>
</p>

## Abstract

Audio-visual emotion models often explain their predictions by describing a speaker's facial movements and vocal delivery. However, obtaining human annotations for individual perceptual claims is costly. A single detector reading may support one description, contradict another, or provide insufficient evidence for a judgment when the necessary reference is unavailable. We propose EmoPRM, a method for verifying perceptual claims in audio-visual emotion explanations. Using existing human annotations of clip-level attributes, EmoPRM maps facial and acoustic measurements to human perceptual judgments. This mapping automatically generates claim-level soft labels that provide weak supervision for a multimodal critic. EmoPRM preserves each claim's original wording and reasoning context, maps the claim to a registered attribute such as frowning or speaking volume, and abstains from assigning a label if the measurement protocol is incompatible or the reading is missing. We use isotonic regression to estimate support for an attribute given a measurement. The estimate and its complement serve as training targets for affirmative claims and their corresponding negations, respectively. With the audio-visual encoders frozen, we train the critic using group-balanced soft cross-entropy to reduce the influence of repeated observations. The trained critic scores claims without invoking detectors. To examine whether the scores depend on audio-visual evidence, we hold the text query fixed and either remove the audio or replace both the audio and video. On the independently annotated MELD-364 volume verification task, the prespecified six-model ensemble achieves a within-stratum area under the receiver operating characteristic curve of 0.848, exceeding the calibrated teacher's score of 0.723 and those of three external verifiers.

## Framework

![EmoPRM: claim extraction, measurement calibration, multimodal critic training and detector-free inference](assets/framework.png)

**Training.** Isotonic regression maps facial and acoustic measurements to human judgments of each attribute. The resulting probability supervises affirmative claims; its complement supervises negations. Repeated descriptions of the same cue, value and polarity in a clip share one group weight.

**Dfull** trains on the original clips. **Dswap** adds examples that pair the same text with another clip and recomputes the target from that clip’s measurements.

**Inference.** The trained critic estimates support from the audio, video and reasoning context. It does not call the behavioral detectors used to construct the training targets.

## Results

How well does the critic rank speaking-volume claims against independent human judgments? The paper reports the following **within-stratum AUROC** on MELD-364 and its nested MELD-306 subset (Table IV).

| Model or reference | MELD-364 | MELD-306 |
| :--- | ---: | ---: |
| Unadapted backbone | 0.577 | 0.587 |
| Acoustic score before calibration | 0.772 | 0.775 |
| Calibrated teacher | 0.723 | 0.732 |
| **EmoPRM (six-model ensemble)** | **0.848** | **0.863** |

Better claim ranking did not guarantee better emotion selection. On 100 MER-Dev clips, choosing the chain with the highest minimum claim score yielded 66 correct answers for Dfull and 69 for Dswap, compared with 73 for majority voting (Table X).

## Quick start

This repository contains the core algorithms for frowning and speaking volume. The [CPU demo](demo.py) starts from normalized claims and synthetic measurements. It runs without a GPU, model weights or dataset access.

From the repository root, install [NumPy and PyTorch](requirements.txt) in a Python environment and run the example:

```bash
python -m pip install -r requirements.txt
python demo.py
```

The demo builds training rows, computes a weighted loss and its gradient, and evaluates four synthetic predictions. These numbers illustrate the calculations, not the paper benchmarks.

```text
Dfull: 5 rows in 4 groups; Dswap: 10 rows
P(loud) = 0.25, target for "not loud" = 0.75
Synthetic batch loss: 0.6567
Synthetic within-stratum AUROC: 0.625
```

Run the [tests](tests):

```bash
python -m unittest discover -s tests
```

## Implementation

| Module | What it does |
| :--- | :--- |
| [claims.py](emoprm/claims.py) | Checks the claim span, modality and temporal scope; builds the query and computes group weights. |
| [calibration.py](emoprm/calibration.py) | Standardizes acoustic measurements and fits a monotone curve for each cue and value. |
| [swap.py](emoprm/swap.py) | Replaces the audio and video, keeps the query fixed and recomputes the target for the donor clip. |
| [critic.py](emoprm/critic.py) | Computes the weighted loss and the support probability from the `+` and `-` logits. |
| [metrics.py](emoprm/metrics.py) | Computes AUROC over comparable pairs within each cue, value and polarity group. |

### Example: “not loud” versus “soft”

Normal volume is consistent with “not loud” but not with “speaking softly.” The claim *“not loud”* therefore uses the complement of the loudness target, not the target for soft speech.

```python
from emoprm.calibration import continuous_target
from emoprm.claims import admission

claim = dict(span="not loud", cue="a_volume", value="loud",
             polarity="absent", time_scope="whole")
assert admission(claim, "acoustic", source="The speaker is not loud.") is None

curves = {"a_volume|loud": {"score": "eff.alpha_z", "x": [-1, 0, 1], "y": [0, 0.25, 0.5]}}
target, status = continuous_target(claim, {"eff.alpha_z": 0}, curves)
assert target == 0.75 and status == "calibrated"
```

<details>
<summary>Using your own claims, measurements and logits</summary>

- **Claim format.** Use `v_frown|yes`, `a_volume|loud` or `a_volume|soft`, with `present` or `absent` polarity and `whole` scope. Pass the original step text to `admission` or provide a previously verified `anchor="anchored"`.
- **Calibration.** Fit the median and scaled MAD on training clips only. For each cue and value, pass oriented measurements and development-set vote shares to `fit_isotonic(x, y)`. A missing measurement yields no training target.
- **Training rows.** `augment` expects paths ending in `/<clip_id>.<extension>` and instances indexed by row ID. See [demo.py](demo.py) for the data structure.
- **Rating.** Pass logits from the position immediately before the rating token to `rating_loss`, with the tokenizer's positive and negative token IDs. `two_way` returns the positive probability. The optional `patch_forward` adapter expects `lm_head`, `loss_function` and one example per device.
- **Evaluation.** Average repeated predictions per evaluation unit before calling `within_auroc`. Each unit needs `cue`, `value`, `polarity`, a binary label `y` and a `pred` dictionary keyed by method. Ties receive half credit. With no comparable pairs, the function returns `None`.

</details>

## Datasets

| Dataset | Role in the paper | Access |
| :--- | :--- | :--- |
| MER2025 | Training, calibration and in-domain evaluation | [MER Challenge](https://huggingface.co/datasets/MERChallenge/MER2025) |
| MELD | Cross-corpus speaking-volume verification | [MELD project](https://affective-meld.github.io/) |
| AVID | Controlled changes in vocal intensity | [Aalto Vocal Intensity Database](https://zenodo.org/records/10524873) |
| EmoReAlM | Sensitivity to question and response format | [Questions and labels](https://huggingface.co/datasets/chaubeyG/EmoReAlM) · [DFEW video access](https://dfew-dataset.github.io/download.html) |

Please obtain each dataset from its provider under the applicable terms. We do not distribute source media or the additional human annotations. This core release does not include checkpoints or the end-to-end training and benchmark pipelines.

## Acknowledgments

The experiments use [Qwen2.5-Omni-7B](https://github.com/QwenLM/Qwen2.5-Omni) as the multimodal backbone. We thank the MER2025, MELD, AVID and EmoReAlM teams for making their research resources available.
