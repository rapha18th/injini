# Injini

[![Download the APK](https://img.shields.io/badge/download-Injini%20APK-BE7C1F?style=for-the-badge)](https://github.com/rapha18th/injini/releases/latest/download/app-debug.apk)
[![Latest release](https://img.shields.io/github/v/release/rapha18th/injini?style=for-the-badge&label=latest&color=1B2A4A)](https://github.com/rapha18th/injini/releases/latest)

Offline acoustic condition monitoring for engines and diesel generators, built for a mid-range Android phone in Zimbabwe and South Africa. Sibling of [SiloSense](https://github.com/rapha18th/SiloSense). A phone listens to a machine the way a mechanic does. It learns the sound of that machine when it runs well, and flags the sound when something changes. No cloud connection required. No specialist hardware. No fault-labeled training data needed to get started.

The link above always points at the current release. Download it straight to a phone, allow installs from the browser or file manager when asked, and install. Debug-signed, no Play Store yet, this is a field-pilot build.

## The idea

Anomalous sound detection has a real 2026 state of the art, and it does not require a fault-labeled dataset for every machine it monitors. A model pretrained on general audio (AudioSet) already carries most of the structure needed to tell a healthy mechanical sound from a strange one. Freeze that model, embed a handful of healthy recordings from one specific machine, and measure how far a new recording sits from that small healthy cluster. The distance is the anomaly score.

Injini ships that recipe, compressed to run entirely on an Arm phone: a frozen AudioSet-distilled MobileNetV3 embedder (EfficientAT), quantised to INT8, scored against a per-machine healthy fingerprint with a whitened distance metric. The neural work is the embedding. The decision is a few lines of linear algebra on the CPU.

The deeper goal is to benchmark that baseline honestly in the field, not just in a lab. Every recording a phone takes gets an eventual real-world verdict, healthy confirmed or an actual fault, once someone has looked at the machine. Comparing the model's on-device guess against that verdict, at scale, across real machines in real conditions, does two things at once: it stress-tests today's baseline outside a curated benchmark, and it builds exactly the labeled dataset a better model would need next.

## Architecture

Data to deployment, end to end.

![Injini architecture, data to deployment](diagrams/architecture.svg)

## The recipe

| Stage | What | Where |
|---|---|---|
| Features | 32 kHz, pre-emphasis, 128 Kaldi mel bands, EfficientAT's exact spec, pure NumPy | `src/features.py`, ported to `AudioFeatures.kt` |
| Embedder | Frozen EfficientAT `mn10_as` (960-d) or `mn04_as` (384-d), feature extractor only | `src/embedder.py` → ONNX |
| Quantise | Static QDQ INT8, per-channel, MinMax calibration on real mels | `export/quantize.py` |
| Score | Per-machine enrollment → Mahalanobis (full-cov in eval, diagonal + kNN on device) | `src/anomaly.py`, `AnomalyScorer.kt` |
| Fault ID | Optional supervised head on frozen embeddings, source-disjoint split | `src/faultid.py` |

## Why whitening matters

A raw, unwhitened distance in embedding space sits at baseline. The dimensions of a frozen embedding carry wildly different variance, and an ordinary distance metric lets the noisiest dimensions dominate the score regardless of what actually changed acoustically. Whitening the embedding space, scaling each dimension by its own variance under the healthy population, before measuring distance is what turns a frozen embedder into a working anomaly detector. This was verified with a direct ablation, not assumed.

## Evaluation

Every claim here is anchored to a published DCASE figure. Data comes from the public HuggingFace mirror `HTill/dcase2025_task2_dev` by default.

```bash
pip install -r requirements.txt

# EfficientAT code + weights
git clone https://github.com/fschmid56/EfficientAT.git vendor_efficientat
mkdir -p vendor_efficientat/resources
wget -P vendor_efficientat/resources \
  https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt \
  https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn04_as_mAP_432.pt
python src/features.py                       # cache the Kaldi mel matrix

# baseline, reference ceiling, then the phone pipeline: all default to the HF mirror
python src/baseline_ae.py  --epochs 100
python src/eval_dcase.py   --backend passt --scorer knn
python src/embedder.py     --name mn10_as --out models/injini_mn10_as_fp32.onnx
python src/eval_dcase.py   --backend onnx:models/injini_mn10_as_fp32.onnx --scorer knn
python export/quantize.py  --fp32 models/injini_mn10_as_fp32.onnx --calib-dir data/calib --n-calib 256
python src/eval_dcase.py   --backend onnx:models/injini_mn10_as_int8.onnx --scorer knn
```

`notebooks/injini_train.ipynb` runs the whole sequence on Kaggle and is fully self-contained: no private dataset, nothing to clone beyond the public EfficientAT repository. `notebooks/injini_faultid_only.ipynb` reruns just the supervised head.

### Results (Kaggle, CPU, five DCASE machine types)

| System | Official score | Mean AUC |
|---|---|---|
| DCASE autoencoder baseline, reproduced | 0.547 | 0.560 |
| PaSST transformer, whitened, kNN | 0.596 | 0.637 |
| **mn10_as, whitened, Mahalanobis (best)** | **0.616** | **0.661** |
| mn10_as, whitened, kNN | 0.613 | 0.655 |
| mn10_as, whitened, kNN, INT8 | 0.599 | 0.640 |
| mn04_as, whitened, kNN | 0.593 | 0.630 |
| mn04_as, whitened, kNN, INT8 | 0.602 | 0.644 |

Every embedder configuration beats the reproduced baseline. `mn10_as` with kNN edges past the PaSST transformer reference under the same scorer, 0.613 against 0.596. PaSST ran capped to CPU and to the same five machine types, so this comparison is directional rather than a definitive verdict on either architecture, but it is fair and matched.

Supervised fault-ID head (secondary mode): **0.362 macro F1** across 12 classes, source-disjoint split, mn10_as embeddings. A clean, randomly split dataset can reach a ceiling near 98 to 99%. A source-disjoint split of a messy, mixed-provenance public corpus earns a lower number honestly, and that honesty is the point of reporting it.

### On-device

| Measurement | INT8 | FP32 |
|---|---|---|
| Steady-state embed | 44.1 ms | 87.5 ms |
| Load time | 241.7 ms | 87.1 ms |
| Executed per node | CPUExecutionProvider: all 3670 nodes | same |

Measured on a mid-range Android phone. Process memory sits at 178.2 MB PSS, thermal status LIGHT.

| Embedder | Params (extractor) | ONNX FP32 | ONNX INT8 |
|---|---|---|---|
| `mn10_as` | 2.97 M | 11.93 MB | 3.55 MB |
| `mn04_as` | 0.52 M | 2.14 MB | 0.93 MB |

## Android: turning deployment into a dataset

Every machine gets its own fingerprint. **Enrol** records six healthy ten-second clips and builds that fingerprint; every one of those clips also joins the training corpus under the healthy label, since a clip recorded during enrolment is healthy by definition. **Check** records one clip, returns an instant three-tier read against the fingerprint, and queues that same clip for a real answer. The model's guess is not the label. The label comes later, from **Add verdict**, once someone has actually looked at the machine: healthy confirmed, or the real fault.

That verdict closes the loop. Every Check gets compared automatically against its eventual outcome, so the app carries a running field benchmark of its own model, not just a growing pile of recordings. A verdict that contradicts a healthy fingerprint flags that machine for re-enrollment, since the fingerprint itself may have been built on a bad sample. The whole recording corpus, including the still-pending queue, can be exported as a zip at any point, or synced to a shared store for retraining. See `hf_space/` for the sync backend.

A one-page printable guide for anyone recording machines in the field is in [`docs/onboarding`](docs/onboarding/Injini_Recording_Machines.pdf).

Build from source:

```bash
cp models/injini_mn10_as_int8.onnx models/injini_mn10_as_fp32.onnx android/app/src/main/assets/
cd android && ./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Feature parity between the Kotlin and Python feature pipelines:

```bash
cd android && ./gradlew testDebugUnitTest --tests "com.injini.app.AudioFeaturesParityTest"
```

## Deze-1: the verifier (v0)

Injini is the listening layer of Deze-1, an open Acoustic Language Model for working machines. The plan for Deze-1 is a small language model that reads the change between a machine's healthy baseline and today's recording and says what changed, trained with a reward that pays only for physical claims the audio supports. `src/deze_verify.py` is that reward, and the first piece of the language layer that runs today.

It does two jobs with one set of measurements:

- `evidence(baseline, current, sr)` measures the change and writes it as claims, a `<physics>` block and one plain sentence. Every claim is a number with its own baseline spread. It abstains when the audio cannot support a reading: too quiet, distorted, too short, a pause in the clip, recorded below 16 kHz, or a machine running at a different speed than at enrolment.
- `verify_claims(claims, baseline, current, sr)` scores claims written by someone else, a person, a template or a language model. A supported claim earns +1, an unsupported or malformed one -1, and a claim about something sound cannot measure (a part, a cause) -0.5. With a change in the audio, the score also rewards covering what the verifier measured.

The measurements are deterministic NumPy and SciPy: broadband level, third-octave band shape, new and lost tones, a shift of the whole tonal family (speed), periodic impacts above 1 kHz, impulsiveness, spectral centroid and flatness. Everything is read at 16 kHz after a steep anti-alias filter, from 30 Hz to 7.6 kHz, so a 48 kHz phone master and a 16 kHz benchmark clip give the same reading. A claim must clear three lines: 3 robust sigmas of the baseline's own variation (the larger of the within-clip and clip-to-clip spread), an absolute size a person could hear, and the largest z the same quantity reached when each baseline clip was checked against the others. The verifier says what changed. It never says why.

```bash
python src/deze_verify.py --baseline healthy1.wav healthy2.wav healthy3.wav healthy4.wav --current today.wav --json today.json
python -m pytest tests/test_deze_verify.py
python bench/deze_verify_bench.py --dcase20 <dcase2020 dev dir> --dcase24 <dcase2024 eval dir> --out bench/deze_verify_results.json
```

### Bench (public DCASE clips, six-clip baseline per machine type)

| Machine type | Claims on normal clips | Claims on anomalous clips | Abstained | Injected tone | Injected impacts | Injected band | Injected level | Swap: own audio | Swap: other audio |
|---|---|---|---|---|---|---|---|---|---|
| dcase20/fan | 83% (n=18) | 67% (n=12) | 0% | 67% | 100% | 33% | 100% | +1.00 | -0.88 |
| dcase20/pump | 67% (n=18) | 100% (n=12) | 0% | 83% | 83% | 50% | 100% | +1.00 | -0.70 |
| dcase24/3DPrinter | 42% (n=50) | 60% (n=50) | 0% | 80% | 60% | 80% | 100% | +1.00 | -0.83 |
| dcase24/AirCompressor | 46% (n=50) | 54% (n=50) | 0% | 70% | 10% | 90% | 100% | +1.00 | -0.77 |
| dcase24/BrushlessMotor | 48% (n=50) | 50% (n=50) | 40% | 33% | 83% | 83% | 0% | +1.00 | -0.82 |
| dcase24/HoveringDrone | 8% (n=50) | 18% (n=50) | 0% | 90% | 50% | 90% | 100% | +1.00 | -0.76 |
| dcase24/RoboticArm | 86% (n=50) | 92% (n=50) | 0% | 29% | 71% | 0% | 43% | +1.00 | -0.59 |

How to read it:

- **Swap** is the result this version exists for. The claims written for an anomalous clip score +1.00 against that clip and fall to between -0.59 and -0.88 when the audio is swapped for another clip. A policy that writes claims without listening earns a negative reward. This is the same audio-swap ablation the Deze-1 language layer must pass in CI.
- **Injected** changes are known changes added to healthy clips: a tone 14 dB below the clip's level, impacts at 5 to 23 per second, a 6 dB lift in one band, a 6 dB level step. Recall counts the right claim in the right place. Each cell rests on 3 to 10 clips, so read it as direction only. BrushlessMotor's level row is 0% because those clips already sit near full scale and a 6 dB step distorts them, which the verifier correctly refuses.
- **Claims on normal clips** are high. DCASE normals mix units and operating conditions that six baseline clips do not cover, so the verifier reports differences that are physically present. RoboticArm's test normals, for example, carry tones at 4.8 and 6.6 kHz that appear in none of the six training clips. The field protocol answers this with the same machine, the same operating state and the same phone at enrolment and at every check. Field false-claim rates will be measured against mechanic verdicts and published.
- **Claims on anomalous clips** barely exceed claims on normal clips. The verifier is a claim checker. Detection stays with the Injini scorer.

Two adversarial review passes (signal processing, reward hacking, robustness) found 42 confirmed defects in earlier drafts. Each is fixed and has a regression test in `tests/test_deze_verify.py`.

## Deze-1 v0: pass marks, published before the result

### Result: it hears, and it does not yet know the machine well enough

The sealed test ran once, on 16 December 2026, after the pass marks below were public. Three of the six sealed gates passed. This is not a full pass.

| Gate | Sealed test | Measured |
|---|---|---|
| G1 Hears | pass | Claim F1 0.35 (0.33 to 0.36). The deaf model scores 0.00. With another clip swapped in, F1 falls to 0.02. |
| G2 Compares | **fail** | With another unit's healthy baseline, F1 falls by 0.09 (0.08 to 0.10), to 0.26. The mark was 0.10. |
| G3 Beats hand-written rules | **fail** | It named 22% of single changes against 14% for the verifier. The gap of 8 points misses the mark of 10, it led by 10 points on 1 of 4 units, and false alarms were 17% against a limit of 15%. |
| G4 Carries information | pass | 1.72 acoustic bits (1.65 to 1.80) out of a possible 3.58. The deaf model carries none. |
| G5 Language earns its place | pass | F1 0.35 against 0.27 for the same ears with no language. Gap 0.08 (0.06 to 0.10). |
| G6 Price helps | **fail** | Priced and flat bars name the same share, 22%. |
| G7 Paying in bits helps | pass, development units only | 40 false claims against 59 at equal recall, from one run of each. |

Brackets hold 95% intervals.

**What it means.** A 135M language model can hear a known change in a factory machine it never met and put it in words. It still leans on today's sound more than on the machine's own healthy past, and it speaks too often when nothing changed. Those two failures are the work ahead, and they need many healthy recordings of the same real machines.

**It is no fault detector.** On real MIMII faults it reaches an AUC of 0.75. The frozen encoder alone, as distance from the baseline, reaches 0.79.

**Read with care.** Four units support no claim about machines in general. The English is templated, and AI helped write the wordings. The healthy clips sit in one corpus. A harmless resample of a healthy clip, an edit it never trained on, made it speak 14% of the time.

### The pass marks, as published at 14:18 Harare time, before the sealed test

A first Deze-1 language model is in training as this section is written (16 December 2026). No final test result exists yet. The marks below were fixed before training started. They go up now so the result can be held to them, pass or fail.

**The question.** Can a small language model hear a known change in a machine it never met, name it, and stay quiet when nothing changed?

**The build.** SmolLM2-135M reads a machine's healthy clips and one new clip through a frozen mn10 encoder, a fine spectrum, an envelope rhythm and loudness. It trains on MIMII 2019 (CC BY-SA 4.0): fan, pump, slider and valve. The changes are ours, added to healthy clips: tones, knocks, band shifts, level and speed. The reward and the labels come from what we added. In v0 the verifier above is a rival to beat.

**The split.** Machine ids 00 and 02 train. Id 04 is for development. Id 06, one unit of each type, is sealed and opened once. These are unheard units of machine types the model has heard. The test changes come from a second change-maker that training never uses.

**The rivals.** The same model with its hearing set to zero. A network with the same ears and no language. The verifier, tuned to the same 10% false-alarm bar, at its best of four versions.

| Gate | Passes when |
|---|---|
| G1 Hears | Claim F1 beats the deaf model by at least 0.20, and swapping in another clip leaves at most half of F1 |
| G2 Compares | Swapping in another unit's healthy baseline lowers F1 by at least 0.10 |
| G3 Beats hand-written rules | Recall at the 10% bar beats the verifier by at least 10 points on 3 of 4 units, the pooled 95% interval sits above 0, and false alarms on healthy test clips stay at or below 15% |
| G4 Carries information | Acoustic bits: the model's 95% interval sits above 0 and the deaf model's does not |
| G5 Language earns its place | F1 beats the no-language network by more than 2 points, interval above 0 |
| G6 Price helps | Pricing each kind of claim by how often healthy clips trigger it beats one flat bar on recall at 10%, interval above 0 |
| G7 Paying in bits helps | Reinforcement learning paid in bits makes at least 25% fewer false claims than plain +1 and -1 at equal recall, on development units |

G1 alone makes a first model worth citing. A full pass is G1 to G4. Every failed gate will be listed here.

**Known limits.** We wrote the changes, the grammar and one of the rivals, so only outside recordings can break that circle. Added sounds are cleaner than real faults. Healthy clips of one machine may come from one session. In an early pilot the verifier, held to the same bar, named few of the faint changes, so G3 is easier than it looks. No field recording is used. The model names changes. It does not name causes.

Files frozen at 13:36 Harare time, before the training run was pushed (SHA-256):

```
41cefe3eaef6ffe97a51416836ba59d6030678e703f18e094d88b21ac4c38b7d  spec
1337f6d0a2c85518fbc8a90efe3e48ddddfa434dea92416d58ab1f337836630e  claim grammar and scorer
479f579458d71def5c0fc62c9123204d5f5d7197e5882b348690bccb7c938a60  training and test script
1e65702db0ecb615a64ea3a217353c23d1f6c76fb05e72462dfa332c3a6eff79  logged deviations
d69a6d8fd617397e0051615f164914ec245ce632bacdc4e7ae0a5e40ae849935  training and development index
5497423e71ed2037d3b072cbc1432b753164f234d8b52d1af1a8f7e79df1fd29  sealed test index
```

## Limitations

- The public HuggingFace mirror used for evaluation holds 5 of the 7 official DCASE 2025 machine types. ToyCar and ToyTrain are missing. Every result here covers bearing, fan, gearbox, slider, and valve.
- The fault-ID head's 0.362 macro F1 reflects a source-disjoint split of a messy, mixed-provenance public corpus, not a ceiling on the method itself.
- On-device calibration with only six enrollment clips across a 960-dimensional embedding is a real, unresolved gap. A near-zero-variance dimension in that small a sample can dominate the whitened distance, and the DCASE evaluation's full-covariance estimate, run on hundreds of clips, does not validate this diagonal, six-clip approximation. A shrinkage estimator (Ledoit-Wolf) over the enrollment covariance is the direct fix, and is the next thing this recipe needs.

## Licences

Code is MIT. EfficientAT weights are MIT (fschmid56/EfficientAT). The DCASE 2025 dev set is CC BY-NC-SA 4.0 and is not redistributed here. Kaggle `zeyadzsm/engine-sounds` declares Apache-2.0. `malakragaie/car-diagnostics-dataset` has no stated licence and is used for local evaluation only. The verifier bench reads DCASE 2020 Task 2 development clips and DCASE 2024 Task 2 evaluation clips with their released ground truth from local copies; neither is redistributed here.
