# Deviations and readings of the spec

All entries were written on 16 Dec 2026, before any GPU run and before any sealed result. Times are Harare. No pass line, split or test was changed.

## Changes

| # | Time | What | Why |
|---|---|---|---|
| 1 | 11:50 | `finish()` and the phone curve run on the GPU as one filter in the frequency domain. | The CPU version would take about 2 s per batch. The filter is the same: squared gain of the same Butterworth, zero phase. The local test prints the difference from `core.finish()`. |
| 2 | 11:50 | The blind model trains its 3,000 steps with the language model unfrozen from the start. | Its audio vectors are zero, so the maps have no gradient. A frozen phase would train nothing. This helps the blind model, so it makes G1 harder. |
| 3 | 11:50 | The mel filter bank is a stored file and the log-mel code is written out. | It gives the same numbers as EfficientAT's `AugmentMelSTFT`, and a torchaudio change cannot break it. |
| 4 | 12:00 | A fourth version of the rival: the verifier limited to the five claim kinds our grammar can say. | Kinds it cannot say cost it false alarms and can never score. The rival in G3 is now the best of four. This makes G3 harder. |
| 5 | 12:00 | Not built: the verifier log inside RL (section 7, "a log only"). | RL is first in the cut order. The log decides nothing. |
| 6 | 12:00 | The smoke test uses all eight training units. | It loads exactly what the real run loads. The spec asked for two units. |

## Readings, where the spec left a choice

1. **Clips per SNR are drawn apart.** 6 dB and 0 dB each get their own 400 normals and their own roles.
2. **Kinds of change are equally likely** (tone, knock, band, level, speed), then the classes inside a kind.
3. **Phone in the tests.** Price and threshold clips keep the phone still. In every other set half the phones moved, as section 3 says. Both halves are reported.
4. **A spoken answer.** The greedy answer is kept, less any claim that does not clear the bar. If nothing is left and the clip may speak, the model gives the one claim it would make if made to open with its strongest kind. So "speaks" always means "A(x) cleared the bar".
5. **A malformed answer** counts as one false claim.
6. **Fewer than 10 of 99** becomes fewer than (n + 1) / 10 for the other points on the listening curve.
7. **Current swap.** The answer comes from another pair of the same unit whose truth differs. It is scored against this pair's truth.
8. **Claim F1** pools healthy, sham, single and multiple changes. Amplitude modulation and real faults stay out.
9. **The model's bar for G3**, flat or priced, is picked on development units and stored in `dev_results.json` before the sealed run. The rival's bar is picked on the sealed units themselves, in its favour.
10. **Checkpoint choice** uses 400 development pairs built by maker B from the 28 spare clips, so the development test clips stay out of it.
11. **Spreads in dB** are scaled by / 5, like differences. Only levels use (x + 60) / 20.
12. **LayerNorm** sits after the first linear layer of each stream, so the absolute level is not divided away before it is read.
13. **One price table per training unit and noise level** in RL.
14. **G7 at equal recall:** the arm with more true claims drops its least certain claims until both arms name the same number. Then false claims are counted.
15. **Development baseline swap** uses training unit 00 of the same type, since development units are the ones being tested.
16. **Pooling.** Claim counts are summed over units. Other measures are the mean of the units.
17. **Kinds the verifier names** are priced under its own nine names.

## Bugs found and fixed before any GPU run

- 12:30. Blind model: the gradient overflowed to NaN at the 61 zero vectors. Each norm multiplies a gradient at a zero vector by 316, and there are 61 norms. The true gradient there is zero. It is now stopped at those positions. A float64 check on two layers gave identical gradients, difference 0.0.
- 12:30. The data loader turned file references into lists and the first real batch failed. Fixed.
- Both came from a free CPU check on Kaggle (`deze-v0-cpucheck`), which is outside the spec and trains nothing that is kept.

## Not built

- The owner's bench clips (section 9). No reader exists for them yet. They carry no pass line.
- The `data` and `data_sealed` kernels ran from an earlier state of `deze_v0.py`. Their part of the script has not changed since.

## Changes after the two reviews, 13:14, before the first GPU run

No pass line changed. Entries 7, 8, 9 and 10 touch how spec sections 2, 3 and 9 are built, so they are logged here as forced changes.

| # | What | Why |
|---|---|---|
| 7 | Maker A's speed change reads from a 4x oversampled copy of the clip. The core file is untouched. | Straight-line reading cut the treble: 2.6 dB at 5,040 Hz and 3.9 dB at 6,300 Hz on average, against an exact resample of 24 real clips. Maker B loses under 0.1 dB. The model could learn "no treble loss, so no speed change". Now A loses 0.17 and 0.27 dB, worst clip 0.32. |
| 8 | Each baseline set now gets pairs of clips, one with the phone still and one moved. | Before, even baseline sets went with one phone state and odd sets with the other, so that split compared different baselines. |
| 9 | 75 more healthy clips per unit, sent through maker B's resampler up 3 percent and back. Reported only. Not in F1, not in a gate, never trained. | `core.sham()` ignores the maker, so the 75 spec shams carry maker A's mark only. They also cut 5 dB at 5,040 Hz. Maker B's peaking filter still has no sham. The card reports both. |
| 10 | The two noise levels share clip numbers. A clip reserved for price at one level is dropped from training pairs at the other (10 to 28 of 337 per unit). A development test clip is dropped from the checkpoint clips at the other level (2 to 14 of 28). | They are most likely the same recordings under different noise. The sealed test is not affected. |
| 11 | No resume. The 15-minute "last" checkpoint stays in /tmp and is lost when a run ends. Only the best is kept. | A failed train means a full repeat. Section 14 asked for both. |
| 12 | RL gradients are summed over slices of 32 answers. | One pass of 128 would not fit a T4. The gradient is the same to 5e-8 in a test. |
| 13 | A repair run, `devtest`, repeats only the development battery from saved weights. | A fault in the battery would otherwise cost a full train. |

More readings:

18. **Minutes heard** on the listening curve now count the 6 baseline clips, and the 63 price clips when the priced bar is used.
19. **Gate edges.** Differences are compared with a tolerance of 1e-9, so exactly 10 points counts as 10 points. G5 needs more than 2 points and still does.
20. **G7** needs at least one false claim in arm A. Zero against zero is no longer a pass.
21. **Recall without the fallback** of reading 4 is printed beside G3.
22. **G5 prints both models' steps.** If they differ it says "unequal training".
23. **The no-language model's rate** drops to 3e-4 at step 1,500 across its whole network, since all of it counts as maps. The spec gives that rate for the maps.
24. **Bootstrap** uses 2,000 draws everywhere, as section 9 says. The earlier code used 500 on development and at 0 dB.

## Smoke, 16 Dec 13:14 to 13:26, version 1, 0.20 GPU-hours

All nine checks passed on the first try, with script SHA-256 479f5794. The script did not change after it. Slowest side: hearing at 1.014 s per joint step, 1.69 h for 6,000 steps. That is under 2.8 h, so no steps were cut: 1,500 frozen and 4,500 joint.
