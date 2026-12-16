# Deze-1 v0: code and results

Deze-1 v0 is an open acoustic language model for old machines. It reads a machine's healthy recordings and one new recording. It writes down what changed in the sound.

Weights and model card: [huggingface.co/rairo/deze-1-v0](https://huggingface.co/rairo/deze-1-v0). Pass marks, results and what they mean: the [Injini README](../README.md).

Three of the six sealed gates failed. Read the gate table before you use it.

## Listen

```bash
pip install -r deze/requirements.txt
python deze/listen.py --baseline healthy1.wav healthy2.wav healthy3.wav healthy4.wav healthy5.wav healthy6.wav --current today.wav
```

It needs 3 to 8 healthy WAV files and one new one, each 10 seconds or longer, at 16 kHz or more. Same machine, same place, same microphone. It runs on a laptop CPU. `--json` prints JSON. `--model` picks a control or an RL arm.

`listen.py` prints the model's raw answer. The speaking bar of the sealed test needs 99 more healthy clips per machine, so it is left out here. Without that bar the model made a claim on 31% of healthy clips in the sealed test.

## Files

| File | What it is |
|---|---|
| `deze_v0.py` | The training and test script, byte for byte |
| `deze_v0_core.py` | The claim grammar, the scorer and the two change-makers, byte for byte |
| `deviations.md` | Every change and every reading of the spec, byte for byte |
| `listen.py` | Inference. It calls the feature and decoding code of `deze_v0.py` |
| `push.py` | Lays out the helper files `deze_v0.py` imports. It pushes nothing |
| `mel_basis.npy` | EfficientAT's mel filter bank, stored |
| `zenodo_crc.json.gz` | Checksums of the MIMII files, read from Zenodo's own index |
| `results/` | `sealed_results.json` and its three plots. `dev_results.json`, `samples_40.txt` and `rl_dev.json` are development units |
| `tests/` | `python -m pytest deze/tests`. Synthetic audio only |

`deze_v0.py`, `deze_v0_core.py` and `deviations.md` match the SHA-256 hashes published before the sealed test. `.gitattributes` keeps git from changing their line endings.

The result files record a different script hash. On Kaggle each run used a copy of `deze_v0.py` with two lines filled in: line 5, the run's name, and line 6, the helper files it carries. Every other line is the same.

## Train it again

The script has one mode per run, set by `DEZE_RUN`. Each run reads the folders of the earlier runs under `DEZE_INPUT` and writes to `DEZE_OUT`. The original runs used Linux and two T4 GPUs on Kaggle. It has not been tried elsewhere.

1. Get the 6 dB and 0 dB files of [MIMII 2019](https://zenodo.org/records/3384388) and unpack each archive into a folder of its own name, such as `6_dB_fan/fan/id_00/normal/00000000.wav`.
2. `DEZE_RUN=data` picks the clips of units 00, 02 and 04 and checks each one. `DEZE_RUN=data_sealed` does the same for unit 06, in a separate folder.
3. `DEZE_RUN=smoke` checks the code and the speed. Training refuses to start until it passes.
4. `DEZE_RUN=train` trains the hearing model, the deaf model and the network with no language, then tests them on development units.
5. `DEZE_RUN=rl` trains the two reinforcement learning arms.
6. `DEZE_RUN=eval` opens the sealed units.

```bash
DEZE_RUN=data DEZE_INPUT=mimii DEZE_OUT=runs/data python deze/deze_v0.py
DEZE_RUN=smoke DEZE_INPUT=runs DEZE_OUT=runs/smoke python deze/deze_v0.py
DEZE_RUN=train DEZE_INPUT=runs DEZE_OUT=runs/train python deze/deze_v0.py
```

Keep the sealed folder outside `DEZE_INPUT` until `eval`. Every other run stops if it sees it. Unit 06 has now been opened, so a new model needs new sealed units.

## Licences

Code here is MIT. MIMII 2019 is CC BY-SA 4.0 and is not redistributed. The weights are CC BY-SA 4.0, see the model card.
