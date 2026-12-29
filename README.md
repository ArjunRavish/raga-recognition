# Raga recognition from short recordings

Goal: name the raga in a short Carnatic recording, and say "not sure" when the evidence is weak.

A first experiment (December 23, 2026) on 480 recordings across 40 ragas, with the test artist and song removed from training:

| Clip length | Correct raga | Correct raga in top three |
| --- | --- | --- |
| 15 seconds | 38% | 62% |
| 30 seconds | 49% | 73% |
| 1 minute | 62% | 82% |
| 2 minutes | 71% | 88% |
| 5 minutes | 82% | 94% |
| Full recording | 85% | not measured |

The aim is to raise the short-clip rows. The code that reproduces this table arrives in steps 1 to 8 of [PLAN.md](PLAN.md).

## Run it

```
pip install -e ".[dev]"
pytest
ragarec-download    # about 400 MB, saved in data/raw
ragarec-quality     # checks the data and writes a report
ragarec-features    # builds one melody map per recording
ragarec-songs       # groups versions of the same song
ragarec-splits      # keeps test artists and songs out of training
```

The latest check found no errors: see the [data quality report](reports/data_quality.md).

Data: [CompMusic Indian Art Music Raga Recognition Dataset (features)](https://zenodo.org/records/7278506), CC BY 4.0. The data is not stored in this repository.
