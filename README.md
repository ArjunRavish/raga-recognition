# Raga recognition from short recordings

A raga is the melodic framework behind a piece of Indian classical music: which notes it uses and how the melody moves between them. Two ragas can share the same notes and still sound different. Trained listeners can often name one within a few phrases.

This project does that for Carnatic (South Indian) music. The goal is to name the raga in a short clip and say "not sure" when the evidence is weak. It is in progress; [PLAN.md](PLAN.md) has the steps and a dated log.

## Results so far

The baseline model names the right raga out of 40 for 84.8% of full recordings, with the test artist and song hidden from training. Guessing would be right 2.5% of the time.

| Hidden from training | Correct raga | 95% range | Correct raga in top three |
| --- | --- | --- | --- |
| The recording only | 86.9% | 82.7 to 90.3 | 96.0% |
| Everything by the same artist | 86.2% | 82.3 to 89.5 | 96.2% |
| Every version of the same song | 85.6% | 81.4 to 89.1 | 95.6% |
| Both artist and song | 84.8% | 81.0 to 88.1 | 95.6% |

`ragarec-baseline` reproduces this table and writes the [report](reports/baseline.md).

Short clips are much harder, and improving them is the point of the project. With the test artist and song hidden:

| Clip length | Correct raga | 95% range | Correct raga in top three |
| --- | --- | --- | --- |
| 15 seconds | 38.8% | 36.4 to 41.0 | 62.6% |
| 30 seconds | 49.3% | 46.4 to 51.9 | 73.6% |
| 1 minute | 60.5% | 57.5 to 63.3 | 81.6% |
| 2 minutes | 71.6% | 68.5 to 74.7 | 87.7% |
| 5 minutes | 81.4% | 78.2 to 84.6 | 93.1% |

`ragarec-clips` reproduces this one from 20 random clips per recording and length: see the [report](reports/short_clips.md).

Training the same model on clips instead of full recordings did not help: 30-second clips fell by 2.8 points (95% range 2.3 to 3.4). The [comparison](reports/clip_training.md) covers every length.

The ranges show how far a score could move with other artists. They come from resampling the 63 artists as whole groups, because recordings by one artist tend to succeed or fail together.

## How it works

1. **Pitch:** the dataset gives the melody's pitch every 4.4 milliseconds and each performer's tonic, the home note. Pitch becomes a position within the octave above that tonic, so high and low voices can be compared.
2. **Melody map:** a 60 by 60 grid counts where the melody is now against where it was 0.3 seconds earlier. This captures movement as well as notes. The idea comes from the time-delayed melody surfaces of Gulati et al. (ISMIR 2016).
3. **Baseline model:** the maps for each raga are averaged, and a new recording gets the raga with the most similar average.
4. **Fair tests:** versions of a song are matched across spellings, and the program stops if a test artist or song reaches training.

## Run it

```
pip install -e ".[dev]"
pytest
ragarec-download    # about 400 MB, saved in data/raw
ragarec-quality     # checks the data and writes a report
ragarec-features    # builds one melody map per recording
ragarec-songs       # groups versions of the same song
ragarec-splits      # keeps test artists and songs out of training
ragarec-baseline    # tests the baseline on full recordings
ragarec-clips       # tests it on clips of 15 seconds to 5 minutes
ragarec-clip-training    # compares training on clips with full recordings
```

## Data

[CompMusic Indian Art Music Raga Recognition Dataset (features)](https://zenodo.org/records/7278506), CC BY 4.0: 480 Carnatic recordings, 12 for each of 40 ragas, 124 hours by 63 artists. The data is not stored in this repository. The latest check found no errors and one warning: see the [data quality report](reports/data_quality.md).

Known limits: the pitch was already extracted by the dataset's authors, so live audio is untested, and song matches come from titles and have not been checked by ear.
