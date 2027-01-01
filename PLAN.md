# Raga project: build plan and log

Built in small steps, one at a time.

## Steps
- [x] Dec 23: baseline experiment (85% on full recordings, 49% on 30-second clips, unseen artists and songs)
- [x] 1. Repo skeleton: README, package layout, config, dataset download module, first test
- [x] 2. Load pitch and tonic, convert to position within the octave, tests
- [x] 3. Data quality checks and a one-page report on the 480 recordings
- [x] 4. Melody map features, saved as versioned tables
- [x] 5. Song matching table, with a list to check by ear
- [x] 6. Unseen artist and song splits, with tests that fail on leakage
- [x] 7. Baseline model; one command reproduces the Dec 23 full-recording results
- [x] 8. Short-clip evaluation at 15, 30, 60, 120 and 300 seconds
- [x] 9. Confidence intervals that resample whole artists
- [x] 10. Train the baseline on clips instead of full recordings; compare
- [ ] 11. Which ragas get confused, and whether the mistakes make musical sense
- [ ] 12. Automated tests and one-command pipeline run
- [ ] 13. Results chart and README write-up of findings so far
- [ ] 14. PyTorch data loader for short pitch sequences
- [ ] 15. Small sequence model, trained on CPU-sized data; compare with baseline
- [ ] 16. Ablations: which inputs and clip lengths matter
- [ ] 17. Confidence calibration and the "not sure" option
- [ ] 18. Pitch extraction from raw audio
- [ ] 19. Tonic estimation from raw audio
- [ ] 20. Measure the loss from live audio against prepared pitch files
- [ ] 21. API that takes a clip and returns the top three ragas or "not sure"
- [ ] 22. Web page to record or upload a clip
- [ ] 23. Docker image, API tests, deployment instructions
- [ ] 24. Request logging, speed measurement, load test
- [ ] 25. Pretrained audio model comparison (skip if too slow without a GPU)
- [ ] 26. Field test kit: consent text, recording instructions, scoring script
- [ ] 27. Final write-up, demo script, resume bullets from measured results only

## Log
- 2026-12-23, step 1: package layout, configuration and a downloader that fetches only the needed files. Choice: Hindustani files are skipped because the project covers Carnatic music.
- 2026-12-24, step 2: loader that turns pitch in Hz into a position within the octave above each singer's tonic. Checked on all 480 recordings: 40 ragas, 64 artists, 124.0 hours, 100.4 million readings at a steady 4.4 ms, 74% voiced on average (61% to 86%). Choice: octaves are folded together, and silence is kept as a gap instead of being filled in.
- 2026-12-24, fix to step 1: the first full download failed at 317 of 480 pitch files because the server limits request rates. The downloader now waits as long as the server asks, and the rerun picked up where it stopped and finished.
- 2026-12-25, step 3: data quality checks and [report](reports/data_quality.md). No errors: 12 recordings per raga, evenly spaced readings, no duplicates. One warning: "Naada Bindu Kalaadi" by M. S. Subbulakshmi matches its raga far better when moved up 490 cents, so the singer's Sa seems to sit about a fourth below the listed tonic. Choice: it stays in the dataset, because dropping hard cases would flatter the results.
- 2026-12-26, step 4: one melody map per recording, saved as a Parquet table (6.9 MB, down from about 100 million pitch readings). The file name carries an id made from the settings, so results from different settings can't be mixed up. Checked against the December 23 experiment: the same nearest-average model still scores 86.9% when one recording is held out. Choice: 60 positions per octave (20 cents each) and a 0.3 second delay, the settings already used in that experiment.
- 2026-12-27, step 5: song matching within each raga, with [every match listed](reports/song_matches.md) and a file for corrections. The 480 recordings cover 363 songs, and 204 recordings have another version of the same song. Identical titles alone would find 88 of those. This is stricter than the December 23 experiment, which found 161. Choice: doubtful pairs count as matches, because a wrong match only costs a little training data while a missed one lets a test song leak into training. Matches come from titles and have not been checked by ear.
- 2026-12-28, step 6: splits that keep test artists and songs out of training, with tests that fail if anything leaks. Fast models are tested one recording at a time; slower ones use [eight artist folds](labels/folds.csv) with 58 to 68 test recordings each, 375 to 398 for training and at least 5 per raga. Found on the way: the dataset spells one singer, Tanjore S. Kalyanaraman, two ways, so there are 63 artists, not 64. Choice: eight folds instead of five, because five left one raga with only 3 training recordings.
- 2026-12-29, step 7: the baseline model and `ragarec-baseline`, which tests it four ways and writes a [report](reports/baseline.md). It scores 86.9% with only the test recording hidden and 84.8% with its artist and song hidden too. The December 23 experiment gave 86.9% and 85.2%; the second number moved because song matching has been stricter since step 5 and hides more recordings. Choice: ties count against the model, so it never gets credit for being undecided. The README now explains what a raga is and how the model works.
- 2026-12-30, step 8: `ragarec-clips` tests the baseline on clips of 15 seconds to 5 minutes, with the clip's artist and song hidden from training, and writes a [report](reports/short_clips.md). Thirty-second clips score 49.3% and five-minute clips 81.4%, against 84.8% for full recordings. Choice: 20 clips per recording and length instead of the 5 used on December 23. Repeating the test with other random clips moved the one-minute score by 3.4 points with 5 clips (nine runs) and 1.4 points with 20 (six runs), and small improvements would be lost in the larger swing. Five-minute clips cover only the 404 recordings long enough for them.
- 2026-12-31, step 9: every score now has a 95% range, made by resampling whole artists 10,000 times. Thirty-second clips score 49.3%, with a range of 46.4 to 51.9. Treating the 9,600 clips as unrelated would have given about 1 point either side, which claims far too much certainty. Hiding the artist and song costs 2.1 points on the same recordings (range 0.4 to 3.6), so the drop is small but probably real. Choice: models will be compared by their difference on the same clips, because two overlapping ranges can hide a real improvement.
- 2027-01-01, step 10: trained the baseline on clips of the tested length and [compared it](reports/clip_training.md) with full-recording training on the same test clips. Clips made it worse or no better: down 2.1 points at 15 seconds, 2.8 at 30, and no change at five minutes. A likely reason, not tested, is that 20 short clips cover only part of a recording, so each raga's average is built from less music. Choice: the baseline keeps training on full recordings. Gains on short clips will have to come from a model that uses more than an average, which starts at step 14.
