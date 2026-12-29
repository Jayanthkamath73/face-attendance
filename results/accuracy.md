# Face comparison accuracy on LFW

The best cut-off was chosen on 2200 train pairs. This table and the chart use 1000 different test pairs.

| Cut-off | False accept rate | False reject rate | Average |
|---|---|---|---|
| Ours: 0.363 | 0.00% (0 of 500) | 2.20% (11 of 500) | 1.10% |
| Best on train: 0.343 | 0.20% (1 of 500) | 2.00% (10 of 500) | 1.10% |

- No face found: 0 of 1549 different test photos.
- Test pairs left out because of that: 0 of 1000 (0 same person, 0 different people).
- False accept: different people called the same person.
- False reject: the same person called different people.

## Standard 10-fold test (6000 pairs)

- Correct, choosing a cut-off for each fold: 99.32% (cut-offs from 0.308 to 0.333).
- Correct with our 0.363: 99.20%.
- False accepts with our cut-off: 2 of 3000.
- False rejects with our cut-off: 46 of 3000.
- No face found: 0 of 7701 different photos.
- Pairs left out because of that: 0.
