# Face attendance

This project finds faces on a webcam with YuNet and compares them with SFace.
It does not record attendance yet.

## Run the app

```shell
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_model.py
.venv/bin/python main.py
```

Press R to remember the largest face, C to forget it and Q to quit.
The remembered face is kept in memory only and is never saved.

## How accurate is it?

We tested it on LFW, a public set of photos of well-known people.
Our cut-off is 0.363: a score at or above it means "same person".

| Test | Result |
|---|---|
| Standard 10-fold test, 6,000 pairs, cut-off chosen for each fold | 99.32% correct |
| Same 6,000 pairs with our fixed 0.363 | 99.20% correct |
| Different people called the same (false accepts) at 0.363 | 2 of 3,000 (0.07%) |
| Same person called different (false rejects) at 0.363 | 46 of 3,000 (1.53%) |
| Photos where no face was found | 0 of 7,701 |

OpenCV reports 99.40% for SFace on the 10-fold test, so our result is close.

We also chose a cut-off on 2,200 pairs and tested it on 1,000 others. It was
0.343, and its average error was the same as ours (1.10%), so we kept 0.363.
See the [full results](results/accuracy.md) and the [chart](results/accuracy.svg).

## Limits

- **Not a webcam test.** LFW is mostly news photos. Your camera, light and
  distance may give worse results.
- **Rare mistakes add up.** Checking one face against many people gives more
  chances for a false accept than checking one pair.
- **Hard photos fail more.** Many rejected pairs had sunglasses, hats, hands on
  the face or people looking away.
- **The face choice is different.** The test uses the face nearest the middle,
  because LFW is about that person. The app remembers the largest face.
- **0.363 may look a little too good here.** OpenCV also chose it using LFW.
- **Not checked for fairness.** We did not measure if some groups of people get
  more mistakes than others.
- **It can be tricked.** The app does not check if a face is a real person or
  just a photo.

## Measure it again

```shell
.venv/bin/pip install -r requirements-accuracy.txt
.venv/bin/python measure_accuracy.py
```

The first run downloads about 200 MB to `~/scikit_learn_data`, outside this
project. Only the totals and the chart are saved in `results/`.

## Run the tests

```shell
.venv/bin/pip install -r requirements-accuracy.txt
.venv/bin/python -m unittest
```
