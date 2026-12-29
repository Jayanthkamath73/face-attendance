"""Measure our face comparison on the LFW pairs dataset.

The cut-off is chosen on the train part and measured on the test part. The
standard 10-fold test on 6,000 pairs lets us compare with published results.
Only totals and one chart are saved: no photos, names or face numbers.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.datasets import fetch_lfw_pairs, get_data_home

from face_comparer import SAME_PERSON_CUTOFF, FaceComparer
from face_detector import FaceDetector

matplotlib.use("Agg")  # draw to a file, without opening a window
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_FOLDER = Path(__file__).parent / "results"
PAIR_LISTS = {
    "train": "pairsDevTrain.txt",
    "test": "pairsDevTest.txt",
    "10-fold": "pairs.txt",
}
FOLD_SIZE = 600  # the 10-fold list has 10 groups of 600 pairs, in order
WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2 - 1))


def download_lfw():
    """Let scikit-learn download LFW if needed, and return its folder."""
    fetch_lfw_pairs(subset="test", funneled=False)
    return Path(get_data_home()) / "lfw_home"


def read_pairs(folder, part):
    """Return a list of (photo path, photo path), and which are the same person."""
    pairs, same = [], []
    for line in (folder / PAIR_LISTS[part]).read_text("utf-8").splitlines():
        words = line.split("\t")
        if len(words) == 3:  # name, photo number, photo number
            name, first, second = words
            other_name = name
        elif len(words) == 4:  # name, photo number, other name, photo number
            name, first, other_name, second = words
        else:
            continue  # the first line only says how many pairs there are
        pairs.append(
            (photo_path(folder, name, first), photo_path(folder, other_name, second))
        )
        same.append(len(words) == 3)
    return pairs, np.array(same)


def photo_path(folder, name, number):
    return str(folder / "lfw" / name / f"{name}_{int(number):04d}.jpg")


def middle_face(faces, photo):
    """Return the face nearest the middle: LFW is about the person there."""
    height, width = photo.shape[:2]

    def distance(face):
        x, y, face_width, face_height = face[:4]
        return np.hypot(
            x + face_width / 2 - width / 2, y + face_height / 2 - height / 2
        )

    return min(faces, key=distance)


def start_worker():
    """Give each worker its own models."""
    global detector, comparer
    cv2.setNumThreads(2)
    detector, comparer = FaceDetector(), FaceComparer()


def read_face(path):
    """Return the path and the middle face's numbers, or None without a face."""
    photo = cv2.imread(path)  # full size, in colour
    if photo is None:
        raise OSError(f"Could not open {path}")
    faces = detector.detect(photo)
    if not faces:
        return path, None
    return path, comparer.face_numbers(photo, middle_face(faces, photo))


def read_faces(paths):
    """Read each different photo once. The numbers stay in memory only."""
    with Pool(WORKERS, start_worker) as pool:
        return dict(pool.imap_unordered(read_face, sorted(paths), chunksize=20))


def score_pairs(pairs, numbers, comparer):
    """Score every pair, with NaN when a face is missing."""
    return np.array(
        [
            np.nan
            if numbers[first] is None or numbers[second] is None
            else comparer.sface.match(
                numbers[first], numbers[second], cv2.FaceRecognizerSF_FR_COSINE
            )
            for first, second in pairs
        ]
    )


def count_errors(scores, same, cutoff):
    """Return (false accepts, false rejects)."""
    accepted = scores >= cutoff
    return int((accepted & ~same).sum()), int((~accepted & same).sum())


def error_rates(scores, same, cutoff):
    """Return (false accept rate, false reject rate), from 0 to 1."""
    false_accepts, false_rejects = count_errors(scores, same, cutoff)
    return false_accepts / (~same).sum(), false_rejects / same.sum()


def best_cutoff(scores, same):
    """Return the cut-off with the lowest average of the two error rates."""
    ordered = np.unique(scores)
    halfway = (ordered[:-1] + ordered[1:]) / 2
    averages = [sum(error_rates(scores, same, c)) / 2 for c in halfway]
    ties = halfway[np.isclose(averages, min(averages))]
    return round(float(ties[len(ties) // 2]), 3)


def ten_fold_accuracy(scores, same):
    """Choose the cut-off on nine folds, test on the tenth, and take turns.

    Return the average accuracy, and the lowest and highest cut-off chosen.
    """
    folds = np.arange(len(scores)) // FOLD_SIZE
    usable = ~np.isnan(scores)
    accuracies, cutoffs = [], []
    for fold in np.unique(folds):
        train, test = usable & (folds != fold), usable & (folds == fold)
        cutoff = best_cutoff(scores[train], same[train])
        cutoffs.append(cutoff)
        accuracies.append(accuracy(scores[test], same[test], cutoff))
    return float(np.mean(accuracies)), min(cutoffs), max(cutoffs)


def accuracy(scores, same, cutoff):
    return float(((scores >= cutoff) == same).mean())


def report(scores, same, cutoffs, face_found, train_pairs_used):
    """Write the results as Markdown. Pairs without two faces are left out."""
    usable = ~np.isnan(scores)
    used_scores, used_same = scores[usable], same[usable]
    same_total, different_total = int(used_same.sum()), int((~used_same).sum())
    no_face = sum(not found for found in face_found.values())
    lines = [
        "# Face comparison accuracy on LFW",
        "",
        f"The best cut-off was chosen on {train_pairs_used} train pairs. "
        f"This table and the chart use {len(used_scores)} different test pairs.",
        "",
        "| Cut-off | False accept rate | False reject rate | Average |",
        "|---|---|---|---|",
    ]
    for name, cutoff in cutoffs.items():
        accepts, rejects = count_errors(used_scores, used_same, cutoff)
        accept_rate, reject_rate = error_rates(used_scores, used_same, cutoff)
        lines.append(
            f"| {name}: {cutoff:.3f} "
            f"| {accept_rate:.2%} ({accepts} of {different_total}) "
            f"| {reject_rate:.2%} ({rejects} of {same_total}) "
            f"| {(accept_rate + reject_rate) / 2:.2%} |"
        )
    lines += [
        "",
        f"- No face found: {no_face} of {len(face_found)} different test photos.",
        f"- Test pairs left out because of that: {int((~usable).sum())} "
        f"of {len(scores)} ({int((~usable & same).sum())} same person, "
        f"{int((~usable & ~same).sum())} different people).",
        "- False accept: different people called the same person.",
        "- False reject: the same person called different people.",
        "",
    ]
    return "\n".join(lines)


def ten_fold_report(scores, same, face_found):
    """Write the 10-fold results as Markdown."""
    average, lowest, highest = ten_fold_accuracy(scores, same)
    usable = ~np.isnan(scores)
    used_scores, used_same = scores[usable], same[usable]
    accepts, rejects = count_errors(used_scores, used_same, SAME_PERSON_CUTOFF)
    fixed = accuracy(used_scores, used_same, SAME_PERSON_CUTOFF)
    no_face = sum(not found for found in face_found.values())
    return "\n".join(
        [
            f"## Standard 10-fold test ({len(scores)} pairs)",
            "",
            f"- Correct, choosing a cut-off for each fold: {average:.2%} "
            f"(cut-offs from {lowest:.3f} to {highest:.3f}).",
            f"- Correct with our {SAME_PERSON_CUTOFF}: {fixed:.2%}.",
            f"- False accepts with our cut-off: {accepts} of {(~used_same).sum()}.",
            f"- False rejects with our cut-off: {rejects} of {used_same.sum()}.",
            f"- No face found: {no_face} of {len(face_found)} different photos.",
            f"- Pairs left out because of that: {(~usable).sum()}.",
            "",
        ]
    )


def draw_chart(scores, same, cutoffs, path):
    """Draw both error rates at every cut-off, with a line at each of ours."""
    grid = np.linspace(-0.2, 1, 601)
    rates = np.array([error_rates(scores, same, c) for c in grid]) * 100
    figure, axes = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for column, name, colour in (
        (0, "False accept rate", "#257de0"),
        (1, "False reject rate", "#f47230"),
    ):
        axes.plot(grid, rates[:, column], color=colour, linewidth=2, label=name)

    # Put the two names on the outer sides, so they never overlap.
    ordered = sorted(cutoffs.items(), key=lambda item: item[1])
    for (name, cutoff), side in zip(ordered, ("right", "left")):
        axes.axvline(cutoff, color="#666666", linewidth=1, linestyle="--")
        axes.annotate(
            f"{name}\n{cutoff:.3f}",
            (cutoff, 92),
            xytext=(-6 if side == "right" else 6, 0),
            textcoords="offset points",
            ha=side,
            va="top",
            color="#191919",
        )

    axes.set(
        title="Errors on the LFW test pairs at each cut-off",
        xlabel="Cut-off (higher is stricter)",
        ylabel="Error rate (%)",
        xlim=(grid[0], grid[-1]),
        ylim=(0, 100),
    )
    axes.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="center right")
    figure.savefig(path, metadata={"Date": None})
    plt.close(figure)


def main():
    try:
        FaceDetector()  # stop early if a model is missing
        comparer = FaceComparer()
    except FileNotFoundError as error:
        print(error)
        return 1

    print("Getting LFW. The first time, this downloads about 200 MB...")
    folder = download_lfw()
    parts = {part: read_pairs(folder, part) for part in PAIR_LISTS}
    photos = {
        part: {path for pair in pairs for path in pair}
        for part, (pairs, _) in parts.items()
    }
    if photos["train"] & photos["test"]:
        print("Stopped: some photos are in both the train and test parts.")
        return 1

    print("Finding and comparing faces...")
    numbers = read_faces(set.union(*photos.values()))
    scores = {
        part: score_pairs(pairs, numbers, comparer)
        for part, (pairs, _) in parts.items()
    }
    found = {
        part: {path: numbers[path] is not None for path in paths}
        for part, paths in photos.items()
    }

    train_scores, train_same = scores["train"], parts["train"][1]
    test_scores, test_same = scores["test"], parts["test"][1]
    usable = ~np.isnan(train_scores)
    cutoffs = {
        "Ours": SAME_PERSON_CUTOFF,
        "Best on train": best_cutoff(train_scores[usable], train_same[usable]),
    }
    text = report(test_scores, test_same, cutoffs, found["test"], int(usable.sum()))
    text += "\n" + ten_fold_report(
        scores["10-fold"], parts["10-fold"][1], found["10-fold"]
    )
    RESULTS_FOLDER.mkdir(exist_ok=True)
    (RESULTS_FOLDER / "accuracy.md").write_text(text)
    usable = ~np.isnan(test_scores)
    draw_chart(
        test_scores[usable], test_same[usable], cutoffs, RESULTS_FOLDER / "accuracy.svg"
    )
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
