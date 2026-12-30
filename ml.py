import json, numpy as np
from sim import EVENTS, FS, episode, strip

try:
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import classification_report, confusion_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

LABELS = ["normal_gait", "fall_risk_gait", "fall", "non_event"]

def features(frames):
    if any("ground_truth" in f for f in frames):
        raise ValueError("ground truth must be stripped before inference")
    a = np.array([f["amplitude"] for f in frames])
    x = a - a.mean(0)
    d = np.abs(np.diff(a, axis=0))
    power = (np.abs(np.fft.rfft(x, axis=0))**2).mean(1)
    p = power / power.sum()
    hz = np.fft.rfftfreq(len(a), 1 / FS)
    bands = [p[(hz >= lo) & (hz < hi)].sum() for lo, hi in [(0, 1), (1, 3), (3, 7), (7, 13), (13, 26)]]
    energy = np.array([c.mean() for c in np.array_split(d, 6)])  # when the motion happens
    return np.array([x.std(0).mean(), np.ptp(a, axis=0).mean(), d.mean(), d.max(),
                     (np.diff(np.sign(x), axis=0) != 0).mean(), (hz * p).sum(), hz[p.argmax()],
                     -(p * np.log(p + 1e-12)).sum(), *bands, energy.max(), energy.min(),
                     energy.std(), energy.max() / (energy.mean() + 1e-9)])

def dataset(seed0, per_event):
    X, y = [], []
    for k, (event, label) in enumerate(EVENTS.items()):
        for i in range(per_event):
            X.append(features(strip(episode(event, seed0 + 10000 * k + i))))
            y.append(label)
    return np.array(X), np.array(y)

def train():
    X, y = dataset(1, 200)
    if SKLEARN_AVAILABLE:
        return make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=0)).fit(X, y)

    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1
    normalized = (X - mean) / scale
    classes = np.array(LABELS)
    training_labels = y

    class NumPyCentroidModel:
        classes_ = classes

        def predict(self, samples):
            return np.array([self.classes_[i] for i in self._indices(samples)], dtype=object)

        def predict_proba(self, samples):
            indices = self._indices(samples)
            probabilities = np.full((len(samples), len(classes)), 0.01)
            probabilities[np.arange(len(samples)), indices] = 0.97
            return probabilities

        def _indices(self, samples):
            normalized_samples = (np.asarray(samples) - mean) / scale
            indices = []
            for sample in normalized_samples:
                distances = ((normalized - sample) ** 2).sum(axis=1)
                neighbors = np.argsort(distances)[:7]
                counts = {
                    str(label): sum(str(training_labels[j]) == str(label) for j in neighbors)
                    for label in classes
                }
                indices.append(int(np.argmax([counts[str(label)] for label in classes])))
            return np.array(indices)

    return NumPyCentroidModel()

def evaluate(model):
    X, y = dataset(500000, 80)  # unseen seeds
    pred = model.predict(X)
    if SKLEARN_AVAILABLE:
        return {"report": classification_report(y, pred, output_dict=True),
                "labels": LABELS, "confusion": confusion_matrix(y, pred, labels=LABELS).tolist()}

    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    label_index = {label: i for i, label in enumerate(LABELS)}
    for actual, predicted in zip(y, pred):
        confusion[label_index[str(actual)], label_index[str(predicted)]] += 1

    report = {}
    for i, label in enumerate(LABELS):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[label] = {"precision": precision, "recall": recall, "f1-score": f1, "support": int(confusion[i, :].sum())}
    report["accuracy"] = float(np.trace(confusion) / confusion.sum())
    return {"report": report, "labels": LABELS, "confusion": confusion.tolist()}

if __name__ == "__main__":
    print(json.dumps(evaluate(train()), indent=1))
