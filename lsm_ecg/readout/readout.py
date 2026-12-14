"""The readout of [1] (Table 3.6) and the per-class measures (4.1.1)."""
import numpy
import sklearn.metrics
import sklearn.utils.class_weight
from sklearn.linear_model import SGDClassifier

from lsm_ecg.config import config


def rates(counts, rows):
    """Window counts (uint8, (n, windows x neurons), window-major) of the given rows as rates: count / 20, float32."""
    return (numpy.asarray(counts[rows], numpy.float64) / config.WINDOW_STEPS).astype(numpy.float32)


def classWeights(labels, power = config.READOUT["classWeightPower"]):
    """Balanced weights n / (3 n_c), raised to the power 0.6."""
    classes = numpy.unique(labels)
    weights = sklearn.utils.class_weight.compute_class_weight(
        class_weight = "balanced",
        classes = classes,
        y = labels
    ) ** power
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def fit(preparedFeatures, labels, loss, shuffleSeed):
    """SGD (hinge for the SVM, log loss for logistic regression), L2 with alpha 1e-4, averaged, 15 epochs of
    mini-batches of 4096 in a fresh random order each epoch, class weights balanced ^ 0.6; one-vs-rest."""
    parameters = config.READOUT
    classifier = SGDClassifier(
        loss = loss,
        penalty = "l2",
        alpha = parameters["alpha"],
        fit_intercept = True,
        learning_rate = "optimal",
        max_iter = 1,
        tol = None,
        class_weight = classWeights(labels),
        average = True,
        random_state = parameters["randomState"]
    )
    classes = numpy.unique(labels)
    generator = numpy.random.default_rng(shuffleSeed)
    rowCount = len(labels)
    for epoch in range(parameters["epochs"]):
        order = generator.permutation(rowCount)
        for start in range(0, rowCount, parameters["batchSize"]):
            selected = order[start:start + parameters["batchSize"]]
            if epoch == 0 and start == 0:
                classifier.partial_fit(preparedFeatures.features[selected], labels[selected], classes = classes)
            else:
                classifier.partial_fit(preparedFeatures.features[selected], labels[selected])
    return classifier


def predict(preparedFeatures, classifier, counts, rows):
    """Predicted class (the highest one-vs-rest score) and the three scores of each row."""
    batchSize = config.READOUT["batchSize"]
    predictions, scores = [], []
    for start in range(0, len(rows), batchSize):
        features = preparedFeatures.transform(counts, rows[start:start + batchSize])
        predictions.append(classifier.predict(features))
        scores.append(classifier.decision_function(features).astype(numpy.float32))
    return numpy.concatenate(predictions).astype(numpy.int8), numpy.concatenate(scores)


def shuffleSeedOf(training):
    """The authors' seeds: 2026 for a fit on DS1, 2026 + 10 repeat + fold for a CV split."""
    if training.startswith("cv-"):
        repeat, fold = config.parseSplit(training)
        return config.READOUT["randomState"] + 10 * repeat + fold
    return config.READOUT["randomState"]


def metrics(labels, predictions):
    """Per class: recall, precision, F1, specificity, support; macro F1, recall and precision; accuracy; the
    confusion matrix (rows: true N, SVEB, VEB)."""
    confusionMatrix = sklearn.metrics.confusion_matrix(labels, predictions, labels = [0, 1, 2])
    truePositives = numpy.diag(confusionMatrix).astype(float)
    support, called, total = (
        confusionMatrix.sum(1).astype(float),
        confusionMatrix.sum(0).astype(float),
        confusionMatrix.sum()
    )
    recall = numpy.divide(truePositives, support, out = numpy.zeros(3), where = support > 0)
    precision = numpy.divide(truePositives, called, out = numpy.zeros(3), where = called > 0)
    f1 = numpy.divide(
        2 * precision * recall,
        precision + recall,
        out = numpy.zeros(3),
        where = (precision + recall) > 0
    )
    trueNegatives = total - support - (called - truePositives)
    specificity = numpy.divide(
        trueNegatives,
        trueNegatives + called - truePositives,
        out = numpy.zeros(3),
        where = (trueNegatives + called - truePositives) > 0
    )
    measures = {
        "accuracy": float(truePositives.sum() / total),
        "macro_f1": float(f1.mean()),
        "macro_recall": float(recall.mean()),
        "macro_precision": float(precision.mean()),
        "n": int(total),
        "confusion_matrix": confusionMatrix.tolist()
    }
    for i, className in enumerate(config.CLASSES):
        measures.update(
            {
                f"f1_{className}": float(f1[i]),
                f"recall_{className}": float(recall[i]),
                f"precision_{className}": float(precision[i]),
                f"specificity_{className}": float(specificity[i]),
                f"support_{className}": int(support[i])
            }
        )
    return measures
