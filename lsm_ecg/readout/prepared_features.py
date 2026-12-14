"""A training matrix scaled once for the readout of [1] (Table 3.6)."""
import numpy
from sklearn.preprocessing import StandardScaler

from lsm_ecg.config import config
from lsm_ecg.readout import readout


class PreparedFeatures:
    """A training matrix scaled once: the scaler fitted on the training rows only (batched partial_fit, as the
    authors fit it), the scaled rows kept for every readout fitted on them.

    Use it to fit several readouts (losses, seeds) on the same rows without scaling again; transform() scales any
    other rows (the test rows) with the same scaler.

    Contract:
        Requires: counts (beats, windows, neurons) and the training rows.
        Guarantees: features are float32, in the order of rows; the scaler never sees a row that is not a training
            row."""

    def __init__(self, counts, rows):
        """Fit the scaler on the training rows batch by batch, then scale them."""
        batchSize = config.READOUT["batchSize"]
        self.scaler = StandardScaler()
        for start in range(0, len(rows), batchSize):
            self.scaler.partial_fit(readout.rates(counts, rows[start:start + batchSize]))
        self.features = numpy.concatenate(
            [self.transform(counts, rows[start:start + batchSize]) for start in range(0, len(rows), batchSize)]
        )

    def transform(self, counts, rows):
        """The rows' rates scaled with the training rows' scaler, as float32."""
        return self.scaler.transform(readout.rates(counts, rows)).astype(numpy.float32)
