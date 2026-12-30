# 03 - Sensors

A magnetometer and a gyroscope are fitted to the tumbling spacecraft of
01. There is still no controller or estimator: the example contrasts each
sensor's clean reading with its noisy, biased one, using the IGRF14 field
from 02 as the magnetometer's truth.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/03_sensors.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/03_sensors.py
Rust: 61 samples, magnetometer + gyroscope only
final |mag reading - clean|: 2.363e-07 T (bias + noise)
final |gyro reading - clean|: 1.671e-04 rad/s (bias + noise)
```
