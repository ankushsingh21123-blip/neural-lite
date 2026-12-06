# Neural Lite

A multi-layer perceptron written from scratch in pure Python: tanh hidden layer, sigmoid output, cross-entropy loss, backpropagation with SGD. No numpy, no ML libraries.

- Synthetic datasets: XOR, concentric circle, two blobs
- Train via API, runs (hyperparameters, accuracies, loss curve, weights) stored in SQLite
- Predict with any stored run
- Dashboard page to train and inspect results

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/health | liveness |
| POST | /api/train | `{dataset, hidden, epochs, lr}` train and store a run |
| GET | /api/runs | latest runs |
| GET | /api/runs/<id> | run with loss curve |
| POST | /api/runs/<id>/predict | `{x, y}` probability and label |

Tests: `python manage.py test` (13 tests, includes learning XOR and loss decrease).
Deployed on Vercel's Python runtime (SQLite at DB_PATH).
