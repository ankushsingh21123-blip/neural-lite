import json
from django.test import TestCase, Client
from .mlp import MLP, make_dataset, sigmoid


class MLPTests(TestCase):
    def test_sigmoid_bounds(self):
        self.assertEqual(sigmoid(-1000), 0.0)
        self.assertEqual(sigmoid(1000), 1.0)
        self.assertAlmostEqual(sigmoid(0), 0.5)

    def test_datasets_labels(self):
        for k in ("xor", "circle", "blobs"):
            d = make_dataset(k, 50)
            self.assertEqual(len(d), 50)
            self.assertTrue({y for _, y in d} <= {0, 1})

    def test_bad_kind(self):
        with self.assertRaises(ValueError):
            make_dataset("nope")

    def test_forward_range(self):
        m = MLP(2, 4)
        _, out = m.forward([0.3, -0.2])
        self.assertTrue(0 < out < 1)

    def test_loss_decreases(self):
        m = MLP(2, 6)
        losses = m.fit(make_dataset("blobs", 120), epochs=20, lr=0.1)
        self.assertLess(losses[-1], losses[0])

    def test_learns_xor(self):
        m = MLP(2, 8)
        data = make_dataset("xor", 240)
        m.fit(data[:180], epochs=200, lr=0.2)
        self.assertGreater(m.accuracy(data[180:]), 0.85)

    def test_roundtrip(self):
        m = MLP(2, 3)
        m2 = MLP.from_dict(m.to_dict())
        self.assertEqual(m.predict_proba([0.1, 0.2]), m2.predict_proba([0.1, 0.2]))


class ApiTests(TestCase):
    def setUp(self):
        self.c = Client()

    def post(self, url, d):
        return self.c.post(url, json.dumps(d), content_type="application/json")

    def test_health(self):
        self.assertEqual(self.c.get("/api/health").json()["status"], "ok")

    def test_train_and_list(self):
        r = self.post("/api/train", {"dataset": "blobs", "epochs": 20})
        self.assertEqual(r.status_code, 201)
        self.assertGreater(r.json()["test_acc"], 0.9)
        self.assertEqual(len(self.c.get("/api/runs").json()["runs"]), 1)

    def test_train_validation(self):
        self.assertEqual(self.post("/api/train", {"dataset": "bad"}).status_code, 400)
        self.assertEqual(self.post("/api/train", {"epochs": 9999}).status_code, 400)

    def test_predict(self):
        rid = self.post("/api/train", {"dataset": "blobs", "epochs": 30}).json()["id"]
        hi = self.post(f"/api/runs/{rid}/predict", {"x": 0.7, "y": 0.7}).json()
        lo = self.post(f"/api/runs/{rid}/predict", {"x": -0.7, "y": -0.7}).json()
        self.assertEqual((hi["label"], lo["label"]), (1, 0))

    def test_predict_bad_input(self):
        rid = self.post("/api/train", {"dataset": "blobs", "epochs": 5}).json()["id"]
        self.assertEqual(self.post(f"/api/runs/{rid}/predict", {"x": "a"}).status_code, 400)

    def test_run_detail_losses(self):
        rid = self.post("/api/train", {"dataset": "circle", "epochs": 10}).json()["id"]
        self.assertEqual(len(self.c.get(f"/api/runs/{rid}").json()["losses"]), 10)
