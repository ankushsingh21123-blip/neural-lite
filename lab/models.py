import json
from django.db import models
from django.utils import timezone


class Run(models.Model):
    dataset = models.CharField(max_length=20)
    hidden = models.IntegerField()
    epochs = models.IntegerField()
    lr = models.FloatField()
    train_acc = models.FloatField()
    test_acc = models.FloatField()
    losses = models.TextField()
    weights = models.TextField()
    created_at = models.DateTimeField(default=timezone.now)

    def summary(self):
        ls = json.loads(self.losses)
        return {"id": self.id, "dataset": self.dataset, "hidden": self.hidden, "epochs": self.epochs,
                "lr": self.lr, "train_acc": round(self.train_acc, 4), "test_acc": round(self.test_acc, 4),
                "first_loss": round(ls[0], 4), "final_loss": round(ls[-1], 4)}
