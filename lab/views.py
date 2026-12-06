import json
from django.http import JsonResponse, HttpResponseBadRequest
from django.shortcuts import render, get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from .mlp import MLP, make_dataset
from .models import Run


def health(request):
    return JsonResponse({"status": "ok", "service": "neural-lite"})


def dashboard(request):
    return render(request, "dashboard.html")


@csrf_exempt
def train(request):
    if request.method != "POST":
        return HttpResponseBadRequest("method not allowed")
    try:
        body = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return HttpResponseBadRequest("invalid JSON")
    kind = body.get("dataset", "xor")
    try:
        hidden = int(body.get("hidden", 6))
        epochs = int(body.get("epochs", 60))
        lr = float(body.get("lr", 0.1))
    except (TypeError, ValueError):
        return HttpResponseBadRequest("hidden/epochs must be integers, lr a number")
    if not (1 <= hidden <= 32 and 1 <= epochs <= 200 and 0 < lr <= 1):
        return HttpResponseBadRequest("hidden 1-32, epochs 1-200, lr in (0,1]")
    try:
        data = make_dataset(kind, 240)
    except ValueError as e:
        return HttpResponseBadRequest(str(e))
    train_set, test_set = data[:180], data[180:]
    m = MLP(2, hidden)
    losses = m.fit(train_set, epochs=epochs, lr=lr)
    run = Run.objects.create(dataset=kind, hidden=hidden, epochs=epochs, lr=lr,
                             train_acc=m.accuracy(train_set), test_acc=m.accuracy(test_set),
                             losses=json.dumps(losses), weights=json.dumps(m.to_dict()))
    return JsonResponse(run.summary(), status=201)


def runs(request):
    return JsonResponse({"runs": [r.summary() for r in Run.objects.order_by("-id")[:20]]})


def run_detail(request, pk):
    r = get_object_or_404(Run, pk=pk)
    d = r.summary()
    d["losses"] = json.loads(r.losses)
    return JsonResponse(d)


@csrf_exempt
def predict(request, pk):
    if request.method != "POST":
        return HttpResponseBadRequest("method not allowed")
    r = get_object_or_404(Run, pk=pk)
    try:
        body = json.loads(request.body or "{}")
        x = [float(body["x"]), float(body["y"])]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return HttpResponseBadRequest("send numeric x and y")
    p = MLP.from_dict(json.loads(r.weights)).predict_proba(x)
    return JsonResponse({"probability": round(p, 4), "label": int(p >= 0.5)})
