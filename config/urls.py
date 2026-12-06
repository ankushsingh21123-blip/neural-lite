from django.urls import path
from lab import views

urlpatterns = [
    path("", views.dashboard),
    path("api/health", views.health),
    path("api/train", views.train),
    path("api/runs", views.runs),
    path("api/runs/<int:pk>", views.run_detail),
    path("api/runs/<int:pk>/predict", views.predict),
]
