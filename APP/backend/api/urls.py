from django.urls import path

from . import views

urlpatterns = [
    path("models", views.ModelsView.as_view()),
    path("articles/parse", views.ParseView.as_view()),
    path("analyze", views.AnalyzeView.as_view()),
    path("predict", views.PredictView.as_view()),
    path("decide", views.DecideView.as_view()),
]
