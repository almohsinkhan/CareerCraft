from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('tailor/', views.tailor_resume, name='tailor_resume'),
    path('resume/<int:resume_id>/', views.resume_detail, name='resume_detail'),
    path('resume/<int:resume_id>/pdf/', views.generate_pdf, name='generate_pdf'),
]
