from django.contrib import admin
from .models import GeneratedResume, MasterExperience, MasterProject, MasterSkill, Profile

admin.site.register(Profile)
admin.site.register(MasterExperience)
admin.site.register(MasterProject)
admin.site.register(MasterSkill)
admin.site.register(GeneratedResume)
