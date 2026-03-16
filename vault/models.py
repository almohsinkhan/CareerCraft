from django.db import models


class Profile(models.Model):
    full_name = models.CharField(max_length=255)
    email = models.EmailField()
    phone = models.CharField(max_length=50)
    location = models.CharField(max_length=255, blank=True)
    headline = models.CharField(max_length=255, blank=True)
    linkedin_url = models.URLField(blank=True)
    github_url = models.URLField(blank=True)

    def __str__(self):
        return self.full_name


class MasterExperience(models.Model):
    company = models.CharField(max_length=255)
    role = models.CharField(max_length=255)
    location = models.CharField(max_length=255, blank=True)
    start_date = models.DateField()
    end_date = models.DateField(null=True, blank=True)
    description = models.TextField(help_text="Detailed description of responsibilities and achievements.")

    def __str__(self):
        return f"{self.role} at {self.company}"

class MasterProject(models.Model):
    title = models.CharField(max_length=255)
    tech_stack = models.CharField(max_length=500, help_text="Comma-separated list of technologies used.")
    description = models.TextField(help_text="Long description of the project.")
    link = models.URLField(blank=True, null=True)
    github_repo_id = models.BigIntegerField(blank=True, null=True, unique=True)
    github_username = models.CharField(max_length=255, blank=True)

    def __str__(self):
        return self.title

class MasterSkill(models.Model):
    CATEGORY_CHOICES = [
        ("Soft Skill", "Soft Skill"),
        ("Hard Skill", "Hard Skill"),
        ("Tool", "Tool"),
    ]

    name = models.CharField(max_length=100)
    category = models.CharField(max_length=100, choices=CATEGORY_CHOICES)
    proficiency_level = models.CharField(max_length=50, help_text="e.g., Beginner, Intermediate, Expert")

    def __str__(self):
        return self.name

class GeneratedResume(models.Model):
    job_description = models.TextField()
    generated_content = models.JSONField(help_text="Stores the structured output of the generated resume.")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Resume generated on {self.created_at.strftime('%Y-%m-%d %H:%M')}"
