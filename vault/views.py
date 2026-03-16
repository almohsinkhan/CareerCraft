from django.contrib import messages
from django.db.utils import OperationalError, ProgrammingError
from django.shortcuts import render, redirect, get_object_or_404
from django.http import HttpResponse
from .models import GeneratedResume, MasterExperience, MasterProject, MasterSkill, Profile
from services.ai_engine import analyze_job_match, generate_tailored_resume
from services.github_importer import GitHubImportError, import_public_repositories
from services.vector_store import add_to_vector_store
from langchain_core.documents import Document


def _get_profile():
    try:
        return Profile.objects.order_by("id").first()
    except (OperationalError, ProgrammingError):
        return None


def _safe_queryset(model, ordering=None):
    try:
        queryset = model.objects.all()
        if ordering:
            queryset = queryset.order_by(*ordering)
        return list(queryset)
    except (OperationalError, ProgrammingError):
        return []


def _project_signature(title, tech_stack="", link=""):
    return (
        (title or "").strip().lower(),
        (link or "").strip().lower(),
        (tech_stack or "").strip().lower(),
    )


def _dedupe_projects(projects):
    unique_projects = []
    seen_signatures = set()
    for project in projects:
        signature = _project_signature(
            getattr(project, "title", ""),
            getattr(project, "tech_stack", ""),
            getattr(project, "link", ""),
        )
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        unique_projects.append(project)
    return unique_projects


def dashboard(request):
    if request.method == "POST":
        item_type = request.POST.get("type")

        try:
            if item_type == "profile":
                profile = _get_profile()
                payload = {
                    "full_name": request.POST.get("full_name"),
                    "email": request.POST.get("email"),
                    "phone": request.POST.get("phone"),
                    "location": request.POST.get("location", ""),
                    "headline": request.POST.get("headline", ""),
                    "linkedin_url": request.POST.get("linkedin_url", ""),
                    "github_url": request.POST.get("github_url", ""),
                }
                if profile:
                    for field, value in payload.items():
                        setattr(profile, field, value)
                    profile.save()
                else:
                    Profile.objects.create(**payload)
                messages.success(request, "Profile saved.")

            elif item_type == "experience":
                exp = MasterExperience.objects.create(
                    company=request.POST.get("company"),
                    role=request.POST.get("role"),
                    location=request.POST.get("location", ""),
                    start_date=request.POST.get("start_date"),
                    end_date=request.POST.get("end_date") or None,
                    description=request.POST.get("description")
                )
                doc = Document(
                    page_content=f"Role: {exp.role}\\nCompany: {exp.company}\\nLocation: {exp.location}\\nDescription: {exp.description}",
                    metadata={"type": "experience", "title": exp.role, "id": str(exp.id)}
                )
                add_to_vector_store([doc])
                messages.success(request, "Experience saved.")

            elif item_type == "project":
                project_data = {
                    "title": request.POST.get("title"),
                    "tech_stack": request.POST.get("tech_stack"),
                    "description": request.POST.get("description"),
                    "link": request.POST.get("link"),
                }
                existing_project = MasterProject.objects.filter(
                    title__iexact=project_data["title"],
                    tech_stack__iexact=project_data["tech_stack"],
                    link=project_data["link"],
                ).first()
                if existing_project:
                    for field, value in project_data.items():
                        setattr(existing_project, field, value)
                    existing_project.save()
                    proj = existing_project
                    messages.info(request, "That project already existed, so it was updated instead of duplicated.")
                else:
                    proj = MasterProject.objects.create(**project_data)
                    messages.success(request, "Project saved.")
                doc = Document(
                    page_content=f"Project: {proj.title}\\nTech Stack: {proj.tech_stack}\\nDescription: {proj.description}",
                    metadata={"type": "project", "title": proj.title, "id": str(proj.id)}
                )
                add_to_vector_store([doc])

            elif item_type == "skill":
                MasterSkill.objects.create(
                    name=request.POST.get("name"),
                    category=request.POST.get("category"),
                    proficiency_level=request.POST.get("proficiency_level")
                )
                messages.success(request, "Skill saved.")

            elif item_type == "github_import":
                username = request.POST.get("github_username", "").strip()
                try:
                    result = import_public_repositories(username)
                    messages.success(
                        request,
                        f"Imported {result['imported']} repositories from @{username}. Skipped {result['skipped']} forked repositories.",
                    )
                except GitHubImportError as exc:
                    messages.error(request, str(exc))
                except Exception:
                    messages.error(request, "GitHub import failed unexpectedly. Check the server logs for details.")
        except (OperationalError, ProgrammingError):
            messages.error(
                request,
                "Database schema is not up to date. Run `python manage.py migrate` before saving data.",
            )
            
        return redirect('dashboard')

    profile = _get_profile()
    experiences = _safe_queryset(MasterExperience)
    projects = _dedupe_projects(_safe_queryset(MasterProject))
    skills = _safe_queryset(MasterSkill)
    resumes = _safe_queryset(GeneratedResume, ordering=["-created_at"])

    try:
        last_github_username = (
            MasterProject.objects.exclude(github_username="")
            .order_by("-id")
            .values_list("github_username", flat=True)
            .first()
            or ""
        )
    except (OperationalError, ProgrammingError):
        last_github_username = ""
        messages.warning(
            request,
            "Database schema is not up to date. Run `python manage.py migrate` to enable profile and GitHub features.",
        )

    context = {
        'profile': profile,
        'experiences': experiences,
        'projects': projects,
        'skills': skills,
        'resumes': resumes,
        'last_github_username': last_github_username,
    }
    return render(request, 'vault/dashboard.html', context)

def tailor_resume(request):
    if request.method == "POST":
        jd = (request.POST.get("job_description") or "").strip()
        action = request.POST.get("action", "analyze")

        if not jd:
            messages.error(request, "Please paste a job description first.")
            return render(request, 'vault/tailor.html', {"job_description": jd})

        if action == "generate":
            structured_resume = generate_tailored_resume(jd)
            resume = GeneratedResume.objects.create(
                job_description=jd,
                generated_content=structured_resume
            )
            return redirect('resume_detail', resume_id=resume.id)

        match_analysis = analyze_job_match(jd)
        return render(
            request,
            'vault/tailor.html',
            {
                "job_description": jd,
                "match_analysis": match_analysis,
            },
        )

    return render(request, 'vault/tailor.html')

def resume_detail(request, resume_id):
    resume = get_object_or_404(GeneratedResume, id=resume_id)
    return render(request, 'vault/resume_detail.html', {'resume': resume})

from django.template.loader import render_to_string
import weasyprint

def generate_pdf(request, resume_id):
    resume = get_object_or_404(GeneratedResume, id=resume_id)
    html_string = render_to_string('vault/pdf_template.html', {'resume': resume})
    
    html = weasyprint.HTML(string=html_string)
    pdf = html.write_pdf()
    
    response = HttpResponse(pdf, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="Tailored_Resume_{resume.id}.pdf"'
    return response
