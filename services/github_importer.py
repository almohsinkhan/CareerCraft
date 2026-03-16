import json
import os
from typing import Iterable

from django.utils.text import Truncator

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from services.ai_engine import llm
from services.vector_store import add_to_vector_store
from vault.models import MasterProject


class GitHubImportError(Exception):
    pass


def _get_github_client():
    try:
        from github import Github
    except ImportError as exc:
        raise GitHubImportError(
            "PyGithub is not installed. Add it to the environment before using GitHub import."
        ) from exc

    token = os.getenv("GITHUB_TOKEN")
    return Github(login_or_token=token) if token else Github()


def _extract_readme_text(repo) -> str:
    try:
        readme = repo.get_readme()
        return readme.decoded_content.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _summarize_readme(repo_name: str, repo_description: str, readme_text: str) -> list[str]:
    source_text = readme_text or repo_description or ""
    if not source_text:
        return [
            f"Built and maintained the {repo_name} project with publicly shared source code and documentation.",
            "Implemented a reusable technical solution with clear application structure and delivery scope.",
            "Documented the project for portfolio review and future resume tailoring workflows.",
        ]

    prompt = f"""
    Summarize the following GitHub repository into exactly 3 concise professional sentences.
    Focus on project purpose, technical implementation, and impact.
    Output only a JSON array of 3 strings. Each string must be one sentence.

    Project: {repo_name}
    Repository Description: {repo_description or "N/A"}
    README:
    {source_text[:12000]}
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    content = str(response.content).strip()

    try:
        if content.startswith("```json"):
            content = content.replace("```json", "", 1)
        if content.endswith("```"):
            content = content[:content.rfind("```")]
        bullets = json.loads(content.strip())
        if isinstance(bullets, list):
            normalized = [str(item).strip().lstrip("- ").strip() for item in bullets if str(item).strip()]
            if len(normalized) == 3:
                return normalized
    except json.JSONDecodeError:
        pass

    cleaned_lines = []
    for line in content.splitlines():
        line = line.strip().lstrip("- ").strip()
        if line:
            cleaned_lines.append(line)
        if len(cleaned_lines) == 3:
            break

    if len(cleaned_lines) == 3:
        return cleaned_lines

    fallback = Truncator(source_text.replace("\n", " ")).chars(280)
    return [
        f"Built {repo_name} to address a defined product or engineering use case.",
        "Implemented the core application logic, repository structure, and supporting technical workflows.",
        f"Documented the project scope and delivery approach in a public README, including: {fallback}",
    ]


def _build_tech_stack(repo) -> str:
    languages = list(repo.get_languages().keys())
    topics = list(repo.get_topics())
    tech_items = languages + [topic for topic in topics if topic not in languages]
    return ", ".join(tech_items[:12]) or "Not specified"


def _project_document(project: MasterProject) -> Document:
    return Document(
        page_content=(
            f"Project: {project.title}\n"
            f"Tech Stack: {project.tech_stack}\n"
            f"Description: {project.description}\n"
            f"GitHub Username: {project.github_username}"
        ),
        metadata={"type": "project", "title": project.title, "id": str(project.id)},
    )


def import_public_repositories(username: str) -> dict[str, int]:
    github = _get_github_client()
    username = username.strip()

    if not username:
        raise GitHubImportError("GitHub username is required.")

    try:
        user = github.get_user(username)
    except Exception as exc:
        raise GitHubImportError(f"Unable to load GitHub user '{username}'.") from exc

    repos: Iterable = user.get_repos(type="public", sort="updated")
    imported = 0
    skipped = 0

    for repo in repos:
        if repo.fork:
            skipped += 1
            continue

        readme_text = _extract_readme_text(repo)
        bullet_points = _summarize_readme(repo.name, repo.description or "", readme_text)
        description = " ".join(point.rstrip(".") + "." for point in bullet_points)
        tech_stack = _build_tech_stack(repo)

        project, _ = MasterProject.objects.update_or_create(
            github_repo_id=repo.id,
            defaults={
                "title": repo.name,
                "tech_stack": tech_stack,
                "description": description,
                "link": repo.html_url,
                "github_username": username,
            },
        )
        add_to_vector_store([_project_document(project)])
        imported += 1

    return {"imported": imported, "skipped": skipped}
