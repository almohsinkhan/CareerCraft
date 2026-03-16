import os
import json
import re
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from .vector_store import semantic_search, semantic_similarity


class GraphState(TypedDict):
    job_description: str
    selection_criteria: List[str]
    keywords: List[str]
    semantic_query: str
    profile: Dict[str, Any]
    vault_experiences: List[Dict[str, Any]]
    vault_projects: List[Dict[str, Any]]
    vault_skills: List[Dict[str, Any]]
    filtered_experiences: List[Dict[str, Any]]
    filtered_projects: List[Dict[str, Any]]
    filtered_skills: List[Dict[str, Any]]
    relevance_notes: List[str]
    skill_match_score: int
    matched_skills: List[str]
    missing_skills: List[str]
    prioritize_experience: bool
    structured_resume: Dict[str, Any]


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_+#./-]+")
MIN_EXPERIENCE_RELEVANCE_SCORE = 0.02
MIN_PROJECT_RELEVANCE_SCORE = 0.01
MIN_SKILL_RELEVANCE_SCORE = 0.08
PROFICIENCY_WEIGHTS = {
    "beginner": 0.7,
    "intermediate": 0.85,
    "advanced": 0.95,
    "expert": 1.0,
}


# function to initialize the LLM with error handling for missing API key
def _build_llm() -> ChatGroq:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your environment or .env file before using resume generation."
        )

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        temperature=0,
        api_key=groq_api_key,
    )


# function to parse JSON responses from the LLM, with error handling to return a fallback value if parsing fails    
def _parse_json_response(raw_content: Any, fallback: Any) -> Any:
    content = str(raw_content).strip()
    try:
        if content.startswith("```json"):
            content = content.replace("```json", "", 1)
        if content.endswith("```"):
            content = content[: content.rfind("```")]
        return json.loads(content.strip())
    except Exception:
        return fallback

# helper function to tokenize text into a set of lowercase tokens, using a regex pattern to match words and common symbols
def _tokenize(text: str) -> set[str]:
    return {match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")}


def _item_search_text(item: Dict[str, Any]) -> str:
    values = [
        item.get("title", ""),
        item.get("role", ""),
        item.get("company", ""),
        item.get("location", ""),
        item.get("description", ""),
        item.get("tech_stack", ""),
        item.get("name", ""),
        item.get("category", ""),
    ]
    return " ".join(str(value) for value in values if value)


def _project_signature(item: Dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(item.get("title", "")).strip().lower(),
        str(item.get("link", "")).strip().lower(),
        str(item.get("tech_stack", "")).strip().lower(),
    )


def _dedupe_project_items(projects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique_projects: List[Dict[str, Any]] = []
    seen_signatures = set()
    for project in projects:
        signature = _project_signature(project)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        unique_projects.append(project)
    return unique_projects


def _relevance_score(query_tokens: set[str], keyword_tokens: set[str], item: Dict[str, Any]) -> float:
    """Score how strongly one saved item matches the target job."""

    item_text = _item_search_text(item).lower()
    item_tokens = _tokenize(item_text)
    if not item_tokens:
        return 0.0

    keyword_matches = item_tokens & keyword_tokens
    keyword_score = (len(keyword_matches) / len(keyword_tokens) * 0.4) if keyword_tokens else 0.0
    keyword_bonus = 0.4 if keyword_matches else 0.0

    tech_stack_match = 0.0
    high_value_terms = {"python", "sql", "machine", "data", "analysis", "ai", "modeling"}
    if any(term in item_tokens for term in high_value_terms):
        tech_stack_match = 0.2

    score = keyword_score + keyword_bonus + tech_stack_match
    return round(min(1.0, score), 4)


def _attach_relevance(
    items: List[Dict[str, Any]],
    query_tokens: set[str],
    keyword_tokens: set[str],
    raw_keywords: List[str],
) -> List[Dict[str, Any]]:
    scored_items: List[Dict[str, Any]] = []
    for item in items:
        enriched_item = dict(item)
        enriched_item["_raw_keywords"] = raw_keywords
        enriched_item["relevance_score"] = _relevance_score(query_tokens, keyword_tokens, enriched_item)
        enriched_item.pop("_raw_keywords", None)
        scored_items.append(enriched_item)
    return scored_items


def _skill_match_credit(skill: Dict[str, Any]) -> float:
    proficiency = str(skill.get("proficiency_level", "")).strip().lower()
    return PROFICIENCY_WEIGHTS.get(proficiency, 0.8)


def _skill_matches_keyword(skill: Dict[str, Any], keyword: str) -> bool:
    skill_name = str(skill.get("name", "")).lower().strip()
    keyword_norm = keyword.lower().strip()
    if not skill_name or not keyword_norm:
        return False

    if keyword_norm in skill_name or skill_name in keyword_norm:
        return True

    similarity = semantic_similarity(skill_name, keyword_norm)
    if similarity is not None:
        return similarity > 0.85

    s_tokens = _tokenize(skill_name)
    k_tokens = _tokenize(keyword_norm)
    return len(set(s_tokens) & set(k_tokens)) > 0


def _compute_skill_alignment(job_keywords: List[str], scored_skills: List[Dict[str, Any]]) -> Dict[str, Any]:
    normalized_keywords = []
    seen_keywords = set()
    for keyword in job_keywords:
        cleaned_keyword = " ".join(str(keyword).split()).strip()
        normalized = cleaned_keyword.lower()
        if cleaned_keyword and normalized not in seen_keywords:
            normalized_keywords.append(cleaned_keyword)
            seen_keywords.add(normalized)

    if not normalized_keywords:
        return {
            "skill_match_score": 0,
            "matched_skills": [],
            "missing_skills": [],
        }

    total_credit = 0.0
    matched_skills: List[str] = []
    missing_skills: List[str] = []

    for keyword in normalized_keywords:
        matching_skills = [
            skill for skill in scored_skills
            if _skill_matches_keyword(skill, keyword)
        ]
        if not matching_skills:
            missing_skills.append(keyword)
            continue

        best_skill = max(
            matching_skills,
            key=lambda skill: (_skill_match_credit(skill), skill.get("relevance_score", 0)),
        )
        total_credit += _skill_match_credit(best_skill)
        skill_name = str(best_skill.get("name", "")).strip()
        if skill_name and skill_name not in matched_skills:
            matched_skills.append(skill_name)

    score = round((total_credit / len(normalized_keywords)) * 100)

    return {
        "skill_match_score": max(0, min(100, score)),
        "matched_skills": matched_skills[:8],
        "missing_skills": missing_skills[:8],
    }


def _match_level(score: int) -> str:
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def _match_recommendation(score: int, relevance_notes: List[str]) -> str:
    if score >= 70 and not relevance_notes:
        return "Your profile looks strongly aligned with this job. Generating a targeted resume is a good next step."
    if score >= 40:
        return "You have a reasonable match for this role. A tailored resume can help highlight the most relevant overlap."
    return "This looks like a lower match right now, but you can still apply and generate a resume that focuses on your transferable strengths."


def _default_professional_summary(state: GraphState) -> str:
    skills = [skill["name"] for skill in state.get("filtered_skills", [])[:4] if skill.get("name")]
    headline = state.get("profile", {}).get("headline", "").strip()
    if skills and headline:
        return f"{headline} with strengths in {', '.join(skills)} and a focus on applying those skills to business problems."
    if skills:
        return f"Candidate with strengths in {', '.join(skills)} and a focus on applying those skills to practical, business-relevant work."
    return headline


def _profile_dict(profile) -> Dict[str, Any]:
    if not profile:
        return {
            "full_name": "Your Name",
            "email": "",
            "phone": "",
            "location": "",
            "headline": "",
            "linkedin_url": "",
            "github_url": "",
        }

    return {
        "full_name": profile.full_name,
        "email": profile.email,
        "phone": profile.phone,
        "location": profile.location,
        "headline": profile.headline,
        "linkedin_url": profile.linkedin_url,
        "github_url": profile.github_url,
    }


def _load_vault_data() -> Dict[str, Any]:
    from vault.models import MasterExperience, MasterProject, MasterSkill, Profile

    profile = Profile.objects.order_by("id").first()
    experiences = [
        {
            "id": exp.id,
            "title": f"{exp.role} at {exp.company}",
            "role": exp.role,
            "company": exp.company,
            "location": exp.location,
            "start_date": exp.start_date.isoformat(),
            "end_date": exp.end_date.isoformat() if exp.end_date else None,
            "description": exp.description,
            "type": "experience",
        }
        for exp in MasterExperience.objects.all().order_by("-start_date")
    ]
    projects = [
        {
            "id": proj.id,
            "title": proj.title,
            "tech_stack": proj.tech_stack,
            "description": proj.description,
            "link": proj.link or "",
            "github_username": proj.github_username,
            "type": "project",
        }
        for proj in MasterProject.objects.all().order_by("title")
    ]
    projects = _dedupe_project_items(projects)
    skills = [
        {
            "id": skill.id,
            "name": skill.name,
            "category": skill.category,
            "proficiency_level": skill.proficiency_level,
        }
        for skill in MasterSkill.objects.all().order_by("category", "name")
    ]

    return {
        "profile": _profile_dict(profile),
        "vault_experiences": experiences,
        "vault_projects": projects,
        "vault_skills": skills,
    }


def analyze_jd(state: GraphState) -> GraphState:
    prompt = f"""
    Analyze the job description below.
    Extract:
    1. 5 to 8 selection criteria.
    2. 8 to 12 keywords.
    3. A semantic_expansion_query: a long string combining the job's tech requirements with their common synonyms and categories to improve retrieval.

    Return only JSON using this schema:
    {{
      "selection_criteria": ["..."],
      "keywords": ["..."],
      "semantic_expansion_query": "..."
    }}

    Job Description:
    {state["job_description"]}
    """ 
    response = _build_llm().invoke([HumanMessage(content=prompt)])
    parsed = _parse_json_response(
        response.content,
        {"selection_criteria": [], "keywords": [], "semantic_expansion_query": ""},
    )
    return {
        "selection_criteria": parsed.get("selection_criteria", []),
        "keywords": parsed.get("keywords", []),
        "semantic_query": parsed.get("semantic_expansion_query", ""),
        **_load_vault_data(),
    }


def filter_vault(state: GraphState) -> GraphState:
    experiences = {item["id"]: item for item in state.get("vault_experiences", [])}
    projects = {item["id"]: item for item in state.get("vault_projects", [])}
    skills = {item["id"]: item for item in state.get("vault_skills", [])}

    query = (
        state.get("semantic_query")
        or " ".join(state.get("selection_criteria") + state.get("keywords"))
        or state["job_description"]
    )
    query_tokens = _tokenize(query)
    keyword_tokens = _tokenize(" ".join(state.get("keywords", [])))
    raw_keywords = state.get("keywords", [])
    docs = semantic_search(query, k=15)

    ranked_experience_ids = []
    ranked_project_ids = []
    ranked_skill_ids = []
    for doc in docs:
        metadata = doc.metadata or {}
        item_type = metadata.get("type")
        item_id = metadata.get("id")
        try:
            item_id = int(item_id)
        except (TypeError, ValueError):
            continue
        if item_type == "experience" and item_id in experiences and item_id not in ranked_experience_ids:
            ranked_experience_ids.append(item_id)
        if item_type == "project" and item_id in projects and item_id not in ranked_project_ids:
            ranked_project_ids.append(item_id)
        if item_type == "skill" and item_id in skills and item_id not in ranked_skill_ids:
            ranked_skill_ids.append(item_id)

    filtered_experiences = _attach_relevance(
        [experiences[item_id] for item_id in ranked_experience_ids[:4]],
        query_tokens,
        keyword_tokens,
        raw_keywords,
    )
    all_scored_projects = _attach_relevance(
        [projects[item_id] for item_id in ranked_project_ids],
        query_tokens,
        keyword_tokens,
        raw_keywords,
    )
    filtered_projects = _dedupe_project_items(
        sorted(
            all_scored_projects,
            key=lambda item: item.get("relevance_score", 0),
            reverse=True,
        )[:4]
    )

    filtered_experiences = [
        item for item in filtered_experiences
        if item.get("relevance_score", 0) >= MIN_EXPERIENCE_RELEVANCE_SCORE
    ]
    prioritize_experience = len(filtered_projects) == 0

    relevance_notes: List[str] = []
    if not filtered_experiences:
        relevance_notes.append(
            "No directly relevant experience was found in the saved vault for this job description."
        )
    if not filtered_projects:
        relevance_notes.append(
            "No directly relevant project was found in the saved vault for this job description."
        )

    skill_query = " ".join(state.get("keywords", [])) or query
    semantic_skill_docs = semantic_search(skill_query, k=20)
    for doc in semantic_skill_docs:
        metadata = doc.metadata or {}
        if metadata.get("type") != "skill":
            continue
        try:
            item_id = int(metadata.get("id"))
        except (TypeError, ValueError):
            continue
        if item_id in skills and item_id not in ranked_skill_ids:
            ranked_skill_ids.append(item_id)

    scored_skills = _attach_relevance(list(skills.values()), query_tokens, keyword_tokens, raw_keywords)
    semantic_skills = _attach_relevance(
        [skills[item_id] for item_id in ranked_skill_ids],
        query_tokens,
        keyword_tokens,
        raw_keywords,
    )
    filtered_skills = sorted(
        semantic_skills or [
            skill for skill in scored_skills
            if skill.get("relevance_score", 0) >= MIN_SKILL_RELEVANCE_SCORE
        ],
        key=lambda skill: skill.get("relevance_score", 0),
        reverse=True,
    )[:8]
    demand_terms = state.get("keywords", []) or state.get("selection_criteria", [])
    skill_alignment = _compute_skill_alignment(demand_terms, scored_skills)

    return {
        "filtered_experiences": filtered_experiences,
        "filtered_projects": filtered_projects,
        "filtered_skills": filtered_skills,
        "relevance_notes": relevance_notes,
        "skill_match_score": skill_alignment["skill_match_score"],
        "matched_skills": skill_alignment["matched_skills"],
        "missing_skills": skill_alignment["missing_skills"],
        "prioritize_experience": prioritize_experience,
    }


def tailor_content(state: GraphState) -> GraphState:
    project_guidance = (
        "Project relevance is weak. Prioritize experience evidence and include projects only if they clearly support the role."
        if state.get("prioritize_experience")
        else "Use both relevant experiences and relevant projects."
    )
    relevance_guardrail = (
        "No directly relevant experience was found. Return an empty experiences array and add an explicit note instead of inferring transferable experience."
        if not state.get("filtered_experiences")
        else "Use only the supplied relevant experiences."
    )
    project_guardrail = (
        "No directly relevant project was found. Return an empty projects array and add an explicit note instead of stretching weak matches."
        if not state.get("filtered_projects")
        else "Use only the supplied relevant projects."
    )
    foundational_project_guidance = (
        "If relevant projects are present but lightweight, you may present them as foundational evidence aligned to Python, data, or analysis work. Do not claim production depth, domain expertise, or outcomes not supported by the source."
        if state.get("filtered_projects")
        else ""
    )

    prompt = f"""
    You are an expert resume writer.

    Rewrite the candidate's selected vault content into a tailored resume that mirrors the job description language.
    Write in a high-impact professional tone.
    Start every bullet point with a strong action verb such as Developed, Analyzed, Automated, Streamlined, Built, or Delivered.
    Use the STAR method only where source data provides specific results. If no metric or outcome is provided in the source, focus on the Action and Task. NEVER invent numerical metrics (%, $, etc.) that are not in the vault.
    Do not invent employers, dates, technologies, or metrics that are not supported by the source content.
    Do not leave placeholders such as [Insert Year], [Company], TBD, or lorem ipsum.
    For every included project, explain how it addresses a pain point, workflow, or requirement stated in the job description.
    For the single most relevant project, ensure the first two bullet points mention the most relevant matching skills from the job description when those skills are supported by the source content.
    Bridge the gap between the candidate's project language and the employer's language by emphasizing equivalent methodologies, adjacent tools, and transferable analytical techniques when they are supported by the source content.
    Interpret candidate projects through a "Financial Engineering" lens. If a project involves "Bitcoin" or "Transactions," treat it as a direct match for "Market Activities" and "Asset Classes." If a project uses "LangChain," highlight it as "Generative Modeling for Financial Research." Force the relevance high by focusing on the underlying methodology (transformers, predictive modeling, risk management).
    {project_guidance}
    {relevance_guardrail}
    {project_guardrail}
    {foundational_project_guidance}

    Return only JSON using this schema:
    {{
      "profile": {{
        "full_name": "...",
        "headline": "...",
        "email": "...",
        "phone": "...",
        "location": "...",
        "linkedin_url": "...",
        "github_url": "..."
      }},
      "professional_summary": "...",
      "skill_match_score": 0,
      "matched_skills": ["..."],
      "missing_skills": ["..."],
      "selection_criteria": ["..."],
      "skills": ["..."],
      "match_notes": ["..."],
      "experiences": [
        {{
          "title": "...",
          "subtitle": "...",
          "bullet_points": ["...", "..."]
        }}
      ],
      "projects": [
        {{
          "title": "...",
          "subtitle": "Use only the Company name for experiences or the Tech Stack for projects. Do not add descriptive adjectives",
          "bullet_points": ["...", "..."]
        }}
      ]
    }}

    Job Description:
    {state["job_description"]}

    Selection Criteria:
    {state.get("selection_criteria", [])}

    Keywords:
    {state.get("keywords", [])}

    Candidate Profile:
    {state.get("profile", {})}

    Selected Experiences:
    {state.get("filtered_experiences", [])}

    Selected Projects:
    {state.get("filtered_projects", [])}

    Selected Skills:
    {state.get("filtered_skills", [])}

    Relevance Notes:
    {state.get("relevance_notes", [])}
    """
    response = _build_llm().invoke([HumanMessage(content=prompt)])
    structured_resume = _parse_json_response(
        response.content,
        {
            "profile": state.get("profile", {}),
            "professional_summary": _default_professional_summary(state),
            "skill_match_score": state.get("skill_match_score", 0),
            "matched_skills": state.get("matched_skills", []),
            "missing_skills": state.get("missing_skills", []),
            "selection_criteria": state.get("selection_criteria", []),
            "skills": [skill["name"] for skill in state.get("filtered_skills", [])],
            "match_notes": state.get("relevance_notes", []),
            "experiences": [],
            "projects": [],
        },
    )
    structured_resume["professional_summary"] = (
        str(structured_resume.get("professional_summary", "")).strip()
        or _default_professional_summary(state)
    )
    structured_resume["skill_match_score"] = state.get("skill_match_score", 0)
    structured_resume["matched_skills"] = state.get("matched_skills", [])
    structured_resume["missing_skills"] = state.get("missing_skills", [])
    if not state.get("filtered_experiences"):
        structured_resume["experiences"] = []
    if not state.get("filtered_projects"):
        structured_resume["projects"] = []

    existing_notes = structured_resume.get("match_notes", [])
    if not isinstance(existing_notes, list):
        existing_notes = [str(existing_notes)]
    structured_resume["match_notes"] = list(dict.fromkeys(existing_notes + state.get("relevance_notes", [])))

    return {"structured_resume": structured_resume}


def review_content(state: GraphState) -> GraphState:
    structured_resume = state.get("structured_resume", {})
    prompt = f"""
    Review the following resume JSON.
    Remove or rewrite any placeholder text such as [Insert Year], [Company], TBD, lorem ipsum, or generic filler.
    Preserve the same JSON schema.
    Return only valid JSON.

    Resume JSON:
    {json.dumps(structured_resume)}
    """
    response = _build_llm().invoke([HumanMessage(content=prompt)])
    reviewed_resume = _parse_json_response(response.content, structured_resume)

    placeholder_pattern = re.compile(r"\[(.*?)\]|TBD|lorem ipsum|insert year|placeholder", re.IGNORECASE)

    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            cleaned = placeholder_pattern.sub("", value)
            return re.sub(r"\s{2,}", " ", cleaned).strip(" -,:")
        if isinstance(value, list):
            cleaned_items = []
            for item in value:
                cleaned_item = scrub(item)
                if cleaned_item:
                    cleaned_items.append(cleaned_item)
            return cleaned_items
        if isinstance(value, dict):
            return {key: scrub(val) for key, val in value.items()}
        return value

    return {"structured_resume": scrub(reviewed_resume)}


def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("analyze", analyze_jd)
    workflow.add_node("filter", filter_vault)
    workflow.add_node("tailor", tailor_content)
    workflow.add_node("review", review_content)

    workflow.set_entry_point("analyze")
    workflow.add_edge("analyze", "filter")
    workflow.add_edge("filter", "tailor")
    workflow.add_edge("tailor", "review")
    workflow.add_edge("review", END)

    return workflow.compile()


graph = build_graph()


def generate_tailored_resume(job_description: str) -> Dict[str, Any]:
    initial_state: GraphState = {
        "job_description": job_description,
        "selection_criteria": [],
        "keywords": [],
        "semantic_query": "",
        "profile": {},
        "vault_experiences": [],
        "vault_projects": [],
        "vault_skills": [],
        "filtered_experiences": [],
        "filtered_projects": [],
        "filtered_skills": [],
        "relevance_notes": [],
        "skill_match_score": 0,
        "matched_skills": [],
        "missing_skills": [],
        "prioritize_experience": False,
        "structured_resume": {},
    }
    result = graph.invoke(initial_state)
    return result.get("structured_resume", {})


def analyze_job_match(job_description: str) -> Dict[str, Any]:
    initial_state: GraphState = {
        "job_description": job_description,
        "selection_criteria": [],
        "keywords": [],
        "semantic_query": "",
        "profile": {},
        "vault_experiences": [],
        "vault_projects": [],
        "vault_skills": [],
        "filtered_experiences": [],
        "filtered_projects": [],
        "filtered_skills": [],
        "relevance_notes": [],
        "skill_match_score": 0,
        "matched_skills": [],
        "missing_skills": [],
        "prioritize_experience": False,
        "structured_resume": {},
    }
    analyzed_state = {**initial_state, **analyze_jd(initial_state)}
    filtered_state = {**analyzed_state, **filter_vault(analyzed_state)}
    score = filtered_state.get("skill_match_score", 0)
    relevance_notes = filtered_state.get("relevance_notes", [])

    return {
        "skill_match_score": score,
        "similarity_level": _match_level(score),
        "recommendation": _match_recommendation(score, relevance_notes),
        "matched_skills": filtered_state.get("matched_skills", []),
        "missing_skills": filtered_state.get("missing_skills", []),
        "selection_criteria": analyzed_state.get("selection_criteria", []),
        "keywords": analyzed_state.get("keywords", []),
        "relevance_notes": relevance_notes,
        "relevant_experience_count": len(filtered_state.get("filtered_experiences", [])),
        "relevant_project_count": len(filtered_state.get("filtered_projects", [])),
    }
