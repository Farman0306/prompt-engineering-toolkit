"""
FastAPI application for the Prompt Engineering Toolkit.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

from src.prompts import PromptTemplate
from src.versioning import PromptRegistry

app = FastAPI(
    title="Prompt Engineering Toolkit",
    description="Prompt versioning, optimization, A/B testing, and management",
    version="1.0.0",
)

registry = PromptRegistry()


# ─── Models ───────────────────────────────────────────────────────────────────

class TemplateCreate(BaseModel):
    name: str
    template: str
    description: str = ""
    system_prompt: str = ""
    tags: List[str] = []


class RenderRequest(BaseModel):
    name: str
    variables: Dict[str, str] = {}


class RenderResponse(BaseModel):
    rendered: str
    version: str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/prompts")
def create_prompt(req: TemplateCreate):
    """Register a new prompt template."""
    template = PromptTemplate(
        name=req.name,
        template=req.template,
        description=req.description,
        system_prompt=req.system_prompt,
        tags=req.tags,
    )
    version = registry.register(template)
    return {"name": req.name, "version": version}


@app.post("/prompts/render", response_model=RenderResponse)
def render_prompt(req: RenderRequest):
    """Render a prompt template with variables."""
    template = registry.get_latest(req.name)
    if not template:
        raise HTTPException(404, f"Prompt '{req.name}' not found")

    rendered = template.render(**req.variables)
    return RenderResponse(rendered=rendered, version=template.version)


@app.get("/prompts")
def list_prompts():
    """List all registered prompts."""
    return {"prompts": registry.list_prompts()}


@app.get("/prompts/{name}/history")
def get_history(name: str):
    """Get version history for a prompt."""
    history = registry.get_history(name)
    if not history:
        raise HTTPException(404, f"Prompt '{name}' not found")
    return {"name": name, "history": history}


@app.get("/prompts/{name}/best")
def get_best(name: str):
    """Get the best-performing version of a prompt."""
    template = registry.get_best(name)
    if not template:
        raise HTTPException(404, f"Prompt '{name}' not found")
    return template.to_dict()


@app.get("/health")
def health():
    return {"status": "healthy"}
