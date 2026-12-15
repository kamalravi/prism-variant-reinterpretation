"""Pydantic schemas for a scraped social media post and its pipeline outputs (Section "The PRISM Corpus")."""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
from datetime import datetime


class TriageBranch(str, Enum):
    BRANCH_1 = "BRANCH_1"   # No prior genetic testing — phenotype pathway
    BRANCH_2 = "BRANCH_2"   # Prior VUS / result — reclassification pathway
    IRRELEVANT = "IRRELEVANT"


class Post(BaseModel):
    id: str
    platform: str
    subreddit: Optional[str] = None
    text: str
    url: str
    created_at: datetime
    triage_branch: Optional[TriageBranch] = None
    triage_confidence: Optional[float] = None


class Branch1Result(BaseModel):
    hpo_terms: list[str] = Field(default_factory=list)
    top_diseases: list[dict] = Field(default_factory=list)


class Branch2Result(BaseModel):
    variant_mentioned: Optional[str] = None
    gene_mentioned: Optional[str] = None
    clinvar_current_class: Optional[str] = None
    clingen_validity: Optional[str] = None
    reclassification_delta: Optional[str] = None


class OutreachDraft(BaseModel):
    post_id: str
    branch: TriageBranch
    comment_text: str
    dry_run: bool = True
    generated_at: datetime = Field(default_factory=datetime.utcnow)
