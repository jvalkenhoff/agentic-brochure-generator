from typing import Literal, TypedDict
from pydantic import BaseModel, Field

class Link(BaseModel):
    type: Literal[
        "about",
        "services",
        "solutions",
        "products",
        "industries",
        "case_studies",
        "careers",
        "contact",
    ]
    url: str


class LinkSelection(BaseModel):
    links: list[Link]


class CrawlResult(BaseModel):
    name: str
    links: list[Link]


class BrochureReview(BaseModel):
    approved: bool
    score: int = Field(ge=1, le=10)
    strengths: list[str]
    weaknesses: list[str]
    suggestions: list[str]


class SocialPost(BaseModel):
    title: str
    content: str
    hashtags: list[str]
    
class BrochureState(TypedDict, total=False):
  name: str
  website_url: str

  notes: str
  pages: dict[str, str]
  rag_context: str

  brochure: str
  review: dict
  revision_count: int
  social_post: dict

  human_decision: str
  human_feedback: str
