from typing import Literal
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


class BrochureAnalysis(BaseModel):
    review: BrochureReview
    social_post: SocialPost