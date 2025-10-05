"""
Data collection module for AI Progress Analyzer.
Fetches data from arXiv, Papers with Code, and Hugging Face APIs.
"""

from .arxiv_fetcher import ArxivFetcher
from .papers_with_code import PapersWithCodeFetcher
from .huggingface_fetcher import HuggingFaceFetcher

__all__ = ['ArxivFetcher', 'PapersWithCodeFetcher', 'HuggingFaceFetcher']
