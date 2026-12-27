"""Gets the text out of documents."""

from .base import Reader, Section
from .read import read_document

__all__ = ["Reader", "Section", "read_document"]
