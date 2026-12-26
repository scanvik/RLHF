"""Trafilatura HTML DOM extractor and sitemap crawler for technical documentation."""

import asyncio
import re
from typing import Optional
from urllib.parse import urljoin
import httpx
from loguru import logger
import trafilatura

from core.schemas import ScrapedDocumentSchema
from ingestion.sources.base import BaseIngestionSource, canonicalize_url, is_safe_public_url

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MiB cap against unbounded response OOM
_ALLOWED_CONTENT_TYPES = ("text/", "application/xhtml+xml", "application/xml")


class TrafilaturaExtractor:
    """High-accuracy HTML DOM extractor using Text-Density Ratio pruning."""

    @staticmethod
    def extract_text(html: str, url: Optional[str] = None) -> Optional[str]:
        """Extract main body text, tables, and code blocks, stripping nav and ads."""
        if not html or not html.strip():
            return None

        # 1. Primary extraction via Trafilatura (F1 > 0.90)
        try:
            extracted = trafilatura.extract(
                html,
                url=url,
                include_tables=True,
                include_comments=False,
                include_links=False,
                favor_precision=True,
                output_format="markdown",
            )
            if extracted and len(extracted.strip()) > 30:
                return extracted.strip()
        except Exception as e:
            logger.debug(f"Trafilatura primary extraction failed: {e}")

        # 2. Fallback lightweight DOM parser
        return TrafilaturaExtractor._fallback_clean(html)

    @classmethod
    def extract_markdown(cls, html: str, url: Optional[str] = None) -> str:
        """Alias for extract_text returning clean Markdown string."""
        return cls.extract_text(html, url=url) or ""

    @staticmethod
    def _fallback_clean(html: str) -> Optional[str]:
        """Fallback cleaner stripping script, style, navigation, and tags."""
        try:
            text = re.sub(r"<(script|style|nav|footer|header|aside)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return text if len(text) > 30 else None
        except Exception:
            return None


class SitemapCrawlerSource(BaseIngestionSource):
    """Deep crawler extracting documentation pages and sitemaps via Trafilatura."""

    def __init__(self, timeout: float = 10.0):
        super().__init__(name="sitemap_crawler")
        self.timeout = timeout
        self.extractor = TrafilaturaExtractor()

    async def fetch(self, query: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Fetch content from direct URL or list of URLs."""
        results: list[ScrapedDocumentSchema] = []
        urls = [query] if isinstance(query, str) else list(query)

        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers, follow_redirects=False) as client:
            for raw_url in urls[:max_results]:
                doc = await self.fetch_single_url(client, raw_url)
                if doc:
                    results.append(doc)

        return results

    async def fetch_single_url(self, client: httpx.AsyncClient, url: str) -> Optional[ScrapedDocumentSchema]:
        """Fetch and extract clean markdown from a single public URL with redirect and size guards."""
        try:
            current_url = url
            for _ in range(MAX_REDIRECTS + 1):
                canon_url = canonicalize_url(current_url)
                if not canon_url or not await asyncio.to_thread(is_safe_public_url, canon_url):
                    logger.warning(f"Blocked unsafe or non-public crawl target: '{current_url}'")
                    return None

                async with client.stream("GET", canon_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = (resp.headers.get("location") or "").strip()
                        if not location:
                            return None
                        current_url = urljoin(canon_url, location)
                        continue

                    if resp.status_code != 200:
                        logger.debug(f"HTTP {resp.status_code} fetching '{canon_url}'")
                        return None

                    content_type = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if content_type and not content_type.startswith(_ALLOWED_CONTENT_TYPES):
                        logger.debug(f"Skipping unsupported content-type '{content_type}' from '{canon_url}'")
                        return None

                    content_length = (resp.headers.get("content-length") or "").strip()
                    if content_length.isdigit() and int(content_length) > MAX_RESPONSE_BYTES:
                        logger.warning(f"Skipping oversized response ({content_length} bytes) from '{canon_url}'")
                        return None

                    raw_bytes = bytearray()
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        raw_bytes.extend(chunk)
                        if len(raw_bytes) > MAX_RESPONSE_BYTES:
                            logger.warning(f"Aborted oversized response (> {MAX_RESPONSE_BYTES} bytes) from '{canon_url}'")
                            return None

                    html = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")

                clean_markdown = self.extractor.extract_text(html, url=canon_url)
                if not clean_markdown:
                    return None

                doc = ScrapedDocumentSchema(
                    url=canon_url,
                    raw_html=html[:50000],  # Truncate raw storage to 50KB to preserve disk
                    clean_markdown=clean_markdown,
                )
                doc.compute_hash()
                return doc

            logger.warning(f"Exceeded max redirects ({MAX_REDIRECTS}) fetching '{url}'")
            return None
        except Exception as e:
            logger.debug(f"Failed to crawl URL '{url}': {e}")
            return None
