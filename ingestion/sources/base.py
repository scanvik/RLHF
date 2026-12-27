"""Base abstraction and URL normalization utilities for ingestion sources."""

import ipaddress
from abc import ABC, abstractmethod
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from loguru import logger

from core.schemas import ScrapedDocumentSchema

# Hostnames that are never a legitimate public-web ingestion target, even though
# they are not IP literals (e.g. cloud metadata services reachable by name).
BLOCKED_HOSTNAMES = {
    "localhost",
    "metadata.google.internal",
}


def _is_unsafe_host(hostname: Optional[str]) -> bool:
    """Reject loopback, private, link-local, reserved, or metadata-style hosts.

    This is the single choke point every ingestion source routes through before
    an outbound fetch is attempted (SitemapCrawlerSource, DuckDuckGoSource result
    links, and IngestionRouter's provenance de-duplication). Blocking here stops
    SSRF to internal services / cloud metadata endpoints regardless of how the
    URL was sourced (a scraped link, a search result, or a query string that a
    classifier mistook for a URL), while leaving ordinary public hostnames (the
    overwhelming majority of traffic) completely unaffected.
    """
    if not hostname:
        return True
    host = hostname.lower()
    if host in BLOCKED_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Not an IP literal -- an ordinary DNS name. We don't resolve it here
        # (that would add a blocking network call to a pure string function),
        # so this check does not protect against DNS-rebinding; see README note.
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )

# Binary and non-text extensions to automatically reject
DISALLOWED_EXTENSIONS = {
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".7z",
    ".exe",
    ".dmg",
    ".iso",
    ".bin",
    ".apk",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".svg",
    ".mp3",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wav",
}

# Tracking query parameters to strip
TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "source",
    "session_id",
}


def canonicalize_url(raw_url: str) -> Optional[str]:
    """Normalize URL, remove tracking query parameters, strip fragments, and discard binaries."""
    try:
        parsed = urlparse(raw_url.strip())
        if parsed.scheme not in ("http", "https"):
            return None

        # Reject loopback/private/link-local/reserved/metadata hosts (SSRF guard)
        if _is_unsafe_host(parsed.hostname):
            return None

        # Check for disallowed binary extensions in path
        path_lower = parsed.path.lower()
        for ext in DISALLOWED_EXTENSIONS:
            if path_lower.endswith(ext):
                return None

        # Filter out tracking parameters
        clean_query = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
        ]

        # Normalize hostname to lowercase and strip default ports
        netloc = parsed.netloc.lower()
        if netloc.endswith(":80"):
            netloc = netloc[:-3]
        elif netloc.endswith(":443"):
            netloc = netloc[:-4]

        # Strip fragment (#) and trailing slashes from path
        path = parsed.path.rstrip("/") if parsed.path != "/" else "/"

        canonical = urlunparse(
            (
                parsed.scheme.lower(),
                netloc,
                path,
                "",  # params
                urlencode(clean_query),
                "",  # fragment
            )
        )
        return canonical
    except Exception as e:
        logger.debug(f"Failed to canonicalize URL '{raw_url}': {e}")
        return None


class BaseIngestionSource(ABC):
    """Abstract base class for all specialized ingestion engines."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def fetch(self, query: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Fetch and return a list of standardized scraped document schemas."""
        pass

