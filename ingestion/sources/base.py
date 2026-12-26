"""Base abstraction and URL normalization utilities for ingestion sources."""

from abc import ABC, abstractmethod
import ipaddress
import socket
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from loguru import logger

from core.schemas import ScrapedDocumentSchema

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
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https") or not parsed.hostname:
            return None
        if parsed.username or parsed.password:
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

        # Normalize hostname to lowercase and strip scheme-matching default port only
        netloc = parsed.netloc.lower()
        if scheme == "http" and netloc.endswith(":80"):
            netloc = netloc[:-3]
        elif scheme == "https" and netloc.endswith(":443"):
            netloc = netloc[:-4]

        # Strip fragment (#) and trailing slashes from path
        path = parsed.path.rstrip("/") if parsed.path != "/" else "/"

        canonical = urlunparse(
            (
                scheme,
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


_NAT64_WELL_KNOWN = ipaddress.IPv6Network("64:ff9b::/96")


def _is_public_ip(raw_ip: str) -> bool:
    """Return True only for globally routable unicast IP addresses."""
    ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _NAT64_WELL_KNOWN:
            return False
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
        elif ip.teredo is not None:
            return _is_public_ip(str(ip.teredo[0])) and _is_public_ip(str(ip.teredo[1]))
    return ip.is_global and not ip.is_multicast


def is_safe_public_url(raw_url: str) -> bool:
    """Reject non-HTTP(S), userinfo, local hostnames, and non-global IP targets (SSRF guard)."""
    try:
        parsed = urlparse(raw_url.strip())
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.username or parsed.password:
            return False

        hostname = parsed.hostname.rstrip(".").lower()
        if not hostname or hostname == "localhost" or hostname.endswith((".localhost", ".local", ".internal")):
            return False

        try:
            return _is_public_ip(hostname)
        except ValueError:
            pass

        # shortcut: resolves DNS before httpx connects; pin resolved IPs via custom transport if defending against active DNS rebinding
        port = parsed.port or (443 if scheme == "https" else 80)
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        return bool(infos) and all(_is_public_ip(info[4][0]) for info in infos)
    except (OSError, ValueError):
        return False


class BaseIngestionSource(ABC):
    """Abstract base class for all specialized ingestion engines."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def fetch(self, query: str, max_results: int = 5) -> list[ScrapedDocumentSchema]:
        """Fetch and return a list of standardized scraped document schemas."""
        pass

