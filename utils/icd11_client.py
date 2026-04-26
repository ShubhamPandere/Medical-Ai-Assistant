from __future__ import annotations

import base64
import json
import os
import time
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen
import threading

from core.config import CONFIG


ICD_API_BASE = "https://id.who.int/icd/release/11/2024-01/mms" 
ICD_TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
DEFAULT_CACHE_PATH = Path("Data/icd11_cache.json")


@dataclass
class ICDMatch:
    label: str
    icd_id: str
    url: str
    score: float
    preferred_label: str
    raw: dict[str, Any]


class ICD11Client:
    def __init__(self, cache_path: str | os.PathLike[str] = DEFAULT_CACHE_PATH):
        self.client_id = (os.getenv("ICD_CLIENT_ID") or "").strip()
        self.client_secret = (os.getenv("ICD_CLIENT_SECRET") or "").strip()
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()
        self._token: str | None = None
        self._token_expires_at: float = 0.0

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_cache(self) -> None:
        """Explicitly save the cache to disk."""
        with self._cache_lock:
            self.cache_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")

    def _auth_header(self) -> str:
        if not self.client_id or not self.client_secret:
            raise RuntimeError("ICD_CLIENT_ID and ICD_CLIENT_SECRET must be set in .env")
        return base64.b64encode(f"{self.client_id}:{self.client_secret}".encode("utf-8")).decode("ascii")

    def _get_token(self) -> str:
        if self._token and time.time() < self._token_expires_at - 30:
            return self._token
        
        data = "scope=icdapi_access&grant_type=client_credentials".encode("utf-8")
        req = Request(
            ICD_TOKEN_URL,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Basic {self._auth_header()}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        try:
            with urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            self._token = payload["access_token"]
            self._token_expires_at = time.time() + float(payload.get("expires_in", 1800))
            return self._token
        except Exception as e:
            print(f"ICD Auth Error: {e}")
            raise

    def search(self, term: str, limit: int = 5) -> list[ICDMatch]:
        query = term.strip().lower()
        if not query:
            return []
        
        with self._cache_lock:
            if query in self._cache:
                cached = self._cache[query].get("results", [])
                return [ICDMatch(**item) for item in cached]

        try:
            token = self._get_token()
            url = f"{ICD_API_BASE}/search?q={quote(term)}&useFlexisearch=true&limit={limit}"
            req = Request(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "Accept-Language": "en",
                    "API-Version": "v2",
                },
            )
            with urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []

        matches: list[ICDMatch] = []
        for item in payload.get("destinationEntities", [])[:limit]:
            title = item.get("title") or ""
            title = re.sub(r"<[^>]+>", "", title)
            icd_id = item.get("id") or item.get("theCode") or ""
            if "/mms/" in icd_id:
                icd_id = icd_id.split("/")[-1]
                
            matches.append(
                ICDMatch(
                    label=term,
                    icd_id=icd_id,
                    url=item.get("browserUrl") or item.get("uri") or "",
                    score=float(item.get("score") or 0.0),
                    preferred_label=title,
                    raw=item,
                )
            )

        with self._cache_lock:
            self._cache[query] = {"results": [m.__dict__ for m in matches]}
            # We NO LONGER save to disk here. We wait for build() to call save_cache().
            
        return matches

    def normalize(self, term: str) -> dict[str, Any]:
        matches = self.search(term, limit=1)
        if not matches:
            return {"query": term, "matched": False}
        best = matches[0]
        return {
            "query": term,
            "matched": True,
            "icd_id": best.icd_id,
            "preferred_label": best.preferred_label,
            "url": best.url,
            "score": best.score,
        }
