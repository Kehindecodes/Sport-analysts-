"""
FBref reader using curl_cffi to bypass Cloudflare TLS fingerprinting.

Drop-in replacement for SeleniumFBref — no browser needed.
Uses curl_cffi's browser impersonation to mimic a real Chrome TLS fingerprint.
"""

import io
import json
import time
import random
import logging
from pathlib import Path
from typing import IO, Callable, Iterable, Optional, Union

import pandas as pd
from curl_cffi import requests as curl_requests

from soccerdata.fbref import FBref, FBREF_DATADIR, FBREF_HEADERS
from soccerdata._common import BaseReader, logger
from soccerdata._config import LEAGUE_DICT

FBREF_BASE_URL = "https://fbref.com"


class CurlFBref(FBref):
    """
    A subclass of FBref that uses curl_cffi for HTTP requests.

    Bypasses Cloudflare's TLS fingerprinting by impersonating a real Chrome browser
    at the TLS/HTTP2 layer, without needing an actual browser.
    """

    @classmethod
    def _all_leagues(cls) -> dict[str, str]:
        if not hasattr(cls, "_all_leagues_dict"):
            cls._all_leagues_dict = {
                k: v["FBref"] for k, v in LEAGUE_DICT.items() if "FBref" in v
            }
            cls._all_leagues_dict.update(
                {"Big 5 European Leagues Combined": "Big 5 European Leagues Combined"}
            )
        return cls._all_leagues_dict

    def __init__(
        self,
        leagues: Optional[Union[str, list[str]]] = None,
        seasons: Optional[Union[str, int, list]] = None,
        proxy: Optional[Union[str, list[str], Callable[[], str]]] = None,
        no_cache: bool = False,
        no_store: bool = False,
        data_dir: Path = FBREF_DATADIR,
    ):
        # Initialize BaseReader directly (skip BaseRequestsReader's tls_requests session)
        BaseReader.__init__(
            self,
            leagues=leagues,
            proxy=proxy,
            no_cache=no_cache,
            no_store=no_store,
            data_dir=data_dir,
        )
        self.rate_limit = 7
        self.max_delay = 3
        self.seasons = seasons

        # Initialize curl_cffi session with Chrome impersonation
        self._session = self._init_curl_session()

    def _init_curl_session(self) -> curl_requests.Session:
        """Create a curl_cffi session that impersonates Chrome."""
        proxy_str = self.proxy() if callable(self.proxy) else None

        proxies = None
        if proxy_str:
            proxies = {"http": proxy_str, "https": proxy_str}

        session = curl_requests.Session(
            impersonate="chrome",
            proxies=proxies,
            headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/131.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,"
                          "image/avif,image/webp,image/apng,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-User": "?1",
                "Cache-Control": "max-age=0",
            },
        )
        return session

    def _download_and_save(
        self,
        url: str,
        filepath: Optional[Path] = None,
        var: Optional[Union[str, Iterable[str]]] = None,
    ) -> IO[bytes]:
        """Download data using curl_cffi with Cloudflare bypass."""
        # Ensure full URL
        if url.startswith("/"):
            url = FBREF_BASE_URL + url

        logging.info(f"SCRAPING URL: {url}")

        for attempt in range(5):
            try:
                # Add jitter before request to look more human
                if attempt > 0:
                    backoff = (attempt * 10) + random.uniform(2, 8)
                    logging.info(f"  Retrying in {backoff:.1f}s (attempt {attempt + 1}/5)")
                    time.sleep(backoff)

                response = self._session.get(url, timeout=30)

                # Rate limit: wait between requests
                delay = self.rate_limit + random.uniform(0, self.max_delay)
                time.sleep(delay)

                # Check for Cloudflare block
                if response.status_code == 403:
                    logging.warning(f"  Got 403 Forbidden — Cloudflare may be blocking.")
                    # Re-init session to get fresh TLS state
                    self._session = self._init_curl_session()
                    continue

                if response.status_code == 429:
                    logging.warning(f"  Got 429 Too Many Requests — rate limited.")
                    time.sleep(30 + random.uniform(5, 15))
                    continue

                response.raise_for_status()

                content = response.content
                if not content or len(content) < 100:
                    raise Exception(f"Empty or too-short response ({len(content)} bytes)")

                # Check if we got a Cloudflare challenge page
                content_str = content.decode("utf-8", errors="ignore")
                if "Just a moment" in content_str or "challenge-platform" in content_str:
                    logging.warning("  Got Cloudflare challenge page — retrying with new session.")
                    self._session = self._init_curl_session()
                    continue

                # Handle JavaScript variable extraction (for Understat-style data)
                if var is not None:
                    import re
                    if isinstance(var, str):
                        var = [var]
                    var_names = "|".join(var)
                    template = rb"(%b)+[\s\t]*=[\s\t]*JSON\.parse\('(.*)'\)"
                    pattern = template % bytes(var_names, encoding="utf-8")
                    results = re.findall(pattern, content)
                    data = {
                        key.decode("unicode_escape"): json.loads(
                            value.decode("unicode_escape")
                        )
                        for key, value in results
                    }
                    payload = json.dumps(data).encode("utf-8")
                else:
                    payload = content

                # Cache to disk
                if not self.no_store and filepath is not None:
                    filepath.parent.mkdir(parents=True, exist_ok=True)
                    with filepath.open(mode="wb") as fh:
                        fh.write(payload)

                return io.BytesIO(payload)

            except Exception as e:
                logger.exception(
                    "Error while scraping %s. (attempt %d of 5): %s",
                    url,
                    attempt + 1,
                    str(e),
                )
                # Re-init session on failure
                self._session = self._init_curl_session()
                continue

        raise ConnectionError(f"Could not download {url} after 5 attempts.")

    # --- Override read_leagues / read_seasons to avoid scraping root pages ---

    def read_leagues(self, split_up_big5: bool = False):
        """Return hardcoded league data to avoid scraping the leagues index page."""
        data = [
            {"league": "ENG-Premier League", "FBref": "9", "region": "Europe", "country": "ENG"},
            {"league": "ESP-La Liga", "FBref": "12", "region": "Europe", "country": "ESP"},
            {"league": "ITA-Serie A", "FBref": "11", "region": "Europe", "country": "ITA"},
            {"league": "GER-Bundesliga", "FBref": "20", "region": "Europe", "country": "GER"},
            {"league": "FRA-Ligue 1", "FBref": "13", "region": "Europe", "country": "FRA"},
        ]
        df = pd.DataFrame(data)
        df.set_index("league", inplace=True)
        return df

    def read_seasons(self, split_up_big5: bool = True):
        """Return hardcoded season data for requested leagues."""
        league_id_map = {
            "ENG-Premier League": "9",
            "ESP-La Liga": "12",
            "ITA-Serie A": "11",
            "GER-Bundesliga": "20",
            "FRA-Ligue 1": "13",
        }

        requested_seasons = self.seasons if isinstance(self.seasons, list) else [self.seasons]
        all_seasons = []
        for league in self.leagues:
            for season in requested_seasons:
                id_val = league_id_map.get(league, "9")
                all_seasons.append(
                    {
                        "league": league,
                        "season": season,
                        "url": f"/en/comps/{id_val}/{season}/{season}-Stats",
                        "format": "round-robin",
                    }
                )

        df = pd.DataFrame(all_seasons)
        if not df.empty:
            df.set_index(["league", "season"], inplace=True)
        return df
