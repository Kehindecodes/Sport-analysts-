"""
FBref reader using Nodriver to bypass Cloudflare Turnstile challenges.

Nodriver (successor to puppeteer-stealth) launches a real Chrome browser that is
nearly invisible to bot detection. It handles Cloudflare JS challenges automatically.

This module bridges Nodriver's async API to soccerdata's sync interface.
"""

import asyncio
import io
import json
import time
import random
import logging
from pathlib import Path
from typing import IO, Callable, Iterable, Optional, Union

import pandas as pd
import nodriver as uc

from soccerdata.fbref import FBref, FBREF_DATADIR
from soccerdata._common import BaseReader, logger
from soccerdata._config import LEAGUE_DICT

FBREF_BASE_URL = "https://fbref.com"


class NodriverFBref(FBref):
    """
    A subclass of FBref that uses Nodriver for HTTP requests.

    Bypasses Cloudflare Turnstile by running a real Chrome browser that is
    undetectable. The browser handles JS challenges automatically.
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
        headless: bool = True,
    ):
        # Initialize BaseReader directly (skip BaseRequestsReader session init)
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
        self.headless = headless

        # Browser will be lazily initialized
        self._browser = None
        self._page = None
        self._loop = None

    def _ensure_loop(self):
        """Get or create an event loop for running async code."""
        if self._loop is None or self._loop.is_closed():
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._loop)
        return self._loop

    def _run_async(self, coro):
        """Run an async coroutine synchronously."""
        loop = self._ensure_loop()
        if loop.is_running():
            # If we're already in an async context, create a new loop in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, coro)
                return future.result()
        else:
            return loop.run_until_complete(coro)

    async def _ensure_browser(self):
        """Launch the browser if not already running."""
        if self._browser is None:
            logging.info("Launching Nodriver browser...")
            self._browser = await uc.start(
                headless=self.headless,
                browser_args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
            )
            # Get
            self._page = await self._browser.get("about:blank")
            logging.info("Browser launched successfully.")

    async def _fetch_page(self, url: str) -> str:
        """Fetch a page with Cloudflare bypass and return HTML content."""
        await self._ensure_browser()

        full_url = FBREF_BASE_URL + url if url.startswith("/") else url
        logging.info(f"SCRAPING URL: {full_url}")

        for attempt in range(5):
            try:
                if attempt > 0:
                    backoff = (attempt * 10) + random.uniform(2, 8)
                    logging.info(f"  Retrying in {backoff:.1f}s (attempt {attempt + 1}/5)")
                    await asyncio.sleep(backoff)

                # Navigate to the page
                self._page = await self._browser.get(full_url)

                # Wait for Cloudflare challenge to resolve
                max_cf_wait = 30
                start = time.time()
                while time.time() - start < max_cf_wait:
                    try:
                        title = await self._page.evaluate("document.title")
                        source = await self._page.evaluate("document.body.innerHTML")
                    except Exception:
                        await asyncio.sleep(1)
                        continue

                    if "Just a moment" not in str(title) and "challenge-platform" not in str(source):
                        break
                    await asyncio.sleep(1)

                # Rate limit
                delay = self.rate_limit + random.uniform(0, self.max_delay)
                await asyncio.sleep(delay)

                # Get page content
                html_content = await self._page.evaluate("document.documentElement.outerHTML")

                if not html_content or len(html_content) < 200:
                    raise Exception(f"Empty or too-short response ({len(html_content)} bytes)")

                # Final check we're past Cloudflare
                if "Just a moment" in html_content[:500]:
                    logging.warning("  Still on Cloudflare challenge page after waiting")
                    continue

                return html_content

            except Exception as e:
                logging.error(f"  Error scraping {full_url} (attempt {attempt + 1}/5): {e}")
                continue

        raise ConnectionError(f"Could not download {full_url} after 5 attempts.")

    def _download_and_save(
        self,
        url: str,
        filepath: Optional[Path] = None,
        var: Optional[Union[str, Iterable[str]]] = None,
    ) -> IO[bytes]:
        """Download data using Nodriver with Cloudflare bypass."""
        full_url = FBREF_BASE_URL + url if url.startswith("/") else url

        html_content = self._run_async(self._fetch_page(full_url))

        # Convert to bytes
        payload = html_content.encode("utf-8")

        # Handle JavaScript variable extraction if needed
        if var is not None:
            import re
            if isinstance(var, str):
                var = [var]
            var_names = "|".join(var)
            template = rb"(%b)+[\s\t]*=[\s\t]*JSON\.parse\('(.*)'\)"
            pattern = template % bytes(var_names, encoding="utf-8")
            results = re.findall(pattern, payload)
            data = {
                key.decode("unicode_escape"): json.loads(
                    value.decode("unicode_escape")
                )
                for key, value in results
            }
            payload = json.dumps(data).encode("utf-8")

        # Cache to disk
        if not self.no_store and filepath is not None:
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with filepath.open(mode="wb") as fh:
                fh.write(payload)

        return io.BytesIO(payload)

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

    def quit(self):
        """Close the browser."""
        if self._browser is not None:
            try:
                self._browser.stop()
            except Exception:
                pass
            self._browser = None
            self._page = None
