"""
Improved FBref reader using SeleniumBase UC mode with reconnect + Turnstile handling.

Key improvements over the original selenium_fbref.py:
  - Uses uc_open_with_reconnect() instead of driver.get() to avoid detection
  - Uses uc_gui_handle_cf() to automatically solve Cloudflare Turnstile challenges
  - Better retry logic with exponential backoff
  - Handles Cloudflare challenges gracefully without manual intervention
"""

import time
import random
import io
import json
import logging
from pathlib import Path
from typing import IO, Callable, Iterable, Optional, Union

import pandas as pd
import seleniumbase as sb

from soccerdata.fbref import FBref, FBREF_DATADIR
from soccerdata._common import BaseReader, logger
from soccerdata._config import LEAGUE_DICT

FBREF_BASE_URL = "https://fbref.com"


# --- Monkey-patch soccerdata's _parse_table to fix lxml getparent() bug ---
def _patched_parse_table(html_table):
    """Parse HTML table into a dataframe (fixed version).

    The original _parse_table uses //span (absolute xpath) which can match
    elements outside the table subtree. When elements are stripped, getparent()
    returns None, causing a crash. This fix uses .//span (relative) and adds
    a null check.
    """
    from lxml import html as lxml_html, etree as lxml_etree

    # remove icons — use RELATIVE xpath (.//span) and check parent exists
    for elem in html_table.xpath(".//span[contains(@class, 'f-i')]"):
        parent = elem.getparent()
        if parent is not None:
            lxml_etree.strip_elements(parent, "span", with_tail=False)
    # remove sep rows
    for elem in html_table.xpath(".//tbody/tr[contains(@class, 'spacer')]"):
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    # remove thead rows in the table body
    for elem in html_table.xpath(".//tbody/tr[contains(@class, 'thead')]"):
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    # parse HTML to dataframe
    # fbref's cached HTML lacks a charset declaration, so lxml decodes it
    # as latin-1 and mangles UTF-8 chars (e.g. "–" becomes "â\x80\x93").
    # Round-trip via latin-1 bytes → utf-8 recovers the original string.
    from lxml import html as _html
    from io import StringIO
    html_str = _html.tostring(html_table, encoding="unicode")
    try:
        html_str = html_str.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    (df_table,) = pd.read_html(StringIO(html_str), flavor="lxml")
    return df_table.convert_dtypes()


# Apply the monkey-patch
import soccerdata.fbref as _fbref_mod
_fbref_mod._parse_table = _patched_parse_table


class ImprovedSeleniumFBref(FBref):
    """
    FBref reader using SeleniumBase UC mode with improved Cloudflare bypass.

    Uses uc_open_with_reconnect and uc_gui_handle_cf for Turnstile challenges.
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
        leagues=None,
        seasons=None,
        proxy=None,
        no_cache=False,
        no_store=False,
        data_dir=FBREF_DATADIR,
        headless=False,  # Non-headless is much better for CF bypass
    ):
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
        self._driver = self._init_webdriver()

    def _init_webdriver(self):
        """Initialize SeleniumBase Driver in UC mode."""
        if hasattr(self, "_driver") and self._driver:
            try:
                self._driver.quit()
            except Exception:
                pass

        proxy_str = self.proxy() if callable(self.proxy) else None
        resolver_rules = None
        if proxy_str:
            resolver_rules = "MAP * ~NOTFOUND , EXCLUDE 127.0.0.1"

        driver = sb.Driver(
            uc=True,
            headless=self.headless,
            host_resolver_rules=resolver_rules,
            proxy=proxy_str,
            guest_mode=True,
        )
        return driver

    def _download_and_save(
        self,
        url,
        filepath=None,
        var=None,
    ):
        """Download data using UC mode with improved Cloudflare handling."""
        from selenium.common.exceptions import JavascriptException

        # Ensure full URL
        if url.startswith("/"):
            url = FBREF_BASE_URL + url

        logging.info(f"SCRAPING URL: {url}")

        for attempt in range(5):
            try:
                if attempt > 0:
                    backoff = (attempt * 10) + random.uniform(3, 10)
                    logging.info(f"  Retrying in {backoff:.1f}s (attempt {attempt + 1}/5)")
                    time.sleep(backoff)
                    # Re-init driver on retry to get fresh browser fingerprint
                    self._driver = self._init_webdriver()

                # Use uc_open_with_reconnect — this is the KEY difference from the
                # original selenium_fbref.py. It disconnects the Selenium websocket
                # before loading the page, making the browser appear as a normal user.
                # reconnect_time is how long to wait before reconnecting.
                self._driver.uc_open_with_reconnect(url, reconnect_time=8)

                # Check if Cloudflare challenge page is present
                page_source = self._driver.page_source
                page_title = self._driver.title

                if "Just a moment" in page_title or "challenge-platform" in page_source:
                    logging.info("  Cloudflare challenge detected — attempting to solve...")

                    # Try the GUI Cloudflare handler (clicks the Turnstile checkbox)
                    try:
                        self._driver.uc_gui_handle_cf()
                        time.sleep(3)
                    except Exception as e:
                        logging.warning(f"  uc_gui_handle_cf failed: {e}")

                    # Wait for challenge to resolve
                    max_wait = 30
                    start = time.time()
                    while time.time() - start < max_wait:
                        page_source = self._driver.page_source
                        page_title = self._driver.title
                        if "Just a moment" not in page_title and "challenge-platform" not in page_source:
                            logging.info("  ✅ Cloudflare challenge resolved!")
                            break
                        time.sleep(1)
                    else:
                        logging.warning("  ⚠️ Cloudflare challenge not resolved after waiting")
                        continue

                # Rate limit delay
                delay = self.rate_limit + random.uniform(0, self.max_delay)
                time.sleep(delay)

                # Get page content
                if var is None:
                    response = self._driver.execute_script(
                        "return document.body.innerHTML;"
                    ).encode("utf-8")
                    if response == b"" or len(response) < 500:
                        raise Exception(f"Response too short ({len(response)} bytes)")
                else:
                    if isinstance(var, str):
                        var_to_get = var
                    else:
                        var_to_get = list(var)[0]
                    try:
                        response = json.dumps(
                            self._driver.execute_script("return " + var_to_get)
                        ).encode("utf-8")
                    except JavascriptException:
                        response = json.dumps(None).encode("utf-8")

                # Cache to disk
                if not self.no_store and filepath is not None:
                    filepath.parent.mkdir(parents=True, exist_ok=True)
                    with filepath.open(mode="wb") as fh:
                        fh.write(response)

                return io.BytesIO(response)

            except Exception as e:
                logger.exception(
                    "Error scraping %s (attempt %d/5): %s",
                    url, attempt + 1, str(e),
                )
                continue

        raise ConnectionError(f"Could not download {url} after 5 attempts.")

    # --- Override read_leagues / read_seasons with hardcoded data ---

    def read_leagues(self, split_up_big5=False):
        """Return hardcoded league data."""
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

    def read_seasons(self, split_up_big5=True):
        """Return hardcoded season data."""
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
                all_seasons.append({
                    "league": league,
                    "season": season,
                    "url": f"/en/comps/{id_val}/{season}/{season}-Stats",
                    "format": "round-robin",
                })
        df = pd.DataFrame(all_seasons)
        if not df.empty:
            df.set_index(["league", "season"], inplace=True)
        return df

    def quit(self):
        """Close the browser."""
        if hasattr(self, "_driver") and self._driver:
            try:
                self._driver.quit()
            except Exception:
                pass
