import time
import random
import io
import json
import logging
from pathlib import Path
from typing import Optional, Union, Callable

import soccerdata
import seleniumbase as sb
from soccerdata.fbref import FBref, FBREF_DATADIR, FBREF_HEADERS
from soccerdata._common import BaseReader, logger
from soccerdata._config import LEAGUE_DICT

class SeleniumFBref(FBref):
    """
    A subclass of FBref that uses SeleniumBase (UC mode) to bypass blocking.
    """
    @classmethod
    def _all_leagues(cls) -> dict[str, str]:
        if not hasattr(cls, "_all_leagues_dict"):
            cls._all_leagues_dict = {
                k: v["FBref"] for k, v in LEAGUE_DICT.items() if "FBref" in v
            }
            cls._all_leagues_dict.update({"Big 5 European Leagues Combined": "Big 5 European Leagues Combined"})
        return cls._all_leagues_dict

    def __init__(
        self,
        leagues: Optional[Union[str, list[str]]] = None,
        seasons: Optional[Union[str, int, list]] = None,
        proxy: Optional[Union[str, list[str], Callable[[], str]]] = None,
        no_cache: bool = False,
        no_store: bool = False,
        data_dir: Path = FBREF_DATADIR,
        headless: bool = True, # Default to True for server environments (Render)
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
        self.seasons = seasons
        self.headless = headless
        self._driver = self._init_webdriver()

    def _init_webdriver(self) -> "sb.Driver":
        if hasattr(self, "_driver"):
            self._driver.quit()

        proxy_str = self.proxy() if self.proxy else None
        if callable(self.proxy):
             proxy_str = self.proxy()

        resolver_rules = None
        if proxy_str is not None:
             resolver_rules = "MAP * ~NOTFOUND , EXCLUDE 127.0.0.1"

        # Initialize SeleniumBase Driver with UC mode
        return sb.Driver(
            uc=True,
            headless=self.headless,
            host_resolver_rules=resolver_rules,
            proxy=proxy_str,
            guest_mode=True, # Optional: might help
        )

    def _download_and_save(
        self,
        url: str,
        filepath: Optional[Path] = None,
        var: Optional[Union[str, list[str]]] = None,
    ):
        import time
        from selenium.common.exceptions import JavascriptException
        logging.info(f"SCRAPING URL: {url}")

        for i in range(5):
            try:
                self._driver.get(url)

                # Wait for Cloudflare
                # "Just a moment" is standard CF title
                max_wait = 60
                start_time = time.time()
                while time.time() - start_time < max_wait:
                    source = self._driver.page_source
                    # Wait while Cloudflare challenge or security verification text is present
                    if "cloudflare" not in source.lower() and "security verification" not in source.lower() and "just a moment" not in self._driver.title.lower():
                        break
                    time.sleep(1)


                if var is None:
                    response = self._driver.execute_script(
                        "return document.body.innerHTML;"
                    ).encode("utf-8")
                    if response == b"":
                        raise Exception("Empty response.")
                else:
                    if not isinstance(var, str):
                         var = var[0] # simplistic handling
                    try:
                        response = json.dumps(self._driver.execute_script("return " + var)).encode("utf-8")
                    except JavascriptException:
                        response = json.dumps(None).encode("utf-8")

                if not self.no_store and filepath is not None:
                    filepath.parent.mkdir(parents=True, exist_ok=True)
                    with filepath.open(mode="wb") as fh:
                        fh.write(response)
                return io.BytesIO(response)
            except Exception as e:
                logger.exception(
                    "Error while scraping %s. Retrying in %d seconds... (attempt %d of 5).",
                    url,
                    i * 10,
                    i + 1,
                )
                time.sleep(i * 10)
                continue

        raise ConnectionError(f"Could not download {url}.")

    def read_leagues(self, split_up_big5: bool = False):
        """Override to return a hardcoded DataFrame of leagues to bypass root page scraping."""
        import pandas as pd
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
        """Override to return a hardcoded DataFrame of seasons for requested leagues."""
        import pandas as pd
        all_seasons = []
        # Map for URLs (helper)
        def read_leagues_id_map(league):
            mapping = {
                "ENG-Premier League": "9",
                "ESP-La Liga": "12",
                "ITA-Serie A": "11",
                "GER-Bundesliga": "20",
                "FRA-Ligue 1": "13"
            }
            return mapping.get(league, "9")

        # We only need to provide info for the seasons we are interested in (2122-2526)
        requested_seasons = self.seasons if isinstance(self.seasons, list) else [self.seasons]


        for league in self.leagues:
            for season in requested_seasons:
                id_val = read_leagues_id_map(league)
                # Convert 2526 to 2025-2026
                if len(str(season)) == 4:
                    s_str = str(season)
                    full_season = f"20{s_str[:2]}-20{s_str[2:]}"
                else:
                    full_season = season
                
                all_seasons.append({
                    "league": league,
                    "season": season,
                    "url": f"/en/comps/{id_val}/{full_season}/{full_season}-Stats",
                    "format": "group"
                })

        df = pd.DataFrame(all_seasons)
        if not df.empty:
            df.set_index(["league", "season"], inplace=True)
        return df

    def quit(self):
        if hasattr(self, "_driver"):
            try:
                self._driver.quit()
            except:
                pass
