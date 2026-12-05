"""Live news RSS ingestion and optional LLM event-to-factor-shock translator."""

from __future__ import annotations

import email.utils
import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone

import requests

from kuber.scenarios import ScenarioSpec, map_event_to_scenario


@dataclass
class NewsHeadline:
    title: str
    published: str
    source: str


def _parse_pubdate(pub_str: str) -> datetime:
    try:
        dt = email.utils.parsedate_to_datetime(pub_str)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.min.replace(tzinfo=timezone.utc)


def fetch_live_headlines(
    query: str,
    max_items: int = 8,
    market_region: str = "US",
) -> list[NewsHeadline]:
    """Fetch recent headlines (last 3-7 days, sorted newest-first) with Bing News RSS fallback."""
    gl, ceid = ("IN", "IN:en") if market_region == "India" else ("US", "US:en")
    items: list[tuple[datetime, NewsHeadline]] = []

    try:
        for window in ("when:3d", "when:7d"):
            encoded = urllib.parse.quote_plus(f"{query} {window}")
            url = f"https://news.google.com/rss/search?q={encoded}&hl=en-{gl}&gl={gl}&ceid={ceid}"
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)

            items.clear()
            for item in root.findall("./channel/item"):
                title = (item.findtext("title") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                source_el = item.find("source")
                source = (source_el.text or "").strip() if source_el is not None else "Unknown"
                if title:
                    dt = _parse_pubdate(pub_date)
                    short_dt = dt.strftime("%b %d") if dt.year > 1900 else ""
                    items.append((dt, NewsHeadline(title=title, published=short_dt or pub_date, source=source)))
            if len(items) >= 3:
                break
    except Exception:
        # Fallback to Bing News RSS if Google News rate-limits (429) or fails
        encoded = urllib.parse.quote_plus(query)
        mkt = "en-IN" if market_region == "India" else "en-US"
        url = f"https://www.bing.com/news/search?q={encoded}&format=rss&mkt={mkt}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall("./channel/item"):
            title = (item.findtext("title") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            if title:
                dt = _parse_pubdate(pub_date)
                short_dt = dt.strftime("%b %d") if dt.year > 1900 else ""
                items.append((dt, NewsHeadline(title=title, published=short_dt or pub_date, source="BingNews")))

    items.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in items[:max_items]]


_NEGATIVE_SHOCK_KEYWORDS = (
    "crash", "burst", "war", "crisis", "ban", "recession", "collapse",
    "shock", "escalation", "tariff", "default", "selloff", "plunge", "panic",
)


def _is_negative_shock_query(event_text: str) -> bool:
    text = event_text.lower()
    return any(k in text for k in _NEGATIVE_SHOCK_KEYWORDS)


def _build_llm_prompt(
    event_text: str,
    headlines: list[NewsHeadline],
    horizon_days: int = 5,
    market_region: str = "US",
) -> str:
    headline_block = "\n".join(f"- [{h.source}] {h.title}" for h in headlines) or "No live headlines fetched."
    shock_instruction = ""
    if _is_negative_shock_query(event_text):
        shock_instruction = (
            "CRITICAL: The user is asking to stress-test a NEGATIVE CRISIS/SHOCK scenario. "
            "Model the downside shock itself (negative Market, negative Semis if tech/AI, higher VIX). "
            "Do NOT make Market positive just because a news headline mentions a daily rebound.\n"
        )
    market_desc = (
        "Indian Equities (Nifty 50 ^NSEI, Brent Oil, USD/INR)"
        if market_region == "India"
        else "US Equities (S&P 500 SPY, WTI Oil, DXY USD)"
    )
    return (
        "You are a quantitative macro risk analyst (like BlackRock Aladdin). "
        f"Target market: {market_desc}. Horizon: {horizon_days} trading day(s).\n"
        "Given the event and recent headlines below, output ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "name": "short scenario title",\n'
        '  "description": "1-sentence summary",\n'
        '  "factor_shocks": {\n'
        '    "Market": <float, e.g. -0.04 for -4%>,\n'
        '    "Oil": <float, e.g. 0.20 for +20%>,\n'
        '    "Rates10Y": <float, percentage-point change e.g. 0.15>,\n'
        '    "VIX": <float, index-point change e.g. 8.0>,\n'
        '    "Gold": <float, e.g. 0.04>,\n'
        '    "USD": <float, e.g. 0.01>,\n'
        '    "Semis": <float, e.g. -0.05>\n'
        "  },\n"
        '  "vol_multiplier": <float between 1.0 and 2.5>,\n'
        '  "shock_persistence": "transient" or "structural",\n'
        '  "transmission_channels": ["channel 1", "channel 2", "channel 3"]\n'
        "}\n\n"
        f"{shock_instruction}"
        f"Guidelines for realistic {horizon_days}-day shocks:\n"
        "- For general 'today/tomorrow' news queries without a crisis word, weigh the overall balance of the headlines; keep Market small (within [-0.015, 0.015] for 1D, [-0.025, 0.025] for 5D).\n"
        "- For crisis/crash/burst/war scenarios, Market should be in [-0.07, -0.02], Semis in [-0.15, -0.04], VIX in [5.0, 15.0].\n\n"
        f"Event: {event_text}\n\n"
        f"Recent Headlines:\n{headline_block}\n"
    )


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned and "{" not in cleaned.split("</think>")[-1]:
        cleaned = cleaned.split("<think>")[0]
    start = cleaned.index("{")
    end = cleaned.rindex("}") + 1
    return json.loads(cleaned[start:end])


def translate_event_with_llm(
    event_text: str,
    headlines: list[NewsHeadline],
    ollama_model: str | None = None,
    lmstudio_model: str | None = None,
    horizon_days: int = 5,
    market_region: str = "US",
) -> tuple[ScenarioSpec, str]:
    """Translate an event + live headlines into a ScenarioSpec using LM Studio, Ollama, Gemini, or OpenAI.

    Returns:
        (ScenarioSpec, provider_used_label)
    """
    prompt = _build_llm_prompt(
        event_text,
        headlines,
        horizon_days=horizon_days,
        market_region=market_region,
    )
    lmstudio_model = (lmstudio_model or os.getenv("LMSTUDIO_MODEL", "")).strip()
    lmstudio_url = os.getenv("LMSTUDIO_URL", "http://localhost:1234/v1").rstrip("/")
    ollama_model = (ollama_model or os.getenv("OLLAMA_MODEL", "")).strip()
    ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if lmstudio_model:
        try:
            url = f"{lmstudio_url}/chat/completions"
            payload = {
                "model": lmstudio_model,
                "messages": [
                    {"role": "system", "content": "Output ONLY valid JSON. Do not include thinking or markdown."},
                    {"role": "user", "content": prompt + "\n/no_think"},
                ],
                "temperature": 0.0,
                "max_tokens": 900,
            }
            r = requests.post(url, json=payload, timeout=180)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            data = _extract_json(text)
            return _dict_to_scenario(data, event_text), f"LM Studio ({lmstudio_model})"
        except Exception as exc:
            fallback = map_event_to_scenario(event_text)
            return fallback, f"Rule-based fallback (LM Studio call failed: {exc})"

    if ollama_model:
        try:
            url = f"{ollama_url}/api/chat"
            payload = {
                "model": ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
            }
            r = requests.post(url, json=payload, timeout=120)
            r.raise_for_status()
            text = r.json()["message"]["content"]
            data = _extract_json(text)
            return _dict_to_scenario(data, event_text), f"Ollama ({ollama_model})"
        except Exception as exc:
            fallback = map_event_to_scenario(event_text)
            return fallback, f"Rule-based fallback (Ollama call failed: {exc})"

    if google_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={google_key}"
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            r = requests.post(url, json=payload, timeout=20)
            r.raise_for_status()
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            data = _extract_json(text)
            return _dict_to_scenario(data, event_text), "Gemini (GOOGLE_API_KEY)"
        except Exception as exc:
            fallback = map_event_to_scenario(event_text)
            return fallback, f"Rule-based fallback (Gemini call failed: {exc})"

    if openai_key:
        try:
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"}
            payload = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=20)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            data = _extract_json(text)
            return _dict_to_scenario(data, event_text), "OpenAI (OPENAI_API_KEY)"
        except Exception as exc:
            fallback = map_event_to_scenario(event_text)
            return fallback, f"Rule-based fallback (OpenAI call failed: {exc})"

    # No API key configured: enrich rule-based scenario with live headlines
    base = map_event_to_scenario(event_text)
    return base, "Rule-based mapper (set GOOGLE_API_KEY or OPENAI_API_KEY for LLM translation)"


_SHOCK_BOUNDS: dict[str, tuple[float, float]] = {
    "Market": (-0.08, 0.06),
    "Oil": (-0.25, 0.30),
    "Rates10Y": (-0.35, 0.35),
    "VIX": (-6.0, 18.0),
    "Gold": (-0.10, 0.12),
    "USD": (-0.04, 0.04),
    "Semis": (-0.15, 0.12),
}


def _dict_to_scenario(data: dict, event_text: str) -> ScenarioSpec:
    base = map_event_to_scenario(event_text)
    raw_shocks = {k: float(v) for k, v in data.get("factor_shocks", {}).items()}
    shocks: dict[str, float] = {}
    for k, val in raw_shocks.items():
        if k in _SHOCK_BOUNDS:
            lo, hi = _SHOCK_BOUNDS[k]
            shocks[k] = max(lo, min(hi, val))
        else:
            shocks[k] = val
    vol_mult = float(data.get("vol_multiplier") or base.vol_multiplier)
    vol_mult = max(1.0, min(2.5, vol_mult))

    # Guardrail: if user explicitly asked for a negative crash/burst/war stress-test
    # but the LLM returned a positive Market shock, fall back to calibrated crisis shocks.
    if _is_negative_shock_query(event_text) and shocks.get("Market", 0.0) >= 0.0:
        return base

    # If the LLM classified an AI/Nvidia query as bullish, use AI boom analogs rather than selloff analogs
    analogs = base.analog_events
    if any(k in event_text.lower() for k in ("nvidia", "nvda", "jensen", "ai")) and shocks.get("Market", 0.0) > 0:
        from kuber.scenarios import SCENARIO_LIBRARY
        analogs = SCENARIO_LIBRARY["jensen_ai_boom"].analog_events

    raw_pers = str(data.get("shock_persistence") or base.shock_persistence).strip().lower()
    persistence = "structural" if raw_pers == "structural" else "transient"

    return ScenarioSpec(
        name=str(data.get("name") or base.name),
        description=str(data.get("description") or base.description),
        factor_shocks=shocks or base.factor_shocks,
        vol_multiplier=vol_mult,
        analog_events=analogs,
        transmission_channels=list(data.get("transmission_channels") or base.transmission_channels),
        shock_persistence=persistence,
    )
