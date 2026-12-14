"""LLM client (Gemini through the OpenAI-compatible endpoint); answers are parsed as JSON."""
import json
import os
import re
import time

from dotenv import load_dotenv
from openai import (APIConnectionError, APIStatusError, InternalServerError,
                    OpenAI, RateLimitError)

load_dotenv(encoding="utf-8-sig")

BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODEL = os.getenv("LLM_MODEL")


class LLMError(Exception):
    pass


def _client() -> OpenAI:
    key = os.getenv("LLM_API_KEY")
    if not key or not MODEL:
        raise LLMError("LLM_API_KEY ou LLM_MODEL manquant dans .env")
    return OpenAI(base_url=BASE_URL, api_key=key)


def _parse_json(raw: str) -> dict:
    # Models sometimes wrap the JSON in a ```json fence: strip it before parsing
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    return json.loads(raw)


def ask_json(system: str, user: str, retries: int = 4) -> dict:
    """Ask the model for a JSON answer.

    Retries on invalid JSON, quota limits (429) and temporary server errors (5xx).
    """
    client = _client()
    last = "réponse non JSON"
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            )
            return _parse_json(resp.choices[0].message.content or "")
        except json.JSONDecodeError:
            last = "JSON invalide"
        except (RateLimitError, InternalServerError, APIConnectionError) as e:
            last = f"service temporairement indisponible ({type(e).__name__})"
            if attempt < retries - 1:
                time.sleep(5 * 2 ** attempt)    # 5 s, 10 s, 20 s
        except APIStatusError as e:             # 400, 401, 404...: retrying is useless
            raise LLMError(f"Erreur API ({e.status_code}) : {e.response.text[:300]}") from e
    raise LLMError(f"Échec après {retries} tentatives : {last}")
