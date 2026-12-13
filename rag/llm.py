"""Appel du LLM (Gemini gratuit via l'endpoint compatible OpenAI), réponse en JSON."""
import json
import os
import re
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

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
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    return json.loads(raw)


def ask_json(system: str, user: str, retries: int = 3) -> dict:
    client = _client()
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
            continue
        except (RateLimitError, APIConnectionError):
            time.sleep(5 * 2 ** attempt)
        except APIStatusError as e:
            raise LLMError(f"Erreur API ({e.status_code}) : vérifie LLM_API_KEY et LLM_MODEL") from e
    raise LLMError(f"Erreur API ({e.status_code}) : {e.message}") from e
