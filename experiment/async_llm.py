"""Async OpenAI-compatible LLM client.

Configure credentials by editing ``API_KEY`` / ``BASE_URL`` or by
exporting ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` (env wins).
"""

import os
import asyncio
from time import sleep
from typing import Callable, List, Optional

import aiohttp


API_KEY = os.environ.get("OPENAI_API_KEY", "your-api-key")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "your-base-url")

DEFAULT_CONCURRENCY = int(os.environ.get("ASYNC_LLM_CONCURRENCY", "250"))


async def create_completion(
    session,
    prompt,
    model,
    temp,
    topp,
    max_tokens=4000,
    max_retry=5,
):
    """Single LLM call with HTTP-level retry; returns the response string
    (possibly empty after exhausting retries)."""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    for _ in range(max_retry):
        try:
            async with session.post(
                url=f"{BASE_URL}chat/completions",
                json={
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": temp,
                    "top_p": topp,
                    "messages": [{"role": "user", "content": prompt}],
                },
                headers=headers,
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return result["choices"][0]["message"]["content"]
                await asyncio.sleep(1)
        except Exception:
            sleep(1)
    return ""


async def run_async(
    prompts,
    model="gpt-4o-mini",
    temp=0,
    topp=1,
    max_tokens=4000,
    concurrency: int = DEFAULT_CONCURRENCY,
):
    """Plain async run with HTTP-level retry only."""
    timeout = aiohttp.ClientTimeout(total=180)
    connector = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        return await asyncio.gather(*(
            create_completion(session, p, model, temp, topp, max_tokens)
            for p in prompts
        ))


async def run_async_with_validate(
    prompts: List[str],
    validator: Callable[[str], bool],
    bump_temp: Callable[[int], float] = lambda i: 0.3 * i,
    model: str = "gpt-4o-mini",
    temp: float = 0,
    topp: float = 1,
    max_tokens: int = 4000,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_validate_retry: int = 2,
    desc: Optional[str] = None,
):
    """Run prompts with output validation. When ``validator(out)`` fails,
    retry up to ``max_validate_retry`` extra times with bumped temperature
    (capped at 1.0). Returns the last response for prompts that never
    validate."""
    timeout = aiohttp.ClientTimeout(total=180)
    connector = aiohttp.TCPConnector(limit=concurrency)
    sem = asyncio.Semaphore(concurrency)

    async def _one(session, prompt):
        async with sem:
            out = await create_completion(session, prompt, model, temp, topp, max_tokens)
        if validator(out):
            return out
        last = out
        for attempt in range(1, max_validate_retry + 1):
            cur_temp = min(1.0, temp + bump_temp(attempt))
            async with sem:
                out2 = await create_completion(session, prompt, model, cur_temp, topp, max_tokens)
            if validator(out2):
                return out2
            last = out2 if out2 else last
        return last

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        return await asyncio.gather(*(_one(session, p) for p in prompts))
