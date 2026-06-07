import os, asyncio, time
from dotenv import load_dotenv
load_dotenv()

GROQ_KEY   = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"

_MAX_RETRIES   = 5
_RATE_WAIT_SEC = 60


def ask(system_prompt, user_content, max_tokens=250, temperature=0.1):
    from groq import Groq
    client = Groq(api_key=GROQ_KEY)
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_content})

    for attempt in range(_MAX_RETRIES):
        try:
            r = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=30
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["rate", "429", "limit", "too many"]):
                print(f"  Groq rate limit — waiting {_RATE_WAIT_SEC}s (attempt {attempt+1}/{_MAX_RETRIES})")
                time.sleep(_RATE_WAIT_SEC)
            else:
                print(f"  Groq error: {e}")
                if attempt == _MAX_RETRIES - 1:
                    return f"ERROR: {e}"
                time.sleep(5)
    return "ERROR: max retries exceeded"


async def ask_async(semaphore, system_prompt, user_content, max_tokens=250, temperature=0.1):
    from groq import AsyncGroq
    client = AsyncGroq(api_key=GROQ_KEY)
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_content})

    async with semaphore:
        for attempt in range(_MAX_RETRIES):
            try:
                r = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=msgs,
                        max_tokens=max_tokens,
                        temperature=temperature
                    ),
                    timeout=30
                )
                return r.choices[0].message.content.strip()
            except Exception as e:
                err = str(e).lower()
                if any(x in err for x in ["rate", "429", "limit", "too many"]):
                    print(f"  Groq rate limit — waiting {_RATE_WAIT_SEC}s (attempt {attempt+1}/{_MAX_RETRIES})")
                    await asyncio.sleep(_RATE_WAIT_SEC)
                else:
                    print(f"  Groq error: {e}")
                    if attempt == _MAX_RETRIES - 1:
                        return f"ERROR: {e}"
                    await asyncio.sleep(5)
    return "ERROR: max retries exceeded"
