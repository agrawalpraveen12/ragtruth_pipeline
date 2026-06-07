import re

def split_into_claims(answer: str) -> list:
    if not answer:
        return []
    if "ERROR:" in answer:
        return []
    if "Insufficient information" in answer:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    claims = []
    for sent in sentences:
        sent = sent.strip().strip('"').strip("'")
        words = sent.split()
        if len(words) >= 5 and len(sent) > 20:
            claims.append(sent)
    if not claims and len(answer.split()) >= 5:
        claims = [answer.strip()]
    return claims[:8]

async def extract_claims_batch(answers: list, concurrency: int = 15) -> list:
    return [split_into_claims(a) for a in answers]
