from __future__ import annotations

import re

QUESTION_STARTS = {
    "what", "why", "how", "when", "where", "which", "who", "whom", "whose",
    "can", "could", "would", "should", "do", "does", "did", "is", "are", "was", "were",
    "have", "has", "had", "will", "shall", "may", "might", "isn't", "aren't", "don't", "doesn't",
    "didn't", "wouldn't", "couldn't", "shouldn't", "explain", "describe", "tell", "walk", "talk",
    "elaborate", "justify", "defend", "clarify", "help", "say",
}

QUESTION_PHRASES = (
    "my question", "the question", "i'm curious", "i am curious", "i wonder", "i'd like to know",
    "i would like to know", "help me understand", "walk us through", "walk me through", "talk about",
    "tell us", "tell me", "say more", "elaborate on", "can you", "could you", "would you", "did you",
    "have you", "how did", "how do", "how would", "why did", "why not", "what about", "what if",
    "convince", "justify", "defend", "clarify", "address", "concern", "worried", "skeptical",
    "not sure i", "i'm not convinced", "how confident", "to what extent", "in what way",
)

_WORD = re.compile(r"[A-Za-z']+")


def question_score(text: str, min_words: int = 4) -> tuple[float, str]:
    t = (text or "").strip()
    words = _WORD.findall(t)
    if len(words) < min_words:
        return 0.0, "too short"
    low = t.lower()
    score = 0.0
    reasons: list[str] = []
    if t.endswith("?"):
        score += 0.6
        reasons.append("ends with ?")
    else:
        # a question asked mid-utterance, followed by more talk: "Is everybody on this slide? It seems like ..."
        for sent in re.split(r"(?<=[.!?])\s+", t):
            if sent.endswith("?") and len(_WORD.findall(sent)) >= 3:
                score += 0.6
                reasons.append("contains a question sentence")
                break
    first = words[0].lower()
    if first in QUESTION_STARTS:
        score += 0.3
        reasons.append(f"starts with '{first}'")
    for phrase in QUESTION_PHRASES:
        if phrase in low:
            score += 0.4
            reasons.append(f"'{phrase}'")
            break
    clauses = re.split(r"[.!?;]\s+", t)
    last_clause = clauses[-1] if clauses else t
    lw = _WORD.findall(last_clause)
    if lw and lw[0].lower() in QUESTION_STARTS and not reasons:
        score += 0.3
        reasons.append(f"last clause starts with '{lw[0].lower()}'")
    return min(score, 1.0), "; ".join(reasons) or "no question cues"


def is_question(text: str, min_words: int = 4, threshold: float = 0.35) -> tuple[bool, float, str]:
    score, why = question_score(text, min_words)
    return score >= threshold, score, why


CHALLENGE_RE = re.compile(
    r"\b(too (small|short|few|little|simple|narrow|weak)|not convinced|unconvinc\w*|overfit\w*|i would have expected|i'?d have expected|"
    r"push back|concern\w*|worr\w*|(?<!no )(?<!not a )problem\w*|weak\w*|doubt\w*|skeptic\w*|surpris\w*|unclear|doesn'?t (prove|show|hold|follow|mean)|"
    r"isn'?t (really|enough|sufficient|convincing)|cherry|leak\w*|p-?hack\w*|arbitrary|why not|should have|could have|questionable|"
    r"no evidence|hardly|only (five|a few|one|two|three)|small sample|not (a )?fair|misleading|not sure|i wonder|hard to believe|"
    r"trivial|circular|confound\w*|bias\w*|flaw\w*|limitation\w*)\b",
    re.I,
)
PROCEDURE_RE = re.compile(
    r"\b(next slide|previous slide|go back to|minutes? left|out of time|short on time|thank you|thanks|nothing further|no further|"
    r"that answers|i'?m satisfied|go next|your turn|over to you|hand (it )?over|let'?s (move|give|hear|take)|do you want to|would you like to|"
    r"take it away|can you hear|you'?re muted|share (your|the) screen|we can'?t see|good (morning|afternoon|evening)|welcome|congratulations|"
    r"clear presentation|nice presentation|well presented|let me introduce|can (everyone|everybody|you all) hear|hear me|am i audible|"
    r"my (audio|video|camera|mic|microphone|internet|connection)|(lost|lose|losing) (you|the connection|connection)|you froze|you'?re frozen|"
    r"screen (is )?frozen|take a (short |quick |brief |\w+[- ]minute )?break|break for|let'?s (pause|stop|wrap)|wrap (it )?up|"
    r"(are|is) (we|everyone|everybody) ready|any other questions|questions from|the floor|deliberat\w*|step out|leave the room|"
    r"please leave|call you back|come back in|we'?re recording|(start|stop) (the )?recording)\b",
    re.I,
)

# Wording that binds an utterance to the exchange in progress: a reply that points back at the answer just given.
FOLLOWUP_RE = re.compile(
    r"^\W*(and|but|okay,? and|ok,? and|so,? and|also|then why|then how|then what)\b"
    r"|^\W*(that|this|it|those|these)\b"
    r"|\b(why|how|what|where|when|which|is|isn'?t|was|wasn'?t|does|doesn'?t|do|did|didn'?t|would|wouldn'?t|could|couldn'?t|can|can'?t|"
    r"should|shouldn'?t)\s+(that|this|it|those|these)\b"
    r"|\b(about|on|with|to|by|of|for|from)\s+(that|this|it|those|these)\s*[?.!,]*$"
    r"|\b(that|this|the) (\w+ )?(one|ones|number|figure|result|table|claim|point|case|step|choice|value|comparison|argument|statement|answer|conclusion|bullet)\b"
    r"|\b(the|your) (first|second|third|last|other|previous|earlier) (one|point|bullet|number|claim|argument|result|case|part|half)\b"
    r"|\byou (said|mentioned|showed|claimed|argued|stated|just|told)\b|\byour (answer|point|claim|argument|response|last|previous|explanation|reasoning)\b"
    r"|\b(a moment ago|just now|a minute ago|earlier you)\b"
    r"|\b(follow(ing)?[- ]?up|following on|going back|coming back|back to|building on|on that note)\b"
    r"|\b(what|how) about\b|\bwhy not\b|\bhow so\b|\bwhy so\b|\bsay more\b|\bmore on\b|\belaborate\b|\bexpand on\b|\bunpack\b|"
    r"\bbe more specific\b|\bwhat do you mean\b|\bmeaning what\b|\bin what sense\b|\bwhich (one|ones)\b"
    r"|\b(same thing|same way|again|instead|the other (one|ones|way|approach|case|arm|model|tokenizer|two))\b",
    re.I,
)


def followup_marker(text: str) -> bool:
    """Does the wording point back at the exchange in progress ("and why would that be?", "what about the linear one?")?"""
    return bool(FOLLOWUP_RE.search((text or "").strip()))


def remark_signals(text: str) -> tuple[bool, bool]:
    """(reads like a challenge to the work, reads like meeting procedure), from wording alone."""
    return bool(CHALLENGE_RE.search(text)), bool(PROCEDURE_RE.search(text))
