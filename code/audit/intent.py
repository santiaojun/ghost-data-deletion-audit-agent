"""Q0: does the request text authorize deletion? (plan 4.1, 11.3)

Two passes:

1. Rule pass. A request is accepted as a deletion only when its opening
   sentence pairs a deletion verb with the account noun in one of the
   supported languages AND the whole text contains none of that language's
   negation, scope-limiting or other-intent cues. The rules only ever say
   "deletion"; they never decide NOT_APPLICABLE.
2. Everything else goes to the LLM with a JSON schema
   ``{authorizes_deletion, request_type, rationale}``. Negation wins.

The classifier receives only the request text. The workflow's reported
status, the case ID and ``CLASSIFY_REQUEST`` activity rows never reach it,
so they cannot influence the decision. If the LLM fails, the decision is flagged
with ``authorizes_deletion=None``; it is never defaulted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from audit.llm.client import LLMClient, text_block
from audit.llm.prompts import Prompt, load_prompt

REQUEST_TYPES = ("account_deletion", "access", "export", "correction", "email_change", "marketing_opt_out",
                 "login_help", "invoice_copy", "other")

INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "authorizes_deletion": {"type": "boolean"},
        "request_type": {"type": "string", "enum": list(REQUEST_TYPES)},
        "rationale": {"type": "string"},
    },
    "required": ["authorizes_deletion", "request_type", "rationale"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class LanguageRule:
    lang: str
    verb: re.Pattern[str]
    noun: re.Pattern[str]
    guard: re.Pattern[str]


_I = re.I
RULES: tuple[LanguageRule, ...] = (
    LanguageRule(
        "en",
        re.compile(r"\b(?:delet(?:e|ed|ion)|eras(?:e|ed|ure)|remove)\b", _I),
        re.compile(r"\baccount\b", _I),
        re.compile(r"\b(?:not|never|without|only|instead|keep|leave|still|stop|unsubscribe|marketing|promotional|"
                   r"copy|download|portable|export|correction|misspelled|change|reset|login|log in|password|"
                   r"invoices?|receipts?)\b|n't\b", _I),
    ),
    LanguageRule(
        "es",
        re.compile(r"\b(?:eliminaci[óo]n|eliminar|borrar|borrado|supresi[óo]n|suprimir)\b", _I),
        re.compile(r"\bcuenta\b", _I),
        re.compile(r"\b(?:no|sin|solo|solamente|mantener|conservar|copia|corregir|cambiar|publicidad)\b", _I),
    ),
    LanguageRule(
        "pt",
        re.compile(r"\b(?:exclus[ãa]o|excluir|apagar|elimina[çc][ãa]o|eliminar)\b", _I),
        re.compile(r"\bconta\b", _I),
        re.compile(r"(?:\bn[ãa]o\b|\bsem\b|\bapenas\b|\bmanter\b|\bc[óo]pia\b|\bcorrigir\b|\balterar\b)", _I),
    ),
    LanguageRule(
        "fr",
        re.compile(r"\b(?:suppression|supprimer|effacement|effacer)\b", _I),
        re.compile(r"\bcompte\b", _I),
        re.compile(r"\b(?:ne|n'|pas|sans|seulement|uniquement|conserver|garder|copie|corriger|modifier)\b", _I),
    ),
    LanguageRule(
        "ko",
        re.compile(r"삭제"),
        re.compile(r"계정"),
        re.compile(r"(?:않|말고|마세요|지 마|유지|대신|사본|수정|변경|아니)"),
    ),
    LanguageRule(
        "ja",
        re.compile(r"削除"),
        re.compile(r"アカウント"),
        re.compile(r"(?:ないで|ません|せず|残して|維持|ではなく|コピー|修正|変更)"),
    ),
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def opening_sentence(text: str) -> str:
    return _SENTENCE_END.split(text.strip(), maxsplit=1)[0]


@dataclass(frozen=True)
class IntentDecision:
    authorizes_deletion: bool | None  # None only when flagged
    request_type: str
    rationale: str
    method: str  # "rule" | "llm" | "flagged"
    detail: str  # rule language, or provider/model

    @property
    def flagged(self) -> bool:
        return self.method == "flagged"


def rule_pass(text: str) -> LanguageRule | None:
    """The language rule that confidently matches a deletion request, or None."""
    first = opening_sentence(text)
    for rule in RULES:
        if rule.verb.search(first) and rule.noun.search(first):
            if rule.guard.search(text):
                return None  # deletion words with a negation/other-intent cue: let the model read it
            return rule
    return None


class IntentClassifier:
    def __init__(self, llm: LLMClient | None, prompt: Prompt | None = None):
        self._llm = llm
        self._prompt = prompt or load_prompt("intent")

    def classify(self, item_id: str, request_text: str, use_rules: bool = True) -> IntentDecision:
        if use_rules:
            rule = rule_pass(request_text)
            if rule is not None:
                return IntentDecision(True, "account_deletion",
                                      "opening sentence asks for account deletion; no negation or other-intent cue",
                                      "rule", rule.lang)
        if self._llm is None:
            return IntentDecision(None, "other", "no rule match and no model configured", "flagged", "")
        result = self._llm.run(
            purpose="intent", item_id=item_id, prompt=self._prompt,
            content=[text_block(f"<request_text>\n{request_text}\n</request_text>")],
            schema=INTENT_SCHEMA, max_tokens=2000)
        if not result.ok:
            return IntentDecision(None, "other", result.error, "flagged", f"{result.provider}/{result.model}")
        data = result.data
        authorizes = bool(data["authorizes_deletion"])
        request_type = data["request_type"]
        if authorizes != (request_type == "account_deletion"):
            # Self-contradictory answer: refuse to guess which half is right.
            return IntentDecision(None, request_type, f"inconsistent model answer: {data['rationale']}", "flagged",
                                  f"{result.provider}/{result.model}")
        return IntentDecision(authorizes, request_type, data["rationale"], "llm", f"{result.provider}/{result.model}")
