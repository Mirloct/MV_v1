"""Optional experts: small local language models read each case and the owner's list, give an urgency from 0 to 9
and say which rule of the owner's filtering criterion the case meets, if any.

Inputs: GGUF files on this machine, prompts/experto_llm.md, the owner's list and the v3 cases.
Created: 2026-12-22

The urgency is the expected digit under the model's own probabilities for the next token, so there is
no free text to parse and one case costs one prompt evaluation. The models run inside this process.
"""
from __future__ import annotations

import re
import statistics
import time
from pathlib import Path

import numpy as np

from agentic.experts import series

PROMPT = Path(__file__).parent / "prompts" / "experto_llm.md"
MONTHS_SHOWN = 5
REPORT_EVERY = 5   # cases between two updates of the page
MONTH_NAMES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")
TABLE_MARK = "\n\nCaso:\n"


def instructions(prompt: str, variables: list[dict]) -> str:
    """The owner's prompt followed by the owner's list."""
    lines = [f"- {v['nombre']} (importancia {v['importancia']}). {v.get('nota', '')}".rstrip() for v in variables]
    return prompt.strip() + "\n\nLista de variables:\n" + "\n".join(lines)


def _amount(value: float) -> str:
    return f"{value:.0f}" if abs(value) >= 10 or value == int(value) else f"{value:.1f}"


def _outside(value: float, usual: float, falls: bool) -> bool:
    """Twice the usual value, or half of it for a variable that worries when it falls."""
    return value < usual / 2 if falls else value > 2 * usual


def _line(case: dict, variable: dict, queue_usual: float) -> str:
    head, falls = f"- {variable['nombre']} (importancia {variable['importancia']})", variable.get("sentido") == "baja"
    values = series(case, variable)
    if not values:
        return f"{head}: sin dato"
    past, last = [v for _, _, v in values[:-MONTHS_SHOWN]], values[-MONTHS_SHOWN:]
    before = statistics.median(past) if past else queue_usual
    usual = min(before, queue_usual) if falls else max(before, queue_usual)
    hits = [(month, v) for _, month, v in last if _outside(v, usual, falls)]
    if not hits:
        return f"{head}: normal"
    months = ", ".join(f"{MONTH_NAMES[int(month[4:]) - 1]} {_amount(v)}" for month, v in hits)
    return f"{head}: FUERA DE LO NORMAL {len(hits)} de {len(last)} meses ({months}); antes {_amount(before)}"


def case_tables(cases: list[dict], variables: list[dict]) -> dict[str, str]:
    """What each model reads of a case: listed variables only, no identifier."""
    usual = []
    for variable in variables:
        known = [v for case in cases for _, _, v in series(case, variable)]
        usual.append(statistics.median(known) if known else 0.0)
    return {case["case_id"]: "\n".join(_line(case, v, u) for v, u in zip(variables, usual)) for case in cases}


def urgency(tables: dict[str, str], model, text: str, tell=lambda done: None) -> tuple[dict[str, float], float]:
    """Per case, the share of the cases it read that the model finds less urgent, and the seconds spent per case.

    The raw digits sit in a narrow band that changes with the model, so only their order counts.
    """
    start = time.perf_counter()
    raw = {}
    for done, (key, table) in enumerate(tables.items(), 1):
        raw[key] = model.intensity(text, table)[0]
        if done % REPORT_EVERY == 0:
            tell(done)
    seconds = (time.perf_counter() - start) / max(len(raw), 1)
    values = np.array(list(raw.values()))
    return {key: round(float((values < value).mean()), 4) for key, value in raw.items()}, seconds


ANSWER_RULE = ("\n\nResponde solo con un dígito: el número de la regla de depuración que se cumple en este caso, "
               "o 0 si el caso se investiga.")
FEW_DIGITS = 0.5   # below this share of its probability on digits, the model did not answer and does not vote


def rule_votes(tables: dict[str, str], model, text: str, rules: set[int], tell=lambda done: None) -> dict[str, tuple]:
    """Per case, ``(vote to filter from 0 to 1, rule cited)``; ``(None, None)`` when it does not answer or cites no rule.

    The vote is the probability the model puts on the rule digits; the rule is the most likely of them.
    """
    votes = {}
    for done, (key, table) in enumerate(tables.items(), 1):
        shares, mass = model.shares(text + ANSWER_RULE, table)
        best = 1 + int(np.argmax(shares[1:]))
        votes[key] = (None, None) if mass < FEW_DIGITS or best not in rules else (round(float(shares[1:].sum()), 4), best)
        if done % REPORT_EVERY == 0:
            tell(done)
    return votes


class LocalModel:
    def __init__(self, path: str, threads: int | None = None):
        if not Path(path).is_file():
            raise ValueError(f"modelos_lenguaje: the file {str(path)!r} does not exist on this machine")
        import jinja2.sandbox
        from llama_cpp import Llama

        # Without the memory map the weights stay once in memory: the CPU build keeps its own reordered copy.
        self.model = Llama(str(path), n_ctx=4096, n_threads=threads, n_gpu_layers=0, verbose=False, logits_all=False,
                           use_mmap=False)
        # The binding copies this table (512 x vocabulary, up to 1 GB) with every saved state. Nothing reads
        # it here: ``intensity`` takes the last logits from the model itself.
        self.model.scores = np.empty((self.model.n_batch, 0), dtype=np.single)
        template = re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", self.model.metadata["tokenizer.chat_template"])
        environment = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        environment.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
        environment.globals["strftime_now"] = lambda _format: ""
        self.template = environment.from_string(template)
        self._prefix, self._state = [], None
        self.digits = [self.model.tokenize(str(d).encode(), add_bos=False, special=False)[-1] for d in range(10)]

    def _tokens(self, text: str) -> list[int]:
        vocabulary = {name: self.model._model.token_get_text(token) if token >= 0 else ""
                      for name, token in (("bos_token", self.model.token_bos()), ("eos_token", self.model.token_eos()))}
        prompt = self.template.render(messages=[{"role": "user", "content": text}], add_generation_prompt=True,
                                      enable_thinking=False, **vocabulary)
        return self.model.tokenize(prompt.encode(), add_bos=False, special=True)

    def _load(self, text: str) -> None:
        """Evaluate the prompt; the instructions, equal for every case, are evaluated once and restored."""
        tokens = self._tokens(text)
        shared = next((i for i, (a, b) in enumerate(zip(self._prefix, tokens)) if a != b), min(len(self._prefix), len(tokens)))
        if not self._prefix or shared < len(self._prefix):
            self._prefix = self._instructions(tokens, text)
            self.model.reset()
            self.model.eval(self._prefix)
            self._state = self.model.save_state()
        else:
            self.model.load_state(self._state)
        self.model.eval(tokens[len(self._prefix):])

    def _instructions(self, tokens: list, text: str) -> list[int]:
        other = self._tokens(text.split(TABLE_MARK)[0] + TABLE_MARK + "x")
        return tokens[:next(i for i, (a, b) in enumerate(zip(tokens, other)) if a != b)]

    def shares(self, instructions: str, table: str) -> tuple[np.ndarray, float]:
        """``(probability of each digit 0 to 9 among digits, probability the model put on digits)``."""
        self._load(instructions + TABLE_MARK + table)
        logits = np.ctypeslib.as_array(self.model._ctx.get_logits_ith(-1), shape=(self.model.n_vocab(),))
        shares = np.exp(logits - logits.max())
        weights = shares[self.digits]
        return weights / weights.sum(), float(weights.sum() / shares.sum())

    def intensity(self, instructions: str, table: str) -> tuple[float, float]:
        """``(expected digit / 9, probability the model put on digits)``."""
        digits, mass = self.shares(instructions, table)
        return float(np.arange(10) @ digits / 9), mass
