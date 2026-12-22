"""Optional expert: a small local language model reads the case table and gives a priority from 0 to 9.

Inputs: a GGUF file on this machine, prompts/experto_llm.md and one v3 case.
Created: 2026-12-22

The intensity is the expected digit under the model's own probabilities for the next token, so there is
no free text to parse and one case costs one prompt evaluation. The model runs inside this process.
"""
from __future__ import annotations

import re
import statistics
from pathlib import Path

import numpy as np

PROMPT = Path(__file__).parent / "prompts" / "experto_llm.md"
MONTHS_SHOWN = 9
TABLE_MARK = "\n\nCaso:\n"


def _ratio(top, bottom) -> str:
    return "sin dato" if top is None or not bottom else f"{top / bottom:.1f}"


def case_table(case: dict, columns: dict) -> str:
    """Last months as ratios to the salary, up to the representative month. No identifier or amount is included."""
    rows = [r for r in case["history"] if r["period"] <= case["representative_period"]][-MONTHS_SHOWN:]
    lines = ["mes | abonos en veces el haber mediano | cargos entre abonos | saldo en veces el haber mediano | haber "
             "frente a su mediana | depositantes en listas"]
    get = lambda row, concept: row.get(columns.get(concept))  # noqa: E731
    known = [v for v in (get(r, "haber_mensual") for r in rows) if v]
    salary = statistics.median(known) if known else None
    for row in rows:
        listed = get(row, "n_depositantes_lista_negativa")
        lines.append(" | ".join([row["period"], _ratio(get(row, "abonos_mes"), salary),
                                 _ratio(get(row, "cargos_mes"), get(row, "abonos_mes")), _ratio(get(row, "saldo_medio"), salary),
                                 _ratio(get(row, "haber_mensual"), salary), "sin dato" if listed is None else f"{listed:.0f}"]))
    return "\n".join(lines)


def opinions(document: dict, columns: dict, model, instructions: str) -> dict[str, dict]:
    """Per case, the share of the queue the model finds less urgent. Its raw digits sit in a narrow band, so only order counts."""
    raw = {c["case_id"]: model.intensity(instructions, case_table(c, columns))[0] for c in document["cases"]}
    values = np.array(list(raw.values()))
    return {key: {"intensity": round(float((values < value).mean()), 4), "detail": f"más urgente que el {(values < value).mean():.0%} de la cola",
                  "evidence": ["/history"]} for key, value in raw.items()}


class LocalModel:
    def __init__(self, path: str, threads: int | None = None):
        if not Path(path).is_file():
            raise ValueError(f"modelo_lenguaje.archivo {str(path)!r} does not exist on this machine")
        import jinja2.sandbox
        from llama_cpp import Llama

        self.model = Llama(str(path), n_ctx=4096, n_threads=threads, n_gpu_layers=0, verbose=False, logits_all=False)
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

    def intensity(self, instructions: str, table: str) -> tuple[float, float]:
        """``(expected digit / 9, probability the model put on digits)``."""
        self._load(instructions + TABLE_MARK + table)
        logits = np.ctypeslib.as_array(self.model._ctx.get_logits_ith(-1), shape=(self.model.n_vocab(),))
        shares = np.exp(logits - logits.max())
        weights = shares[self.digits]
        return float(np.arange(10) @ weights / weights.sum() / 9), float(weights.sum() / shares.sum())
