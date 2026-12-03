"""Code-defined rules: events into assertions, tool results into outcomes.

Both are tables a consumer writes, and both exist for the same reason: where a
domain knows what its events mean, a code rule beats a model, costs nothing, and
cannot invent anything. Nothing in this module ever calls a model.

- `RuleProducer` turns an event into memories. A model-facing remember tool was
  tested with an agent and got 0 calls in 27 runs; a rule table cannot fail that way.
- `OutcomeRules` turns a tool result into a success or failure for the episode.
  Text heuristics ("the output contains 'error'") are deliberately absent: a
  consumer that knows `run_tests` exits non-zero on failure says so in a rule.
"""

import importlib
import json


class Producer:
    name = "producer"

    def produce(self, store, user_id, payload, project="", source=""):
        """Return a list of (memory_id, superseded_id)."""
        raise NotImplementedError


class RuleProducer(Producer):
    """Code-defined event -> assertion mapping.

    rules maps event kind -> {predicate: callable(event_data) -> value|None}.
    A None value emits nothing, so a rule can decline per event.

        RuleProducer({
            "host_seen": {
                "role":          lambda d: d.get("role") or None,
                "name":          lambda d: d.get("name") or None,
            },
        })
    """

    name = "rule"

    def __init__(self, rules):
        self.rules = rules

    def produce(self, store, user_id, event, project="", source=""):
        """event: a row/dict as returned by Store.recent_events, or an event id."""
        if isinstance(event, int):
            row = store.event(event)
            if row is None:
                return []
            event = row

        rules = self.rules.get(event["kind"])
        if not rules:
            return []

        data = event.get("data") or "{}"
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                data = {}

        subject_type = event.get("subject_type")
        subject_key = event.get("subject_key")
        position = None
        if event.get("map_id") is not None:
            position = (event["map_id"], event.get("x"), event.get("y"), event.get("z"))

        written = []
        for predicate, extract in rules.items():
            try:
                value = extract(data)
            except Exception:
                continue
            if value is None or value is False or value == "":
                continue

            text = self.render(subject_type, subject_key, predicate, value)
            written.append(store.add(
                user_id,
                text,
                kind="fact",
                attribution="observed",
                subject_type=subject_type,
                subject_key=subject_key,
                predicate=predicate,
                project=project,
                source=source or event.get("source", ""),
                event_id=event.get("id"),
                valid_from=event.get("observed_at"),
                position=position,
            ))
        return written

    @staticmethod
    def render(subject_type, subject_key, predicate, value):
        subject = f"{subject_type}:{subject_key}" if subject_type else "it"
        readable = predicate.replace("_", " ")
        if value is True:
            return f"{subject} {readable}."
        return f"{subject} {readable} is {value}."


class OutcomeRules:
    """Tool result -> 'success' | 'failure' | None, by code.

        OutcomeRules({
            "run_tests": lambda args, result: "success" if "passed" in result else "failure",
            "deploy":    lambda args, result: None,   # decided by the app, later
        })

    Keyed by tool name; "*" applies to any tool without its own rule. A rule
    returning None records nothing. A rule that raises records nothing either --
    a broken rule must not fabricate an outcome.
    """

    def __init__(self, rules=None):
        self.rules = dict(rules or {})

    def classify(self, name, arguments, result):
        rule = self.rules.get(name) or self.rules.get("*")
        if rule is None:
            return None
        try:
            verdict = rule(arguments if isinstance(arguments, dict) else {}, result or "")
        except Exception:
            return None
        if verdict in ("success", "failure"):
            return verdict
        return None

    def __bool__(self):
        return bool(self.rules)

    @classmethod
    def load(cls, spec):
        """`pkg.module:NAME` -> OutcomeRules. NAME may be an OutcomeRules or a dict."""
        module_name, _, attribute = spec.partition(":")
        if not module_name or not attribute:
            raise ValueError(f"outcome rules must be 'module:NAME', not {spec!r}")
        value = getattr(importlib.import_module(module_name), attribute)
        if isinstance(value, OutcomeRules):
            return value
        if isinstance(value, dict):
            return cls(value)
        raise TypeError(f"{spec} is {type(value).__name__}, expected OutcomeRules or dict")
