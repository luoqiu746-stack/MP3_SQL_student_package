"""V5: bounded AST search with a train-only sparse ranker."""
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

DIM = 4096


@lru_cache(maxsize=512)
def tree(sql):
    try:
        xs = sqlglot.parse(sql, read="sqlite")
        if len(xs) == 1 and isinstance(
            xs[0], (exp.Select, exp.SetOperation)
        ):
            return xs[0]
    except (sqlglot.errors.SqlglotError, RecursionError):
        pass
    return None


@lru_cache(maxsize=4096)
def key(sql):
    t = tree(sql)
    # Preserve literal case: 'USA' and 'usa' can differ.
    return t.sql(dialect="sqlite") if t is not None else sql.strip()


def candidates(question, seeds, example):
    """One AST edit at a time; no database access or answer constants."""
    result, seen = [], set()

    def add(t, source):
        s = (
            t.sql(dialect="sqlite")
            if isinstance(t, exp.Expression)
            else t
        )
        k = key(s)
        if (
            k not in seen
            and len(s.encode()) <= 16000
            and tree(s) is not None
        ):
            seen.add(k)
            result.append((s, source))

    for sql, source in seeds:
        add(sql, source)

    for sql, source in seeds:
        t = tree(sql)
        if t is None:
            continue

        def edit(node, replacement, tag):
            z = t.copy()
            nodes = list(t.walk())
            index = next(
                i for i, n in enumerate(nodes) if n is node
            )
            target = list(z.walk())[index]

            if target is z:
                z = replacement.copy()
            else:
                target.replace(replacement.copy())

            add(z, tag)

        for node in t.walk():
            if isinstance(node, exp.Select):
                z = node.copy()
                z.set(
                    "distinct",
                    None
                    if z.args.get("distinct")
                    else exp.Distinct(),
                )
                edit(node, z, "distinct")

                # Public example column expressions describe output shape.
                # Reuse only columns already present in this SQL.
                cols = {
                    c.name.lower(): c
                    for c in node.find_all(exp.Column)
                }
                projections = []

                for name in example.get("columns", []):
                    p = tree("SELECT " + name)
                    if p is None or len(p.expressions) != 1:
                        break

                    e = p.expressions[0]
                    if any(
                        c.name.lower() not in cols
                        for c in e.find_all(exp.Column)
                    ):
                        break

                    if any(
                        isinstance(v, (exp.Subquery, exp.Literal))
                        for v in e.walk()
                    ):
                        break

                    e = e.transform(
                        lambda c: cols[c.name.lower()].copy()
                        if isinstance(c, exp.Column)
                        else c
                    )
                    projections.append(e)

                if projections and len(projections) == len(
                    example.get("columns", [])
                ):
                    z = node.copy()
                    z.set("expressions", projections)
                    edit(node, z, "projection")

            if isinstance(node, exp.Count):
                z = node.copy()
                arg = node.this

                if isinstance(arg, exp.Distinct):
                    z.set("this", arg.expressions[0].copy())
                    edit(node, z, "count_plain")

                elif not isinstance(arg, exp.Star):
                    z.set(
                        "this",
                        exp.Distinct(expressions=[arg.copy()]),
                    )
                    edit(node, z, "count_distinct")

                # COUNT(*) over joins may count relations, not entities.
                if isinstance(arg, exp.Star):
                    for c in list(t.find_all(exp.Column))[:8]:
                        if c.name.lower().endswith("id"):
                            z = node.copy()
                            z.set(
                                "this",
                                exp.Distinct(
                                    expressions=[c.copy()]
                                ),
                            )
                            edit(node, z, "count_distinct")

            if isinstance(
                node,
                (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ),
            ):
                if isinstance(node.expression, exp.Literal):
                    for cls in (
                        exp.GT,
                        exp.GTE,
                        exp.LT,
                        exp.LTE,
                        exp.EQ,
                        exp.NEQ,
                    ):
                        if cls is not type(node):
                            edit(
                                node,
                                cls(
                                    this=node.this.copy(),
                                    expression=node.expression.copy(),
                                ),
                                "compare",
                            )

            if isinstance(node, exp.Ordered):
                z = node.copy()
                z.set("desc", not bool(z.args.get("desc")))
                edit(node, z, "order")

            if isinstance(node, (exp.Max, exp.Min, exp.Sum, exp.Avg)):
                for cls in (exp.Max, exp.Min, exp.Sum, exp.Avg):
                    if cls is not type(node):
                        edit(
                            node,
                            cls(this=node.this.copy()),
                            "aggregate",
                        )

            if isinstance(node, (exp.And, exp.Or)):
                cls = exp.Or if isinstance(node, exp.And) else exp.And
                edit(
                    node,
                    cls(
                        this=node.this.copy(),
                        expression=node.expression.copy(),
                    ),
                    "boolean",
                )

    return result


def features(q, original, sql, source):
    t = tree(sql)
    names = ["bias", "source=" + source]

    if t is None:
        names.append("invalid")
    else:
        ops = sorted({n.key for n in t.walk()})
        words = re.findall(r"[a-z]+|\d+", q.lower())

        names += ["op=" + v for v in ops]
        names += [
            "q=" + w + "|op=" + v
            for w in set(words)
            for v in ops
        ]
        names += [
            "q=" + w + "|src=" + source for w in set(words)
        ]
        names += [
            "tables="
            + str(min(5, len(list(t.find_all(exp.Table)))))
        ]
        names += ["outputs=" + str(len(t.expressions))]

        for literal in t.find_all(exp.Literal):
            names.append(
                "literal_in_question="
                + str(literal.this.lower() in q.lower())
            )

    names.append("unchanged=" + str(key(sql) == key(original)))

    out = {}
    for name in names:
        h = int.from_bytes(
            hashlib.blake2s(
                name.encode(), digest_size=4
            ).digest(),
            "little",
        )
        i = h % DIM
        out[i] = out.get(i, 0.0) + (
            1 if h & 0x80000000 else -1
        )

    norm = math.sqrt(sum(v * v for v in out.values()))
    return {i: v / norm for i, v in out.items()}


def value(weights, x):
    return sum(weights[i] * v for i, v in x.items())


class Agent:
    def __init__(self, model):
        self.w = model["weights"]
        self.pool = None
        self.scores = {}

    def act(self, o):
        original = o["issue_sql"]
        q = o["task"]["question"]

        checked = {
            key(e["sql"]): e["observation"]
            for e in o["history"]
            if e["tool"] == "check"
        }

        # The exact original draft must be checked first.
        if not o["history"] and o["remaining"]:
            return {"tool": "check", "sql": original}

        hint_events = [
            e for e in o["history"]
            if e["tool"] == "repair_hint"
        ]

        # Do not stop merely because the original passes.
        if not hint_events and o["remaining"]:
            return {"tool": "repair_hint"}

        if self.pool is None:
            hints = (
                hint_events[0]["observation"]
                if hint_events
                else []
            )
            seeds = [(original, "original")] + [
                (s, "hint")
                for s in hints
                if isinstance(s, str) and s.strip()
            ]

            self.pool = candidates(q, seeds, o["example"])

            for s, source in self.pool:
                self.scores[key(s)] = value(
                    self.w,
                    features(q, original, s, source),
                )

        ranked = sorted(
            self.pool,
            key=lambda p: self.scores[key(p[0])],
            reverse=True,
        )

        if o["remaining"]:
            # Test hints before speculative rewrites.
            unseen = [
                p for p in ranked if key(p[0]) not in checked
            ]
            hinted = [p for p in unseen if p[1] == "hint"]

            if hinted or unseen:
                return {
                    "tool": "check",
                    "sql": (hinted or unseen)[0][0],
                }

        tested = [
            p for p in ranked if key(p[0]) in checked
        ]

        def final_score(p):
            fb = checked[key(p[0])]
            return (
                bool(fb.get("matches_example")),
                bool(fb.get("ok")),
                self.scores[key(p[0])],
            )

        best = (
            max(tested, key=final_score)[0]
            if tested
            else original
        )
        return {"tool": "submit", "sql": best}


@lru_cache(maxsize=4)
def load_model(path):
    model = json.loads(Path(path).read_text())
    if (
        model.get("version") != 5
        or len(model["weights"]) != DIM
    ):
        raise ValueError("Invalid V5 checkpoint")
    return model


def create_agent(checkpoint=None):
    path = checkpoint or Path(__file__).with_name("model_v5.json")
    return Agent(load_model(str(path)))