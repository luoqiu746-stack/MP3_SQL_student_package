"""Propose a schema-grounded flat SELECT when V11 still has an ambiguous answer."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re

from sqlglot import exp
from repair_v16.agent_v11 import create_agent as make_base, normalized
from repair_v16.agent_v9_release import comparable, output_terms
from repair_v16.agent_v5 import tree


def words(value):
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
    return {w.removesuffix("s") for w in re.findall("[a-z]+", value.lower()) if len(w) > 1}


def cues(question, labels, ordered):
    text = question.lower()
    patterns = {
        "sort": r"\b(ascending|descending|order|ordered|sorted|alphabetical)",
        "extreme": r"\b(highest|lowest|most|least|largest|smallest|oldest|youngest|recent|maximum|minimum|top)\b",
        "each": r"\b(each|per|every|grouped)\b",
        "qty": r"\b(how many|count|number of)\b",
        "distinct": r"\b(distinct|different|unique)\b",
        "condition": r"\b(where|whose|who|with|than|named|called|located|from|contains)\b",
        "relation": r"\b(both|either|never|without|all of|corresponding)\b",
    }
    result = [k for k, pattern in patterns.items() if re.search(pattern, text)]
    result.append("ordered=" + str(bool(ordered)))
    result.extend("out=" + t.key for t in output_terms(labels))
    return sorted(set(result))


def shape(query):
    if not isinstance(query, exp.Select):
        return None
    src = query.args.get("from")
    if not src or not isinstance(src.this, exp.Table) or query.args.get("joins"):
        return None
    if any(query.args.get(k) for k in ("with", "having", "offset", "qualify")):
        return None
    if sum(1 for _ in query.find_all(exp.Select)) != 1:
        return None
    return "".join(str(int(bool(query.args.get(k)))) for k in
                   ("where", "group", "order", "limit", "distinct"))


@lru_cache(maxsize=1)
def model():
    return json.loads(Path(__file__).with_name("model_v12.json").read_text())


@lru_cache(maxsize=4096)
def prior(program, signals):
    data = model()
    def rate(counts):
        return (counts.get(program, 0) + 0.5) / (sum(counts.values()) + 1)
    base = math.log(rate(data["all"]))
    votes = [math.log(rate(data[s])) - base for s in signals if s in data]
    return base + sum(votes) / max(1, len(votes) ** 0.5)


def unqualify(expr):
    expr = expr.copy()
    for col in expr.find_all(exp.Column):
        col.set("table", None)
        col.set("this", exp.to_identifier(col.name, quoted=True))
    return expr


def field_names(expr):
    return {c.name.lower() for c in expr.find_all(exp.Column)}


def components(seeds, question):
    conditions, orders = {}, {}
    support = Counter()
    q = question.lower()
    for sql in dict.fromkeys(seeds):
        raw = tree(sql)
        if raw is None:
            continue
        support.update({t.name.lower() for t in raw.find_all(exp.Table)})
        outer = normalized(sql)
        if outer is None:
            continue
        where = outer.args.get("where")
        if where is not None:
            terms = list(where.this.flatten()) if isinstance(where.this, exp.And) else [where.this]
            for entry in [where.this, *terms]:
                if not field_names(entry) or entry.find(exp.Select):
                    continue
                literals = list(entry.find_all(exp.Literal))
                if not literals or any(not lit.this.strip("%") or lit.this.strip("%").lower() not in q
                                       for lit in literals):
                    continue
                pred = unqualify(entry)
                conditions[pred.sql()] = pred
                if isinstance(pred, (exp.GTE, exp.LTE, exp.GT, exp.LT, exp.NEQ)) and any(l.is_string for l in literals):
                    if not re.search(r"\b(not|except|before|after|than|over|under)\b", q):
                        eq = exp.EQ(this=pred.this.copy(), expression=pred.expression.copy())
                        conditions[eq.sql()] = eq
                if isinstance(pred, exp.EQ) and isinstance(pred.expression, exp.Literal) and pred.expression.is_string:
                    if re.search(r"\b(contain\w*|includes?|begins?|starts?|ends?)\b", q):
                        value = pred.expression.this
                        start = bool(re.search(r"\b(begins?|starts?)\b", q))
                        end = bool(re.search(r"\bends?\b", q))
                        like = exp.Like(this=pred.this.copy(), expression=exp.Literal.string(
                            ("" if start else "%") + value + ("" if end else "%")))
                        conditions[like.sql()] = like
        order = outer.args.get("order")
        if order:
            for node in order.expressions:
                term = node.this
                if isinstance(term, (exp.Column, exp.Count, exp.Sum, exp.Avg)):
                    term = unqualify(term)
                    orders[term.sql()] = term
    return conditions.values(), orders.values(), support


def proposals(o, schema, seeds, use_prior):
    labels = o["example"]["columns"]
    projections = [unqualify(term) for term in output_terms(labels)]
    if not projections or len(projections) != len(labels):
        return []
    q = o["task"]["question"]
    qwords = words(q)
    signals = cues(q, labels, o["ordered"])
    flags = set(signals)
    if "relation" in flags:
        return []
    filters, seed_orders, support = components(seeds, q)
    required = set.union(*(field_names(t) for t in projections))
    outputs = [t for t in projections if isinstance(t, exp.Column)]
    aggs = any(t.find(exp.AggFunc) is not None for t in projections)
    desc = not bool(re.search(r"\b(least|lowest|smallest|youngest|earliest|fewest|minimum|ascending|alphabetical\w*)\b", q.lower()))
    if "extreme" not in flags:
        desc = bool(re.search(r"\b(descending|decreasing|reverse)\b", q.lower()))
    candidates = {}
    for record in schema:
        table = record["name"]
        fields = {col["name"].lower(): col["name"] for col in record["columns"]}
        if not required <= fields.keys():
            continue
        table_hit = len(words(table) & qwords)
        if not table_hit and not support[table.lower()] and not required:
            continue
        grounded = [p for p in filters if field_names(p) <= fields.keys()]
        orders = {term.sql(): term for term in seed_orders if field_names(term) <= fields.keys()}
        if "extreme" in flags or "sort" in flags or o["ordered"]:
            for name in fields.values():
                if words(name) & qwords:
                    col = exp.column(name, quoted=True)
                    orders[col.sql()] = col
            if len(outputs) == 1:
                orders[outputs[0].sql()] = outputs[0]
        order_choices = [None] + (list(orders.values()) if ("extreme" in flags or "sort" in flags or o["ordered"]) else [])
        for predicate in [None, *grounded]:
            for order in order_choices:
                z = exp.select(*(e.copy() for e in projections)).from_(
                    exp.Table(this=exp.to_identifier(table, quoted=True)))
                if predicate is not None:
                    z = z.where(predicate.copy())
                if outputs and (aggs or ("each" in flags and isinstance(order, exp.AggFunc))):
                    z = z.group_by(*(c.copy() for c in outputs))
                if "distinct" in flags and not aggs and not z.args.get("group"):
                    z = z.distinct()
                if order is not None:
                    z = z.order_by(exp.Ordered(this=order.copy(), desc=desc, nulls_first=not desc))
                    if "extreme" in flags:
                        top = re.search(r"\btop\s+(\d+)\b", q.lower())
                        z = z.limit(int(top[1]) if top else 1)
                weight = min(3, support[table.lower()]) * 0.3 + 1.3 * min(2, table_hit)
                if predicate is not None:
                    weight += 2 + 0.3 * len(list(predicate.find_all(exp.Literal)))
                    weight += 0.5 * len(words(" ".join(field_names(predicate))) & qwords)
                    if isinstance(predicate, exp.Like) and re.search(r"\b(contain\w*|starts?|ends?)\b", q.lower()):
                        weight += 2
                if order is not None:
                    weight += 1 + 0.65 * len(words(" ".join(field_names(order))) & qwords)
                    if order.sql() in {s.sql() for s in seed_orders}:
                        weight += 0.5
                if use_prior:
                    weight += prior(shape(z), tuple(signals))
                sql = z.sql(dialect="sqlite")
                if len(sql.encode()) <= 16000:
                    candidates[sql] = weight
    return sorted(candidates, key=lambda s: -candidates[s])


class GroundedAgent:
    def __init__(self, checkpoint, use_prior=True, on_sparse=True):
        self.base = make_base(checkpoint)
        self.use_prior = use_prior
        self.on_sparse = on_sparse
        self.fallback = None
        self.pending = None
        self.deferred = None

    def act(self, o):
        if self.pending is not None:
            feedback = o["history"][-1]["observation"]
            return {"tool": "submit", "sql": self.pending if feedback["matches_example"] else self.fallback}
        action = self.deferred if self.deferred is not None else self.base.act(o)
        self.deferred = None
        if not o["remaining"] or action["tool"] not in ("submit", "check"):
            return action
        checks = [e for e in o["history"] if e["tool"] == "check"]
        passing = [e for e in checks if e["observation"]["matches_example"]]
        if passing and (not self.on_sparse or o["example"]["row_count"] > 1):
            return action
        if passing and action["tool"] != "submit":
            return action
        if not passing and o["remaining"] != 1 and action["tool"] != "submit":
            return action
        fallback = action["sql"]
        if passing and shape(tree(fallback)) is not None:
            return action
        schema = next((e["observation"] for e in o["history"] if e["tool"] == "schema"), None)
        if schema is None:
            if passing and o["remaining"] >= 2:
                self.deferred = action
                return {"tool": "schema"}
            return action
        seeds = [o["issue_sql"], *(s for e in o["history"] if e["tool"] == "repair_hint" for s in e["observation"])]
        seen = {comparable(e["sql"]) for e in checks}
        seen.add(comparable(fallback))
        required_tables = set()
        if passing:
            question_words = words(o["task"]["question"])
            parent = tree(fallback)
            if parent is not None:
                required_tables = {t.name.lower() for t in parent.find_all(exp.Table)
                                   if words(t.name) and words(t.name) <= question_words}
        for sql in proposals(o, schema, seeds, self.use_prior):
            if required_tables and not required_tables <= {t.name.lower() for t in tree(sql).find_all(exp.Table)}:
                continue
            if comparable(sql) not in seen:
                self.pending, self.fallback = sql, fallback
                return {"tool": "check", "sql": sql}
        return action


def create_agent(checkpoint=None):
    return GroundedAgent(checkpoint)
