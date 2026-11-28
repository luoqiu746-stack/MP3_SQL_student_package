"""V8. Use public check feedback to repair a SELECT projection within the V7 budget."""
import re
from collections import Counter

from sqlglot import exp

from repair_v16.agent_v5 import key, tree
from repair_v16.agent_v7_release import create_agent as make_v7
from repair_v16.agent_v7_release import signature


def output_terms(labels):
    """Accept column and aggregate expressions. Copy only the parsed expression."""
    allowed = (exp.Column, exp.Identifier, exp.Star, exp.Count, exp.Avg, exp.Min,
               exp.Max, exp.Sum, exp.Distinct)
    result = []
    for label in labels:
        parsed = tree("SELECT " + label)
        if not isinstance(parsed, exp.Select) or len(parsed.expressions) != 1:
            return []
        if any(value for name, value in parsed.args.items() if name != "expressions"):
            return []
        expression = parsed.expressions[0]
        if expression.is_star or any(not isinstance(node, allowed) for node in expression.walk()):
            return []
        result.append(expression.copy())
    return result


def infer_projection(query, feedback, expected):
    """Match complete columns by their value multisets, preserving multiplicities."""
    if not feedback["ok"] or not expected["rows"] or expected["truncated"] or feedback["truncated"]:
        return None
    if feedback["row_count"] != expected["row_count"] or len(feedback["columns"]) != len(query.expressions):
        return None
    mapped = []
    for index, label in enumerate(expected["columns"]):
        wanted = Counter(row[index] for row in expected["rows"])
        matches = [i for i in range(len(feedback["columns"]))
                   if Counter(row[i] for row in feedback["rows"]) == wanted]
        if len(matches) > 1:
            matches = [i for i in matches if signature(feedback["columns"][i]) == signature(label)]
        if len(matches) != 1 or matches[0] in mapped:
            return None
        mapped.append(matches[0])
    return [query.expressions[i].copy() for i in mapped]


def replace_projection(query, outputs):
    fixed = query.copy()
    aliases = {e.alias.lower(): e.this for e in query.expressions if isinstance(e, exp.Alias)}
    for name in ("group", "having", "order"):
        clause = fixed.args.get(name)
        if clause:
            for col in list(clause.find_all(exp.Column)):
                if not col.table and col.name.lower() in aliases:
                    col.replace(aliases[col.name.lower()].copy())
    fixed.set("expressions", [e.copy() for e in outputs])
    return fixed


def projection_from_headers(query, labels):
    outputs = output_terms(labels)
    if not outputs:
        return None
    selectable = {}
    for col in query.find_all(exp.Column):
        selectable.setdefault(col.name.lower(), {})[col.table.lower()] = col
    for expression in outputs:
        for col in expression.find_all(exp.Column):
            locations = selectable.get(col.name.lower(), {})
            if len(locations) == 1:
                source = next(iter(locations.values()))
                col.set("table", source.args["table"].copy() if source.table else None)
            elif len(locations) > 1:
                if col.table.lower() not in locations:
                    return None
            elif col.table:
                col.set("table", None)
    return replace_projection(query, outputs)


def candidates(event, observation):
    query = tree(event["sql"])
    if not isinstance(query, exp.Select) or query.find(exp.Subquery):
        return
    expected = observation["example"]
    question = observation["task"]["question"].lower()
    mapped = infer_projection(query, event["observation"], expected)
    if mapped:
        yield 9, replace_projection(query, mapped)
    fixed = projection_from_headers(query, expected["columns"])
    if fixed is None:
        return
    yield 3, fixed
    joins = fixed.args.get("joins") or []
    if any(join.side == "LEFT" for join in joins) and not re.search(
        r"\b(no|zero|without|including|even|none|not|never)\b", question
    ):
        fixed = fixed.copy()
        for join in fixed.args["joins"]:
            if join.side == "LEFT":
                join.set("side", None)
                join.set("kind", None)
        yield 5, fixed
    if fixed.args.get("group"):
        columns = [e.unalias() for e in fixed.expressions if isinstance(e.unalias(), exp.Column)]
        if columns:
            grouped = fixed.copy()
            grouped.set("group", exp.Group(expressions=[c.copy() for c in columns]))
            yield 4, grouped
    if fixed.args.get("distinct") and not re.search(r"\b(distinct|different|unique)\b", question):
        plain = fixed.copy()
        plain.set("distinct", None)
        yield 3, plain


class ProjectionAgent:
    def __init__(self, base, use_repairs=True, use_aggregate_rank=True):
        self.base = base
        self.use_repairs = use_repairs
        self.use_aggregate_rank = use_aggregate_rank
        self.offered = set()

    def act(self, observation):
        action = self.base.act(observation)
        if self.base.pool is None or observation["remaining"] > 4:
            return action
        checks = [e for e in observation["history"] if e["tool"] == "check"]
        passing = [e for e in checks if e["observation"]["matches_example"]]
        labels = [signature(s) for s in observation["example"]["columns"]]
        has_expression_label = any("(" in label for label in labels)

        def exact_projection(sql):
            query = tree(sql)
            return isinstance(query, exp.Select) and [
                signature(e.unalias().sql(dialect="sqlite")) for e in query.expressions
            ] == labels

        if passing:
            if self.use_aggregate_rank and action["tool"] == "submit" and has_expression_label and not exact_projection(action["sql"]):
                aligned = [e for e in passing if exact_projection(e["sql"])]
                if aligned:
                    best = max(aligned, key=lambda e: self.base.scores.get(key(e["sql"]), -100))
                    return {"tool": "submit", "sql": best["sql"]}
            if not has_expression_label or any(exact_projection(e["sql"]) for e in passing):
                return action
        if not self.use_repairs or not observation["remaining"] or len(self.offered) >= 2:
            return action
        checked = {key(e["sql"]) for e in checks}
        seeds = {key(sql) for sql, _ in self.base.seeds}
        proposals = []
        for event in passing or checks:
            if key(event["sql"]) not in seeds or not event["observation"]["ok"]:
                continue
            for priority, expression in candidates(event, observation):
                sql = expression.sql(dialect="sqlite")
                if len(sql.encode()) <= 16000 and key(sql) not in checked:
                    proposals.append((priority + int(event["sql"] != observation["issue_sql"]), sql))
        if proposals:
            sql = max(proposals, key=lambda pair: pair[0])[1]
            self.offered.add(key(sql))
            self.base.add([(sql, "projection")], observation)
            return {"tool": "check", "sql": sql}
        return action


def create_agent(checkpoint=None):
    return ProjectionAgent(make_v7(checkpoint))
