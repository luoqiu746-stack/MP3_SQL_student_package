"""Construct set operations at the grain of the requested output."""
import re
from sqlglot import exp
from repair_v16 import agent_v14
from repair_v16.agent_v5 import tree
from repair_v16.agent_v9_release import comparable
def quote(name):
    return exp.to_identifier(name, quoted=True).sql(dialect="sqlite")


def literal(value):
    return exp.Literal.string(value).sql(dialect="sqlite")


def identifier(text):
    return bool(re.fullmatch(r"[\w ]+", text))


def members(select):
    result = {}
    for p in select.find_all(exp.In, exp.EQ, exp.NEQ, exp.Like):
        if not isinstance(p.this, exp.Column):
            continue
        vals = p.expressions if isinstance(p, exp.In) else [p.expression]
        for v in vals:
            if isinstance(v, exp.Literal) and v.is_string:
                value = v.this.strip("%")
                if value:
                    result.setdefault(p.this.name, set()).add(value)
    return result


def proposals(o, intersection=True, union=True):
    q = o["task"]["question"].casefold()
    labels = o["example"]["columns"]
    if len(labels) != 1 or not identifier(labels[0]):
        return []
    output = labels[0]
    both = intersection and bool(re.search(r"\bboth\b.*\band\b", q))
    minus = intersection and bool(re.search(r"\bbut (?:not|never)\b", q))
    vertical = union and " and " in q
    if not (both or minus or vertical):
        return []
    seeds = [s for e in o["history"] if e["tool"] == "repair_hint" for s in e["observation"]]
    seeds.append(o["issue_sql"])
    options = {}
    for sql in dict.fromkeys(seeds):
        t = tree(sql)
        if t is None:
            continue
        for s in t.find_all(exp.Select):
            sources = {n.alias_or_name.casefold(): n.name for n in s.find_all(exp.Table)
                       if n.find_ancestor(exp.Select) is s}
            projected = [c for p in s.expressions for c in [p.unalias()]
                         if isinstance(c, exp.Column) and c.name.casefold() == output.casefold()]
            owners = list(dict.fromkeys(sources[c.table.casefold()] for c in projected
                                        if c.table.casefold() in sources))
            if not owners and len(sources) == 1 and projected:
                owners = list(sources.values())
            if vertical and len(owners) == 2 and all(
                    re.search(r"\b" + re.escape(n.casefold().rstrip("s")) + r"s?\b", q)
                    for n in owners):
                options[" UNION ".join(f"SELECT {quote(n)}.{quote(output)} FROM {quote(n)}" for n in owners)] = 4
            if not (both or minus) or len(owners) != 1:
                continue
            src = s.args.get("from")
            if src is None:
                continue
            for name, vals in members(s).items():
                mentioned = sorted((q.find(v.casefold()), v) for v in vals
                                   if len(v) <= 128 and v.casefold() in q)
                if len(mentioned) != 2:
                    continue
                left, right = (v for _, v in mentioned)
                sep = " INTERSECT " if both else " EXCEPT "
                simple = [f"SELECT {quote(owners[0])}.{quote(output)} FROM {quote(owners[0])} "
                          f"WHERE {quote(owners[0])}.{quote(name)} = {literal(v)}" for v in (left, right)]
                options.setdefault(sep.join(simple), 3)
                # Also preserve a cross-table relationship supplied by the draft.
                if s.args.get("joins") and projected:
                    col = next((c for c in s.find_all(exp.Column) if c.name == name and
                                c.table.casefold() in sources and c.find_ancestor(exp.Select) is s), None)
                    if col is not None:
                        sides = []
                        for v in (left, right):
                            arm = exp.select(projected[0].copy()).from_(src.this.copy())
                            arm.set("joins", [j.copy() for j in s.args["joins"]])
                            sides.append(arm.where(col.copy().eq(exp.Literal.string(v))).sql(dialect="sqlite"))
                        options.setdefault(sep.join(sides), 2)
    return [s for s in sorted(options, key=lambda s: -options[s]) if len(s.encode()) <= 16000]


class Agent:
    def __init__(self, checkpoint=None, model=None, intersection=True, union=True):
        self.base = agent_v14.Agent(checkpoint, agent_v14.asset() if model is None else model)
        self.intersection, self.union = intersection, union
        self.considered = []
        self.deferred = self.pending = None
        self.done = False

    def act(self, o):
        if self.pending:
            last = o["history"][-1]
            assert last["tool"] == "check" and last["sql"] == self.pending
            self.pending = None
            if last["observation"]["matches_example"]:
                return {"tool":"submit", "sql":last["sql"]}
            return self.deferred
        action = self.base.act(o)
        # The inherited guarded probe can already have promised its last check.
        if action["tool"] == "check" and self.base.base.pending and self.base.base.deferred:
            return action
        if self.done or action["tool"] not in ("check", "submit"):
            return action
        if not (o["remaining"] == 2 or action["tool"] == "submit"):
            return action
        self.done = True
        self.considered = proposals(o, self.intersection, self.union)
        checked = {comparable(e["sql"]): e["observation"]["matches_example"]
                   for e in o["history"] if e["tool"] == "check"}
        for sql in self.considered:
            k = comparable(sql)
            if k == comparable(action["sql"]):
                return action
            if k in checked:
                if checked[k]:
                    return {"tool":"submit","sql":sql}
            elif o["remaining"]:
                self.pending, self.deferred = sql, action
                return {"tool":"check","sql":sql}
        return action


def create_agent(checkpoint=None):
    return Agent(checkpoint)
