"""Diversify SQL checks and compare output expressions structurally."""
import re
from functools import lru_cache

from sqlglot import exp
from repair_v16.agent_v5 import key, tree
from repair_v16.agent_v6 import compatible
from repair_v16.agent_v7_release import tie_features
from repair_v16.agent_v8_release import create_agent as make_v8, output_terms as v8_output_terms


@lru_cache(maxsize=2048)
def identity(sql):
    t = tree(sql)
    if not isinstance(t, exp.Select) or t.find(exp.Subquery) or t.args.get("with") or sum(1 for _ in t.find_all(exp.Select)) != 1:
        return key(sql)
    z = t.copy()
    tables = list(z.find_all(exp.Table))
    aliases = {tab.alias_or_name.casefold(): tab.name.casefold() for tab in tables}
    if len(set(aliases.values())) != len(tables):
        return key(sql)
    for c in z.find_all(exp.Column):
        if c.table.casefold() in aliases:
            c.set("table", exp.to_identifier(aliases[c.table.casefold()], quoted=True))
    for tab in tables:
        tab.set("alias", None)
    return z.sql(dialect="sqlite")


def expression_key(expression):
    node = expression.unalias().copy()
    for col in node.find_all(exp.Column):
        col.set("table", None)
    return node.sql(dialect="sqlite", normalize=True)


class DiverseAgent:
    def __init__(self, checkpoint):
        self.v8 = make_v8(checkpoint)

    def act(self, o):
        action = self.v8.act(o)
        engine = self.v8.base
        if engine.pool is None:
            return action
        checks = [e for e in o["history"] if e["tool"] == "check"]
        if action["tool"] == "check":
            visited = {identity(e["sql"]) for e in checks}
            if identity(action["sql"]) in visited:
                fresh = [(s,src) for s,src in engine.pool if identity(s) not in visited and compatible(s,o["example"])]
                if fresh:
                    sql, _ = max(fresh, key=lambda p: (p[1]=="hint",engine.scores[key(p[0])]))
                    return {"tool":"check", "sql":sql}
            return action
        if action["tool"] != "submit":
            return action
        passing = [e for e in checks if e["observation"]["matches_example"]]
        if len(passing) < 2:
            return action
        expected = [expression_key(e) for e in v8_output_terms(o["example"]["columns"])]
        hints = {key(s) for s,src in engine.seeds if src=="hint"}
        def score(event):
            sql = event["sql"]
            query = tree(sql)
            if query is None:
                return -float("inf")
            x = tie_features(sql,o["issue_sql"],hints,o["task"]["question"],
                             o["example"]["columns"],event["observation"]["row_count"])
            prior = engine.scores.get(key(sql),-100) + sum(w*v for w,v in zip(engine.tie,x))
            if isinstance(query,exp.Select) and expected:
                actual = [expression_key(e) for e in query.expressions]
                if actual == expected:
                    prior += 3
            if o["ordered"] and query.args.get("order"):
                prior += 2
            return prior
        return {"tool":"submit","sql":max(passing,key=score)["sql"]}



def propose(sql, question):
    t = tree(sql)
    if not isinstance(t, exp.Select) or any(t.args.get(k) for k in ("limit","group","order","having","with")):
        return
    if not t.args.get("where") or t.find(exp.Subquery) or any(e.find(exp.AggFunc) for e in t.expressions):
        return
    predicate = t.args["where"].this.unnest()
    if re.search(r"\bboth\b",question):
        if isinstance(predicate,exp.In) and len(predicate.expressions)==2:
            terms = [exp.EQ(this=predicate.this.copy(), expression=v.copy()) for v in predicate.expressions]
        elif isinstance(predicate,(exp.Or,exp.And)):
            terms = [predicate.this.unnest(),predicate.expression.unnest()]
        else:
            return
        if not all(isinstance(p,exp.EQ) and isinstance(p.expression,exp.Literal) for p in terms):
            return
        if terms[0].this != terms[1].this or terms[0].expression == terms[1].expression:
            return
        arms = [t.copy(),t.copy()]
        for arm,term in zip(arms,terms):
            arm.set("where",exp.Where(this=term.copy()))
        yield exp.Intersect(this=arms[0],expression=arms[1],distinct=True)
    elif re.search(r"\b(never|without|not|no)\b",question) and t.args.get("joins"):
        if not isinstance(predicate,(exp.EQ,exp.NEQ,exp.Like)) or not isinstance(predicate.expression,exp.Literal):
            return
        projected = [e.unalias() for e in t.expressions]
        if not projected or not all(isinstance(c,exp.Column) and c.table for c in projected):
            return
        owner = projected[0].table.lower()
        if not all(c.table.lower()==owner for c in projected):
            return
        tabs = [tab for tab in t.find_all(exp.Table) if tab.alias_or_name.lower()==owner]
        if len(tabs)!=1:
            return
        left = exp.select(*(e.copy() for e in t.expressions)).from_(tabs[0].copy())
        right = t.copy()
        if isinstance(predicate,exp.NEQ):
            right.set("where",exp.Where(this=exp.EQ(this=predicate.this.copy(),expression=predicate.expression.copy())))
        yield exp.Except(this=left,expression=right,distinct=True)


class SetAgent:
    def __init__(self, checkpoint):
        self.base = DiverseAgent(checkpoint)
        self.proposed = {}

    def act(self,o):
        action = self.base.act(o)
        engine = self.base.v8.base
        if engine.pool is None:
            return action
        checks = {key(e["sql"]):e["observation"] for e in o["history"] if e["tool"]=="check"}
        if action["tool"]=="submit":
            for k,s in self.proposed.items():
                if checks.get(k,{}).get("matches_example"):
                    return {"tool":"submit","sql":s}
        if 0<o["remaining"]<=3 and len(self.proposed)<2:
            for seed,_ in reversed(engine.seeds):
                for z in propose(seed,o["task"]["question"].lower()):
                    s=z.sql(dialect="sqlite")
                    if len(s.encode())>16000 or key(s) in checks:
                        continue
                    self.proposed[key(s)]=s
                    engine.add([(s,"projection")],o)
                    return {"tool":"check","sql":s}
        return action



def output_terms(columns):
    result = []
    allowed = (exp.Column, exp.Identifier, exp.Star, exp.Count, exp.Avg, exp.Min,
               exp.Max, exp.Sum, exp.Distinct)
    for label in columns:
        parsed = tree("SELECT " + label)
        if not isinstance(parsed, exp.Select) or set(parsed.args) - {"expressions", "kind", "hint", "distinct", "limit", "operation_modifiers"}:
            return []
        if len(parsed.expressions) != 1:
            return []
        expr = parsed.expressions[0]
        if any(not isinstance(n, allowed) for n in expr.walk()) or expr.is_star:
            return []
        result.append(expr.copy())
    return result


def schema_candidates(sql, labels, schema):
    root = tree(sql)
    if not isinstance(root, exp.Select) or root.find(exp.Subquery) or root.args.get("with"):
        return
    source = root.args.get("from") or root.args.get("from_")
    if not source or not isinstance(source.this, exp.Table):
        return
    joins = root.args.get("joins") or []
    if not all(isinstance(j.this, exp.Table) for j in joins):
        return
    tables = {t["name"].lower(): t for t in schema}
    fields = {name: {c["name"].lower() for c in t["columns"]} for name,t in tables.items()}
    used = [source.this] + [j.this for j in joins]
    aliases = {t.alias_or_name.lower(): t.name.lower() for t in used}
    if len(aliases) != len(used):
        return

    outputs = output_terms(labels)
    z = root.copy()
    projected_aliases = {e.alias.lower(): e.this for e in z.expressions if e.alias}
    for name in ("order", "having", "group"):
        if z.args.get(name):
            for col in list(z.args[name].find_all(exp.Column)):
                if not col.table and col.name.lower() in projected_aliases:
                    col.replace(projected_aliases[col.name.lower()].copy())
    if outputs:
        z.set("expressions", outputs)
    # Preserve the filters/aggregation/order. Collapse to a single table only
    # when every referenced column is declared by that table.
    simple = z.copy()
    simple.set("joins", None)
    used_cols = list(simple.find_all(exp.Column))
    wanted = {c.name.lower() for c in used_cols}
    if wanted and all(c.name != "*" for c in used_cols):
        for name, meta in tables.items():
            if wanted <= fields[name] and (name in aliases.values() or not any(wanted <= fields.get(v,set()) for v in aliases.values())):
                fixed = simple.copy()
                fixed.set("from", exp.From(this=exp.Table(this=exp.to_identifier(meta["name"], quoted=True))))
                for c in fixed.find_all(exp.Column):
                    c.set("table", None)
                yield 4 + int(name in aliases.values()), fixed

    # Correct or extend one JOIN using declared foreign keys, in either direction.
    for alias, owner in aliases.items():
        for peer, peer_meta in tables.items():
            if owner == peer or owner not in tables:
                continue
            relations = [(fk["from"],fk["to"]) for fk in tables[owner]["foreign_keys"] if fk["table"].lower() == peer]
            relations += [(fk["to"],fk["from"]) for fk in peer_meta["foreign_keys"] if fk["table"].lower() == owner]
            for left, right in relations:
                if not left or not right:
                    continue
                for i, j in enumerate(joins):
                    other = j.this.alias_or_name
                    if j.this.name.lower() != peer or alias not in [t.alias_or_name.lower() for t in used[:i+1]]:
                        continue
                    if not isinstance(j.args.get("on"), exp.EQ):
                        continue
                    condition = exp.EQ(this=exp.column(left, table=alias), expression=exp.column(right, table=other))
                    changed = z.copy()
                    changed.args["joins"][i].set("on", condition)
                    yield 4, changed
                if peer in aliases.values():
                    continue
                missing = [c for c in z.find_all(exp.Column) if c.name.lower() not in
                           (fields.get(aliases.get(c.table.lower()), set()) if c.table else
                            set.union(set(), *(fields.get(v,set()) for v in aliases.values())))]
                if not missing or not all(c.name.lower() in fields[peer] for c in missing):
                    continue
                fixed = z.copy()
                for c in fixed.find_all(exp.Column):
                    if any(c == m for m in missing):
                        c.set("table", exp.to_identifier(peer_meta["name"], quoted=True))
                condition = exp.EQ(this=exp.column(left,table=alias), expression=exp.column(right,table=peer_meta["name"]))
                fixed.append("joins", exp.Join(this=exp.Table(this=exp.to_identifier(peer_meta["name"], quoted=True)), on=condition))
                yield 7, fixed


def comparable(sql):
    """Ignore identifier case/quoting, preserving case-sensitive SQL literals."""
    t = tree(sql)
    if t is None:
        return sql
    z = t.copy()
    for i in z.find_all(exp.Identifier):
        i.set("quoted", False)
        i.set("this", i.this.lower())
    return z.sql(dialect="sqlite")


class Agent:
    def __init__(self, checkpoint):
        self.base = SetAgent(checkpoint)
        self.repairs = None

    def act(self, o):
        action = self.base.act(o)
        checks = [e for e in o["history"] if e["tool"]=="check"]
        engine = self.base.base.v8.base
        if engine.pool is None or o["remaining"] == 0 or any(e["observation"]["matches_example"] for e in checks):
            return action
        schema = next((e["observation"] for e in o["history"] if e["tool"]=="schema"), None)
        if schema is None:
            if o["remaining"] == 3 and not self.base.proposed:
                return {"tool":"schema"}
            return action
        if o["remaining"]>2:
            return action
        if self.repairs is None:
            options = []
            for sql,source in dict.fromkeys(engine.seeds):
                for priority,expr in schema_candidates(sql,o["example"]["columns"],schema):
                    s=expr.sql(dialect="sqlite")
                    if len(s.encode())<=16000:
                        options.append((priority+int(source=="hint"),s))
            self.repairs = sorted(options,key=lambda pair:pair[0],reverse=True)
        visited = {comparable(e["sql"]) for e in checks}
        for _,sql in self.repairs:
            if comparable(sql) not in visited:
                engine.add([(sql,"projection")],o)
                return {"tool":"check","sql":sql}
        return action


def create_agent(checkpoint=None):
    return Agent(checkpoint)
