"""Experimental V11. CPU-only SQL repair using a V9 base and a structural prior."""
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from sqlglot import exp
from repair_v16.agent_v5 import key, tree
from repair_v16.agent_v8_release import projection_from_headers
from repair_v16.agent_v9_release import comparable, create_agent as make_v9, expression_key, output_terms

VOCAB = set("""count number many much total sum average mean maximum minimum most least fewest largest
highest lowest smallest top first last descending ascending alphabetical order sorted each per every
same unique distinct different more less fewer above below greater than at between equal exactly both
either or and not no never without have has had all any only include including how show list what
which names ids name id oldest youngest recent times common frequent two three one four five before
after different together corresponding respectively combined aggregate grouped apart except""".split())


@lru_cache(maxsize=2048)
def structure(sql):
    q = tree(sql)
    if q is None:
        return ()
    joins = q.args.get("joins") or []
    group = q.args.get("group")
    outputs = [expression_key(e) for e in q.expressions]
    keys = [expression_key(e) for e in group.expressions] if group else []
    counts = list(q.find_all(exp.Count))
    orders = list(q.find_all(exp.Ordered))
    flags = [bool(q.args.get("distinct")), bool(joins), len(joins)>1, bool(group),
             bool(q.args.get("order")), bool(q.args.get("limit")), bool(q.args.get("where")),
             bool(q.args.get("having")), bool(keys and set(keys)<=set(outputs)),
             any(k.lower().endswith("id") for k in keys), any(j.side=="LEFT" for j in joins),
             any(isinstance(c.this,exp.Star) for c in counts),
             any(isinstance(c.this,exp.Distinct) for c in counts),
             any(o.args.get("desc") for o in orders)]
    for cls in (exp.Subquery,exp.Exists,exp.Intersect,exp.Except,exp.Union,exp.In,exp.Not,
                exp.Or,exp.Like,exp.GTE,exp.GT,exp.LTE,exp.LT,exp.Avg,exp.Max,exp.Min,exp.Sum):
        flags.append(q.find(cls) is not None)
    return tuple(map(int,flags))


def signals(question, labels, ordered, original, hints):
    # Retain grammatical cues and abstract syntax; discard database vocabulary.
    tokens = [w if w in VOCAB else "#" if w.isdigit() else "_" for w in
              re.findall(r"[a-z]+|[0-9]+",question.lower())]
    cues = {w for w in tokens if w!="_"}
    cues.update(a+" "+b for a,b in zip(tokens,tokens[1:]) if a!="_" or b!="_")
    cues.add("cols="+str(min(5,len(labels))))
    if ordered:
        cues.add("ordered")
    for e in output_terms(labels):
        cues.add("output="+e.key)
    for prefix,sql in (("draft",original),("hint",hints[0] if hints else original)):
        cues.update(prefix+str(i) for i,b in enumerate(structure(sql)) if b)
    return sorted(cues)


@lru_cache(maxsize=1)
def assets():
    return json.loads(Path(__file__).with_name("model_v11.json").read_text())


def logits(cues):
    model=assets()
    result=list(model["bias"])
    for cue in cues:
        weights=model["weights"].get(cue)
        if weights:
            for i,w in enumerate(weights):
                result[i]+=w
    return tuple(max(-4,min(4,x)) for x in result)


def exact(sql,labels):
    t=tree(sql)
    target=[expression_key(e) for e in output_terms(labels)]
    return bool(target) and isinstance(t,exp.Select) and [expression_key(e) for e in t.expressions]==target


def score(sql,prior):
    return sum(value for value,active in zip(prior,structure(sql)) if active)


def shape_edits(sql):
    t=tree(sql)
    if not isinstance(t,exp.Select) or t.find(exp.Subquery):
        return
    columns=[e.unalias() for e in t.expressions if isinstance(e.unalias(),exp.Column)]
    if len(columns)==len(t.expressions) and not t.args.get("group"):
        z=t.copy()
        z.set("distinct",None if t.args.get("distinct") else exp.Distinct())
        yield z
    if t.args.get("group") and columns:
        z=t.copy()
        z.set("group",exp.Group(expressions=[c.copy() for c in columns]))
        yield z
        z=t.copy()
        for n in z.find_all(exp.Count):
            n.set("this",exp.Star())
        yield z
    joins=t.args.get("joins") or []
    if any(j.side=="LEFT" for j in joins):
        z=t.copy()
        for j in z.args["joins"]:
            if j.side=="LEFT":
                j.set("side",None)
                j.set("kind",None)
        yield z

@lru_cache(maxsize=2048)
def normalized(sql):
    """Resolve local aliases for comparisons and clause transfer in flat SELECTs."""
    t = tree(sql)
    if not isinstance(t, exp.Select) or sum(1 for _ in t.find_all(exp.Select)) != 1:
        return None
    source = t.args.get("from")
    joins = t.args.get("joins") or []
    if not source or t.args.get("with"):
        return None
    tables = [source.this] + [j.this for j in joins]
    if not all(isinstance(tab, exp.Table) for tab in tables):
        return None
    owners = {tab.alias_or_name.lower(): tab.name for tab in tables}
    if len({name.lower() for name in owners.values()}) != len(tables):
        return None
    z = t.copy()
    for col in z.find_all(exp.Column):
        if col.table and col.table.lower() in owners:
            col.set("table", exp.to_identifier(owners[col.table.lower()], quoted=True))
    for tab in z.find_all(exp.Table):
        tab.set("alias", None)
    return z


@lru_cache(maxsize=2048)
def canonical(sql):
    z = normalized(sql)
    return comparable(z.sql(dialect="sqlite") if z is not None else sql)


def affinity(feedback, wanted):
    if not feedback["ok"]:
        return -4.
    a = Counter(tuple(row) for row in feedback["rows"])
    b = Counter(tuple(row) for row in wanted["rows"])
    overlap = sum((a & b).values()) / max(1, sum((a | b).values()))
    size = abs(feedback["row_count"] - wanted["row_count"]) / max(1,feedback["row_count"],wanted["row_count"])
    return 2*overlap - size + int(len(feedback["columns"]) == len(wanted["columns"]))


def transfer(parent, donor, wanted):
    """Reuse coherent groups of clauses and let the checker verify their composition."""
    owners = {tab.name.lower() for tab in parent.find_all(exp.Table)}
    for keys in (("where",), ("group","having"), ("order","limit"), ("group","having","order","limit")):
        if all(parent.args.get(k) == donor.args.get(k) for k in keys):
            continue
        if any(c.table and c.table.lower() not in owners for k in keys if donor.args.get(k)
               for c in donor.args[k].find_all(exp.Column)):
            continue
        z = parent.copy()
        for k in keys:
            node = donor.args.get(k)
            z.set(k, node.copy() if node is not None else None)
        yield 2., z
        aligned = projection_from_headers(z,wanted["columns"])
        if aligned is not None and aligned != z:
            yield 2.5, aligned


def edits(t, feedback, wanted, question):
    projected = projection_from_headers(t, wanted["columns"])
    # Try the expected projection together with a change to row membership.
    z = projected if projected is not None else t
    if projected is not None and projected != t:
        yield 2.5, projected
    if not feedback["ok"]:
        return
    actual = [tuple(r) for r in feedback["rows"]]
    expected = [tuple(r) for r in wanted["rows"]]
    if actual and expected and not feedback["truncated"] and not wanted["truncated"]:
        if len(actual)>len(expected) and set(actual)==set(expected) and len(expected)==len(set(expected)):
            yield 9., z.distinct()
    if not t.args.get("group") and not t.args.get("limit") and t.args.get("order") and not wanted["truncated"]:
        limit = wanted["row_count"]
        match = re.search(r"\btop\s+(\d+)\b",question)
        if match and int(match[1])==limit and 0<limit<feedback["row_count"]:
            yield 7.,z.limit(limit)
    too_few = feedback["row_count"] < wanted["row_count"]
    null_scalar = actual in ([(None,)], [(0,)]) and expected != actual
    if too_few or null_scalar:
        folded = z.copy()
        changed = False
        for node in folded.walk():
            if isinstance(node,(exp.EQ,exp.In)) and isinstance(node.this,exp.Column):
                values = node.expressions if isinstance(node,exp.In) else [node.expression]
                if values and all(isinstance(v,exp.Literal) and v.is_string and v.this.lower() in question
                                  and re.search("[a-z]",v.this,re.I) for v in values):
                    node.set("this",exp.Collate(this=node.this.copy(),expression=exp.Var(this="NOCASE")))
                    changed=True
        if changed:
            yield 6.,folded
    # Re-root a query on the one table supplying every used column. Require
    # qualified references and equality joins to avoid guessing column ownership.
    joins=z.args.get("joins") or []
    if joins and all(isinstance(j.args.get("on"),exp.EQ) for j in joins):
        pruned=z.copy()
        pruned.set("joins",None)
        owners={c.table.lower() for c in pruned.find_all(exp.Column)}
        if len(owners)==1 and "" not in owners:
            owner=next(iter(owners))
            tab=next((tab for tab in z.find_all(exp.Table) if tab.name.lower()==owner),None)
            if tab is not None:
                pruned.set("from",exp.From(this=tab.copy()))
                yield 4.,pruned


class SearchAgent:
    def __init__(self, checkpoint=None, crossover=True, feedback=True):
        self.base=make_v9(checkpoint)
        self.crossover=crossover
        self.feedback=feedback
        self.pending=None
        self.reserve=None

    def act(self,o):
        default=self.base.act(o)
        checks=[e for e in o["history"] if e["tool"]=="check"]
        if self.pending:
            recent=checks[-1]["observation"]
            if checks[-1]["sql"] == self.pending and recent["matches_example"]:
                return {"tool":"submit","sql":self.pending}
            if self.reserve:
                return {"tool":"submit","sql":self.reserve}
            return default
        if o["remaining"]!=1 or any(e["observation"]["matches_example"] for e in checks):
            return default
        if default["tool"] not in ("check","submit"):
            return default
        hints=[s for e in o["history"] if e["tool"]=="repair_hint" for s in e["observation"]]
        if not hints:
            return default
        donors=[normalized(s) for s in dict.fromkeys([o["issue_sql"],*hints])]
        visited={canonical(e["sql"]) for e in checks}
        visited.add(canonical(default["sql"]))
        best_score=float("-inf")
        choice=None
        expected=o["example"]
        question=o["task"]["question"].lower()
        for e in checks:
            parent=normalized(e["sql"])
            if parent is None:
                continue
            result=e["observation"]
            pool=[]
            if self.feedback:
                pool.extend(edits(parent,result,expected,question))
            if self.crossover:
                for donor in donors:
                    if donor is not None and donor!=parent:
                        pool.extend(transfer(parent,donor,expected))
            similarity=affinity(result,expected)
            for priority,t in pool:
                score=priority+similarity
                if score<=best_score:
                    continue
                sql=t.sql(dialect="sqlite")
                if len(sql.encode())<=16000 and canonical(sql) not in visited:
                    best_score,choice=score,sql
        if choice:
            self.pending=choice
            self.reserve=default["sql"]
            return {"tool":"check","sql":choice}
        return default



def wants_unique(q,t):
    if not isinstance(t,exp.Select) or t.args.get("group") or not t.expressions:
        return False
    if not all(isinstance(e.unalias(),exp.Column) for e in t.expressions):
        return False
    return bool(re.search(r"\b(?:show|list|find|return|what are|give me)\s+(?:all\s+|the\s+)?(?:distinct|unique|different)\b",q.lower()))


def text_variant(t,q):
    if t is None:
        return None
    z=t.copy()
    changed=False
    for n in z.walk():
        if not isinstance(n,(exp.EQ,exp.NEQ,exp.In)) or not isinstance(n.this,exp.Column):
            continue
        values=n.expressions if isinstance(n,exp.In) else [n.expression]
        if not values or not all(isinstance(v,exp.Literal) and v.is_string and len(v.this)>1 and
                                  v.this.lower() in q and re.search("[a-z]",v.this,re.I) for v in values):
            continue
        n.set("this",exp.Collate(this=n.this.copy(),expression=exp.Var(this="NOCASE")))
        changed=True
    return z if changed else None


class SemanticAgent:
    def __init__(self,base, use_structure=True,use_text=True):
        self.base=base
        self.prior=None
        self.pending=None
        self.use_structure=use_structure
        self.use_text=use_text

    def act(self,o):
        action=self.base.act(o)
        checks=[e for e in o["history"] if e["tool"]=="check"]
        passing=[e["sql"] for e in checks if e["observation"]["matches_example"]]
        if not passing:
            return action
        if self.pending:
            parent,candidate=self.pending
            if candidate in passing and (key(action.get("sql",""))==key(parent) or action["tool"]=="submit" and len(passing)==2):
                return {"tool":"submit","sql":candidate}
        if o["remaining"]>1 and action["tool"]!="submit":
            return action
        labels=o["example"]["columns"]
        q=o["task"]["question"]
        if self.prior is None:
            hints=[s for e in o["history"] if e["tool"]=="repair_hint" for s in e["observation"]]
            self.prior=logits(signals(q,labels,o["ordered"],o["issue_sql"],hints))
        def value(s):
            t=tree(s)
            unique=wants_unique(q,t) and bool(t.args.get("distinct"))
            return score(s,self.prior)+2*exact(s,labels)+9*unique
        if action["tool"]=="submit" and self.use_structure:
            best=max(passing,key=value)
            if value(best)>value(action["sql"])+8:
                action={"tool":"submit","sql":best}
        if not o["remaining"] or self.pending:
            return action
        parent=action["sql"] if action["tool"]=="submit" and action["sql"] in passing else max(passing,key=value)
        visited={key(e["sql"]) for e in checks}
        options=[]
        if self.use_structure:
            for z in shape_edits(parent):
                s=z.sql(dialect="sqlite")
                margin=value(s)-value(parent)
                if margin>3:
                    options.append((margin,s))
        if self.use_text and o["example"]["row_count"]<=1:
            z=text_variant(tree(parent),q.lower())
            if z is not None:
                options.append((3.,z.sql(dialect="sqlite")))
        for _,s in sorted(options,key=lambda x:x[0],reverse=True):
            if len(s.encode())<=16000 and key(s) not in visited:
                self.pending=parent,s
                return {"tool":"check","sql":s}
        return action



def tokens(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {w[:-3]+"y" if w.endswith("ies") else w.removesuffix("s") for w in words if len(w)>2}


def intent(question):
    if re.search(r"\b(never|without|do not|does not|don't|doesn't|no)\b", question):
        return "exclude"
    if re.search(r"\b(most|fewest|least|highest|largest|great(?:est)|maximum|minimum)\b", question):
        if re.search(r"\b(number|count|many|often|common|times|frequent|most|fewest)\b", question):
            return "frequency"
    if re.search(r"\b(at least|more than|at most|fewer than) (\d+|one|two|three|four|five)\b",question):
        return "frequency"
    if re.search(r"\b(each|per|for every)\b",question) and re.search(r"\b(how many|count|number of)\b",question):
        return "frequency"
    return None


def predicates(seeds,q):
    seen=set()
    for sql in seeds:
        t=tree(sql)
        if t is None:
            continue
        for n in t.walk():
            if not isinstance(n,(exp.EQ,exp.NEQ,exp.Like,exp.GT,exp.GTE,exp.LT,exp.LTE,exp.In)):
                continue
            if not isinstance(n.this,exp.Column):
                continue
            vals=n.expressions if isinstance(n,exp.In) else [n.expression]
            if not vals or not all(isinstance(v,exp.Literal) and v.this.strip("%").lower() in q for v in vals):
                continue
            pos=n.copy()
            if isinstance(pos,exp.NEQ):
                pos=exp.EQ(this=pos.this.copy(),expression=pos.expression.copy())
            pos.this.set("table",None)
            if pos.sql() not in seen:
                seen.add(pos.sql())
                yield pos


def table_ref(name):
    return exp.Table(this=exp.to_identifier(name,quoted=True))


def column(name,owner):
    return exp.column(name,table=owner,quoted=True)


def render_candidates(o,schema,seeds):
    q=o["task"]["question"].lower()
    mode=intent(q)
    outs=output_terms(o["example"]["columns"])
    if not outs or mode is None or any(not isinstance(e,(exp.Column,exp.Count)) for e in outs):
        return
    entity_cols=[e.name for e in outs if isinstance(e,exp.Column)]
    if not entity_cols or (mode=="exclude" and len(entity_cols)!=len(outs)):
        return
    if any(isinstance(e,exp.Count) and not isinstance(e.this,exp.Star) for e in outs):
        return
    fields={t["name"].lower():{c["name"].lower() for c in t["columns"]} for t in schema}
    primary={t["name"].lower():[c["name"] for c in t["columns"] if c["pk"]] for t in schema}
    edges=defaultdict(list)
    for t in schema:
        a=t["name"].lower()
        for fk in t["foreign_keys"]:
            b=fk["table"].lower()
            if b in fields and a!=b and fk["to"] and fk["from"]:
                edges[a].append((a,b,fk["from"],fk["to"]))
                edges[b].append((b,a,fk["to"],fk["from"]))
    qwords=tokens(q)
    seed_tables={t.name.lower() for s in seeds if tree(s) is not None for t in tree(s).find_all(exp.Table)}
    filters=list(predicates(seeds,q))
    for root,cols in fields.items():
        if not all(c.lower() in cols for c in entity_cols):
            continue
        paths=[[]]+[[e] for e in edges[root]]
        paths.extend([e,f] for e in edges[root] for f in edges[e[1]] if f[1]!=root)
        for path in paths:
            names=[root]+[edge[1] for edge in path]
            end=names[-1]
            weight=2*len(tokens(root)&qwords)+2*len(tokens(end)&qwords)+int(root in seed_tables)+int(end in seed_tables)-len(path)
            linked=[(p,owner) for p in filters for owner in names if p.this.name.lower() in fields[owner]]
            source=exp.select(*(column(e.name,root) if isinstance(e,exp.Column) else e.copy() for e in outs)).from_(table_ref(root))
            for a,b,x,y in path:
                source=source.join(table_ref(b),on=exp.EQ(this=column(x,a),expression=column(y,b)))
            if mode=="exclude":
                for pred,owner in linked or [(None,None)]:
                    if not path and pred is None:
                        continue
                    if path and not (tokens(end)&qwords or owner==end):
                        continue
                    right=source.copy()
                    if pred is not None:
                        p=pred.copy()
                        p.this.set("table",exp.to_identifier(owner,quoted=True))
                        right=right.where(p)
                    left=exp.select(*(column(c,root) for c in entity_cols)).from_(table_ref(root))
                    yield weight+2*int(pred is not None)+int(owner==end),exp.Except(this=left,expression=right,distinct=True)
                continue
            if path and not tokens(end)&qwords:
                continue
            if not path and not (root in seed_tables and tokens(root)&qwords):
                continue
            threshold=re.search(r"\b(at least|more than|at most|fewer than) (\d+|one|two|three|four|five)\b",q)
            freq=exp.Count(this=exp.Star())
            if threshold and re.search(r"\b(distinct|different|unique)\b",q[threshold.end():]) and len(primary[end])==1:
                freq=exp.Count(this=exp.Distinct(expressions=[column(primary[end][0],end)]))
            # Retain a named condition on a table in the selected path.
            string_filters=[(p,owner) for p,owner in linked if any(v.is_string for v in p.find_all(exp.Literal))]
            for pred,owner in (string_filters or [(None,None)]):
                fixed=source.copy()
                if pred is not None:
                    p=pred.copy()
                    p.this.set("table",exp.to_identifier(owner,quoted=True))
                    fixed=fixed.where(p)
                group_keys=primary[root] if path and len(primary[root])==1 else entity_cols
                fixed=fixed.group_by(*(column(c,root) for c in group_keys))
                if threshold:
                    numbers={"one":1,"two":2,"three":3,"four":4,"five":5}
                    value=numbers.get(threshold[2],threshold[2])
                    cls={"at least":exp.GTE,"more than":exp.GT,"at most":exp.LTE,"fewer than":exp.LT}[threshold[1]]
                    fixed=fixed.having(cls(this=freq.copy(),expression=exp.Literal.number(value)))
                extreme=re.search(r"\b(most|fewest|least|highest|largest|great(?:est)|maximum|minimum)\b",q)
                if extreme and not threshold:
                    desc=extreme[1] not in ("fewest","least","minimum")
                    top=re.search(r"\btop\s+(\d+)\b",q)
                    fixed=fixed.order_by(exp.Ordered(this=freq.copy(),desc=desc,nulls_first=not desc)).limit(int(top[1]) if top else 1)
                elif re.search(r"\b(alphabetical|alphabetically)\b",q):
                    fixed=fixed.order_by(column(entity_cols[0],root))
                yield weight+int(bool(path))+int(pred is not None),fixed


class RelationAgent:
    def __init__(self,base):
        self.base=base
        self.pending=None
        self.reserve=None

    def act(self,o):
        action=self.base.act(o)
        if self.pending:
            event=o["history"][-1]
            if event["tool"]=="check" and event["sql"]==self.pending:
                if event["observation"]["matches_example"]:
                    return {"tool":"submit","sql":self.pending}
                if not o["remaining"] and self.reserve:
                    return {"tool":"submit","sql":self.reserve}
        if o["remaining"]!=1 or action["tool"] not in ("check","submit") or self.pending:
            return action
        checks=[e for e in o["history"] if e["tool"]=="check"]
        if any(e["observation"]["matches_example"] for e in checks):
            return action
        schema=next((e["observation"] for e in o["history"] if e["tool"]=="schema"),None)
        if schema is None or not intent(o["task"]["question"].lower()):
            return action
        seeds=list(dict.fromkeys(e["sql"] for e in checks))
        blocked={comparable(s) for s in seeds+[action["sql"]]}
        options=sorted(render_candidates(o,schema,seeds),key=lambda p:p[0],reverse=True)
        for _,expr in options:
            s=expr.sql(dialect="sqlite")
            if len(s.encode())<=16000 and comparable(s) not in blocked:
                self.pending=s
                self.reserve=action["sql"]
                return {"tool":"check","sql":s}
        return action


def reductions(t,expected):
    if t is None:
        return
    z=projection_from_headers(t,expected["columns"])
    if z is None:
        z=t
    where=z.args.get("where")
    if where:
        p=where.this.unnest()
        if isinstance(p,exp.And):
            for term in p.flatten():
                fixed=z.copy()
                fixed.set("where",exp.Where(this=term.copy()))
                yield "predicate",fixed
        if isinstance(p,exp.EQ) and isinstance(p.expression,exp.Literal) and p.expression.is_string:
            v=p.expression.this
            if len(v)>=2 and not any(c in v for c in "%_"):
                for pattern in (v+"%","%"+v+"%"):
                    fixed=z.copy()
                    fixed.set("where",exp.Where(this=exp.Like(this=p.this.copy(),expression=exp.Literal.string(pattern))))
                    yield "affix",fixed
    if z.args.get("group"):
        cols=[e.unalias() for e in z.expressions if isinstance(e.unalias(),exp.Column)]
        if cols:
            fixed=z.copy()
            fixed.set("group",exp.Group(expressions=[c.copy() for c in cols]))
            yield "group",fixed
        fixed=z.copy()
        for n in fixed.find_all(exp.Count):
            n.set("this",exp.Star())
        yield "count",fixed


def bank(o):
    checks=[e for e in o["history"] if e["tool"]=="check"]
    expected=o["example"]
    schema=next((e["observation"] for e in o["history"] if e["tool"]=="schema"),None)
    q=o["task"]["question"].lower()
    seeds=list(dict.fromkeys([o["issue_sql"]]+[s for e in o["history"] if e["tool"]=="repair_hint" for s in e["observation"]]))
    visited={canonical(e["sql"]) for e in checks}
    candidates={}
    def add(tag,z,priority,parent_score):
        sql=z.sql(dialect="sqlite")
        if len(sql.encode())>16000:
            return
        ident=canonical(sql)
        if ident in visited:
            return
        value=.4*min(8,priority)+parent_score+int(exact(sql,expected["columns"]))
        if ident not in candidates or value>candidates[ident][2]:
            candidates[ident]=(tag,sql,value)
    donors=[normalized(s) for s in seeds]
    for e in checks:
        parent=normalized(e["sql"])
        fb=e["observation"]
        if parent is None:
            continue
        closeness=affinity(fb,expected)
        for priority,z in edits(parent,fb,expected,q):
            add("guided",z,priority,closeness)
        for tag,z in reductions(parent,expected):
            add(tag,z,2.,closeness)
        for donor in donors:
            if donor is not None and donor!=parent:
                for priority,z in transfer(parent,donor,expected):
                    add("crossover",z,priority,closeness)
    if schema and intent(q):
        for priority,z in render_candidates(o,schema,seeds):
            add("schema",z,priority,1.)
    return sorted(candidates.values(),key=lambda item:item[2],reverse=True)[:48]


class RecoveryAgent:
    def __init__(self,base):
        self.base=base

    def act(self,o):
        action=self.base.act(o)
        if action["tool"]!="submit":
            return action
        checks=[e for e in o["history"] if e["tool"]=="check"]
        if any(e["observation"]["matches_example"] for e in checks):
            return action
        if not any(key(e["sql"])==key(action["sql"]) for e in checks):
            return action
        options=bank(o)
        if options:
            tag,s,_=max(options,key=lambda item:item[2]+{"schema":2,"group":1}.get(item[0],0))
            return {"tool":"submit","sql":s}
        return action


def build(checkpoint=None,search=True,semantics=True):
    base=SearchAgent(checkpoint) if search else make_v9(checkpoint)
    if semantics:
        base=SemanticAgent(base)
    return RecoveryAgent(RelationAgent(base)) if search else base


def create_agent(checkpoint=None):
    return build(checkpoint)
