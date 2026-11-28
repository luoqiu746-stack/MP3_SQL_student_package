"""Resolve a hint's result shape while preserving dependencies of removed aliases."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree


def normal(s):
    return re.sub(r'[^\w*()]', '', s.lower())


def shaped(o):
    labels=o['example']['columns']
    for event in reversed(o['history']):
        if event['tool']!='check':
            continue
        res=event['observation']
        columns=res['columns']
        if not res['ok'] or len(columns)<=len(labels) or not res['rows']:
            continue
        keys=[normal(s) for s in columns]
        if not all(keys.count(normal(s))==1 for s in labels):
            continue
        indices=[keys.index(normal(s)) for s in labels]
        if len(set(indices))!=len(indices):
            continue
        rows=[tuple(row[i] for i in indices) for row in res['rows']]
        target=list(map(tuple,o['example']['rows']))
        if res['row_count']!=o['example']['row_count'] or not target or set(rows)!=set(target):
            continue
        t=tree(event['sql'])
        if not isinstance(t, exp.Select) or len(t.expressions)!=len(columns):
            continue
        t=t.copy()
        removed={x.alias.lower():x.this for i,x in enumerate(t.expressions) if i not in indices and isinstance(x,exp.Alias)}
        # ORDER BY / HAVING may still use an alias that would disappear from SELECT.
        for clause in ('group','having','order'):
            node=t.args.get(clause)
            if node is None:continue
            for c in list(node.find_all(exp.Column)):
                if not c.table and c.name.lower() in removed:
                    c.replace(removed[c.name.lower()].copy())
        if any(isinstance(c.this,exp.Literal) and not c.this.is_string for c in t.find_all(exp.Ordered)):
            continue
        t.set('expressions',[t.expressions[i] for i in indices])
        yield 30,'project-verified-columns',t


def entity_average(o,hints):
    if not re.search(r'\b(who|that|which) (have|has|had)\b',o['task']['question'],re.I):return
    for sql in dict.fromkeys(hints):
        t=tree(sql)
        if not isinstance(t,exp.Select) or len(t.expressions)!=1 or len(t.args.get('joins') or [])!=1:continue
        avg=t.expressions[0].unalias()
        if not isinstance(avg,exp.Avg) or not isinstance(avg.this,exp.Column):continue
        if any(t.args.get(k) for k in ('where','group','having','limit','order','with')):continue
        tables=list(t.find_all(exp.Table))
        if len(tables)!=2 or t.find(exp.Subquery):continue
        join=t.args['joins'][0]
        condition=join.args.get('on')
        if join.side or not isinstance(condition,exp.EQ):continue
        parent,child=tables
        if avg.this.table.lower()!=parent.alias_or_name.lower():continue
        if not all(isinstance(c,exp.Column) for c in (condition.this,condition.expression)):continue
        fields={c.table.lower():c for c in (condition.this,condition.expression)}
        if set(fields)!={parent.alias_or_name.lower(),child.alias_or_name.lower()}:continue
        nested=exp.select(fields[child.alias_or_name.lower()].copy()).from_(child.copy())
        t=t.copy()
        t.set('joins',None)
        yield 28,'entity-average',t.where(fields[parent.alias_or_name.lower()].isin(query=nested))


def fact_evidence(o,hints):
    q=o['task']['question'].lower()
    if re.search(r'\b(at most|at least|no more than|or|shared|same|ascending|descending|alphabetical|top \d+|most common|most frequent|at least|more than|fewer than)\b',q):return False
    return any(re.search(r'\bjoin\b',s,re.I) and re.search(r'\bcount\s*\(',s,re.I) for s in hints)
