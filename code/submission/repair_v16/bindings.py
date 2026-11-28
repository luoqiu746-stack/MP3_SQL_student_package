"""Use a declared edge or a scoped output expression to repair a broken binding."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v6 import schema_repair


def seeds(o,hints):
    return dict.fromkeys([*hints,o['issue_sql']])


def projected_measure(o,hints):
    labels=o['example']['columns']
    if len(labels)!=1 or not re.match(r'^(count|sum|avg|min|max)\s*\(',labels[0],re.I):return
    parsed=tree('SELECT '+labels[0])
    if not isinstance(parsed,exp.Select) or len(parsed.expressions)!=1:return
    expression=parsed.expressions[0]
    if not isinstance(expression,exp.AggFunc):return
    refs=list(expression.find_all(exp.Column))
    if len(refs)!=1 or not refs[0].table:return
    for sql in seeds(o,hints):
        t=tree(sql)
        if not isinstance(t,exp.Select) or t.find(exp.Subquery) or len(t.expressions)!=1:continue
        aliases={a.alias_or_name.lower() for a in t.find_all(exp.Table)}
        if refs[0].table.lower() not in aliases:continue
        old=t.expressions[0].unalias()
        if type(old)!=type(expression) or not any(c.name.lower()==refs[0].name.lower() for c in old.find_all(exp.Column)):continue
        if old.sql().lower()==expression.sql().lower():continue
        t=t.copy()
        t.set('expressions',[expression.copy()])
        yield 31,'bind-visible-aggregate',t


def fk_options(o,hints,schema):
    meta={t['name'].lower():t for t in schema}
    for sql in seeds(o,hints):
        t=tree(sql)
        if not isinstance(t,exp.Select) or t.find(exp.Subquery):continue
        tables={a.alias_or_name.lower():a.name.lower() for a in t.find_all(exp.Table)}
        for idx,j in enumerate(t.args.get('joins') or []):
            on=j.args.get('on')
            if not isinstance(on,exp.EQ) or not all(isinstance(c,exp.Column) for c in (on.this,on.expression)):continue
            left,right=on.this,on.expression
            l,r=tables.get(left.table.lower()),tables.get(right.table.lower())
            if l not in meta or r not in meta or l==r:continue
            pairs={(f['from'],f['to']) for f in meta[l]['foreign_keys'] if f['table'].lower()==r}
            pairs.update((f['to'],f['from']) for f in meta[r]['foreign_keys'] if f['table'].lower()==l)
            if len(pairs)!=1:continue
            a,b=next(iter(pairs))
            if not a or not b or (a.lower(),b.lower())==(left.name.lower(),right.name.lower()):continue
            copy=t.copy()
            eq=exp.column(a,table=left.table,quoted=True).eq(exp.column(b,table=right.table,quoted=True))
            copy.args['joins'][idx].set('on',eq)
            aligned=sum(1 for col,pr in zip(o['example']['columns'],copy.expressions) if col.lower()==pr.unalias().name.lower())
            yield 12+aligned,'repair-declared-edge',copy


def error_binding(o,hints,schema):
    cols=set()
    for event in o['history']:
        if event['tool']!='check':continue
        err=event['observation'].get('error') or {}
        m=re.search(r'no such column: (\w+)\.(\w+)',err.get('message',''),re.I)
        if m:cols.add(m.group(2).lower())
    if not cols:return
    for sql in seeds(o,hints):
        if not any(n in sql.lower() for n in cols):continue
        repaired=schema_repair(sql,schema)
        if repaired:
            t=tree(repaired)
            if t is not None and len(t.expressions)==len(o['example']['columns']):
                yield 17,'bind-scoped-column',t
