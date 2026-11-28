"""Bind the output to an explicitly requested relation while retaining the filter."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v15_release import quote


def focused_hints(o,hints):
    q=o['task']['question'].lower()
    labels=[s.lower() for s in o['example']['columns']]
    if not all(re.fullmatch(r'\w+',s) for s in labels):return
    for sql in dict.fromkeys(hints):
        t=tree(sql)
        if not isinstance(t,exp.Select) or len(t.args.get('joins') or [])<2:continue
        if t.find(exp.Subquery) or any(t.args.get(k) for k in ('distinct','group','having','order','limit')):continue
        condition=t.args.get('where')
        if condition is None or not isinstance(condition.this,exp.EQ):continue
        eq=condition.this
        if not isinstance(eq.this,exp.Column) or not isinstance(eq.expression,exp.Literal):continue
        if eq.expression.this.lower() not in q:continue
        tables={tab.alias_or_name.lower():tab.name for tab in t.find_all(exp.Table)}
        src=tables.get(eq.this.table.lower())
        if not src:continue
        if len(t.expressions)!=len(labels) or not all(isinstance(x.unalias(),exp.Column) for x in t.expressions):continue
        if [x.unalias().name.lower() for x in t.expressions]!=labels:continue
        for alias,relation in tables.items():
            tokens=re.findall('[a-z0-9]+',re.sub(r'([a-z])([A-Z])',r'\1 \2',relation).lower())
            if not tokens or relation.lower()==src.lower():continue
            # Require the full noun phrase immediately after an output preposition.
            name=r'\s+'.join(re.escape(tok.rstrip('s'))+r's?' for tok in tokens)
            if not re.search(r'\b(?:of|for|about)\s+(?:(?:the|all|those)\s+)*'+name+r'\b',q):continue
            if all(x.unalias().table.lower()==alias for x in t.expressions):continue
            yield relation,src,eq.this.name,eq.expression


def reconnect(o,schema,plans):
    catalog={t['name'].lower():t for t in schema}
    for owner,source,field,literal in plans:
        par=catalog.get(owner.lower())
        fact=catalog.get(source.lower())
        if not par or not fact:continue
        cols={c['name'].lower():c['name'] for c in par['columns']}
        labels=[c.lower() for c in o['example']['columns']]
        if any(c not in cols for c in labels):continue
        pairs={(f['from'],f['to']) for f in par['foreign_keys'] if f['table'].lower()==source.lower()}
        pairs.update((f['to'],f['from']) for f in fact['foreign_keys'] if f['table'].lower()==owner.lower())
        if len(pairs)!=1:continue
        left,right=next(iter(pairs))
        if not left or not right:continue
        select=', '.join(quote(owner)+'.'+quote(cols[c]) for c in labels)
        val=literal.sql(dialect='sqlite')
        compare=' COLLATE NOCASE' if literal.is_string else ''
        expr=(f'SELECT {select} FROM {quote(owner)} JOIN {quote(source)} '
              f'ON {quote(owner)}.{quote(left)} = {quote(source)}.{quote(right)} '
              f'WHERE {quote(source)}.{quote(field)}{compare} = {val}')
        yield 24,'focus-filter-edge',tree(expr)
