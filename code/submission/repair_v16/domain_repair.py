"""Resolve storage conventions and simple missing relations with explicit language cues."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v16 import words
from repair_v16.agent_v15_release import quote


def tokens(s):
    return {w[:5] if len(w)>5 else w for w in words(s)}


def storage(o,hints):
    question=o['task']['question'].lower()
    for sql in dict.fromkeys([o['issue_sql'],*hints]):
        t=tree(sql)
        if not isinstance(t,exp.Select) or t.find(exp.Subquery):continue
        for cond in t.find_all(exp.EQ,exp.NEQ):
            col,val=cond.this,cond.expression
            if not isinstance(col,exp.Column) or not isinstance(val,exp.Literal) or not val.is_string or not val.this.isdigit():continue
            field=' '.join(re.findall('[a-z]+',col.name.lower()))
            if not field or not re.search(r'\b'+re.escape(field)+r'\b',question):continue
            # In multi-condition queries the wrong connective or scope is equally plausible.
            if t.find(exp.And,exp.Or,exp.In):continue
            number=val.this
            if not re.search(r'\b'+number+r'\b',question):continue
            # Preserve both encodings while keeping SQL NULL semantics.
            alternative=exp.Lower(this=col.copy()).isin(exp.Literal.string(number),exp.Literal.string(field+' '+number))
            if isinstance(cond,exp.NEQ):alternative=exp.Not(this=alternative)
            yield 19,'categorical-number',t.transform(lambda n:alternative.copy() if n==cond else n)
        for condition in t.find_all(exp.Not):
            node=condition.this
            if not isinstance(node,exp.Is) or not isinstance(node.expression,exp.Null) or not isinstance(node.this,exp.Column):continue
            if not re.search(r'\b(are|is|were|was|have been) \w+(?:ed|en|ive|able)\b',question):continue
            if re.search(r'\b(null|available value|missing|known|recorded)\b',question):continue
            replacement=node.this.copy().eq(exp.Literal.number(1))
            yield 18,'boolean-status',t.transform(lambda n:replacement.copy() if n==condition else n)


def schema_intent(o):
    q=o['task']['question'].lower()
    if re.search(r'\b(most recently|latest|earliest|most recent)\b',q):
        if o['example']['row_count']==1:return 'time'
    if len(o['example']['columns'])==1 and re.search(r"\b(without|never|don't|doesn't|do not|does not)\b",q):return 'anti'


def rebuild(o,schema):
    intent=schema_intent(o)
    q=tokens(o['task']['question'])
    labels=o['example']['columns']
    if not labels or not all(re.fullmatch(r'\w+',s) for s in labels):return
    meta={t['name'].lower():t for t in schema}
    for t in schema:
        cols={c['name'].lower():c['name'] for c in t['columns']}
        if not all(s.lower() in cols for s in labels):continue
        relation=quote(t['name'])
        output=', '.join(quote(cols[s.lower()]) for s in labels)
        if intent=='time':
            for c in t['columns']:
                if not ({'time','date','year','timestamp'} & words(c['name']) or any(w in c['type'].lower() for w in ('date','time'))):continue
                direction='ASC' if 'earliest' in o['task']['question'].lower() else 'DESC'
                expr=f'SELECT {output} FROM {relation} ORDER BY {quote(c["name"])} {direction} LIMIT 1'
                yield 15+len(q & tokens(t['name']))+len(q & tokens(c['name'])),'temporal-entity',tree(expr)
        if intent=='anti' and q & tokens(t['name']) and len(labels)==1:
            for child in meta.values():
                if not q & tokens(child['name']):continue
                for f in child['foreign_keys']:
                    if f['table'].lower()!=t['name'].lower() or not f['from'] or not f['to'] or labels[0].lower()!=f['to'].lower():continue
                    role=tokens(f['from'])-tokens(t['name'])-{'id','code','key'}
                    if not role & q:continue
                    expr=f'SELECT {output} FROM {relation} EXCEPT SELECT {quote(f["from"])} FROM {quote(child["name"])}'
                    yield 21,'anti-foreign-key-role',tree(expr)
