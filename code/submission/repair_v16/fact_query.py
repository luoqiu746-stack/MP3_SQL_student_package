"""Bind display fields and a counted fact to opposite ends of a declared foreign key."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v15_release import quote
from repair_v16.agent_v16 import words


def grain(o):
    question=o['task']['question'].lower()
    headers=o['example']['columns']
    if not all(re.fullmatch(r'[\w ]+|count\(\*\)',h,re.I) for h in headers):
        return None
    if re.search(r'\b(without|never|zero|including|except|least one)\b',question):return None
    number=bool(re.search(r'\b(number|count|many|times|kinds|most|fewest|greatest)\b',question))
    aggregate=any(h.lower()=='count(*)' for h in headers)
    top=bool(re.search(r'\b(most|fewest|greatest number|highest number|largest number)\b',question))
    threshold=re.search(r'\b(more than|at least|fewer than|less than) (one|two|three|\d+)\b',question)
    if not ((aggregate and number) or top and number or threshold):return None
    return aggregate,top,threshold


def synthesize(o,schema,hints):
    mode=grain(o)
    if not mode:return
    aggregate,top,threshold=mode
    labels=o['example']['columns']
    question=o['task']['question'].lower()
    qw=words(question)
    seeds=[tree(s) for s in dict.fromkeys([*hints,o['issue_sql']])]
    tables=[{t.name.lower() for t in s.find_all(exp.Table)} for s in seeds if s is not None]
    if not aggregate and not any(s is not None and s.find(exp.Count) for s in seeds):return
    meta={t['name'].lower():t for t in schema}
    def qualified(t,c):return quote(t)+'.'+quote(c)
    for child in schema:
        for fk in child['foreign_keys']:
            parent=meta.get(fk['table'].lower())
            if not parent or parent is child or not fk['from'] or not fk['to']:continue
            par,src=parent['name'],child['name']
            fields={c['name'].lower():c['name'] for c in parent['columns']}
            if not all(h.lower() in fields or h.lower()=='count(*)' for h in labels):continue
            if all(h.lower()=='count(*)' for h in labels):continue
            support=sum({par.lower(),src.lower()}<=s for s in tables)
            if not support:continue
            child_words=words(src)|set().union(*(words(c['name']) for c in child['columns']))
            evidence=(child_words-words(par)-{'id','name','of','number'})&qw
            if not evidence:continue
            output=[qualified(par,fields[h.lower()]) if h.lower() in fields else 'COUNT(*)' for h in labels]
            fk_col=qualified(src,fk['from']); pk=qualified(par,fk['to'])
            text=f"SELECT {', '.join(output)} FROM {quote(src)} JOIN {quote(par)} ON {fk_col} = {pk} GROUP BY {fk_col}"
            if threshold:
                phrase,n=threshold.groups(); limit={'one':'1','two':'2','three':'3'}.get(n,n)
                op={'more than':'>','at least':'>=','fewer than':'<','less than':'<'}[phrase]
                text+=f' HAVING COUNT(*) {op} {limit}'
            if top:text+=' ORDER BY COUNT(*) '+('ASC' if 'fewest' in qw else 'DESC')+' LIMIT 1'
            score=10+min(2,support)+len(words(par)&qw)+len(evidence)/4
            yield score,'count-related-rows',tree(text)
