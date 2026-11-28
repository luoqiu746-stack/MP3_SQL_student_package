"""Candidate actions derived only from the incumbent and its public trajectory."""
import re
from collections import Counter
from functools import lru_cache
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v8_release import projection_from_headers
from repair_v16.agent_v9_release import comparable as normalize_sql, expression_key, output_terms
from repair_v16.agent_v11 import normalized, structure, bank
from repair_v16.v14_semantics import transfers

comparable = lru_cache(maxsize=8192)(normalize_sql)


@lru_cache(maxsize=8192)
def tokens(text):
    return frozenset(w[:-3]+'y' if w.endswith('ies') else w.removesuffix('s')
                     for w in re.findall('[a-z]+',text.lower()) if len(w)>1)


def fingerprint(expr):
    return expression_key(expr).casefold().replace('"','')


def edits(sql, question, labels):
    root = tree(sql)
    if not isinstance(root,exp.Select):
        return
    q = question.lower()
    unique = bool(re.search(r'\b(distinct|unique|different)\b',q))
    group = root.args.get('group')
    if not group and all(isinstance(e.unalias(),exp.Column) for e in root.expressions):
        if bool(root.args.get('distinct')) != unique:
            z = root.copy()
            z.set('distinct',exp.Distinct() if unique else None)
            yield 'add_unique' if unique else 'drop_unique', z
    flat = normalized(sql)
    if flat is None:
        return
    outputs = [e.unalias() for e in flat.expressions]
    target = projection_from_headers(flat,labels)
    if target is not None and [fingerprint(e) for e in outputs] != [fingerprint(e) for e in target.expressions]:
        yield 'output',target
    inputs = [flat]
    if target is not None and target != flat:
        inputs.append(target)
    for body in inputs:
        cols = [e.unalias() for e in body.expressions if isinstance(e.unalias(),exp.Column)]
        group = body.args.get('group')
        if group and cols:
            z = body.copy()
            z.set('group',exp.Group(expressions=[c.copy() for c in cols]))
            yield 'group_display',z
        if group and not cols and len(body.expressions)==1 and body.expressions[0].find(exp.AggFunc) is not None:
            if not body.args.get('having') and not re.search(r'\b(each|every|per|for all)\b',q):
                z = body.copy()
                z.set('group',None)
                yield 'scalar_aggregate',z
        if body.args.get('distinct') and group:
            z = body.copy()
            z.set('distinct',None)
            yield 'group_multiplicity',z
        joins = list(body.args.get('joins') or [])
        if not joins or any(j.side or not isinstance(j.args.get('on'),exp.EQ) for j in joins):
            continue
        stripped = body.copy()
        stripped.set('joins',None)
        used = {c.table.lower() for c in stripped.find_all(exp.Column)}
        if '' in used or not used:
            continue
        source = body.args['from'].this
        tables = {t.name.lower():t for t in [source,*(j.this for j in joins)]}
        mentioned = {t for t in tables if tokens(t) and tokens(t)<=tokens(q)}
        # Remove only unreferenced leaf tables. Keep the connected core and
        # equality conditions between all retained tables.
        edges = []
        for j in joins:
            a,b = j.args['on'].this,j.args['on'].expression
            if isinstance(a,exp.Column) and isinstance(b,exp.Column) and a.table and b.table:
                edges.append((a.table.lower(),b.table.lower(),j.args['on']))
        if len(edges)!=len(joins) or any(a not in tables or b not in tables or a==b for a,b,_ in edges):
            continue
        remaining = set(tables)
        if len(edges)!=len(remaining)-1:
            continue
        while True:
            degree = Counter(t for a,b,_ in edges for t in (a,b) if a in remaining and b in remaining)
            leaves = {t for t in remaining-used-mentioned if degree[t]==1}
            if not leaves:
                break
            remaining -= leaves
        if remaining==set(tables):
            continue
        first = source.name.lower() if source.name.lower() in remaining else sorted(remaining)[0]
        stripped.set('from',exp.From(this=tables[first].copy()))
        seen = {first}
        while seen != remaining:
            for a,b,cond in edges:
                if a in remaining and b in remaining and ((a in seen)!=(b in seen)):
                    added = b if a in seen else a
                    stripped.append('joins',exp.Join(this=tables[added].copy(),on=cond.copy()))
                    seen.add(added)
                    break
            else:
                break
        if seen==remaining:
            yield 'trim_leaf',stripped
    # Keep the scope/layout and bind predicates to explicit comparison cues.
    for node in flat.find_all(exp.GT,exp.GTE,exp.LT,exp.LTE,exp.EQ,exp.NEQ):
        lit = node.expression
        if not isinstance(node.this,exp.Column) or not isinstance(lit,exp.Literal):
            continue
        replacement = None
        if not lit.is_string:
            for pattern,cls in [(r'at least|no fewer than',exp.GTE),(r'at most|no more than',exp.LTE),
                                (r'more than|greater than|over',exp.GT),(r'less than|fewer than|under',exp.LT)]:
                if re.search(r'\b(?:'+pattern+r')\s+'+re.escape(lit.this)+r'\b',q):
                    if not isinstance(node,cls):
                        replacement = cls(this=node.this.copy(),expression=lit.copy())
                    break
        elif lit.this.lower() in q and re.search(r'\b(contain\w*|starts? with|ends? with)\b',q):
            v = lit.this
            if v and not any(c in v for c in '_%'):
                left = '' if 'start' in q else '%'
                right = '' if 'ends with' in q or 'end with' in q else '%'
                replacement = exp.Like(this=node.this.copy(),expression=exp.Literal.string(left+v+right))
        if replacement is not None:
            yield 'literal_operator',flat.transform(lambda n:replacement.copy() if n==node else n)


def descriptors(sql, o, hints):
    t = tree(sql)
    if t is None:
        return {}
    q = o['task']['question']
    qw = tokens(q)
    expected = [fingerprint(e) for e in output_terms(o['example']['columns'])]
    root = t.this if isinstance(t,exp.SetOperation) else t
    projected = [fingerprint(e) for e in root.expressions]
    names = {a.name.lower() for a in t.find_all(exp.Table)}
    x = {'output':int(bool(expected) and projected==expected),
         'width':int(len(projected)==len(o['example']['columns'])),
         'mentioned_tables':sum(bool(tokens(s)) and tokens(s)<=qw for s in names),
         'other_tables':sum(not (tokens(s)&qw) for s in names),
         'length':min(2,len(sql)/220),'hints':hints[comparable(sql)],
         'draft':int(comparable(sql)==comparable(o['issue_sql'])),
         'order_agrees':int(bool(t.args.get('order'))==o['ordered'])}
    for k in ('distinct','where','group','having','order','limit','joins'):
        x[k] = int(bool(root.args.get(k)))
    x['distinct_cued'] = int(bool(x['distinct']) and bool(qw & {'distinct','unique','different'}))
    for cls in (exp.Count,exp.Distinct,exp.And,exp.Or,exp.Subquery,exp.Except,exp.Intersect,exp.Like):
        x['n_'+cls.key] = min(3,sum(1 for _ in t.find_all(cls)))
    literals = [s.this.lower().strip('%') for s in t.find_all(exp.Literal) if s.is_string]
    x['unmentioned_literals'] = sum(v not in q.lower() for v in literals)
    for join in t.find_all(exp.Join):
        e = join.args.get('on')
        if isinstance(e,exp.EQ) and isinstance(e.this,exp.Column) and isinstance(e.expression,exp.Column):
            x['self_equality'] = x.get('self_equality',0) + int(e.this==e.expression)
    return x


def materialized(base,o):
    engine = base
    while not hasattr(engine,'pool'):
        engine = engine.v8 if hasattr(engine,'v8') else engine.base
    result = list(engine.pool or [])
    checks=[e for e in o['history'] if e['tool']=='check']
    if checks and not any(e['observation']['matches_example'] for e in checks):
        result.extend((sql,'fallback_'+tag) for tag,sql,_ in bank(o))
    return result


def cues(o):
    q=o['task']['question'].lower()
    words=('distinct','different','unique','each','every','per','ordered','ascending','descending',
           'highest','lowest','average','total','both','either','without','never','only','most',
           'least','after','before','contains','at least','more than','number of','how many')
    found=[w for w in words if re.search(r'\b'+w+r'\b',q)]
    found.append('width='+str(min(4,len(o['example']['columns']))))
    found.append('ordered='+str(o['ordered']))
    found.extend('output='+e.key for e in output_terms(o['example']['columns']))
    return sorted(set(found))


def choices(route,o,incumbent,pool=()):
    events = [e for e in o['history'] if e['tool']=='check']
    outcomes = {comparable(e['sql']):e['observation']['matches_example'] for e in events}
    hints = [s for e in o['history'] if e['tool']=='repair_hint' for s in e['observation']]
    votes = Counter(comparable(s) for s in hints)
    basekey = comparable(incumbent)
    prior = descriptors(incumbent,o,votes)
    options = []
    if route=='existing':
        options.extend(('checked',e['sql']) for e in events if e['observation']['matches_example'])
        options.extend(('hint',s) for s in hints)
        options.extend(('pool/'+src,s) for s,src in pool)
    else:
        for tag,t in edits(incumbent,o['task']['question'],o['example']['columns']):
            options.append((tag,t.sql(dialect='sqlite')))
        sources=list(dict.fromkeys([o['issue_sql'],*hints,*(e['sql'] for e in events)]))
        for tag,t in transfers(incumbent,sources,o):
            options.append((tag,t.sql(dialect='sqlite')))
        for seed in hints:
            if comparable(seed)==basekey:
                continue
            for tag,t in edits(seed,o['task']['question'],o['example']['columns']):
                options.append(('hint_'+tag,t.sql(dialect='sqlite')))
    seen = {basekey}
    rows = []
    for tag,sql in options:
        if len(sql.encode())>16000:
            continue
        k = comparable(sql)
        if k in seen or outcomes.get(k) is False:
            continue
        seen.add(k)
        verified = outcomes.get(k) is True
        check = bool(not verified and o['remaining'])
        state = 'checked' if verified else 'probe' if check else 'unchecked'
        old = 'passed' if outcomes.get(basekey) else 'other'
        candidate = descriptors(sql,o,votes)
        features = {k:candidate.get(k,0)-prior.get(k,0) for k in set(candidate)|set(prior)}
        for i,(a,b) in enumerate(zip(structure(sql),structure(incumbent))):
            if a!=b:
                features['shape/'+str(i)] = a-b
        features.update({'bias':1,'tag/'+tag:1,'state/'+state:1,'old/'+old:1,
                         'tag_state/'+tag+'/'+state:1,'tag_old/'+tag+'/'+old:1,
                         'sparse':int(o['example']['row_count']<=1)})
        rows.append((sql,check,features))
        if len(rows)>=40:
            break
    return rows
