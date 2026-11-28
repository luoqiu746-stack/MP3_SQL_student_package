"""V6: V5 ranking plus output-shape pruning and structural repair.
No new training: uses model_v5.json. Agent reads only observations/checkpoint.
"""
from pathlib import Path
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from repair_v16.agent_v5 import candidates, tree, key, features, value, load_model


def extra_candidates(seeds, example):
    result = []
    for sql, source in seeds:
        t = tree(sql)
        if t is None:
            continue
        nodes = list(t.walk())
        def edit(node, replacement):
            z = t.copy()
            i = next(i for i, n in enumerate(nodes) if n is node)
            target = list(z.walk())[i]
            if target is z:
                z = replacement.copy()
            else:
                target.replace(replacement.copy())
            result.append((z.sql(dialect='sqlite'), 'projection'))
        for n in nodes:
            if isinstance(n, exp.Join) and n.side.upper() == 'LEFT':
                z = n.copy(); z.set('side', None)
                edit(n, z)
            if isinstance(n, exp.Count) and not isinstance(n.this, exp.Star):
                edit(n, exp.Count(this=exp.Star()))
            if isinstance(n, exp.Select):
                # Redundant GROUP BY after removing an unwanted aggregate.
                if n.args.get('group') and not n.args.get('having'):
                    if not any(e.find(exp.AggFunc) for e in n.expressions):
                        z = n.copy(); z.set('group', None)
                        edit(n, z)
            if isinstance(n, exp.Like) and isinstance(n.expression, exp.Literal):
                literal = n.expression.this
                if literal.startswith('%') and literal.endswith('%'):
                    edit(n, exp.EQ(this=n.this.copy(),
                                  expression=exp.Literal.string(literal.strip('%'))))
    # Two edits: structural repair followed by output projection/distinct.
    # Keep this neighborhood bounded; no arbitrary SQL synthesis.
    base = result[:24]
    for s, source in candidates('', seeds + base, example):
        if source in ('projection', 'distinct'):
            result.append((s, source))
    return result


def schema_repair(sql, schema):
    """Resolve misplaced/ambiguous columns within their SQL scope."""
    t = tree(sql)
    if t is None:
        return None
    t = t.copy()
    tables = {tab['name'].lower(): {c['name'].lower(): c['name']
              for c in tab['columns']} for tab in schema}
    changed = False
    for scope in traverse_scope(t):
        sources = {alias: tables.get(src.name.lower(), {})
                   for alias, src in scope.sources.items()
                   if isinstance(src, exp.Table)}
        for c in scope.columns:
            name = c.name.lower()
            owners = [a for a, cols in sources.items() if name in cols]
            current = next((a for a in sources if a.lower() == c.table.lower()), None)
            if c.table and current is not None and name in sources[current]:
                continue
            if len(owners) == 1:
                c.set('table', exp.to_identifier(owners[0])); changed = True
            elif not c.table and len(owners) > 1:
                # Only collapse ambiguity when a join explicitly equates it.
                equal = any(isinstance(n, exp.EQ) and
                            isinstance(n.this, exp.Column) and
                            isinstance(n.expression, exp.Column) and
                            n.this.name.lower() == name == n.expression.name.lower()
                            for j in scope.expression.args.get('joins', [])
                            for n in j.walk())
                if equal:
                    c.set('table', exp.to_identifier(owners[0])); changed = True
    return t.sql(dialect='sqlite') if changed else None


def compatible(sql, example):
    t = tree(sql)
    if t is None:
        return False
    while isinstance(t, exp.SetOperation):
        t = t.this
    if not isinstance(t, exp.Select):
        return True
    if any(e.is_star for e in t.expressions):
        return True
    return len(t.expressions) == len(example.get('columns', []))


class AgentV6:
    def __init__(self, model, mode='full'):
        self.w = model['weights']
        self.mode = mode
        self.pool = None
        self.scores = {}
        self.seen = set()
        self.repaired = set()

    def add(self, pool, o):
        for s, source in pool:
            k = key(s)
            if k in self.seen or tree(s) is None or len(s.encode()) > 16000:
                continue
            self.seen.add(k); self.pool.append((s, source))
            self.scores[k] = value(self.w, features(
                o['task']['question'], o['issue_sql'], s, source))

    def act(self, o):
        original = o['issue_sql']
        checked = {key(e['sql']): e['observation'] for e in o['history'] if e['tool']=='check'}
        if not o['history'] and o['remaining']:
            return {'tool':'check', 'sql':original}
        if self.mode == 'early' and checked.get(key(original), {}).get('matches_example'):
            return {'tool':'submit', 'sql':original}
        hints = [e for e in o['history'] if e['tool']=='repair_hint']
        if not hints and o['remaining']:
            return {'tool':'repair_hint'}
        if self.pool is None:
            raw = hints[0]['observation'] if hints else []
            self.seeds = [(original,'original')] + [(s,'hint') for s in raw
                          if isinstance(s,str) and s.strip()]
            self.pool = []
            base = candidates(o['task']['question'], self.seeds, o['example'])
            if self.mode == 'no_ast':
                base = [p for p in base if p[1] in ('original','hint')]
            self.add(base, o)
            if self.mode != 'no_ast':
                self.add(extra_candidates(self.seeds, o['example']), o)
        schemas = [e for e in o['history'] if e['tool']=='schema']
        has_pass = any(f.get('matches_example') for f in checked.values())
        seed_keys = {key(s) for s,src in self.seeds}
        seeds_checked = seed_keys <= checked.keys()
        errors = any(not f.get('ok') for k,f in checked.items() if k in seed_keys)
        if (self.mode != 'no_ast' and not schemas and not has_pass and errors
                and seeds_checked and o['remaining'] >= 3):
            return {'tool':'schema'}
        if schemas:
            for s, src in self.seeds:
                if key(s) in self.repaired:
                    continue
                self.repaired.add(key(s))
                repaired = schema_repair(s, schemas[0]['observation'])
                if repaired:
                    new = [(repaired,'hint')]
                    self.add(new, o)
                    self.add(candidates(o['task']['question'],new,o['example']),o)
                    self.add(extra_candidates(new,o['example']),o)
        ranked = sorted(self.pool,key=lambda p:self.scores[key(p[0])],reverse=True)
        if o['remaining']:
            unseen = [p for p in ranked if key(p[0]) not in checked]
            # Always test original hints first, preserving causal feedback.
            hint = [p for p in unseen if p[1]=='hint']
            eligible = [p for p in unseen if compatible(p[0],o['example'])]
            if hint or eligible:
                return {'tool':'check','sql':(hint or eligible)[0][0]}
        tested = [p for p in ranked if key(p[0]) in checked]
        def score(p):
            fb = checked[key(p[0])]
            return (bool(fb.get('matches_example')),bool(fb.get('ok')),self.scores[key(p[0])])
        return {'tool':'submit','sql':max(tested,key=score)[0] if tested else original}


def create_agent(checkpoint=None):
    return AgentV6(load_model(str(checkpoint or Path(__file__).with_name('model_v5.json'))))
