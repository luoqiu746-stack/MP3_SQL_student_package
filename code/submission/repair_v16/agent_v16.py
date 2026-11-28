"""Repair quantifier, group and relationship semantics with metered public checks."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v15_release import Agent as Parent, quote


def words(s):
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])",r"\1 \2",s).lower())}


def negative(q):
    return bool(re.search(r"\b(without|never|not (?:used|have|associated)|do(?:es)? not (?:have|use)|don't|doesn't)\b",q))


def transforms(s,q):
    if not isinstance(s,exp.Select):
        return
    for comp in s.find_all(exp.LT,exp.GT,exp.LTE,exp.GTE):
        rhs=comp.expression
        if isinstance(rhs,(exp.Any,exp.All)):
            sub=rhs.find(exp.Select)
            if sub is None or len(sub.expressions)!=1 or sub.args.get("group"):
                continue
            col=sub.expressions[0]
            if not isinstance(col,exp.Column):
                continue
            grows=isinstance(comp,(exp.GT,exp.GTE))
            use_max=grows==isinstance(rhs,exp.All)
            if re.search(r'\b(before|earlier than) (?:the .*?of )?any\b',q):
                use_max=False
            agg=exp.Max if use_max else exp.Min
            fixed=sub.copy()
            fixed.set('expressions',[agg(this=col.copy())])
            yield 10,'quantifier',s.transform(lambda n: fixed.subquery() if n==rhs else n)
    order=s.args.get('order')
    if order and s.args.get('limit') and len(order.expressions)==1:
        metric=order.expressions[0].this
        if s.args.get('group') and isinstance(metric,(exp.Count,exp.Sum)) and re.search(r'\b(times|number of|how many|kinds? of)\b',q):
            yield 8,'frequency',s.transform(lambda n:exp.Count(this=exp.Star()) if n==metric else n)
        if (not s.args.get('group') and isinstance(metric,exp.Column) and len(s.expressions)==1
            and isinstance(s.expressions[0],exp.Column) and metric!=s.expressions[0]
            and re.search(r'\b(most|fewest|total|greatest number)\b',q)):
            fixed=s.transform(lambda n:exp.Sum(this=n.copy()) if n==metric else n)
            yield 6,'total-by-output',fixed.group_by(s.expressions[0].copy())


def relationships(schema,o):
    q=o['task']['question'].lower()
    labels=o['example']['columns']
    if re.search(r'\b(more|less|fewer|before|after|having|where)\b',q):return
    fields=[]
    for label in labels:
        m=re.fullmatch(r'(?:(avg|sum|max|min)\(([\w ]+)\)|([\w ]+))',label,re.I)
        if not m:return
        fields.append((m[1],m[2] or m[3]))
    for child in schema:
        for fk in child['foreign_keys']:
            parent=next((t for t in schema if t['name'].lower()==fk['table'].lower()),None)
            if not parent or not fk['to'] or parent is child:continue
            cols={c['name'].lower():c['name'] for c in parent['columns']}
            if any(c.lower() not in cols for _,c in fields):continue
            subwords=words(child['name'])|words(fk['from'])
            if not ((subwords-words(parent['name'])-{'id'})&words(q)):continue
            target=quote(parent['name']); source=quote(child['name'])
            left=f"{target}.{quote(fk['to'])}"; right=f"{source}.{quote(fk['from'])}"
            outputs=[]
            for func,c in fields:
                col=f"{target}.{quote(cols[c.lower()])}"
                outputs.append(f"{func}({col})" if func else col)
            prefix=f"SELECT {', '.join(outputs)} FROM {target}"
            priority=len(subwords&words(q))+len(words(parent['name'])&words(q))
            yield 8+priority,'anti-relationship',f"{prefix} WHERE NOT EXISTS (SELECT 1 FROM {source} WHERE {right} = {left})"
            if not any(f for f,_ in fields):
                projected_pk=any(c.get("pk") and c["name"].lower() in {f.lower() for _,f in fields}
                                 for c in parent["columns"])
                yield (7 if projected_pk else 9)+priority,'anti-output' ,f"{prefix} EXCEPT {prefix} JOIN {source} ON {right} = {left}"


class Agent:
    def __init__(self,checkpoint=None,model=None):
        self.base=Parent(checkpoint,model)
        self.pending=False
        self.done=False
        self.considered=[]

    def act(self,o):
        history=o['history']
        if self.pending:
            self.pending=False
            last=history[-1]
            if last['observation']['matches_example']:
                return {'tool':'submit','sql':last['sql']}
        if not self.done and o['remaining']>=3 and any(e['tool']=='repair_hint' for e in history):
            q=o['task']['question'].lower()
            checks={e['sql']:e['observation'] for e in history if e['tool']=='check'}
            passing=any(e['matches_example'] for e in checks.values())
            schema=next((e['observation'] for e in history if e['tool']=='schema'),None)
            if negative(q) and not passing and schema is None and o['remaining']==5:
                return {'tool':'schema'}
            if len(checks)>=2 or o['remaining']<=4:
                self.done=True
                candidates=[]
                if negative(q) and schema:
                    candidates.extend(relationships(schema,o))
                seeds=[s for e in history if e['tool']=='repair_hint' for s in e['observation']]
                for sql in dict.fromkeys(seeds+[o['issue_sql']]):
                    for priority,tag,fixed in transforms(tree(sql),q):
                        if passing and tag not in ('quantifier','frequency'):continue
                        candidates.append((priority,tag,fixed.sql(dialect='sqlite')))
                seen=set()
                for priority,tag,sql in sorted(candidates,key=lambda x:-x[0]):
                    if len(sql.encode())>16000 or sql in seen:continue
                    seen.add(sql)
                    self.considered.append((tag,sql))
                    if len(seen)>=6:break
                for tag,sql in self.considered:
                    if sql in checks:continue
                    self.pending=True
                    return {'tool':'check','sql':sql}
        return self.base.act(o)


def create_agent(checkpoint=None):
    return Agent(checkpoint)
