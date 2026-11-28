"""Build count queries from their output contract and the relation carrying the count."""
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v16 import Agent as Parent, words
from repair_v16.agent_v15_release import quote, proposals as set_proposals


def columns(select):
    return [x.unalias() for x in select.expressions]


def local_column(query, name):
    matches = [c for c in query.find_all(exp.Column) if c.name.lower() == name.lower()
               and c.find_ancestor(exp.Select) is query]
    return next((c.copy() for c in matches if c.table),matches[0].copy() if matches else None)


def grouped(seed, labels, question):
    if not isinstance(seed, exp.Select) or not seed.args.get('joins') or not seed.args.get('group'):
        return
    if seed.find(exp.Subquery) or not any(h.lower().replace(' ','')=='count(*)' for h in labels):
        return
    if not all(re.fullmatch(r'[\w ]+|count\(\s*\*\s*\)',h,re.I) for h in labels):
        return
    projection=[]
    keys=[]
    for h in labels:
        if '(' in h:
            projection.append(exp.Count(this=exp.Star()))
        else:
            c=local_column(seed,h)
            if c is None:return
            keys.append(c)
            projection.append(c.copy())
    if not keys:return
    query=seed.copy()
    query.set('expressions',projection)
    query.set('group',exp.Group(expressions=[c.copy() for c in keys]))
    # A count of related records implies inner joins unless the question asks for zero counts.
    if not re.search(r'\b(including|zero|even|regardless|whether)\b',question):
        for join in query.args['joins']:
            if join.side=='LEFT':join.set('side',None)
    if query.args.get('order') and re.search(r'\b(most|least|fewest|greatest|highest)\b',question):
        desc=not re.search(r'\b(least|fewest|lowest)\b',question)
        query.set('order',exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()),desc=desc)]))
        query=query.limit(1)
    yield 5,'measure-projection',query
    # Count the relation explicitly named by the question. A trailing many-side join
    # changes that measure's multiplicity even though its columns may never be projected.
    joins=query.args['joins']
    qwords=words(question)
    if len(joins)>1 and all(isinstance(j.this,exp.Table) for j in joins):
        tail=joins[-1]
        parent=joins[-2].this
        supported=words(parent.name)&qwords
        if supported and not words(tail.this.name)&qwords and not query.args.get('where') and not query.args.get('having'):
            other=query.copy()
            other.set('joins',other.args['joins'][:-1])
            if not any(c.table.lower()==tail.this.alias_or_name.lower() for c in other.find_all(exp.Column)):
                yield 7,'count-named-relation',other


def branches(seed,labels,q):
    if not isinstance(seed,exp.Select):return
    where=seed.args.get('where')
    src=seed.args.get('from')
    joins=seed.args.get('joins') or []
    if (src and isinstance(src.this,exp.Table) and len(joins)==1 and joins[0].side=='LEFT'
        and where and isinstance(where.this,exp.Is) and isinstance(where.this.expression,exp.Null)
        and isinstance(where.this.this,exp.Column) and isinstance(joins[0].this,exp.Table)
        and where.this.this.table.lower()==joins[0].this.alias_or_name.lower()
        and re.search(r"\b(without|neither|never|not|no)\b",q)
        and not any(seed.args.get(k) for k in ('order','group','having','limit','with'))):
        outputs=columns(seed)
        if (len(outputs)==len(labels) and all(isinstance(c,exp.Column) and c.name.lower()==h.lower()
            and c.table.lower()==src.this.alias_or_name.lower() for c,h in zip(outputs,labels))):
            left=seed.copy();left.set('joins',None);left.set('where',None);left.set('distinct',None)
            right=seed.copy();right.set('where',None);right.set('distinct',None);right.args['joins'][0].set('side',None)
            yield 9,'anti-output-from-hint',left.except_(right)
    if (src and isinstance(src.this,exp.Table) and where and isinstance(where.this,exp.EQ)
        and isinstance(where.this.this,exp.Column) and isinstance(where.this.expression,exp.Subquery)
        and re.search(r"\b(highest|lowest|largest|smallest|oldest|youngest|greatest)\b",q)):
        inner=where.this.expression.this
        if isinstance(inner,exp.Select) and len(inner.expressions)==1 and not inner.args.get('where'):
            agg=inner.expressions[0]; target=where.this.this
            same=inner.args.get('from') and inner.args['from'].this.name.lower()==src.this.name.lower()
            others=set().union(*(words(j.this.name) for j in joins)) if joins else set()
            if (same and not (others-words(src.this.name))&words(q) and isinstance(agg,(exp.Max,exp.Min))
                and isinstance(agg.this,exp.Column) and agg.this.name.lower()==target.name.lower()
                and len(labels)==len(columns(seed)) and all(isinstance(c,exp.Column) and
                    c.table.lower()==src.this.alias_or_name.lower() and c.name.lower()==h.lower()
                    for c,h in zip(columns(seed),labels))):
                fixed=exp.select(*(c.copy() for c in columns(seed))).from_(src.this.copy())
                fixed.set('order',exp.Order(expressions=[exp.Ordered(this=target.copy(),desc=isinstance(agg,exp.Max))]))
                yield 8,'extreme-entity',fixed.limit(1)
    if where and seed.args.get('joins') and isinstance(where.this,exp.EQ):
        pred=where.this
        if isinstance(pred.this,exp.Column) and (isinstance(pred.expression,exp.Boolean) or
                isinstance(pred.expression,exp.Literal) and pred.expression.this in ('0','1')
                and words(pred.this.name)&{'if','is','has','flag'}
                and not re.search(r'(?<!\w)'+pred.expression.this+r'(?!\w)',q)):
            # The named role can already be expressed by selection of the joining key.
            # An additional status/outcome flag on that relation is an independent restriction.
            qwords=words(q)
            status=words(pred.this.name)-{'if','is','has','flag','id','of','in'}
            role=set()
            for j in seed.args['joins']:
                if j.args.get('on') is not None:
                    for c in j.args['on'].find_all(exp.Column):
                        if c.table and c.table==pred.this.table:
                            role.update(words(c.name)-{'id','code','name'})
            conveys_role=bool(role & qwords) and bool(status-qwords)
            explicit_status=bool(re.search(r'\b(win|won|winning|lose|lost|true|false|yes|no|active|inactive)\b',q))
            if conveys_role and not explicit_status:
                fixed=seed.copy();fixed.set('where',None)
                yield 7,'role-without-extra-status',fixed
    if where and isinstance(where.this,exp.And) and ' or ' in q and ' but ' in q:
        parts=(where.this.this,where.this.expression)
        for member,extra in (parts,parts[::-1]):
            if not isinstance(member,exp.In) or len(member.expressions)!=2:continue
            vals=member.expressions
            if not all(isinstance(v,exp.Literal) for v in vals):continue
            if not all(re.search(r'(?<!\w)'+re.escape(v.this.lower())+r'(?!\w)',q) for v in vals):continue
            first,last=sorted(vals,key=lambda v:q.find(v.this.lower()))
            arms=[]
            for v in (first,last):
                arm=seed.copy();arm.set('where',None);arm.set('distinct',None)
                test=member.this.copy().eq(v.copy())
                if v is last:test=exp.and_(test,extra.copy())
                arms.append(arm.where(test))
            yield 8,'qualify-second-disjunct',arms[0].union(arms[1])
    # One branch asks for a global extremum and the other for ordinary rows.
    if (len(labels)==1 and ' or ' in q and re.search(r'\b(largest|maximum|smallest|minimum)\b',q)
        and (m:=re.fullmatch(r'(max|min)\((\w+)\)',labels[0],re.I)) and seed.args.get('where')
        and not any(seed.args.get(k) for k in ('joins','group','having','with'))):
        col=local_column(seed,m[2])
        if col is not None:
            arm=seed.copy()
            for key in ('order','limit','distinct'):arm.set(key,None)
            arm.set('expressions',[col.copy()])
            extreme=arm.copy()
            extreme.set('where',None)
            extreme.set('expressions',[(exp.Max if m[1].lower()=='max' else exp.Min)(this=col.copy())])
            yield 9,'extremum-union',extreme.union(arm)
    # Count entities in the difference of two projected sets, with independent row scopes.
    if not re.search(r'\bbut not\b',q) or len(labels)!=1 or labels[0].lower()!='count(*)':return
    count=next(seed.find_all(exp.Count),None)
    if not count or not isinstance(count.this,exp.Distinct) or len(count.this.expressions)!=1:return
    key=count.this.expressions[0]
    if not isinstance(key,exp.Column):return
    pairs={}
    for pred in seed.find_all(exp.EQ,exp.NEQ,exp.Like):
        if isinstance(pred.this,exp.Column) and isinstance(pred.expression,exp.Literal):
            val=pred.expression.this.strip('%')
            if val.lower() in q:pairs.setdefault(pred.this.name.lower(),[]).append((q.index(val.lower()),pred.this,val))
    for values in pairs.values():
        if len({v for _,_,v in values})!=2:continue
        l,r=sorted(values,key=lambda v:v[0])[0],sorted(values,key=lambda v:v[0])[-1]
        arms=[]
        for _,_,val in (l,r):
            arm=seed.copy()
            for k in ('where','order','group','limit','having'):arm.set(k,None)
            arm.set('expressions',[key.copy()])
            arms.append(arm.where(l[1].copy().eq(exp.Literal.string(val.lower()))))
        yield 9,'count-set-difference',exp.select(exp.Count(this=exp.Star())).from_(arms[0].except_(arms[1]).subquery())

def target_field(labels):
    if len(labels)==1:
        match=re.fullmatch(r'count\(\s*distinct\s+(?:[\w]+\.)?([\w]+)\s*\)',labels[0],re.I)
        return match and match[1]


def measure_binding(seeds,schema,target,q):
    """Ground an explicitly requested distinct measure using one declared FK edge."""
    owners=[t for t in schema if any(c['name'].lower()==target.lower() for c in t['columns'])]
    for sql in seeds:
        query=tree(sql)
        if not isinstance(query,exp.Select) or query.find(exp.Subquery) or len(query.expressions)!=1:continue
        if not query.find(exp.Count) or any(query.args.get(k) for k in ('group','order','limit','having')):continue
        tables={t.name.lower():t for t in query.find_all(exp.Table)}
        for owner in owners:
            name=owner['name']
            if name.lower() in tables:
                alias=tables[name.lower()].alias_or_name
                bodies=[query.copy()]
            else:
                alias=name
                bodies=[]
                for t in schema:
                    for fk in t['foreign_keys']:
                        if not fk['from'] or not fk['to']:continue
                        left,right=t['name'].lower(),fk['table'].lower()
                        if left==name.lower() and right in tables:
                            a,b=fk['from'],fk['to'];src=tables[right].alias_or_name
                        elif right==name.lower() and left in tables:
                            a,b=fk['to'],fk['from'];src=tables[left].alias_or_name
                        else:continue
                        on=exp.column(a,table=alias,quoted=True).eq(exp.column(b,table=src,quoted=True))
                        bodies.append(query.join(exp.Table(this=exp.to_identifier(name,quoted=True)),on=on))
            for body in bodies:
                col=exp.column(target,table=alias,quoted=True)
                body.set('expressions',[exp.Count(this=exp.Distinct(expressions=[col]))])
                body.set('distinct',None)
                score=10+len(words(name)&words(q))
                yield score,'bind-distinct-measure',body



class Agent:
    def __init__(self,checkpoint=None,model=None):
        self.base=Parent(checkpoint,model)
        self.considered=[]
        self.attempted=False
        self.pending=False

    def act(self,o):
        history=o['history']
        if self.pending:
            self.pending=False
            last=history[-1]
            if last['observation']['matches_example']:
                return {'tool':'submit','sql':last['sql']}
        if (not self.attempted and history and history[-1]['tool'] in ('repair_hint','schema')
                and o['remaining']>=3 and any(e['tool']=='repair_hint' for e in history)):
            labels=o['example']['columns']
            q=o['task']['question'].lower()
            hints=next(e['observation'] for e in history if e['tool']=='repair_hint')
            seeds=[*hints,o['issue_sql']]
            target=target_field(labels)
            schema=next((e['observation'] for e in history if e['tool']=='schema'),None)
            if target and all(target.lower() not in s.lower() or not re.search(r'count\s*\(\s*distinct',s,re.I) for s in hints):
                if schema is None:return {'tool':'schema'}
            self.attempted=True
            seen={tree(e['sql']).sql(dialect='sqlite') for e in history if e['tool']=='check' and tree(e['sql']) is not None}
            candidates=[]
            if schema and target:
                candidates.extend(measure_binding(seeds,schema,target,q))
            for sql in set_proposals(o,intersection=False,union=True):
                candidate=tree(sql)
                if isinstance(candidate,exp.Union):
                    candidates.append((8,'early-entity-union',candidate))
            for sql in dict.fromkeys(seeds):
                query=tree(sql)
                candidates.extend(grouped(query,labels,q))
                candidates.extend(branches(query,labels,q))
            for _,tag,x in sorted(candidates,key=lambda c:-c[0]):
                sql=x.sql(dialect='sqlite')
                if sql in seen or len(sql.encode())>16000:continue
                seen.add(sql)
                self.considered.append((tag,sql))
                if len(self.considered)>=4:break
            if self.considered:
                self.pending=True
                return {'tool':'check','sql':self.considered[0][1]}
        return self.base.act(o)


def create_agent(checkpoint=None):
    return Agent(checkpoint)
