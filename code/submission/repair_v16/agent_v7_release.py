"""V7 SQL repair controller. Requires agent_v5, agent_v6 and three JSON assets."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from sqlglot import exp
from repair_v16.agent_v5 import key, tree, load_model
from repair_v16.agent_v6 import AgentV6

@lru_cache(maxsize=4096)
def signature(text):
    # Compare reported output expressions independent of table aliases.
    return re.sub(r'\b\w+\.', '', re.sub(r'[\s"`\[\]]', '', text.lower()))


def alignment(sql, example, question):
    t = tree(sql)
    if not isinstance(t, exp.Select):
        return 0.0
    expected = tuple(map(signature, example['columns']))
    columns = [e.unalias() for e in t.expressions]
    actual = tuple(signature(e.sql(dialect='sqlite')) for e in columns)
    score = 0.0
    if not any(e.is_star for e in columns):
        if len(columns) != len(expected):
            score -= 3
        elif expected:
            score += 2 * sum(a == b for a,b in zip(actual,expected)) / len(expected)
    q = question.lower()
    if t.args.get('distinct'):
        score += 1 if re.search(r'\b(unique|distinct|different)\b', q) else -0.65
    for n in t.find_all(exp.Binary):
        if not isinstance(n.expression, exp.Literal):
            continue
        literal = re.escape(n.expression.this.lower())
        for phrase, cls in [(r'at least|no less than',exp.GTE),
                            (r'at most|no more than',exp.LTE),
                            (r'more than|greater than|above|over',exp.GT),
                            (r'less than|fewer than|below|under',exp.LT)]:
            if re.search(r'\b(?:'+phrase+r')\s+'+literal+r'\b', q):
                score += 1.5 if type(n) is cls else -1
                break
    return score


@lru_cache(maxsize=2048)
def properties(sql):
    t=tree(sql)
    if t is None:
        return ()
    return tuple(bool(t.find(cls)) for cls in (
        exp.Distinct, exp.Group, exp.Having, exp.Order, exp.Limit,
        exp.Join, exp.Subquery, exp.Count, exp.Avg, exp.Sum, exp.Max, exp.Min,
        exp.Except, exp.Intersect, exp.Union, exp.Where))

def terms(question):
    words=re.findall('[a-z]+|[0-9]+',question.lower())
    words=['NUMBER' if w.isdigit() else w for w in words]
    return set(words+[' '.join(pair) for pair in zip(words,words[1:])])

def directed(sql, question, example):
    t=tree(sql)
    if not isinstance(t,exp.Select) or not isinstance(t.args.get('from') or t.args.get('from_'),exp.From):
        return
    q=question.lower()
    # Build a grouped count on the projected entity for explicit frequency conditions.
    labels=example['columns']
    if len(labels)==1 and re.fullmatch(r'[A-Za-z_]\w*',labels[0]):
        name=labels[0].lower()
        field=next((c for c in t.find_all(exp.Column) if c.name.lower()==name),None)
        src=(t.args.get('from') or t.args.get('from_')).this
        if isinstance(src,exp.Table) and field is not None and (
            not field.table or field.table.lower()==src.alias_or_name.lower()):
            nums={'one':1,'two':2,'three':3,'four':4,'five':5}
            m=re.search(r'\b(at least|more than|at most|fewer than) (\d+|one|two|three|four|five)\b',q)
            if m:
                val=m[2] if m[2].isdigit() else str(nums[m[2]])
                cls={'at least':exp.GTE,'more than':exp.GT,'at most':exp.LTE,'fewer than':exp.LT}[m[1]]
                z=exp.select(field.copy()).from_(src.copy()).group_by(field.copy()).having(
                    cls(this=exp.Count(this=exp.Star()),expression=exp.Literal.number(val)))
                yield z,'group_frequency'
    joins=t.args.get('joins') or []
    if len(joins)==1 and re.search(r'\b(without|never|no|not)\b',q):
        j=joins[0]
        cond=j.args.get('on')
        if isinstance(j.this,exp.Table) and isinstance(cond,exp.EQ) and not t.args.get('where'):
            z=t.copy()
            z.set('joins',None)
            inner=exp.select('1').from_(j.this.copy()).where(cond.copy())
            yield z.where(exp.Not(this=exp.Exists(this=inner))),'anti_join'
    # A grouped query sorted by frequency should rank by the group's size.
    if t.args.get('group') and t.args.get('limit') and re.search(r'\b(most|fewest|least|highest number|largest number)\b',q):
        z=t.copy()
        desc=not re.search(r'\b(fewest|least)\b',q)
        z.set('order',exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()),desc=bool(desc),nulls_first=not desc)]))
        yield z,'frequency_order'





def alternatives(sql, question, example):
    t=tree(sql)
    if not isinstance(t,exp.Select):
        return
    for z,tag in directed(sql,question,example):
        yield z.sql(dialect='sqlite'),tag
    # SQLite can resolve unqualified output columns from tables in scope,
    # including columns that the draft did not previously reference.
    expressions=[]
    for label in example['columns']:
        p=tree('SELECT '+label)
        if not isinstance(p,exp.Select) or len(p.expressions)!=1:
            break
        e=p.expressions[0].copy()
        allowed=(exp.Identifier,exp.Column,exp.Star,exp.Count,exp.Max,
                 exp.Min,exp.Avg,exp.Sum,exp.Distinct)
        if any(not isinstance(n,allowed) for n in e.walk()):
            break
        for c in e.find_all(exp.Column):
            c.set('table',None)
        expressions.append(e)
    if expressions and len(expressions)==len(example['columns']):
        z=t.copy()
        z.set('expressions',expressions)
        yield z.sql(dialect='sqlite'),'output'
        if z.args.get('group') and not z.args.get('having') and not z.args.get('order') and not any(e.find(exp.AggFunc) for e in expressions):
            z.set('group',None)
            yield z.sql(dialect='sqlite'),'ungroup'
    # Single comparison: check case and affixes when SQLite text equality fails.
    for i,node in enumerate(t.walk()):
        if isinstance(node,exp.EQ) and isinstance(node.expression,exp.Literal) and node.expression.is_string and isinstance(node.this,exp.Column):
            literal=node.expression.this
            if literal and literal.lower() in question.lower() and not any(c in literal for c in '%_'):
                z=t.copy()
                list(z.walk())[i].replace(exp.Like(this=node.this.copy(), expression=node.expression.copy()))
                yield z.sql(dialect='sqlite'),'case'
                z=t.copy()
                list(z.walk())[i].replace(exp.Like(this=node.this.copy(), expression=exp.Literal.string('%'+literal+'%')))
                yield z.sql(dialect='sqlite'),'contains'


class Rescue(AgentV6):
    def __init__(self,model):
        super().__init__(model)
        self.offered=False

    def act(self,o):
        checks=[e for e in o['history'] if e['tool']=='check']
        if (self.pool is not None and not self.offered and 0<o['remaining']<=4
                and not any(e['observation']['matches_example'] for e in checks)):
            self.offered=True
            checked={key(e['sql']) for e in checks}
            for sql,_ in reversed(self.seeds):
                for s,tag in alternatives(sql,o['task']['question'],o['example']):
                    k=key(s)
                    if k in checked:
                        continue
                    self.add([(s,tag)],o)
                    if k in self.scores:
                        self.scores[k]+=3
        return super().act(o)


def tie_features(sql, original, hint, question, columns, row_count):
    t=tree(sql)
    if t is None:
        return None
    nodes=list(t.walk())
    q=question.lower()
    expressions=t.expressions if isinstance(t,exp.Select) else []
    norm=lambda s: re.sub(r'\b\w+\.|[\s"`\[\]]','',s.lower())
    match=[norm(e.unalias().sql(dialect='sqlite'))==norm(c) for e,c in zip(expressions,columns)]
    # Discard schema-specific names after comparing the observable output shape.
    features=[int(key(sql)==key(original)),int(key(sql) in hint),
              int(len(columns)==len(expressions)),sum(match)/max(len(columns),1),
              int(row_count==0),int(row_count==1)]
    for cls in (exp.Join,exp.Distinct,exp.Group,exp.Having,exp.Subquery,exp.Order,exp.Limit,
                exp.Count,exp.Sum,exp.Avg,exp.Like,exp.Not,exp.Or,exp.EQ,exp.GT,exp.GTE,exp.LT,exp.LTE):
        features.append(min(3,sum(isinstance(n,cls) for n in nodes)))
    for cue,cls in [(r'different|distinct|unique',exp.Distinct),(r'each|every|per',exp.Group),
                    (r'how many|number of',exp.Count),(r'at least',exp.GTE),(r'more than',exp.GT),
                    (r'at most',exp.LTE),(r'less than',exp.LT),(r'most|highest|least',exp.Limit)]:
        features.append(int(bool(re.search(cue,q)))*int(any(isinstance(n,cls) for n in nodes)))
    return features


class AgentV7(Rescue):
    def __init__(self, model, stats, tie):
        super().__init__(model)
        self.stats=stats
        self.tie=tie
        self.logits=None

    def add(self,pool,o):
        start=len(self.pool)
        super().add(pool,o)
        if self.logits is None:
            n,base=self.stats['__all__']
            active=[self.stats[w] for w in sorted(terms(o['task']['question'])) if w in self.stats]
            self.logits=[]
            for i,count in enumerate(base):
                prior=(count+1)/(n+2)
                baseline=math.log(prior/(1-prior))
                evidence=[]
                for freq,vec in active:
                    p=(vec[i]+12*prior)/(freq+12)
                    evidence.append(math.log(p/(1-p))-baseline)
                # Bound correlated evidence from overlapping unigrams and bigrams.
                strongest=sorted(evidence,key=abs,reverse=True)[:3]
                self.logits.append(max(-3,min(3,baseline+sum(strongest)*0.6)))
        for sql,_ in self.pool[start:]:
            self.scores[key(sql)] += alignment(sql,o['example'],o['task']['question'])
            self.scores[key(sql)] += 0.5*sum(v for v,on in zip(self.logits,properties(sql)) if on)

    def act(self,o):
        action=super().act(o)
        if action['tool']!='submit' or self.pool is None:
            return action
        passing=[e for e in o['history'] if e['tool']=='check' and e['observation']['matches_example']]
        if len(passing)<2:
            return action
        hints={key(s) for s,src in self.seeds if src=='hint'}
        def score(e):
            sql=e['sql']
            x=tie_features(sql,o['issue_sql'],hints,o['task']['question'],
                           o['example']['columns'],e['observation']['row_count'])
            base=self.scores.get(key(sql),-100)
            if x is None:
                return base
            return base + sum(w*v for w,v in zip(self.tie,x))
        return {'tool':'submit','sql':max(passing,key=score)['sql']}


@lru_cache(maxsize=2)
def stats_file(path):
    return json.loads(path.read_text())


def create_agent(checkpoint=None):
    folder = Path(__file__).parent
    return AgentV7(load_model(str(checkpoint or folder/'model_v5.json')),
                   stats_file(folder/'model_v7_structure.json'),
                   stats_file(folder/'model_v7_tie.json'))
