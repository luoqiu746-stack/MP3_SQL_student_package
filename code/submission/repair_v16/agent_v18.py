"""Use public result discrepancies to resolve competing owners of an output column."""
from repair_v16.focus import focused_hints,reconnect
from repair_v16.domain_repair import storage,schema_intent,rebuild
from repair_v16.bindings import projected_measure,fk_options,error_binding
from repair_v16.fact_query import grain,synthesize
from repair_v16.result_shape import shaped,entity_average,fact_evidence
import re
from sqlglot import exp
from repair_v16.agent_v5 import tree
from repair_v16.agent_v16 import words
from repair_v16.agent_v17 import Agent as Parent


def mismatch(obs, result):
    example=obs['example']
    if not result['ok'] or not result['rows'] or not example['rows']:
        return []
    if len(result['columns'])!=len(example['columns']):
        return []
    bad=[]
    for i in range(len(result['columns'])):
        want={r[i] for r in example['rows']}
        got={r[i] for r in result['rows']}
        if not want & got:
            bad.append(i)
    return bad


def flat(s):
    t=tree(s)
    if not isinstance(t,exp.Select) or not t.args.get('joins') or t.find(exp.Subquery):
        return None
    return t


def suspect(obs):
    for event in reversed(obs['history']):
        if event['tool']!='check' or event['observation']['matches_example']:
            continue
        t=flat(event['sql'])
        if t is None:continue
        for i in mismatch(obs,event['observation']):
            if i<len(t.expressions) and isinstance(t.expressions[i].unalias(),exp.Column):
                yield t,i


def owners(obs,schema):
    catalog={t['name'].lower():{c['name'].lower():c for c in t['columns']} for t in schema}
    for query,i in suspect(obs):
        c=query.expressions[i].unalias()
        label=obs['example']['columns'][i].lower()
        if not re.fullmatch(r'[\w ]+',label):continue
        for table in query.find_all(exp.Table):
            cols=catalog.get(table.name.lower(),{})
            if label not in cols or (table.alias_or_name.lower()==c.table.lower() and label==c.name.lower()):continue
            fixed=query.copy()
            exprs=list(fixed.expressions)
            exprs[i]=exp.column(cols[label]['name'],table=table.alias_or_name,quoted=True)
            fixed.set('expressions',exprs)
            duplicate_rows=len(set(map(tuple,obs['example']['rows']))) < len(obs['example']['rows'])
            if fixed.args.get('distinct') and duplicate_rows:continue
            yield 8,'output-owner',fixed


def run_options(options,o):
    seen={e['sql'] for e in o['history'] if e['tool']=='check'}
    rendered=[]
    for priority,tag,t in sorted(options,key=lambda x:-x[0]):
        sql=t.sql(dialect='sqlite')
        if len(sql.encode())<=16000 and sql not in seen:
            seen.add(sql);rendered.append((tag,sql))
            if len(rendered)==5:break
    return rendered


class Agent:
    def __init__(self,checkpoint=None,model=None):
        self.base=Parent(checkpoint,model)
        self.considered=[]
        self.pending=False
        self.done=False

    def act(self,o):
        history=o['history']
        if self.pending:
            self.pending=False
            e=history[-1]
            if e['observation']['matches_example']:
                return {'tool':'submit','sql':e['sql']}
        hints=next((e['observation'] for e in history if e['tool']=='repair_hint'),None)
        checks=[e for e in history if e['tool']=='check']
        available=(not self.done and hints and o['remaining']>=2 and not self.base.pending and not self.base.base.pending)
        if available:
            no_match=not any(e['observation']['matches_example'] for e in checks)
            domains=list(storage(o,hints)) if no_match else []
            direct=run_options([*domains,*projected_measure(o,hints),*shaped(o),*entity_average(o,hints)],o)
            if direct:
                return self.probe(direct)
        if available and len(checks)>=2 and o['remaining']>=3:
            facts=grain(o) and fact_evidence(o,hints)
            owner=not any(e['observation']['matches_example'] for e in checks) and next(suspect(o),None) is not None
            no_match=not any(e['observation']['matches_example'] for e in checks)
            joined_hint=any('join ' in s.lower() for s in hints)
            scoped_error=any(re.search('no such column:|ambiguous column name:',str(e['observation'].get('error')),re.I) for e in checks)
            bind=joined_hint and no_match and (scoped_error or (all(e['observation']['ok'] for e in checks) and not re.search(r'\b(top|limit) \d+',o['task']['question'],re.I)))
            intent=no_match and schema_intent(o)
            focus=list(focused_hints(o,hints)) if scoped_error and not o['example']['rows'] else []
            if owner or facts or bind or intent or focus:
                schema=next((e['observation'] for e in history if e['tool']=='schema'),None)
                if schema is None:
                    return {'tool':'schema'}
                options=list(synthesize(o,schema,hints)) if facts else []
                if focus:options.extend(reconnect(o,schema,focus))
                if intent:options.extend(rebuild(o,schema))
                if bind:
                    options.extend(fk_options(o,hints,schema))
                    options.extend(error_binding(o,hints,schema))
                if owner:options.extend(owners(o,schema))
                self.done=True
                candidates=run_options(options,o)
                if candidates:return self.probe(candidates)
        return self.base.act(o)

    def probe(self,candidates):
        self.done=True
        self.considered=candidates
        self.pending=True
        return {'tool':'check','sql':candidates[0][1]}


def create_agent(checkpoint=None):
    return Agent(checkpoint)
