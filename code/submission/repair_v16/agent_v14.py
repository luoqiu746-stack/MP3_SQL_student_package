"""Choose a terminal repair or retain the incumbent under the original budget."""
import json
import math
from functools import lru_cache
from pathlib import Path
from repair_v16.agent_v12_guarded import create_agent as make_base
from repair_v16.v14_candidates import choices,cues,materialized


@lru_cache(maxsize=1)
def asset():
    return json.loads(Path(__file__).with_name('model_v14.json').read_text())


def prior_gain(x, signals, prior):
    gain = 0.
    for k,v in x.items():
        if k.startswith('shape/'):
            i=int(k[6:])
            base=prior['bias'][i]
            active=[prior['offset'][s][i] for s in signals if s in prior['offset']]
            gain+=v*(base+sum(active)/max(1,len(active))**.5)
    return max(-3,min(3,gain/3))


def select(model, candidates, signals):
    weights = model['weights']
    best = None
    margin = model['threshold']
    for sql,check,x in candidates:
        x = dict(x, prior=prior_gain(x,signals,model['prior']))
        score = sum(weights.get(k,0.)*v for k,v in sorted(x.items()))
        if score>margin:
            margin,best = score,(sql,check)
    return best


class Agent:
    def __init__(self,checkpoint,model):
        self.base = make_base(checkpoint)
        self.model = model
        self.pending = None

    def act(self,o):
        if self.pending:
            candidate,incumbent = self.pending
            e = o['history'][-1]
            if e['tool']!='check' or e['sql']!=candidate:
                raise ValueError('Missing public check')
            return {'tool':'submit','sql':candidate if e['observation']['matches_example'] else incumbent}
        action = self.base.act(o)
        if action['tool']!='submit':
            return action
        route=self.model['route']
        pool=materialized(self.base,o) if route=='existing' else ()
        selected = select(self.model,choices(route,o,action['sql'],pool),cues(o))
        if selected is None:
            return action
        sql,check = selected
        if check:
            self.pending = sql,action['sql']
            return {'tool':'check','sql':sql}
        return {'tool':'submit','sql':sql}


def create_agent(checkpoint=None):
    return Agent(checkpoint,asset())
