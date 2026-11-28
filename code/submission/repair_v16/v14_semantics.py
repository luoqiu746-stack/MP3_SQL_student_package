"""Scope-preserving clause transfers and text/set interpretations."""
import re
from sqlglot import exp
from repair_v16.agent_v11 import normalized, text_variant
from repair_v16.agent_v8_release import projection_from_headers


def transfers(incumbent, sources, o):
    parent = normalized(incumbent)
    if parent is None:
        return
    labels = o['example']['columns']
    question = o['task']['question'].lower()
    parents = [parent]
    aligned = projection_from_headers(parent,labels)
    if aligned is not None and aligned!=parent:
        parents.append(aligned)
    for base in parents:
        text = text_variant(base,question)
        if text is not None:
            yield 'fold_text',text
        where = base.args.get('where')
        if where and isinstance(where.this,exp.Not) and not base.args.get('group') and not base.args.get('limit') and not base.args.get('order'):
            if all(isinstance(c.unalias(),exp.Column) for c in base.expressions):
                left,right=base.copy(),base.copy()
                left.set('where',None)
                right.set('where',exp.Where(this=where.this.this.copy()))
                yield 'set_exclusion',exp.Except(this=left,expression=right,distinct=True)
        if where and isinstance(where.this,exp.EQ) and isinstance(where.this.expression,exp.Literal):
            literal=where.this.expression
            if literal.is_string and literal.this.lower() in question and re.search(r'\b(contains?|including|starts? with|begins? with|ends? with)\b',question):
                wildcard = exp.Literal.string(('' if 'starts with' in question or 'begins with' in question else '%')
                                              +literal.this+('' if 'ends with' in question else '%'))
                z=base.copy()
                z.set('where',exp.Where(this=exp.Like(this=where.this.this.copy(),expression=wildcard)))
                yield 'text_pattern',z
    owners={t.name.casefold() for t in parent.find_all(exp.Table)}
    for sql in sources:
        donor=normalized(sql)
        if donor is None or donor==parent:
            continue
        donor_tables={t.name.casefold() for t in donor.find_all(exp.Table)}
        for parts,tag in [(('where',),'filter'),(('group','having','order','limit'),'grain'),
                          (('order','limit'),'sort')]:
            if all(parent.args.get(k)==donor.args.get(k) for k in parts):
                continue
            borrowed=[donor.args[k] for k in parts if donor.args.get(k) is not None]
            if any((c.table and c.table.casefold() not in owners) or
                   (not c.table and owners!=donor_tables) for n in borrowed for c in n.find_all(exp.Column)):
                continue
            for base in parents:
                z=base.copy()
                for k in parts:
                    n=donor.args.get(k)
                    z.set(k,n.copy() if n is not None else None)
                yield 'borrow_'+tag,z
