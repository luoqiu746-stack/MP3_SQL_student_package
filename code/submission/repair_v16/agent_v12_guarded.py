"""Preserve the incumbent's last check while considering a reconstructed query."""
from repair_v16.agent_v11 import create_agent as make_base
from repair_v16.agent_v12 import proposals
from repair_v16.agent_v9_release import comparable


class GuardedAgent:
    def __init__(self, checkpoint, use_prior=True, early_probe=True):
        self.base = make_base(checkpoint)
        self.use_prior = use_prior
        self.early_probe = early_probe
        self.pending = None
        self.deferred = None

    def act(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        if self.pending is not None:
            last = history[-1]
            if last["tool"] != "check" or last["sql"] != self.pending:
                raise ValueError("Missing feedback on the proposed query")
            self.pending = None
            if last["observation"]["matches_example"]:
                return {"tool": "submit", "sql": last["sql"]}
            action, self.deferred = self.deferred, None
            return action
        action = self.base.act(observation)
        if action["tool"] not in ("check", "submit"):
            return action
        checks = [e for e in history if e["tool"] == "check"]
        if not checks or any(e["observation"]["matches_example"] for e in checks):
            return action
        can_probe = self.early_probe and remaining == 2 and action["tool"] == "check"
        at_end = action["tool"] == "submit"
        if not (can_probe or at_end):
            return action
        schema = next((e["observation"] for e in history if e["tool"] == "schema"), None)
        if schema is None:
            return action
        seeds = [observation["issue_sql"], *(s for e in history if e["tool"] == "repair_hint"
                                             for s in e["observation"])]
        seen = {comparable(e["sql"]) for e in checks}
        options = proposals(observation, schema, seeds, self.use_prior)
        # An unverified final fallback may already be correct. Change it at
        # zero budget only when it repeats a query with negative feedback.
        incumbent = comparable(action["sql"])
        if at_end and not remaining and incumbent not in seen:
            return action
        for sql in options:
            identity = comparable(sql)
            if identity in seen or identity == incumbent:
                continue
            if not remaining:
                return {"tool": "submit", "sql": sql}
            self.pending, self.deferred = sql, action
            return {"tool": "check", "sql": sql}
        return action


def create_agent(checkpoint=None):
    return GuardedAgent(checkpoint)
