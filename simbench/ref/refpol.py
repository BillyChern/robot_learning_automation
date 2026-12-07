"""Meta-World's own hand-written scripted policies, wrapped as policy specs (reference only, not visible to agents)."""
import metaworld.policies as P

import metaworld.env_dict as _e
_P = {n.lower(): n for n in dir(P) if n.endswith("Policy")}
NAMES = {t: _P.get("sawyer" + t.replace("-", "").replace("pegINSERT", "") + "policy") for t in _e.MT50_V3}
NAMES["peg-insert-side-v3"] = "SawyerPegInsertionSideV3Policy"


class Ref:
    def __init__(self, task):
        self.p = getattr(P, NAMES[task])()

    def act(self, obs):
        return self.p.get_action(obs)


def make(task):
    return Ref(task)
