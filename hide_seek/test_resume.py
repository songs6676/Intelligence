"""Check a real optimizer update across a checkpoint boundary."""
import unittest

import numpy as np
from arena import Arena, END
from history import RUNS
from policy import Memory, REPEAT


class ResumeTest(unittest.TestCase):
    def test_resumed_update_matches_saved_policy(self):
        folder=RUNS/'teams17'/'local'
        start=folder/'checkpoint_000230400.pt'
        reference=folder/'policy_000235200.npz'
        if not (start.exists() and reference.exists()):
            self.skipTest('Requires teams17 training data')
        try:
            import train
        except ModuleNotFoundError as e:
            if e.name!='torch':
                raise
            self.skipTest('Requires PyTorch for training')
        a=Arena()
        self.addCleanup(a.env.close)
        model=train.Pair(Memory().encode(a).shape[1])
        opt=train.paired_optimizer(model)
        cfg=dict(variant='local',seed=17,paired=True,relative=False,end=END,repeat=REPEAT,episodes=196)
        with self.assertRaises(ValueError):
            train.restore(start,model,opt,dict(cfg,variant='god'))
        self.assertEqual(train.restore(start,model,opt,cfg),192)
        batch=[train.episode(a,model,18000+j,1700000+j,scripted=(j==196))[0]
               for j in range(193,197)]
        train.optimize_pair(model,opt,batch)
        with np.load(reference) as expected:
            for name,value in model.state_dict().items():
                np.testing.assert_allclose(value.numpy(),expected[name],atol=1e-7,rtol=0,err_msg=name)


if __name__=='__main__':
    unittest.main()
