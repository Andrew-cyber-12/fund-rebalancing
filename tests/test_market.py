import unittest
import numpy as np
from src.market import Scenario,simulate,phases,bs,P0,DECAY,YEAR
from src.experiment import CS,reference,facts
from src.extension import fit_garch


class MarketTests(unittest.TestCase):
    def setUp(self):
        self.cfg = [Scenario('main',c,.12,.40) for c in CS]

    def test_calendar(self):
        for c in CS:
            x=phases(c)
            self.assertEqual(len(x),40)
            self.assertEqual(np.bincount(x).max(),round(40*c))
            reviews=(np.arange(2000)[:,None]%5==x)
            np.testing.assert_array_equal(reviews.sum(0),np.repeat(400,40))

    def test_matched_seed_and_signal_off(self):
        a,b=[Scenario('a',c,0.,.4) for c in (.2,1.)]
        sim=simulate([a,b],[20,21],.22,100)
        np.testing.assert_array_equal(sim['log_price'][:,:2],sim['log_price'][:,2:])
        np.testing.assert_allclose(sim['log_price'][:,1],simulate([a],[21],.22,100)['log_price'][:,0])
        self.assertFalse(np.array_equal(sim['log_price'][:,0],sim['log_price'][:,1]))

    def test_accounting(self):
        for cfg in self.cfg:
            out=simulate([cfg],[4],.24,180,audit=True)
            self.assertEqual(out['cash'].shape,(180,160))
            r=np.diff(out['log_price'][:,0])
            np.testing.assert_allclose(r,out['orders'].sum(1),atol=1.e-14)
            np.testing.assert_allclose(out['positions'].sum(1)+out['details'][:,2],0.,atol=1.e-12)
            np.testing.assert_allclose(out['cash'].sum(1)+out['details'][:,3]-16000.,
                                       out['details'][:,4].cumsum(),atol=1.e-9)
            np.testing.assert_allclose(out['sigma'][1:,0]**2,
              DECAY*out['sigma'][:-1,0]**2+(1-DECAY)*YEAR*r[:-1]**2)
            mask=phases(cfg.c)[None,:]!=out['details'][:,1,None]
            self.assertTrue(np.all(out['orders'][:,:40][mask]==0))

            S=P0*np.exp(out['log_price'][60,0])
            expected=cfg.dealer/20*(out['details'][60,5]-max(S-P0,0))
            self.assertAlmostEqual(out['details'][60,4],expected)

    def test_delta(self):
        args=(100,.25,.24)
        call,delta=bs(100.,*args)
        self.assertAlmostEqual(delta,(bs(100.001,*args)[0]-bs(99.999,*args)[0])/.002,places=7)
        self.assertGreater(call,0)

    def test_timing(self):
        x=simulate(self.cfg,[42],.24,100,audit=False)
        np.testing.assert_allclose(x['crowd'],np.tile(x['crowd'][:,[0]],(1,5)))
        self.assertEqual(x['sigma'][0,0],.24)
        self.assertGreater(x['fund'][:,-1].std(),0)

    def test_drawdown_includes_initial_peak(self):
        r=np.random.default_rng(42).normal(0,.01,(100,1))
        r[0]=-.5
        zz=np.exp(np.cumsum(r))
        self.assertAlmostEqual(facts(r,-.05)['mdd'][0],100*(1-zz.min()))

    def test_filter(self):
        r,ann,_=reference()
        a,b=fit_garch(r.loc[:'2011'].to_numpy())
        self.assertTrue(0<a+b<1)
        x=simulate(self.cfg,[42],ann,100,garch=(a,b))
        np.testing.assert_allclose(x['sigma'][1:]**2,
            (1-a-b)*ann**2+b*x['sigma'][:-1]**2+a*YEAR*np.diff(x['log_price'],axis=0)[:-1]**2)


if __name__=='__main__':
    unittest.main()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
