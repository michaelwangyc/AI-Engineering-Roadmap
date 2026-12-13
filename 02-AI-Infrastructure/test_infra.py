import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from labs import Engine,TinyLM,greedy,tiled,softmax,rmsnorm,sectors,traffic,tensor_parallel,compile_lab


class InfraTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)

    def test_irregular_tiles(self):
        rng=np.random.default_rng(5)
        for m,k,n in [(1,1,1),(3,17,19),(33,31,1)]:
            a=rng.normal(size=(m,k));b=rng.normal(size=(k,n))
            np.testing.assert_allclose(tiled(a,b),a@b,atol=1e-12)

    def test_reductions(self):
        x=np.array([[1000.,1000.,999.],[0.,0.,0.]])
        np.testing.assert_allclose(softmax(x),torch.tensor(x).softmax(-1).numpy())
        np.testing.assert_allclose(rmsnorm(x,np.ones(3)),torch.nn.functional.rms_norm(torch.tensor(x),(3,),eps=1e-5).numpy())

    def test_sectors_ring(self):
        self.assertEqual((sectors(4),sectors(128),traffic(64,4)),(4,32,96))

    def test_column_shards(self):
        x=torch.randn(4,5);w=torch.randn(5,7)
        torch.testing.assert_close(tensor_parallel(x,w),x@w)

    def test_graph(self):
        self.assertEqual(compile_lab().shape,(5,3))

    def test_scheduler(self):
        model=TinyLM().eval()
        engine=Engine(model,pages=6,page_size=2,max_batch=3,chunk=2)
        requests=[([1,2,3],4),([4,3,2],4),([2],3),([1,2,3],4)]
        for _ in range(2):
            rows=engine.generate(requests)
            self.assertEqual([s.generated for s in rows],[greedy(model,*r) for r in requests])
            self.assertEqual(sorted(engine.pool.free),list(range(6)))

    def test_eos_and_validation(self):
        model=TinyLM().eval()
        engine=Engine(model,pages=2,page_size=2)
        eos=greedy(model,[3],1)[0]
        self.assertEqual(engine.generate([([3],3)],eos)[0].generated,[eos])
        for req in [([],1),([16],1),([1],0),([1],5)]:
            with self.assertRaises(ValueError):
                engine.generate([req])

    def test_checkpoint_and_cached_logits(self):
        model=TinyLM(width=16,layers=1).eval()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"tiny.pt"
            torch.save({"architecture":{"width":16,"layers":1},"weights":model.state_dict()},path)
            engine=Engine.from_checkpoint(path,pages=6,page_size=2,chunk=2)
            for state,request in zip(engine.generate([([1,4,3],3),([2,4],4)]),
                                     [([1,4,3],3),([2,4],4)]):
                self.assertEqual(state.generated,greedy(model,*request))

    def test_page_roundtrip(self):
        from engine import Sequence
        engine=Engine(TinyLM(),pages=6,page_size=2)
        ids=torch.tensor([[1,3,5],[6,2,4]])
        with torch.inference_mode():
            _,kv=engine.model(ids)
            batch=[]
            for row in range(2):
                seq=Sequence(tuple(ids[row].tolist()),1,engine.pool.reserve(3),length=3)
                engine.pool.store(seq.pages,0,kv,row)
                batch.append(seq)
            fetched=engine.pool.gather(batch)
            for pair,original in zip(fetched,kv):
                for tensor,expected in zip(pair,original):
                    torch.testing.assert_close(tensor,expected)
            extension=torch.tensor([[2,3],[8,9]])
            chunk,_=engine.model(extension,fetched)
            full,_=engine.model(torch.cat((ids,extension),1))
            torch.testing.assert_close(chunk,full[:,-2:],atol=1e-5,rtol=1e-5)

    def test_failure_releases_pages(self):
        engine=Engine(TinyLM(),pages=4)
        with patch.object(engine.model,"forward",side_effect=RuntimeError("injected")):
            with self.assertRaises(RuntimeError):
                engine.generate([([1],2),([2],2)])
        self.assertEqual(sorted(engine.pool.free),list(range(4)))


if __name__=="__main__":
    unittest.main()
