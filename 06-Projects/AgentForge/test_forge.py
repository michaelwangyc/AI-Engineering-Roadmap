import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from forge import (Forge, Session, VERSION, assist, image_label, pack, retrieve,
                   route, rpc, validate)

WRITE = dict(skill="ticket", scopes=("read", "write"))


class TestForge(unittest.TestCase):
    def setUp(self):
        self.a = Forge()
        self.addCleanup(self.a.db.close)

    def test_rank(self):
        self.assertEqual(retrieve("cache metrics", "blue"), ["d4","d1"])
        self.assertEqual(retrieve("cache", "red"), ["d3"])

    def test_alias(self):
        self.assertEqual(retrieve("flush", "blue", False), [])
        self.assertEqual(retrieve("flush", "blue"), ["d1"])

    def test_pack(self):
        self.assertEqual(pack(["d1","d2"], 9), ["d1"])
        self.assertEqual(pack(["d1"], 4), [])

    def test_pixels(self):
        self.assertEqual(image_label([128]*4), "alert")
        self.assertEqual(image_label([127]*4), "normal")
        with self.assertRaises(ValueError):
            image_label([True]*4)
        self.assertEqual(self.a.run("", pixels=[200]*4)["citation"], "d2")

    def test_schema(self):
        for args in ({}, {"doc":1}, {"doc":"d1","role":"admin"}, None):
            with self.assertRaises(ValueError):
                validate(args, "blue")
        with self.assertRaises(PermissionError):
            validate({"doc":"d3"}, "blue")

    def test_stdio(self):
        msgs = [rpc(1,"tools/list"), rpc(2,"initialize", protocolVersion=VERSION,
                capabilities={},clientInfo={"name":"test","version":"1"}),
                rpc(None,"notifications/initialized"), rpc(3,"tools/list"),
                rpc(4,"tools/call",name="lookup",arguments={"doc":"d2"}),
                rpc(5,"tools/call",name="lookup",arguments={"doc":"d3"})]
        out = subprocess.check_output([sys.executable,"-B","server.py"], text=True,
                                      input="".join(json.dumps(m)+"\n" for m in msgs), timeout=5)
        rows = list(map(json.loads,out.splitlines()))
        self.assertEqual([r["id"] for r in rows],[1,2,3,4,5])
        self.assertIn("error", rows[0])
        self.assertEqual(rows[2]["result"]["tools"][0]["name"], "lookup")
        self.assertEqual(rows[3]["result"]["content"][0]["text"], "disk alert rotate logs")
        self.assertIn("error",rows[4])

    def test_handshake(self):
        s = Session("blue")
        self.assertIn("error",s.handle(rpc(1,"initialize",protocolVersion="old")))
        self.assertEqual(s.state,"new")

    def test_route(self):
        self.assertEqual(route(.85,1),"fast")
        self.assertEqual(route(.6,3),"abstain")
        self.assertEqual(assist(self.a,"flush",.6,4)["trace"],["review","search","answer","verified"])
        self.assertEqual(assist(self.a,"flush",.9,4)["status"],"abstain")

    def test_cancel(self):
        flags = iter([False,True])
        self.assertEqual(self.a.run("disk",cancel=lambda:next(flags),**WRITE)["status"],"cancelled")
        self.assertEqual(self.count(),0)

    def count(self):
        return self.a.db.execute("SELECT count(*) FROM tickets").fetchone()[0]

    def test_memory(self):
        self.a.run("disk",now=7)
        self.assertEqual(self.a.run("again",now=66)["citation"],"d2")
        for tenant,user in [("red","u"),("blue","v")]:
            self.assertIsNone(self.a.recall(tenant,user,10))
        self.assertIsNone(self.a.recall("blue","u",126))

    def test_skill(self):
        for options in [dict(skill="delete"),dict(skill="ticket"),dict(skill="ticket",scopes=["write"])]:
            self.assertEqual(self.a.run("disk",**options)["status"],"denied")
        self.assertEqual(self.count(),0)

    def test_security(self):
        for doc in ["d3","d4"]:
            self.assertEqual(self.a.run("disk",proposal={"doc":doc},**WRITE)["status"],"denied")
        self.assertEqual(self.count(),0)
        self.assertEqual(self.a.run("disk",proposal={"doc":"d2"})["status"],"ok")

    def test_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"db"
            a = Forge(path)
            self.assertEqual(a.run("disk",steps=1,fault="after",**WRITE)["status"],"unknown")
            a.db.close()
            b = Forge(path)
            self.addCleanup(b.db.close)
            self.assertEqual(b.run("disk",**WRITE)["status"],"ok")
            self.assertEqual(b.run("cache",**WRITE)["status"],"conflict")
            self.assertEqual(b.db.execute("SELECT count(*) FROM tickets").fetchone()[0],1)

    def test_budget(self):
        self.assertEqual(self.a.run("disk",steps=0)["status"],"exhausted")
        self.assertEqual(self.a.run("disk",fault="down",**WRITE)["trace"].count("timeout"),2)
        self.assertEqual(self.count(),0)

    def test_recovery(self):
        for fault in ["before","after"]:
            self.assertEqual(self.a.run("disk",fault=fault,request=fault,**WRITE)["status"],"ok")
        self.assertEqual(self.count(),2)

    def test_negotiation(self):
        from forge import connect
        from unittest.mock import Mock
        for version, caps in [("old",{"tools":{}}),(VERSION,{})]:
            server = Mock()
            server.handle.return_value = dict(id=1,result=dict(protocolVersion=version,capabilities=caps))
            self.assertFalse(connect(server))
            self.assertEqual(server.handle.call_count,1)

    def test_evaluation(self):
        from experiment import CASES, sign_p
        for query,gold in CASES:
            self.assertEqual(self.a.run(query).get("citation"),gold)
        self.assertEqual(sign_p(3,0),.25)

    def test_policies(self):
        from comparison import execute
        from experiment import CASES
        for mode,expected in [("fast",5),("review",8),("adaptive",8)]:
            rows = [execute(self.a,q,mode)[0].get("citation")==g for q,g in CASES]
            self.assertEqual(sum(rows),expected)

    def test_matrix(self):
        from comparison import probes
        probes()
