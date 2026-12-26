"""Use real Python clients, LangGraph and ToolNode. Both HTTP peers are in-process."""
import io
import json
import socket
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from cosens.rsi import CloudRSIClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import tracing_context

from real_sdk import attach, build_chat_graph, main, preview
from scenarios import live_data, resolve_author


class Checks(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError("network")))
        self.calls = []
        self.jobs = []
        self.test_status = "passed"
        self.sdk = CloudRSIClient(region="CN", api_key="dummy-rsi",
                                   transport=httpx.MockTransport(self.cosens))
        self.addCleanup(self.sdk.close)
        client = httpx.Client(transport=httpx.MockTransport(self.chat))
        self.addCleanup(client.close)
        self.model = ChatOpenAI(model="test-chat", api_key="dummy-model", max_retries=0,
                                base_url="https://mock.invalid/v1", http_client=client,
                                use_responses_api=False)

    def cosens(self, req):
        self.assertEqual(req.headers["authorization"], "Bearer dummy-rsi")
        if req.method == "POST" and req.url.path.endswith("/executions"):
            self.jobs.append(json.loads(req.content))
            return httpx.Response(200, json={"id":"job", "status":"queued"})
        self.assertEqual(req.method, "GET")
        if req.url.path.endswith("/executions/job"):
            return httpx.Response(200, json={"id":"job","status":"completed",
                "recipe_id":"live", "recipe_version_id":"tested",
                "result":{"published":True, "test_status":self.test_status, "provisional":False}})
        if req.url.path.endswith("/recipes/live"):
            self.assertEqual(req.url.params["version"], "tested")
            return httpx.Response(200, json={"id":"live","active_version_id":"newer",
                "selected_version":{"id":"tested","content":{"name":"方法","description":"直播",
                    "instructions":"只有昵称时先查询作者 ID"}}})
        if req.url.path.endswith("/recipes"):
            return httpx.Response(200, json=[{"recipe_id":"live","active_version_id":"tested"}])
        self.fail("Unknown SDK request")

    def chat(self, req):
        self.assertEqual(req.headers["authorization"],"Bearer dummy-model")
        self.assertTrue(req.url.path.endswith("/chat/completions"))
        body = json.loads(req.content)
        self.assertTrue(body["tools"])
        self.calls.append(body["messages"])
        i = len(self.calls)
        msg = {"role":"assistant","content":"观看人数 42"}
        if i < 3:
            name, args = (("resolve_author", {"name":"小林"}) if i == 1
                          else ("live_data",{"author_id":"A17"}))
            msg.update(content=None, tool_calls=[{"id":f"c{i}","type":"function",
                       "function":{"name":name,"arguments":json.dumps(args)}}])
        return httpx.Response(200,json={"id":"response","object":"chat.completion",
            "created":1,"model":"test-chat","choices":[{"index":0, "message":msg,
            "finish_reason":"tool_calls" if i < 3 else "stop"}]})

    def test_verified_preview(self):
        result = preview(self.sdk, self.model, "查小林的直播观看人数",execution_id="job")
        self.assertEqual(result["recipe_version"],"tested")
        self.assertTrue(result["injected"])
        self.assertEqual(result["tools"], ["resolve_author","live_data"])
        self.assertEqual(result["answer"],"观看人数 42")
        self.assertIn("只有昵称时先查询作者 ID",self.calls[0][1]["content"])
        self.assertIn("A17",self.calls[1][-1]["content"])
        self.assertEqual(self.calls[2][-1]["content"],"观看人数 42")
        self.assertFalse(self.jobs)

    def test_failed_blocked(self):
        self.test_status = "failed"
        with self.assertRaises(ValueError):
            preview(self.sdk,self.model,"test",execution_id="job")
        self.assertFalse(self.calls or self.jobs)

    def test_attach_and_confirm(self):
        builder = build_chat_graph(self.model,[resolve_author, live_data])
        rsi, graph = attach(builder,self.sdk,checkpointer=InMemorySaver())
        turn = rsi.turn(delivery_id="event1")
        question = "查小林的直播观看人数"
        result = graph.invoke({"messages":[("user",question)]},turn.config(
                              {"configurable":{"thread_id":"t"}}))
        self.assertEqual(result["messages"][-1].text,"观看人数 42")
        args = dict(question=question, accepted_answer="观看人数 42",feedback="先解析昵称")
        self.assertEqual(turn.submit(confirmed=False, **args)["status"],"skipped")
        self.assertFalse(self.jobs)
        for _ in range(2):
            self.assertEqual(turn.submit(confirmed=True, **args)["id"],"job")
        self.assertEqual(len(self.jobs),1)
        self.assertIn("resolve_author",self.jobs[0]["context"]["content"])
        self.assertNotIn("dummy-",json.dumps(self.jobs))

    def test_default_and_catalog(self):
        with patch("real_sdk.cloud_client",return_value=self.sdk) as c:
            with redirect_stdout(io.StringIO()) as output:
                main([])
            self.assertFalse(json.loads(output.getvalue())["network_used"])
            c.assert_not_called()
            with redirect_stdout(io.StringIO()) as output:
                main(["catalog"])
            self.assertEqual(json.loads(output.getvalue()),[{"recipe_id":"live","active":"tested"}])
            self.assertFalse(self.calls or self.jobs)


if __name__ == "__main__":
    unittest.main()
