"""Orchestrator workers must ask for approval exactly like the main agent.

Offline: a fake SDK client plays the model and the CLI permission check, and a
fake WhatsApp records prompts.  The tests go through agent.handle_message(), so
they use the options and callback really installed on each worker session.
"""
import asyncio
import re
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from claude_agent_sdk import AssistantMessage, PermissionResultAllow, ResultMessage, TextBlock

# Importing this module also installs its offline memory.* stubs.
from test_agent_approval_runtime import _FakeMolly, _FakeWA

import agent
import config
import workers
from approval import ApprovalManager, RequestApprovalState
from orchestrator import Subtask, TriageResult

CHAT = "123@s.whatsapp.net"
MESSAGES = "mcp__apple-mcp__messages"
NOTES = "mcp__apple-mcp__notes"
SEND_BOB = {"operation": "send", "phoneNumber": "+15550100", "message": "hi bob"}
SEND_ALICE = {"operation": "send", "phoneNumber": "+15550101", "message": "hi alice"}


class _FakeSDKClient:
    """Plays a scripted turn; checks permissions in the order the real CLI does.

    Like the real SDK, tool callbacks run in a task of their own that only
    disconnect() cancels.
    """

    scripts: dict = {}
    executed: list = []
    sessions: list = []

    def __init__(self, options):
        self.options = options
        self.tasks: list[asyncio.Task] = []
        self.sessions.append(self)

    async def connect(self):
        return None

    async def query(self, prompt, session_id="default"):
        script = next(fn for marker, fn in self.scripts.items() if marker in prompt)
        self.turn = self.spawn(script(self))

    def spawn(self, coro):
        self.tasks.append(asyncio.create_task(coro))
        return self.tasks[-1]

    async def use_tool(self, name, tool_input):
        allowed = (
            self.options.permission_mode == "bypassPermissions"
            or name in self.options.allowed_tools
        )
        if not allowed:
            result = await self.options.can_use_tool(name, tool_input, None)
            allowed = isinstance(result, PermissionResultAllow)
        if allowed:
            self.executed.append((name, tool_input))
        return allowed

    async def receive_response(self):
        await asyncio.wait({self.turn})
        yield AssistantMessage(content=[TextBlock(text=self.turn.result())], model="fake")
        yield ResultMessage(
            subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
            num_turns=1, session_id="fake-session",
        )

    async def disconnect(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


def _uses(*calls, text="done"):
    async def script(client):
        for name, tool_input in calls:
            await client.use_tool(name, tool_input)
        return text

    return script


class WorkerApprovalTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = ApprovalManager()
        self.molly = _FakeMolly()
        self.state = RequestApprovalState()
        _FakeSDKClient.scripts = {}
        _FakeSDKClient.executed = self.executed = []
        _FakeSDKClient.sessions = self.sessions = []
        for registry in (agent._CHAT_RUNTIMES, workers._circuit_states, workers._worker_semaphores):
            registry.clear()

        for target, value in {
            "agent.ClaudeSDKClient": _FakeSDKClient,
            "workers.ClaudeSDKClient": _FakeSDKClient,
            "agent._load_mcp_servers": lambda: {},
            "workers._load_mcp_servers_for_profile": lambda _profile: {},
            "agent.load_identity_stack": lambda: "identity",
            "agent.retrieve_context": AsyncMock(return_value=""),
            "agent.match_skills": lambda _message: [],
            "agent.get_skill_context": lambda _skills: "",
            "agent.process_conversation": AsyncMock(),
            "agent.RequestApprovalState": lambda: self.state,
            "memory.retriever.get_vectorstore": MagicMock(),
            "foundry_adapter.write_observation": MagicMock(),
            "config.ORCHESTRATOR_ENABLED": True,
        }.items():
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def turn(self, scripts, chat=CHAT, **overrides):
        """Start one turn: a parallel worker per script; "MAIN" is the main agent."""
        _FakeSDKClient.scripts = scripts
        triage = TriageResult(
            classification="complex",
            confidence=1.0,
            subtasks=[Subtask(id=m, description=m, profile="general") for m in scripts if m != "MAIN"],
        )
        patcher = patch("orchestrator.classify_message", AsyncMock(return_value=triage))
        patcher.start()
        self.addCleanup(patcher.stop)
        kwargs = {"approval_manager": self.manager, "molly_instance": self.molly, **overrides}
        return asyncio.create_task(agent.handle_message("MAIN", chat, source="whatsapp", **kwargs))

    async def prompt_id(self, needle, nth=0):
        """Wait for the nth prompt containing needle and return its request id."""
        async with asyncio.timeout(2):
            while True:
                found = [text for _jid, text in self.molly.wa.sent if needle in text]
                if len(found) > nth:
                    return re.search(r"Request ID: ([a-f0-9]{8})", found[nth]).group(1)
                await asyncio.sleep(0.005)

    def worker(self, marker):
        return asyncio.create_task(workers._execute_worker(
            Subtask(id=marker, description=marker, profile="general"),
            approval_manager=self.manager, molly=self.molly, chat_jid=CHAT,
            request_state=self.state,
        ))

    def reply(self, text, chat=CHAT):
        self.assertTrue(self.manager.try_resolve(text, chat))

    def assert_nothing_pending(self):
        self.assertEqual(self.manager.get_all_pending(), [])
        self.assertEqual(self.manager._pending_by_request_chat, {})
        self.assertEqual(self.manager._pending_by_response_chat, {})
        self.assertEqual(self.state.inflight_tool_approvals, {})

    async def test_auto_runs_without_prompt_and_session_does_not_bypass(self):
        read = (MESSAGES, {"operation": "read", "phoneNumber": "+15550100"})
        calendar = ("mcp__google-calendar__calendar_list", {})
        await self.turn({"W1": _uses(read, calendar)})

        self.assertEqual(self.executed, [read, calendar])
        self.assertEqual(self.molly.wa.sent, [])
        options = self.sessions[0].options
        self.assertIsNone(options.permission_mode)
        self.assertEqual(options.allowed_tools, workers._get_allowed_tools("general"))

    async def test_approved_action_runs_after_the_main_agents_prompt(self):
        async def ask(orchestrator):
            self.molly.wa.sent.clear()
            agent._CHAT_RUNTIMES.clear()
            script = _uses((MESSAGES, SEND_BOB))
            with patch("config.ORCHESTRATOR_ENABLED", orchestrator):
                task = self.turn({"MAIN": script} if not orchestrator else {"W1": script})
                request_id = await self.prompt_id("hi bob")
                self.assertEqual(self.executed, [])
                self.reply("YES")
                await task
            self.assertEqual(self.executed, [(MESSAGES, SEND_BOB)])
            self.executed.clear()
            return [(jid, text.replace(request_id, "ID")) for jid, text in self.molly.wa.sent]

        main_prompts = await ask(orchestrator=False)
        self.assertEqual(await ask(orchestrator=True), main_prompts)
        self.assertEqual(main_prompts[0][0], CHAT)

    async def test_non_whatsapp_origin_asks_owner(self):
        task = self.turn({"W1": _uses((MESSAGES, SEND_BOB))}, chat="web:8d94e06e")
        await self.prompt_id("hi bob")
        self.reply("YES", chat=self.molly.wa.sent[0][0])
        await task
        self.assertEqual(self.executed, [(MESSAGES, SEND_BOB)])

    async def test_denied_action_does_not_run(self):
        task = self.turn({"W1": _uses((MESSAGES, SEND_BOB))})
        await self.prompt_id("hi bob")
        self.reply("NO")
        await task
        self.assertEqual(self.executed, [])
        self.assert_nothing_pending()

    async def test_timed_out_approval_does_not_run(self):
        with patch("config.APPROVAL_TIMEOUT", 0.05):
            await self.turn({"W1": _uses((MESSAGES, SEND_BOB))})
        self.assertEqual(len(self.molly.wa.sent), 1)
        self.assertEqual(self.executed, [])
        self.assert_nothing_pending()

    async def test_blocked_is_denied_without_prompt(self):
        await self.turn({"W1": _uses(("mcp__gmail__gmail_delete", {"message_id": "1"}))})
        self.assertEqual(self.executed, [])
        self.assertEqual(self.molly.wa.sent, [])

    async def test_no_usable_destination_denies(self):
        no_transport = _FakeMolly()
        no_transport.wa = None
        for overrides in (
            {"molly_instance": _FakeMolly(wa=_FakeWA(always_fail=True))},
            {"molly_instance": no_transport},
            {"approval_manager": None},
            {"molly_instance": None},
        ):
            with self.subTest(overrides):
                await self.turn({"W1": _uses((MESSAGES, SEND_BOB))}, **overrides)
                self.assertEqual(self.executed, [])
                self.assert_nothing_pending()

    async def test_concurrent_workers_each_resolved_by_own_reply(self):
        task = self.turn({
            "W1": _uses((MESSAGES, SEND_BOB)),
            "W2": _uses((MESSAGES, SEND_ALICE)),
        })
        bob, alice = await self.prompt_id("hi bob"), await self.prompt_id("hi alice")

        self.reply(f"YES id:{alice}")
        await asyncio.sleep(0.02)
        self.assertEqual(self.executed, [(MESSAGES, SEND_ALICE)])

        self.reply(f"YES id:{bob}")
        await task
        self.assertEqual(self.executed, [(MESSAGES, SEND_ALICE), (MESSAGES, SEND_BOB)])

    async def test_all_covers_the_turn_but_not_an_action_answered_no(self):
        reworded = {**SEND_ALICE, "message": "hello alice"}
        note = (NOTES, {"operation": "create", "title": "t"})

        async def main_agent(client):
            self.state.reset_for_retry()  # as after a transport error
            return await _uses(note, (MESSAGES, reworded))(client)

        # Empty worker output sends the turn to the serial main agent.
        task = self.turn({
            "W1": _uses((MESSAGES, SEND_BOB), text=""),
            "W2": _uses((MESSAGES, SEND_ALICE), text=""),
            "MAIN": main_agent,
        })
        bob, alice = await self.prompt_id("hi bob"), await self.prompt_id("hi alice")
        self.reply(f"NO id:{alice}")
        await asyncio.sleep(0.02)
        self.reply(f"ALL id:{bob}")

        await self.prompt_id("hello alice")  # asked again, not covered by ALL
        self.assertEqual(self.executed, [(MESSAGES, SEND_BOB), note])
        self.reply("NO")
        await task
        self.assertEqual(self.executed, [(MESSAGES, SEND_BOB), note])
        self.assertEqual(len(self.molly.wa.sent), 3)

    async def test_wait_longer_than_worker_deadline_then_runs(self):
        with patch("config.WORKER_TIMEOUT_DEFAULT", 0.1):
            task = self.turn({"W1": _uses((MESSAGES, SEND_BOB), text="sent")})
            await self.prompt_id("hi bob")
            await asyncio.sleep(0.3)
            self.reply("YES")
            response, _session = await task
        self.assertEqual(self.executed, [(MESSAGES, SEND_BOB)])
        self.assertEqual(response, "sent")

    async def test_execution_time_around_the_wait_still_counts(self):
        async def slow(client):
            await asyncio.sleep(0.12)
            await client.use_tool(MESSAGES, SEND_BOB)
            await asyncio.sleep(0.12)
            return "too late"

        with patch("config.WORKER_TIMEOUT_DEFAULT", 0.2):
            task = self.turn({"W1": slow, "MAIN": _uses(text="fallback")})
            await self.prompt_id("hi bob")
            self.reply("YES")
            response, _session = await task
        self.assertEqual(response, "fallback")

    async def test_processing_without_a_reply_wait_counts_against_the_deadline(self):
        def slow_log(*_args, **_kwargs):
            time.sleep(0.16)

        cases = {
            "AUTO": (MESSAGES, {"operation": "read"}),
            "BLOCKED": ("mcp__gmail__gmail_delete", {"message_id": "1"}),
            "CONFIRM, no destination": (MESSAGES, SEND_BOB),
        }
        self.molly.wa = None
        for label, call in cases.items():
            with self.subTest(label), patch("agent._log_tool", slow_log), \
                    patch("config.WORKER_TIMEOUT_DEFAULT", 0.1):
                workers._circuit_states.clear()
                _FakeSDKClient.scripts = {"W1": _uses(call)}
                result = await self.worker("W1")
                self.assertFalse(result.success)
                self.assertIn("Timed out", result.error)
                self.assertEqual(self.executed, [])

    async def test_deadline_spent_on_sending_the_prompt_fires_without_a_reply(self):
        send = self.molly.wa.send_message

        def slow_send(jid, text):
            time.sleep(0.16)
            return send(jid, text)

        _FakeSDKClient.scripts = {"W1": _uses((MESSAGES, SEND_BOB))}
        with patch.object(self.molly.wa, "send_message", slow_send), \
                patch("config.WORKER_TIMEOUT_DEFAULT", 0.1), patch("config.APPROVAL_TIMEOUT", 2):
            result = await asyncio.wait_for(self.worker("W1"), timeout=1)
        self.assertIn("Timed out", result.error)
        self.assertEqual(self.executed, [])
        self.assert_nothing_pending()

    async def test_approval_reaching_an_expired_worker_never_allows(self):
        send, log_tool = self.molly.wa.send_message, agent._log_tool
        loop = asyncio.get_running_loop()

        def reply_during_slow_send(jid, text):
            time.sleep(0.1)
            self.reply("YES")
            return send(jid, text)

        def reply_queued_by_slow_send(jid, text):
            time.sleep(0.1)
            loop.call_soon(self.reply, "YES")
            return send(jid, text)

        def reply_in_time(jid, text):
            loop.call_soon(self.reply, "YES")
            return send(jid, text)

        def slow_log(*args, **kwargs):
            time.sleep(0.1)
            return log_tool(*args, **kwargs)

        for label, send_message, log in (
            ("reply during slow send", reply_during_slow_send, log_tool),
            ("reply queued by slow send", reply_queued_by_slow_send, log_tool),
            ("expired after a timely reply", reply_in_time, slow_log),
        ):
            with self.subTest(label), patch.object(self.molly.wa, "send_message", send_message), \
                    patch("agent._log_tool", log), patch("config.WORKER_TIMEOUT_DEFAULT", 0.05):
                self.executed.clear()
                self.state.worker_denied_tools.clear()
                _FakeSDKClient.scripts = {"W1": _uses((MESSAGES, SEND_BOB))}
                result = await self.worker("W1")
                self.assertIn("Timed out", result.error)
                self.assertEqual(self.executed, [])
                self.assertEqual(self.state.worker_denied_tools, {MESSAGES})
                self.assert_nothing_pending()

    async def test_raising_transport_denies_and_leaves_sibling_prompt_valid(self):
        send = self.molly.wa.send_message

        def offline_for_bob(jid, text):
            if "hi bob" in text:
                raise OSError("offline")
            return send(jid, text)

        _FakeSDKClient.scripts = {
            "W1": _uses((MESSAGES, SEND_BOB)),
            "W2": _uses((MESSAGES, SEND_ALICE)),
        }
        with patch.object(self.molly.wa, "send_message", offline_for_bob):
            sibling = self.worker("W2")
            alice = await self.prompt_id("hi alice")
            denied = await self.worker("W1")

        self.assertTrue(denied.success, denied.error)  # a denial, not an error
        self.assertEqual(self.executed, [])
        self.assertEqual([p.request_id for p in self.manager.get_all_pending()], [alice])
        self.assertEqual(self.manager._pending_by_request_chat, self.manager._pending_by_response_chat)
        self.assertEqual([len(ids) for ids in self.manager._pending_by_request_chat.values()], [1])
        self.assertEqual(list(self.state.inflight_tool_approvals), [alice])

        self.reply("YES")  # unambiguous: no stale prompt
        self.assertTrue((await sibling).success)
        self.assertEqual(self.executed, [(MESSAGES, SEND_ALICE)])
        self.assert_nothing_pending()

    async def test_cancelled_worker_cleans_only_its_own_prompt(self):
        _FakeSDKClient.scripts = {
            "W1": _uses((MESSAGES, SEND_BOB)),
            "W2": _uses((MESSAGES, SEND_ALICE)),
        }
        first, second = (
            asyncio.create_task(workers._execute_worker(
                Subtask(id=marker, description=marker, profile="general"),
                approval_manager=self.manager, molly=self.molly, chat_jid=CHAT,
                request_state=self.state,
            ))
            for marker in ("W1", "W2")
        )
        await self.prompt_id("hi bob")
        alice = await self.prompt_id("hi alice")

        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        self.assertEqual([p.request_id for p in self.manager.get_all_pending()], [alice])
        self.assertEqual([len(ids) for ids in self.manager._pending_by_request_chat.values()], [1])
        self.assertEqual([len(ids) for ids in self.manager._pending_by_response_chat.values()], [1])
        self.assertEqual(list(self.state.inflight_tool_approvals), [alice])

        self.reply("YES")  # unambiguous again
        self.assertTrue((await second).success)
        self.assertEqual(self.executed, [(MESSAGES, SEND_ALICE)])
        self.assert_nothing_pending()

    async def test_failed_worker_cleans_up_its_prompt(self):
        async def crash(client):
            client.spawn(client.use_tool(MESSAGES, SEND_BOB))
            await self.prompt_id("hi bob")
            raise RuntimeError("transport died")

        await self.turn({"W1": crash, "MAIN": _uses()})
        self.assertEqual(self.executed, [])
        self.assert_nothing_pending()

    def test_allowed_tools_never_preapprove_operation_dependent_tools(self):
        for profile in workers.WORKER_PROFILES:
            allowed = set(workers._get_allowed_tools(profile))
            for tool in ("messages", "mail", "notes", "reminders", "calendar", "maps"):
                self.assertFalse(allowed & {tool, f"mcp__apple-mcp__{tool}"})
        self.assertIn("calendar_list", workers._get_allowed_tools("calendar"))

    async def test_flag_off_keeps_serial_path_and_all_scope(self):
        with patch("config.ORCHESTRATOR_ENABLED", False), \
                patch("workers.run_workers", new=AsyncMock()) as run_workers:
            task = self.turn({"MAIN": _uses((MESSAGES, SEND_BOB), (NOTES, {"operation": "create"}),
                                            (MESSAGES, SEND_ALICE))})
            await self.prompt_id("hi bob")
            self.reply("NO")
            await self.prompt_id("notes requested")
            self.reply("ALL")
            await task
        run_workers.assert_not_awaited()
        self.assertEqual(len(self.molly.wa.sent), 2)
        self.assertEqual(self.executed, [(NOTES, {"operation": "create"}), (MESSAGES, SEND_ALICE)])


if __name__ == "__main__":
    unittest.main()
