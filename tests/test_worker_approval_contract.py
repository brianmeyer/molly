"""Acceptance-contract tests for issue 10: workers ask like the main agent.

Fully offline.  A fake SDK client records the ClaudeAgentOptions really passed,
applies allow rules before can_use_tool (as the CLI does), and runs each tool
call in its own task that disconnect() cancels.  A fake WhatsApp records sends.
TestRealSdkProtocol repeats the key cases through the real ClaudeSDKClient over
an in-memory transport.  C1-C7 in the test names are the contract lines.
"""
import asyncio
import json
import re
import time
import unittest
from unittest.mock import AsyncMock, patch

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeSDKClient,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    TextBlock,
    Transport,
)

# Importing this module first installs its offline memory.* stubs.
from test_agent_approval_runtime import _FakeMolly, _FakeWA

import agent
import approval
import config
import workers
from approval import ApprovalManager, RequestApprovalState
from orchestrator import Subtask, TriageResult

CHAT = "123@s.whatsapp.net"
OWNER = "999000@s.whatsapp.net"
MESSAGES = "mcp__apple-mcp__messages"
NOTES = "mcp__apple-mcp__notes"
BLOCKED = "mcp__gmail__gmail_delete"


def _send(text):
    return {"operation": "send", "phoneNumber": "+15550100", "message": text}


def _note(title):
    return {"operation": "create", "title": title}


class FakeClient:
    """Stands in for ClaudeSDKClient in both workers and the serial path."""

    def __init__(self, sdk, options):
        self.sdk, self.options = sdk, options
        self.tasks: list[asyncio.Task] = []
        self.prompt = ""

    async def connect(self):
        return None

    async def query(self, prompt, session_id="default"):
        self.prompt = prompt
        marker, script = next(
            (m, s) for m, s in self.sdk.scripts.items() if m in prompt
        )
        self.turn = self.spawn(script(self))

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.append(task)
        return task

    async def use_tool(self, name, tool_input):
        """One tool call, permission-checked in the CLI's order."""
        if self.options.permission_mode == "bypassPermissions" or name in self.options.allowed_tools:
            self.sdk.executed.append((name, tool_input))
            return PermissionResultAllow()
        # Like the SDK: the callback runs apart from the turn; only disconnect cancels it.
        result = await asyncio.shield(
            self.spawn(self.options.can_use_tool(name, tool_input, None))
        )
        if isinstance(result, PermissionResultAllow):
            self.sdk.executed.append((name, tool_input))
        return result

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


class FakeSDK:
    def __init__(self):
        self.scripts: dict = {}
        self.executed: list = []
        self.results: list = []
        self.clients: list[FakeClient] = []

    def client(self, options):
        self.clients.append(FakeClient(self, options))
        return self.clients[-1]


def calls(*tool_calls, text="done"):
    """Script: make the tool calls in order, then answer with *text*."""
    async def script(client):
        for name, tool_input in tool_calls:
            client.sdk.results.append(await client.use_tool(name, tool_input))
        return text

    return script


def _triage(*ids, profile="general"):
    return TriageResult(
        classification="simple" if len(ids) == 1 else "complex",
        confidence=1.0,
        subtasks=[Subtask(id=i, profile=profile, description=f"job-{i}") for i in ids],
    )


class Base(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        workers._circuit_states.clear()
        workers._worker_semaphores.clear()
        agent._CHAT_RUNTIMES.clear()
        self.sdk = FakeSDK()
        self.manager = ApprovalManager()
        self.molly = _FakeMolly(owner_jid=CHAT, wa=_FakeWA())
        self.state = RequestApprovalState()
        self._patch("workers.ClaudeSDKClient", self.sdk.client)
        self._patch("agent.ClaudeSDKClient", self.sdk.client)
        # The real loader disables unimportable servers' tools process-wide.
        self._patch("agent._load_mcp_servers", dict)
        self._patch("config.DISABLED_TOOL_NAMES", set())
        # A wrong wait must fail the test quickly, not hang for ten minutes.
        self._patch("config.APPROVAL_TIMEOUT", 5)

    def _patch(self, target, value):
        patcher = patch(target, value)
        mock = patcher.start()
        self.addCleanup(patcher.stop)
        return mock

    # -- driving -----------------------------------------------------------

    def run_workers(self, *ids, chat=CHAT, profile="general", **overrides):
        kwargs = dict(
            approval_manager=self.manager, molly=self.molly,
            chat_jid=chat, request_state=self.state,
        )
        kwargs.update(overrides)
        return asyncio.create_task(
            workers.run_workers(_triage(*ids, profile=profile), "msg", **kwargs)
        )

    def worker(self, sid, profile="general"):
        return asyncio.create_task(workers._execute_worker(
            Subtask(id=sid, profile=profile, description=f"job-{sid}"),
            approval_manager=self.manager, molly=self.molly,
            chat_jid=CHAT, request_state=self.state,
        ))

    # -- observing ---------------------------------------------------------

    async def until(self, predicate, what, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail(f"timed out waiting for {what}; sent={self.molly.wa.sent}")
            await asyncio.sleep(0.005)

    async def prompts(self, count):
        await self.until(lambda: len(self.molly.wa.sent) >= count, f"{count} prompt(s)")
        await asyncio.sleep(0.02)
        self.assertEqual(len(self.molly.wa.sent), count, self.molly.wa.sent)
        return [text for _, text in self.molly.wa.sent]

    def id_for(self, needle):
        text = next(t for _, t in reversed(self.molly.wa.sent) if needle in t)
        return re.search(r"Request ID: ([a-f0-9]{8})", text).group(1)

    def reply(self, text, chat=CHAT):
        self.assertTrue(self.manager.try_resolve(text, chat), f"reply not consumed: {text!r}")

    def assert_nothing_pending(self, *states):
        self.assertEqual(self.manager._pending, {})
        self.assertEqual(self.manager._pending_by_request_chat, {})
        self.assertEqual(self.manager._pending_by_response_chat, {})
        for state in states or (self.state,):
            self.assertEqual(state.inflight_tool_approvals, {})


class TestSessionOptions(Base):
    async def test_c1_c2_every_profile_session_is_gated(self):
        real = agent.make_tool_checker
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        self._patch("agent.make_tool_checker", spy)
        profiles = [*workers.WORKER_PROFILES, "no-such-profile"]
        self.sdk.scripts = {"job-": calls()}
        for index, profile in enumerate(profiles):
            await self.run_workers(f"p{index}", profile=profile)

        self.assertEqual(len(self.sdk.clients), len(profiles))
        for profile, client in zip(profiles, self.sdk.clients):
            with self.subTest(profile=profile):
                options = client.options
                self.assertIn(options.permission_mode, (None, "default"))
                self.assertTrue(callable(options.can_use_tool))
                self.assertFalse(
                    [a for a in (options.extra_args or {}) if "permission" in a]
                )
        self.assertEqual(len(seen), len(profiles))
        for kwargs in seen:
            self.assertIs(kwargs["approval_manager"], self.manager)
            self.assertIs(kwargs["molly"], self.molly)
            self.assertIs(kwargs["request_state"], self.state)
            self.assertEqual(kwargs["chat_jid"], CHAT)

    async def test_c3_no_allow_rule_covers_an_operation_dependent_or_non_auto_tool(self):
        self.sdk.scripts = {"job-": calls()}
        for index, profile in enumerate(workers.WORKER_PROFILES):
            await self.run_workers(f"p{index}", profile=profile)

        ops = {None, "no-such-op"}
        for table in (approval._APPLE_MCP_READ_OPS, approval._APPLE_MCP_WRITE_OPS):
            for values in table.values():
                ops |= values
        for profile, client in zip(workers.WORKER_PROFILES, self.sdk.clients):
            for rule in client.options.allowed_tools:
                short = agent._normalize_tool_name(rule.split("(")[0])
                for op in ops:
                    with self.subTest(profile=profile, rule=rule, op=op):
                        tool_input = {} if op is None else {"operation": op}
                        if short != "Bash":
                            self.assertEqual(approval.get_action_tier(short, tool_input), "AUTO")
                        self.assertNotIn(
                            short, ("messages", "mail", "notes", "reminders", "calendar", "maps")
                        )

    async def test_c2_handle_message_passes_the_parent_turns_objects(self):
        run = self._patch("workers.run_workers", AsyncMock(return_value="ok"))
        for target, value in _handle_message_patches(_triage("a")):
            self._patch(target, value)

        await agent.handle_message(
            "msg", CHAT, approval_manager=self.manager,
            molly_instance=self.molly, source="whatsapp",
        )

        kwargs = run.await_args.kwargs
        self.assertIs(kwargs["approval_manager"], self.manager)
        self.assertIs(kwargs["molly"], self.molly)
        self.assertEqual(kwargs["chat_jid"], CHAT)
        self.assertIsInstance(kwargs["request_state"], RequestApprovalState)


class TestTiers(Base):
    async def test_c3_auto_runs_and_blocked_is_denied_without_prompts(self):
        self.state.approved_all_confirm = True  # ALL never unlocks BLOCKED
        self.sdk.scripts = {"job-a": calls(
            (MESSAGES, {"operation": "read"}),
            ("mcp__gmail__gmail_send", {"to": "x@example.com"}),
            ("Read", {"file_path": "/dev/null"}),
            (BLOCKED, {"message_id": "1"}),
            ("gmail_delete", {"message_id": "1"}),
        )}
        await self.run_workers("a")

        self.assertEqual(
            [type(r) for r in self.sdk.results],
            [PermissionResultAllow] * 3 + [PermissionResultDeny] * 2,
        )
        self.assertEqual(
            [name for name, _ in self.sdk.executed],
            [MESSAGES, "mcp__gmail__gmail_send", "Read"],
        )
        self.assertEqual(self.molly.wa.sent, [])

    async def test_c3_confirm_prompt_matches_main_agent_and_waits(self):
        for name, tool_input in (
            (MESSAGES, _send("hi")),
            ("messages", _send("hi")),
            ("mcp__someserver__unknown_tool", {"x": 1}),
            ("create_reminder", {"title": "t"}),
        ):
            for chat in (CHAT, "555@g.us", "web:abc"):
                with self.subTest(tool=name, chat=chat):
                    main = agent.make_tool_checker(self.manager, self.molly, chat, RequestApprovalState())
                    main_task = asyncio.create_task(main(name, tool_input, None))
                    await self.until(lambda: self.molly.wa.sent, "main prompt")
                    main_target, main_text = self.molly.wa.sent.pop()
                    self.manager.cancel_pending(chat)
                    await main_task

                    self.sdk.executed.clear()
                    self.sdk.scripts = {"job-a": calls((name, tool_input))}
                    task = self.run_workers("a", chat=chat)
                    await self.prompts(1)
                    self.assertEqual(self.sdk.executed, [], "ran before the reply")
                    target, text = self.molly.wa.sent[0]
                    strip = lambda t: re.sub(r"Request ID: [a-f0-9]{8}", "ID", t)
                    self.assertEqual((target, strip(text)), (main_target, strip(main_text)))
                    self.reply("YES", target)
                    await task
                    self.assertEqual(self.sdk.executed, [(name, tool_input)])
                    self.molly.wa.sent.clear()
                    self.assert_nothing_pending()

    async def test_c3_non_whatsapp_origin_goes_to_owner_whatsapp(self):
        self.molly = _FakeMolly(owner_jid=OWNER)
        self._patch("approval.OWNER_PRIMARY_WHATSAPP_JID", OWNER)
        self.sdk.scripts = {"job-a": calls((MESSAGES, _send("hi")))}
        task = self.run_workers("a", chat="web:abc")
        await self.prompts(1)
        self.assertEqual(self.molly.wa.sent[0][0], OWNER)
        self.reply("YES", OWNER)
        await task
        self.assertEqual(len(self.sdk.executed), 1)

    async def test_c3_no_edit_and_timeout_deny_and_clean_up(self):
        for label, reply, timeout in (
            ("no", "NO", 5), ("no-reason", "no: not now", 5),
            ("edit", "EDIT: say hello instead", 5), ("timeout", None, 0.05),
        ):
            with self.subTest(label), patch("config.APPROVAL_TIMEOUT", timeout):
                self.state = RequestApprovalState()
                self.sdk.results.clear()
                self.molly.wa.sent.clear()
                self.sdk.scripts = {"job-a": calls((MESSAGES, _send("hi")))}
                task = self.run_workers("a")
                await self.prompts(1)
                if reply:
                    self.reply(reply)
                await asyncio.wait_for(task, 5)
                self.assertEqual(self.sdk.executed, [])
                self.assertIsInstance(self.sdk.results[0], PermissionResultDeny)
                if label == "edit":
                    self.assertIn("say hello instead", self.sdk.results[0].message)
                self.assert_nothing_pending()

    async def test_c3_send_failure_or_no_destination_or_no_manager_denies(self):
        self._patch("approval.OWNER_PRIMARY_WHATSAPP_JID", "")
        self._patch("approval.OWNER_APPROVAL_JID_FALLBACKS", ("",))
        self._patch("config.OWNER_IDS", set())
        nowhere = _FakeMolly(owner_jid="")
        failing = _FakeMolly(wa=_FakeWA(always_fail=True))
        no_wa = _FakeMolly()
        no_wa.wa = None
        for label, overrides, chat in (
            ("send fails", {"molly": failing}, CHAT),
            ("no destination", {"molly": nowhere}, "web:abc"),
            ("no whatsapp", {"molly": no_wa}, CHAT),
            ("no manager", {"approval_manager": None}, CHAT),
            ("no molly", {"molly": None}, CHAT),
        ):
            with self.subTest(label):
                self.sdk.results.clear()
                self.sdk.scripts = {"job-a": calls((MESSAGES, _send("hi")))}
                await asyncio.wait_for(self.run_workers("a", chat=chat, **overrides), 2)
                self.assertEqual(self.sdk.executed, [])
                self.assertIsInstance(self.sdk.results[0], PermissionResultDeny)
                self.assert_nothing_pending()
        self.assertEqual(nowhere.wa.sent, [], "non-WhatsApp target must not be sent to")


class TestBudgetAndCleanup(Base):
    BUDGET = 0.5

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._patch("config.WORKER_TIMEOUT_DEFAULT", self.BUDGET)

    async def test_c4_wait_is_not_charged_and_approved_action_runs(self):
        self.sdk.scripts = {"job-a": calls((MESSAGES, _send("1")), (NOTES, _note("2")))}
        task = self.worker("a")
        for count in (1, 2):
            await self.prompts(count)
            await asyncio.sleep(self.BUDGET * 1.6)
            self.reply("YES")
        result = await task
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(self.sdk.executed), 2)

    async def test_c4_budget_still_spans_real_work_on_both_sides_of_a_wait(self):
        async def script(client):
            await asyncio.sleep(self.BUDGET * 0.7)
            await client.use_tool(MESSAGES, _send("hi"))
            await asyncio.sleep(self.BUDGET * 0.7)
            return "too slow"

        self.sdk.scripts = {"job-a": script}
        task = self.worker("a")
        await self.prompts(1)
        await asyncio.sleep(self.BUDGET * 1.2)
        self.reply("YES")
        result = await asyncio.wait_for(task, 3)
        self.assertFalse(result.success)
        self.assertIn("Timed out", result.error)

    async def test_c4_clock_stays_stopped_while_any_parallel_prompt_is_open(self):
        async def script(client):
            await asyncio.gather(
                client.use_tool(MESSAGES, _send("first")),
                client.use_tool(NOTES, _note("second")),
                client.use_tool("Read", {}),
            )
            return "both"

        self.sdk.scripts = {"job-a": script}
        task = self.worker("a")
        await self.prompts(2)
        self.reply(f"YES id:{self.id_for('first')}")
        await asyncio.sleep(self.BUDGET * 1.6)
        self.reply(f"YES id:{self.id_for('second')}")
        result = await task
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(self.sdk.executed), 3)

    async def test_c4_denial_wait_is_not_charged_either(self):
        self.sdk.scripts = {"job-a": calls((MESSAGES, _send("hi")))}
        task = self.worker("a")
        await self.prompts(1)
        await asyncio.sleep(self.BUDGET * 1.6)
        self.reply("NO")
        result = await task
        self.assertTrue(result.success, result.error)

    async def _assert_only_sibling_left(self, sibling_task):
        await self.until(lambda: len(self.manager._pending) == 1, "one pending prompt")
        (survivor,) = self.manager._pending.values()
        self.assertEqual(survivor.request_id, self.id_for("keep"))
        self.assertEqual(self.manager._pending_by_request_chat, {CHAT: {survivor.id}})
        self.assertEqual(self.manager._pending_by_response_chat, {CHAT: {survivor.id}})
        self.assertEqual(list(self.state.inflight_tool_approvals), [survivor.request_id])
        self.assertFalse(survivor.future.done())
        self.reply("YES")
        self.assertTrue((await sibling_task).success)
        self.assertEqual([i["title"] for _, i in self.sdk.executed], ["keep"])
        self.assert_nothing_pending()

    async def test_c4_cancelled_worker_drops_only_its_own_prompt(self):
        self.sdk.scripts = {
            "job-a": calls((MESSAGES, _send("drop"))),
            "job-b": calls((NOTES, _note("keep"))),
        }
        doomed, sibling = self.worker("a"), self.worker("b")
        await self.prompts(2)
        doomed.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await doomed
        await self._assert_only_sibling_left(sibling)

    async def test_c4_failed_worker_drops_only_its_own_prompt(self):
        crash = asyncio.Event()

        async def failing(client):
            client.spawn(client.use_tool(MESSAGES, _send("drop")))
            await crash.wait()
            raise RuntimeError("boom")

        self.sdk.scripts = {"job-a": failing, "job-b": calls((NOTES, _note("keep")))}
        doomed, sibling = self.worker("a"), self.worker("b")
        await self.prompts(2)
        crash.set()
        self.assertFalse((await doomed).success)
        await self._assert_only_sibling_left(sibling)

    async def test_c4_cancelling_the_whole_turn_leaves_nothing_pending(self):
        self.sdk.scripts = {
            "job-a": calls((MESSAGES, _send("a"))),
            "job-b": calls((NOTES, _note("b"))),
        }
        task = self.run_workers("a", "b")
        await self.prompts(2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.until(lambda: not self.manager._pending, "cleanup")
        self.assert_nothing_pending()
        self.assertEqual(self.sdk.executed, [])


class TestConcurrentPrompts(Base):
    async def test_c5_each_reply_resolves_its_own_worker(self):
        ids = ("a", "b", "c")
        self.sdk.scripts = {
            f"job-{i}": calls((MESSAGES, _send(f"body-{i}"))) for i in ids
        }
        task = self.run_workers(*ids)
        await self.prompts(3)
        request_ids = {i: self.id_for(f"body-{i}") for i in ids}
        self.assertEqual(len(set(request_ids.values())), 3)
        for bare in ("YES", "NO", "ALL"):
            self.assertFalse(self.manager.try_resolve(bare, CHAT), bare)
        self.reply(f"YES id:{request_ids['c']}")
        self.reply(f"NO id:{request_ids['a']}")
        self.reply(f"YES id:{request_ids['b']}")
        await task
        self.assertEqual(
            sorted(i["message"] for _, i in self.sdk.executed), ["body-b", "body-c"]
        )
        self.assert_nothing_pending()

    async def test_c5_all_covers_the_parent_turn_only(self):
        gate = asyncio.Event()

        async def later(client):
            await gate.wait()
            await client.use_tool(NOTES, _note("later"))
            return "later"

        self.sdk.scripts = {"job-a": calls((MESSAGES, _send("first"))), "job-b": later}
        task = self.run_workers("a", "b")
        await self.prompts(1)
        self.reply("ALL")
        await self.until(lambda: self.sdk.executed, "first action")
        gate.set()
        await task
        self.assertEqual(len(self.sdk.executed), 2)
        self.assertEqual(len(self.molly.wa.sent), 1)

        self.state = RequestApprovalState()  # next turn
        self.sdk.scripts = {"job-a": calls((NOTES, _note("next turn")))}
        task = self.run_workers("a")
        await self.prompts(2)
        self.reply("NO")
        await task
        self.assertEqual(len(self.sdk.executed), 2)

    async def test_c7_all_on_one_prompt_never_authorizes_a_no_on_another(self):
        """Same tool and input; both reply orders; the denied worker retries."""
        for order in ("no-first", "all-first"):
            with self.subTest(order=order):
                self.state = RequestApprovalState()
                self.molly.wa.sent.clear()
                self.sdk.executed.clear()
                self.sdk.scripts = {
                    "job-a": calls((MESSAGES, _send("aaa"))),
                    "job-b": calls((MESSAGES, _send("bbb")), (MESSAGES, _send("retry"))),
                }
                task = self.run_workers("a", "b")
                await self.prompts(2)
                no = f"NO id:{self.id_for('bbb')}"
                yes_all = f"ALL id:{self.id_for('aaa')}"
                for text in ((no, yes_all) if order == "no-first" else (yes_all, no)):
                    self.reply(text)
                await self.prompts(3)  # the retry asks again despite ALL
                self.reply("NO")
                await task
                self.assertEqual([i["message"] for _, i in self.sdk.executed], ["aaa"])


def _handle_message_patches(triage, flag=True):
    """Everything handle_message needs to run offline."""
    return [
        ("agent.load_identity_stack", lambda: "identity"),
        ("agent.retrieve_context", AsyncMock(return_value="")),
        ("agent.match_skills", lambda _message: []),
        ("agent.get_skill_context", lambda _skills: ""),
        ("agent.process_conversation", AsyncMock()),
        ("agent._maybe_log_skill_gap", lambda **_kwargs: None),
        ("foundry_adapter.write_observation", lambda **_kwargs: None),
        ("config.ORCHESTRATOR_ENABLED", flag),
        ("orchestrator.classify_message", AsyncMock(return_value=triage)),
    ]


class TestHandleMessageFallback(Base):
    """C6/C7 through agent.handle_message, workers and serial path both real."""

    def setup_turn(self, *ids, flag=True):
        for target, value in _handle_message_patches(_triage(*ids), flag):
            self._patch(target, value)

    def turn(self):
        return asyncio.create_task(agent.handle_message(
            "parent-msg", CHAT, approval_manager=self.manager,
            molly_instance=self.molly, source="whatsapp",
        ))

    def scripts(self, serial, **worker_scripts):
        # "parent-msg" is only in the serial prompt; worker prompts hold "job-x".
        self.sdk.scripts = {
            **{f"job-{k}": v for k, v in worker_scripts.items()},
            "parent-msg": serial,
        }

    @staticmethod
    def failing_after(*tool_calls):
        async def script(client):
            for name, tool_input in tool_calls:
                await client.use_tool(name, tool_input)
            raise RuntimeError("worker died")

        return script

    async def test_c7_denied_or_timed_out_action_is_asked_again_by_serial_fallback(self):
        for label, timeout in (("no", 5), ("timeout", 0.3)):
            with self.subTest(label), patch("config.APPROVAL_TIMEOUT", timeout):
                agent._CHAT_RUNTIMES.clear()
                workers._circuit_states.clear()
                self.molly.wa.sent.clear()
                self.sdk.executed.clear()
                self.scripts(
                    calls((MESSAGES, _send("serial-try"))),
                    a=self.failing_after((MESSAGES, _send("worker-try"))),
                )
                self.setup_turn("a")
                task = self.turn()
                await self.prompts(1)
                if label == "no":
                    self.reply("NO")
                await self.prompts(2)
                self.assertEqual(self.sdk.executed, [])
                self.reply("NO")
                await task
                self.assertEqual(self.sdk.executed, [])

    async def test_c7_all_then_no_then_fallback_still_asks(self):
        self.scripts(
            calls((MESSAGES, _send("serial-try")), text="serial done"),
            a=self.failing_after((NOTES, _note("allowed"))),
            b=self.failing_after((MESSAGES, _send("refused"))),
        )
        self.setup_turn("a", "b")
        task = self.turn()
        await self.prompts(2)
        self.reply(f"NO id:{self.id_for('refused')}")
        self.reply(f"ALL id:{self.id_for('allowed')}")
        await self.prompts(3)
        self.assertNotIn(MESSAGES, [n for n, _ in self.sdk.executed])
        self.reply("NO")
        response, _ = await task
        self.assertEqual(response, "serial done")
        self.assertNotIn(MESSAGES, [n for n, _ in self.sdk.executed])

    async def test_c7_prompt_abandoned_by_a_dead_worker_is_not_covered_by_all(self):
        crash = asyncio.Event()

        async def abandons(client):
            client.spawn(client.use_tool(MESSAGES, _send("unanswered")))
            await crash.wait()
            raise RuntimeError("worker died")

        self.scripts(
            calls((MESSAGES, _send("serial-try"))),
            a=abandons,
            b=self.failing_after((NOTES, _note("allowed"))),
        )
        self.setup_turn("a", "b")
        task = self.turn()
        await self.prompts(2)
        self.reply(f"ALL id:{self.id_for('allowed')}")
        crash.set()
        await self.prompts(3)
        self.assertNotIn(MESSAGES, [n for n, _ in self.sdk.executed])
        self.reply("NO")
        await task
        self.assertNotIn(MESSAGES, [n for n, _ in self.sdk.executed])

    async def test_c6_c7_flag_off_never_runs_workers_and_serial_is_unchanged(self):
        run = self._patch("workers.run_workers", AsyncMock())
        self.scripts(calls((MESSAGES, _send("one")), (NOTES, _note("two")), (MESSAGES, _send("three"))))
        self.setup_turn("a", flag=False)
        task = self.turn()
        await self.prompts(1)
        self.reply("NO")
        await self.prompts(2)
        self.reply("ALL")
        await task
        run.assert_not_awaited()
        # Serial behaviour as before: ALL covers a tool refused earlier in the turn.
        self.assertEqual([i.get("message", i.get("title")) for _, i in self.sdk.executed], ["two", "three"])
        self.assertEqual(len(self.sdk.clients), 1)
        options = self.sdk.clients[0].options
        self.assertIsNone(options.permission_mode)
        self.assertEqual(options.allowed_tools, sorted(config.ACTION_TIERS["AUTO"]))


class _CliTransport(Transport):
    """In-memory CLI: handshakes, then asks permission for one tool call."""

    def __init__(self, tool_name, tool_input):
        self.tool = (tool_name, tool_input)
        self.out: asyncio.Queue = asyncio.Queue()
        self.decision = None
        self.closed = False

    async def connect(self):
        return None

    async def write(self, data):
        for line in data.splitlines():
            message = json.loads(line)
            if message["type"] == "control_request":  # initialize
                self.out.put_nowait({"type": "control_response", "response": {
                    "subtype": "success", "request_id": message["request_id"], "response": {},
                }})
            elif message["type"] == "user":
                name, tool_input = self.tool
                self.out.put_nowait({"type": "control_request", "request_id": "perm-1", "request": {
                    "subtype": "can_use_tool", "tool_name": name, "input": tool_input,
                    "permission_suggestions": None, "blocked_path": None, "tool_use_id": "t1",
                }})
            elif message["type"] == "control_response":
                self.decision = message["response"]["response"]
                self.out.put_nowait({"type": "assistant", "message": {
                    "model": "fake", "content": [{"type": "text", "text": "done"}],
                }, "parent_tool_use_id": None, "session_id": "s"})
                self.out.put_nowait({
                    "type": "result", "subtype": "success", "duration_ms": 1,
                    "duration_api_ms": 1, "is_error": False, "num_turns": 1, "session_id": "s",
                })

    async def read_messages(self):
        while (message := await self.out.get()) is not None:
            if isinstance(message, Exception):
                raise message
            yield message

    async def end_input(self):
        return None

    def is_ready(self):
        return not self.closed

    async def close(self):
        self.closed = True
        self.out.put_nowait(None)


class TestRealSdkProtocol(Base):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._patch("config.WORKER_TIMEOUT_DEFAULT", 0.5)
        self.transport = _CliTransport(MESSAGES, _send("hi"))
        self._patch(
            "workers.ClaudeSDKClient",
            lambda options: ClaudeSDKClient(options=options, transport=self.transport),
        )

    async def test_c3_c4_real_client_waits_then_allows(self):
        task = self.worker("a", profile="writer")
        await self.prompts(1)
        self.assertIsNone(self.transport.decision)
        await asyncio.sleep(0.8)
        self.reply("YES")
        result = await asyncio.wait_for(task, 5)
        self.assertTrue(result.success, result.error)
        self.assertEqual(self.transport.decision["behavior"], "allow")
        self.assert_nothing_pending()

    async def test_c3_real_client_relays_the_denial(self):
        task = self.worker("a", profile="writer")
        await self.prompts(1)
        self.reply("NO")
        await asyncio.wait_for(task, 5)
        self.assertEqual(self.transport.decision["behavior"], "deny")

    async def test_c4_real_client_cancel_mid_wait_cleans_up(self):
        task = self.worker("a", profile="writer")
        await self.prompts(1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        self.assertTrue(self.transport.closed)
        self.assertIsNone(self.transport.decision)
        self.assert_nothing_pending()

    async def test_c4_real_client_cli_crash_mid_wait_cleans_up(self):
        task = self.worker("a", profile="writer")
        await self.prompts(1)
        self.transport.out.put_nowait(RuntimeError("cli crashed"))
        result = await asyncio.wait_for(task, 5)
        self.assertFalse(result.success)
        await asyncio.sleep(0.05)
        self.assertIsNone(self.transport.decision)
        self.assert_nothing_pending()


if __name__ == "__main__":
    unittest.main()
