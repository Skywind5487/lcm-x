"""#243 P2: a normal-stop reply that only lost its outer closer is recovered by appending it.

The defect: ``_check_summary_contract`` tolerates a missing closer only while the body holds no
tag-like token, because that branch reuses the unclosed-body tag guard as a reasoning-leak check.
A summary that merely *quotes* ``<path>`` or ``<system>`` from the transcript was therefore
discarded with ``finish_reason=stop`` and an intact body.

The repair is one admission decision plus one proof: append the fixed constant
``"\\n</lcm-summary>"`` only, never ask the model for the suffix, never rewrite a body byte.
"""

from __future__ import annotations

import logging
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

import hermes_lcm.escalation as escalation

NONCE = "0123456789abcdef0123456789abcdef"
OPEN = f'<lcm-summary nonce="{NONCE}">'
CLOSER = "\n</lcm-summary>"
MAX_TOKENS = 160

BODY = (
    "Task and current state \u00b7 the envelope lost its closer while the body stayed intact.\n"
    "Files and identifiers \u00b7 the transcript quoted <path>escalation.py</path> and "
    "<system>summary</system>.\n"
    "Open items \u00b7 confirm the recovered body is persisted byte for byte.\n"
    "Expand for details about: closer recovery and body preservation"
)


def _recover(reply: str, finish: str = "stop") -> tuple[str, dict]:
    return escalation._recover_unclosed_summary(reply, NONCE, MAX_TOKENS, finish)


def test_tag_quoting_body_is_recovered_by_the_fixed_closer_only():
    reply = f"{OPEN}\n{BODY}"
    assert escalation._check_summary_contract(reply, NONCE, MAX_TOKENS)[1] == "envelope:body_tag"
    body, evidence = _recover(reply)
    assert body == BODY
    assert evidence["action"] == "append"
    assert evidence["closer_appends"] == 1
    assert evidence["appended_bytes"] == CLOSER
    assert evidence["model_calls"] == 0
    assert evidence["body_unchanged"] is True
    # The repaired text the caller would persist parses to exactly the same body.
    assert escalation._check_summary_contract(reply.rstrip() + CLOSER, NONCE, MAX_TOKENS)[0] == BODY


@pytest.mark.parametrize(("finish", "reason"), [
    ("length", "truncated"), ("max_tokens", "truncated"), ("content_filter", "truncated"),
    ("", "truncated"), (None, "truncated"),
])
def test_non_normal_finish_is_never_recovered(finish, reason):
    body, evidence = _recover(f"{OPEN}\n{BODY}", finish)
    assert body == "" and evidence["action"] == "reject" and evidence["reason"] == reason


@pytest.mark.parametrize(("reply", "reason"), [
    (f'{OPEN}\n{BODY}\n{OPEN}', "nonce_mismatch"),
    (f'<lcm-summary nonce="{"f" * 32}">\n{BODY}', "nonce_mismatch"),
    (f"{OPEN}\n{BODY}\n</lcm-summary> is quoted here.\nExpand for details about: x", "stray_closer"),
    (f"{OPEN}\n{BODY}\n<summary>wrapper</summary>", "stray_closer"),
])
def test_wrong_nonce_duplicate_opener_and_stray_closer_are_refused(reply, reason):
    body, evidence = _recover(reply)
    assert body == "" and evidence["action"] == "reject" and evidence["reason"] == reason


@pytest.mark.parametrize(("marker", "reason"), [
    ("<thinking>", "reasoning_marker"),
    ("<|channel|>analysis", "reasoning_marker"),
    ("[thought]", "reasoning_marker"),
    ("Thinking process: decide first.", "reasoning_marker"),
    ("- _Chain of thought:_ pick one", "reasoning_marker"),
    # #1177 counterexamples: spaced / inline / late spellings must not slip through.
    ("Summary: < think> it leaked", "reasoning_marker"),
    ("Notes: < Thinking >", "reasoning_marker"),
    ("Then <| think |> it went on", "reasoning_marker"),
    ("Done. </ think> and more", "reasoning_marker"),
    ("<scratchpad note=\"x\">", "reasoning_marker"),
])
def test_repaired_path_reasoning_safeguard_is_independent_of_the_parser_guard(marker, reason):
    body, evidence = _recover(f"{OPEN}\n{BODY}\n{marker}\nExpand for details about: leak")
    assert body == "" and evidence["reason"] == reason


def test_channel_marker_at_the_body_head_is_refused():
    body, evidence = _recover(f"{OPEN}\nAnalysis channel: private notes follow\n{BODY}")
    assert body == "" and evidence["reason"] == "channel_marker"


def test_missing_hint_and_control_tail_are_refused():
    no_hint = BODY.rsplit("\n", 1)[0]
    body, evidence = _recover(f"{OPEN}\n{no_hint}")
    assert body == "" and evidence["reason"] == "hint_missing"
    body, evidence = escalation._recover_unclosed_summary(
        f"{OPEN}\n{BODY}\n[SILENT]", NONCE, MAX_TOKENS, "stop",
        ("unclosed_envelope", "hint_trailing_control"))
    assert body == "" and evidence["reason"] == "unsafe_proposal"


def test_no_nonce_is_not_recoverable():
    body, evidence = escalation._recover_unclosed_summary(f"{OPEN}\n{BODY}", "", MAX_TOKENS, "stop")
    assert body == "" and evidence["reason"] == "nonce_mismatch"


# -- through the real seam: one provider call, no suffix regeneration ---------------------------------

SECRET = "SECRET_TRANSCRIPT_MARKER"


def _install_call_llm(monkeypatch, make_reply, finish="stop"):
    module = ModuleType("agent.auxiliary_client")
    calls = []

    def call_llm(**kwargs):
        calls.append(kwargs)
        nonce = re.search(r'<lcm-summary nonce="([0-9a-f]{32})">', kwargs["messages"][0]["content"]).group(1)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=make_reply(nonce)),
                                     finish_reason=finish)])

    module.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", module)
    return calls


def _summarize(caplog) -> str:
    prompt = escalation._build_l1_prompt(f"{SECRET} historical transcript " * 30, token_budget=80, depth=0)
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        return escalation._call_llm_for_summary(prompt, MAX_TOKENS, model="tier-x")


def test_seam_recovers_with_a_single_provider_call(monkeypatch, caplog):
    calls = _install_call_llm(monkeypatch, lambda nonce: f'<lcm-summary nonce="{nonce}">\n{BODY}')
    result = _summarize(caplog)
    assert result == BODY
    assert len(calls) == 1  # no second call to regenerate the suffix
    assert escalation._summary_call.recovery["action"] == "append"
    assert any("recovered unclosed_envelope" in r.getMessage() for r in caplog.records)


def test_seam_keeps_the_discard_path_for_a_truncated_reply(monkeypatch, caplog):
    calls = _install_call_llm(monkeypatch, lambda nonce: f'<lcm-summary nonce="{nonce}">\n{BODY}', "length")
    assert _summarize(caplog) == ""
    assert len(calls) == 1
    assert escalation._summary_call.recovery["reason"] == "truncated"
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "LCM summary discarded output that violated the integrity contract (model=tier-x, "
        "check=envelope:body_tag); escalating"]


def test_attempt_carries_the_recovery_decision(monkeypatch):
    _install_call_llm(monkeypatch, lambda nonce: f'<lcm-summary nonce="{nonce}">\n{BODY}')
    prompt = escalation._build_l1_prompt(f"{SECRET} historical transcript " * 30, token_budget=80, depth=0)
    attempt = escalation._invoke_summary_attempt(prompt, MAX_TOKENS, model="tier-x")
    assert attempt.text == BODY
    assert attempt.recovery["action"] == "append"
    assert attempt.recovery["model_calls"] == 0
