#!/usr/bin/env python3
"""Receive-side DAVE tests: the 6 Dec 2026 13:36 UTC zero-frames failure.

Two halves, matching the two halves of the fix:

Part 1 — the bridge transition hook (convai_bridge.py) driven against a
REAL davey.DaveSession through the REAL discord.py 2.7.1 handshake flow
(process_commit with the vectors from davey's own test suite). The
existing hook tests in test_convai_bridge.py use a FakeDaveSession that
*models* prepare-flips-ready; these tests prove the real state machine
flips. Without the hook the session stays not-ready forever (test 1 —
the 13:36 root cause, pinned against the real session).

Part 2 — the fork decoder (rdphillips7/discord-ext-voice-recv @ e0cc062,
patched by dave-receive-fix.patch): PacketDecoder driven with synthetic
RTP packets under each readiness state. The patched behaviour is:
undecryptable packets on an E2EE call are DROPPED (never Opus-decoded
into noise), decrypt is gated per davey's USAGE.md (ready AND
(dave-ready OR can_passthrough)), and decrypt is never called with a
None member (the sender id comes from the SSRC map). Part 2 loads the
fork from $DAVE_FORK_PATH, /tmp/dave-fork-fixed, or /tmp/dave-fork, and
SKIPS when none exists (the fork is not vendored in this repo). Run
against the PRISTINE fork, the new-behaviour tests fail — that is how
they catch the bug; run against the PATCHED fork they pass.

Run: .venv/bin/python test_dave_receive.py
"""
import importlib
import math
import os
import struct
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import discord
import discord.opus as _discord_opus

sys.path.insert(0, str(Path(__file__).resolve().parent))

import convai_bridge as cb  # noqa: E402

# ---------------------------------------------------------------- vectors
# Fixed byte vectors from davey-python/test/test_session.py (Snazzah/davey)
# — the only public fixtures that bootstrap a DaveSession to active.
EXTERNAL_SENDER = bytes([
    0x40, 0x41, 0x04, 0xca, 0x1a, 0x2b, 0x10, 0x25, 0x01, 0xd0, 0x67, 0x2b, 0xd4, 0x5e, 0xd7,
    0x4f, 0xfb, 0x83, 0xe0, 0x78, 0xb2, 0xba, 0x5b, 0x12, 0xc3, 0xf6, 0x9f, 0xad, 0x56, 0xf0, 0x83, 0xb6, 0xa3, 0x5f,
    0xc9, 0x89, 0xc6, 0x73, 0x6b, 0x58, 0x52, 0xb5, 0xae, 0xcd, 0xfc, 0xdf, 0x20, 0x6e, 0x15, 0x6d, 0x3d, 0x1d, 0xba,
    0x8e, 0x3e, 0x5b, 0x2f, 0x89, 0xfc, 0x0c, 0x16, 0xf1, 0x16, 0x14, 0xe8, 0x4e, 0x4a, 0x00, 0x01, 0x01, 0x00,
])
APPENDING_PROPOSALS = bytes([
    0x41, 0xf0, 0x00, 0x01, 0x00, 0x01, 0x08, 0x0c, 0xde, 0x77, 0xea, 0xdc, 0x82, 0x30, 0x33, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00, 0x01, 0x00, 0x02, 0x40, 0x41,
    0x04, 0xa6, 0x1a, 0xcd, 0x34, 0xff, 0x05, 0x48, 0xe6, 0xf7, 0x67, 0xcc, 0x4d, 0xf9, 0x61, 0x9b, 0x51, 0xba, 0x58,
    0x14, 0xd5, 0x2e, 0xe5, 0x58, 0x28, 0x4f, 0xc5, 0x54, 0x40, 0x57, 0x68, 0xe9, 0xe7, 0x41, 0xba, 0x32, 0x27, 0x64,
    0x14, 0x94, 0x1b, 0x7c, 0x01, 0x90, 0xdc, 0xb5, 0xdf, 0xc3, 0x34, 0x9a, 0x16, 0x8f, 0x12, 0x47, 0xec, 0xbd, 0xf6,
    0xfc, 0x69, 0xf3, 0xee, 0xca, 0xb3, 0x76, 0x5d, 0x40, 0x41, 0x04, 0xf4, 0x4d, 0xa2, 0x4e, 0x5a, 0xa9, 0xf7, 0x37,
    0x96, 0xfa, 0x38, 0xbe, 0x11, 0x55, 0x56, 0xe6, 0xb7, 0xd4, 0xf6, 0xba, 0x55, 0xd2, 0xec, 0xc3, 0xf1, 0xb9, 0xd1,
    0x98, 0xaf, 0x62, 0x37, 0xe3, 0xfc, 0x8f, 0xc6, 0x35, 0x99, 0x6b, 0x6c, 0x76, 0xe7, 0x7b, 0x4a, 0xca, 0xce, 0x33,
    0xf5, 0xcf, 0xd7, 0x45, 0xad, 0x0d, 0x54, 0x0d, 0xd6, 0xf0, 0x3f, 0x0d, 0xa8, 0x5c, 0x82, 0xe1, 0x47, 0x14, 0x40,
    0x41, 0x04, 0xe7, 0x79, 0x39, 0x85, 0xed, 0x07, 0x4a, 0xf4, 0x95, 0x68, 0xb5, 0x3c, 0xf2, 0xe3, 0x97, 0x46, 0x88,
    0x27, 0x9f, 0x02, 0xee, 0x8d, 0x7c, 0x7d, 0xf0, 0x99, 0xce, 0x3c, 0x7a, 0x1a, 0x28, 0xe7, 0x47, 0xf5, 0x9a, 0x7c,
    0x7c, 0x23, 0xe9, 0xef, 0x4f, 0x78, 0x15, 0xfb, 0x34, 0x69, 0xf3, 0x9e, 0xa1, 0x24, 0xf8, 0xb7, 0x67, 0x12, 0xc4,
    0x1b, 0x76, 0x3a, 0x55, 0xb8, 0x67, 0xe6, 0xb4, 0x8b, 0x00, 0x01, 0x08, 0x02, 0x33, 0x39, 0x99, 0x40, 0x02, 0x00,
    0x00, 0x02, 0x00, 0x01, 0x02, 0x00, 0x02, 0x00, 0x00, 0x02, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x40, 0x48, 0x30, 0x46, 0x02, 0x21, 0x00, 0xd8,
    0x74, 0xdc, 0x77, 0x7d, 0x4e, 0xde, 0x7e, 0x6d, 0x33, 0x74, 0xf7, 0x37, 0xbc, 0x13, 0x94, 0xac, 0x0f, 0xfd, 0x06,
    0x35, 0xab, 0xdc, 0x9d, 0x02, 0xb3, 0xe3, 0x59, 0xe0, 0x59, 0x46, 0x6a, 0x02, 0x21, 0x00, 0xe6, 0x2e, 0x97, 0xae,
    0xfd, 0x5c, 0x6b, 0x32, 0xff, 0x0a, 0xc5, 0xc5, 0x15, 0x9d, 0xbe, 0x94, 0xf6, 0xf5, 0xa0, 0x1b, 0xd0, 0xdd, 0x14,
    0xa9, 0xdc, 0xc4, 0xd1, 0xe6, 0x24, 0x89, 0x72, 0xac, 0x00, 0x40, 0x47, 0x30, 0x45, 0x02, 0x20, 0x51, 0x68, 0xab,
    0xdf, 0x8d, 0x83, 0xa4, 0x8d, 0xaf, 0x8d, 0x59, 0x60, 0xaf, 0xb3, 0x05, 0x02, 0x2d, 0xe7, 0x07, 0xc7, 0x49, 0x60,
    0x87, 0xfe, 0xb4, 0x30, 0x04, 0xc9, 0xfd, 0x2b, 0xe5, 0xe8, 0x02, 0x21, 0x00, 0x83, 0x12, 0xa6, 0xf6, 0xdf, 0x1f,
    0xf5, 0x93, 0x67, 0x1a, 0x39, 0xf9, 0x96, 0x6f, 0x6d, 0x1c, 0xae, 0xf4, 0x3e, 0x0c, 0x6d, 0x53, 0xc7, 0x43, 0x00,
    0xba, 0x08, 0x9c, 0xee, 0xec, 0xfb, 0xf4, 0x40, 0x47, 0x30, 0x45, 0x02, 0x21, 0x00, 0xcd, 0xbe, 0x80, 0x4b, 0xa0,
    0x6a, 0x9b, 0xe1, 0x76, 0x15, 0xfe, 0x3c, 0x7f, 0x90, 0x55, 0xf3, 0x1a, 0x6d, 0x0e, 0xa9, 0x40, 0x2d, 0xd9, 0xfd,
    0xa6, 0xd1, 0x09, 0xe9, 0xa3, 0xcb, 0x63, 0x2b, 0x02, 0x20, 0x67, 0x40, 0x9e, 0x59, 0xf6, 0xb7, 0xf0, 0xa3, 0xed,
    0xdd, 0x33, 0x0a, 0x09, 0x2a, 0x6c, 0x13, 0xd9, 0x9d, 0x12, 0xab, 0xae, 0xbe, 0x0d, 0x6d, 0x40, 0xa0, 0xda, 0xe4,
    0x35, 0xc2, 0xa7, 0xa2,
])
SILENCE_FRAME = bytes([0xF8, 0xFF, 0xFE])
CHANNEL_ID = 927310423890473011
MY_USER_ID = 158049329150427136
OTHER_USER_ID = 158533742254751744
BEN_ID = 491638742327623689
SSRC = 19538


def _load_opus_for_test():
    if _discord_opus.is_loaded():
        return True
    for candidate in ("/usr/lib/x86_64-linux-gnu/libopus.so.0",
                      "/usr/lib/libopus.so.0"):
        try:
            _discord_opus.load_opus(candidate)
            return True
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    return False


def _real_session_with_commit():
    """A real DaveSession driven to awaiting_response, returning
    (session, commit_bytes) — the exact input discord.py's
    MLS_ANNOUNCE_COMMIT_TRANSITION handler receives."""
    import davey
    session = davey.DaveSession(1, MY_USER_ID, CHANNEL_ID)
    session.set_external_sender(EXTERNAL_SENDER)
    session.get_serialized_key_package()
    cw = session.process_proposals(davey.ProposalsOperationType.append,
                                   APPENDING_PROPOSALS)
    assert cw is not None
    return session, cw.commit


def _real_active_session(passthrough=None):
    """A real DaveSession driven to active + ready via prepare(0)."""
    import davey
    session, commit = _real_session_with_commit()
    session.process_commit(commit)
    session.prepare_transition(0, session.protocol_version)
    assert session.ready
    if passthrough is not None:
        session.set_passthrough_mode(*passthrough)
    return session


def _plain_opus_frame():
    """A real 20 ms Opus frame (440 Hz sine, 48 kHz mono)."""
    enc = _discord_opus.Encoder()
    pcm = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / 48000)))
                   for i in range(960))
    frame = enc.encode(pcm, 960)
    assert len(frame) > 10 and frame != SILENCE_FRAME
    return frame


# ---------------------------------------------------------------- Part 1
# The bridge hook against a REAL session + a faithful model of
# discord.py 2.7.1's DAVE handlers (gateway.py received_message /
# received_binary_message, voice_state.py _execute_transition).

class _RealDaveConn:
    """VoiceConnectionState's DAVE bits, with discord.py 2.7.1's
    transition bookkeeping reproduced exactly (pending map, protocol
    version, downgraded flag) — but WITHOUT any davey calls, i.e. the
    gap the bridge hook closes."""

    def __init__(self, session, ws=None):
        self.dave_session = session
        self.dave_protocol_version = 1
        self.dave_pending_transitions = {}
        self.dave_downgraded = False
        self.ws = ws
        self.transition_ready_sent = []

    @property
    def can_encrypt(self):
        return (self.dave_protocol_version != 0
                and self.dave_session is not None
                and self.dave_session.ready)

    def _execute_transition(self, transition_id):
        if transition_id not in self.dave_pending_transitions:
            return
        old_version = self.dave_protocol_version
        self.dave_protocol_version = self.dave_pending_transitions.pop(transition_id)
        if old_version != self.dave_protocol_version and self.dave_protocol_version == 0:
            self.dave_downgraded = True
        elif transition_id > 0 and self.dave_downgraded:
            self.dave_downgraded = False
            if self.dave_session:
                self.dave_session.set_passthrough_mode(True, 10)

    async def orig_received_message(self, msg):
        op = msg.get("op")
        data = msg.get("d") or {}
        if op == 21:  # DAVE_PREPARE_TRANSITION
            self.dave_pending_transitions[data["transition_id"]] = data["protocol_version"]
            if data["transition_id"] == 0:
                self._execute_transition(data["transition_id"])
            else:
                self.transition_ready_sent.append(data["transition_id"])
        elif op == 22:  # DAVE_EXECUTE_TRANSITION
            self._execute_transition(data["transition_id"])

    async def orig_received_binary_message(self, msg):
        op = msg[2]
        if op == 29:  # MLS_ANNOUNCE_COMMIT_TRANSITION
            tid = struct.unpack_from(">H", msg, 3)[0]
            self.dave_session.process_commit(msg[5:])
            if tid != 0:
                self.dave_pending_transitions[tid] = self.dave_protocol_version
                self.transition_ready_sent.append(tid)


class _RealDaveWS:
    """DiscordVoiceWebSocket stand-in: delegates to the conn's
    discord.py-faithful originals; the hook wraps these two methods."""

    def __init__(self, conn):
        self._conn = conn

    async def received_message(self, msg):
        await self._conn.orig_received_message(msg)

    async def received_binary_message(self, msg):
        await self._conn.orig_received_binary_message(msg)


class _RealDaveVC:
    def __init__(self, conn):
        self._connection = conn


def _commit_binary(commit, transition_id=0):
    return struct.pack(">H", 1) + bytes([29]) + struct.pack(">H", transition_id) + commit


class TestHookWithRealSession(unittest.IsolatedAsyncioTestCase):
    """The bridge hook against a REAL DaveSession (not a fake model)."""

    def _install(self, session, commit):
        conn = _RealDaveConn(session)
        ws = _RealDaveWS(conn)
        conn.ws = ws
        vc = _RealDaveVC(conn)
        hook = cb.install_dave_transition_hook(vc)
        self.assertIsNotNone(hook)
        return vc, ws, hook, conn

    async def test_discord_py_flow_without_hook_leaves_session_not_ready(self):
        # 13:36 root cause, pinned against the real session: discord.py
        # processes the commit (status active, epoch 1, group members
        # present) but never prepares the transition, so ready and
        # can_encrypt stay False forever.
        import davey
        session, commit = _real_session_with_commit()
        conn = _RealDaveConn(session)
        await conn.orig_received_binary_message(_commit_binary(commit, 0))
        self.assertEqual(str(session.status), "SessionStatus.active")
        self.assertEqual(session.epoch, 1)
        self.assertIn(OTHER_USER_ID, session.get_user_ids())
        self.assertFalse(session.ready)
        self.assertFalse(session.can_encrypt)
        self.assertFalse(conn.can_encrypt)
        ready, detail = cb.dave_ready_check(_RealDaveVC(conn))
        self.assertFalse(ready)
        self.assertIn("WITHOUT DAVE encryption", detail)

    async def test_hook_drives_real_session_ready_via_commit(self):
        session, commit = _real_session_with_commit()
        vc, ws, hook, conn = self._install(session, commit)
        await ws.received_binary_message(_commit_binary(commit, 0))
        self.assertTrue(session.ready, "hook must prepare transition 0 after the commit")
        self.assertTrue(session.can_encrypt)
        self.assertEqual(hook.prepares_ok, 1)
        self.assertEqual(hook.last_prepared_epoch, 1)
        ready, _ = cb.dave_ready_check(vc)
        self.assertTrue(ready)

    async def test_hook_drives_real_session_ready_via_prepare_message(self):
        # Handshake landed BEFORE the hook was installed (commit already
        # processed, session active but not ready): op 21 must rescue it.
        session, commit = _real_session_with_commit()
        session.process_commit(commit)
        self.assertFalse(session.ready)
        vc, ws, hook, conn = self._install(session, commit)
        await ws.received_message({"op": 21, "d": {"transition_id": 0, "protocol_version": 1}})
        self.assertTrue(session.ready)
        self.assertTrue(session.can_encrypt)
        # op 22 for id 0: already executed inside prepare — must not raise.
        await ws.received_message({"op": 22, "d": {"transition_id": 0}})
        self.assertTrue(session.ready)

    async def test_hook_nonzero_transition(self):
        session, commit = _real_session_with_commit()
        vc, ws, hook, conn = self._install(session, commit)
        await ws.received_binary_message(_commit_binary(commit, 3))
        self.assertTrue(session.ready)
        self.assertEqual(hook.prepares_ok, 1)
        await ws.received_message({"op": 22, "d": {"transition_id": 3}})
        self.assertTrue(session.ready)
        self.assertEqual(hook.executes_ok, 1)

    async def test_catchup_rescues_hookless_handshake(self):
        session, commit = _real_session_with_commit()
        session.process_commit(commit)
        self.assertFalse(session.ready)
        conn = _RealDaveConn(session)
        vc = _RealDaveVC(conn)
        hook = cb.DaveHookState()
        self.assertTrue(cb.dave_catchup(vc, hook))
        self.assertTrue(session.ready)
        self.assertTrue(session.can_encrypt)
        self.assertEqual(hook.catchups, 1)
        ready, _ = cb.dave_ready_check(vc)
        self.assertTrue(ready)

    def test_catchup_skips_pending_group_real_session(self):
        import davey
        session = davey.DaveSession(1, MY_USER_ID, CHANNEL_ID)
        session.set_external_sender(EXTERNAL_SENDER)
        session.get_serialized_key_package()
        self.assertEqual(str(session.status), "SessionStatus.pending")
        vc = _RealDaveVC(_RealDaveConn(session))
        self.assertFalse(cb.dave_catchup(vc, cb.DaveHookState()))
        self.assertFalse(session.ready)


# ---------------------------------------------------------------- Part 2
# The fork decoder. Loaded from $DAVE_FORK_PATH, /tmp/dave-fork-fixed
# (patched), or /tmp/dave-fork (pristine); skipped when none exists.

def _find_fork():
    candidates = []
    env = os.environ.get("DAVE_FORK_PATH")
    if env:
        candidates.append(Path(env))
    candidates += [Path("/tmp/dave-fork-fixed"), Path("/tmp/dave-fork")]
    for cand in candidates:
        voice_recv = cand / "discord" / "ext" / "voice_recv"
        if (voice_recv / "opus.py").exists() and (voice_recv / "router.py").exists():
            return voice_recv, cand
    return None, None


_FORK_DIR, _FORK_ROOT = _find_fork()
FORK_AVAILABLE = _FORK_DIR is not None

if FORK_AVAILABLE:
    _pkg = types.ModuleType("fork_under_test")
    _pkg.__path__ = [str(_FORK_DIR)]
    sys.modules["fork_under_test"] = _pkg
    _fork_opus = importlib.import_module("fork_under_test.opus")
    _fork_router = importlib.import_module("fork_under_test.router")
    _fork_rtp = importlib.import_module("fork_under_test.rtp")
    _fork_utils = importlib.import_module("fork_under_test.utils")


def _make_rtp(seq, payload, ssrc=SSRC, ts=None):
    hdr = struct.pack(">BBHII", 0x80, 0x78, seq & 0xFFFF,
                      (ts if ts is not None else seq * 960) & 0xFFFFFFFF, ssrc)
    pkt = _fork_rtp.decode_rtp(hdr + payload)
    pkt.decrypted_data = bytes(payload)
    return pkt


class _FakeMember:
    def __init__(self, uid):
        self.id = uid


class _FakeGuild:
    def __init__(self, known):
        self._known = set(known)

    def get_member(self, uid):
        return _FakeMember(uid) if uid in self._known else None


class _FakeClient:
    def __init__(self, known):
        self._known = set(known)

    def get_user(self, uid):
        return _FakeMember(uid) if uid in self._known else None


class _StubSession:
    """Stand-in DaveSession with scripted ready/decrypt behaviour."""

    def __init__(self, ready, decrypt_fn=None):
        self.ready = ready
        self._decrypt_fn = decrypt_fn
        self.passthrough_calls = []

    def decrypt(self, user_id, media_type, data):
        if self._decrypt_fn is None:
            raise ValueError("stub: no decrypt_fn")
        return self._decrypt_fn(user_id, media_type, data)

    def set_passthrough_mode(self, enabled, expiry=None):
        self.passthrough_calls.append((enabled, expiry))

    def can_passthrough(self, user_id):
        return False


class _FakeVC:
    def __init__(self, session, ssrc_to_id, known_users, protocol_version=1):
        self._connection = types.SimpleNamespace(
            dave_session=session,
            dave_protocol_version=protocol_version,
            dave_downgraded=False)
        self._ssrc_to_id = dict(ssrc_to_id)
        self.guild = _FakeGuild(known_users)
        self.client = _FakeClient(set())

    def _get_id_from_ssrc(self, ssrc):
        return self._ssrc_to_id.get(ssrc)


class _FakeReader:
    def __init__(self):
        self.dave_failures = 0
        self.dave_ok = 0
        self.dave_dropped = 0
        self.dave_skipped = 0
        self.error = None
        self.voice_client = types.SimpleNamespace(stop_listening=lambda: None)


class _CollectSink:
    def __init__(self, vc):
        self.voice_client = vc
        self.writes = []  # (user_id, pcm_len, pcm_all_zero)
        self.seqs = []

    def wants_opus(self):
        return False

    def write(self, user, data):
        pcm = getattr(data, "pcm", b"") or b""
        self.seqs.append(data.packet.sequence)
        self.writes.append((getattr(user, "id", None), len(pcm),
                            pcm == b"\x00" * len(pcm) if pcm else None))


class _FakeRouter:
    def __init__(self, sink):
        self.sink = sink
        self.waiter = _fork_utils.MultiDataEvent()
        self.reader = _FakeReader()


def _build_decoder(session, ssrc_to_id, known_users=(BEN_ID,), protocol_version=1):
    vc = _FakeVC(session, ssrc_to_id, set(known_users), protocol_version)
    sink = _CollectSink(vc)
    router = _FakeRouter(sink)
    dec = _fork_opus.PacketDecoder(router, SSRC)
    return dec, sink, router, vc


def _route(dec, sink, out):
    """Emulate PacketRouter._do_run gating: sink.write only if source set."""
    if out is not None and out.source is not None:
        sink.write(out.source, out)


@unittest.skipUnless(FORK_AVAILABLE, "fork not found (set $DAVE_FORK_PATH)")
@unittest.skipUnless(_load_opus_for_test(), "libopus not available")
class TestForkDecoder(unittest.TestCase):
    """PacketDecoder under each readiness state (fork from _FORK_ROOT)."""

    @classmethod
    def setUpClass(cls):
        cls.plain = _plain_opus_frame()
        cls.session = _real_active_session()
        cls.ciphertext = cls.session.encrypt_opus(cls.plain)

    def test_not_ready_e2ee_packets_are_dropped_not_noise(self):
        # 13:36 pre-fix behaviour: ready=False + known member meant the
        # DAVE ciphertext was Opus-decoded into loud noise and fed to
        # the SDK as if it were speech. Patched: dropped + counted.
        dec, sink, router, vc = _build_decoder(
            _StubSession(ready=False), {SSRC: BEN_ID}, protocol_version=1)
        dec.push_packet(_make_rtp(100, self.ciphertext))
        out = dec.pop_data(timeout=0)
        self.assertIsNotNone(out)
        self.assertIsNone(out.source, "undecryptable E2EE packet must not reach the sink")
        self.assertEqual(out.pcm, b"")
        _route(dec, sink, out)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_skipped, 1)
        self.assertEqual(router.reader.dave_failures, 0)

    def test_not_ready_transport_only_still_decodes(self):
        dec, sink, router, vc = _build_decoder(
            None, {SSRC: BEN_ID}, protocol_version=0)
        dec.push_packet(_make_rtp(100, self.plain))
        out = dec.pop_data(timeout=0)
        self.assertIsNotNone(out)
        self.assertEqual(getattr(out.source, "id", None), BEN_ID)
        self.assertEqual(len(out.pcm), 3840)
        _route(dec, sink, out)
        self.assertEqual(len(sink.writes), 1)

    def test_decrypt_failure_drops_and_counts(self):
        def boom(uid, mt, data):
            raise ValueError("Failed to decrypt: DecryptionFailed(DecryptionFailure)")
        dec, sink, router, vc = _build_decoder(
            _StubSession(ready=True, decrypt_fn=boom), {SSRC: BEN_ID})
        dec.push_packet(_make_rtp(100, self.ciphertext))
        out = dec.pop_data(timeout=0)
        self.assertIsNotNone(out)
        self.assertIsNone(out.source)
        self.assertEqual(out.pcm, b"")
        _route(dec, sink, out)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_failures, 1)
        self.assertEqual(router.reader.dave_dropped, 1)

    def test_decrypt_success_delivers_real_pcm(self):
        dec, sink, router, vc = _build_decoder(
            _StubSession(ready=True, decrypt_fn=lambda u, m, d: self.plain),
            {SSRC: BEN_ID})
        dec.push_packet(_make_rtp(100, self.ciphertext))
        out = dec.pop_data(timeout=0)
        self.assertEqual(getattr(out.source, "id", None), BEN_ID)
        self.assertEqual(len(out.pcm), 3840)
        self.assertFalse(out.pcm == b"\x00" * len(out.pcm))
        _route(dec, sink, out)
        self.assertEqual(len(sink.writes), 1)
        self.assertEqual(router.reader.dave_ok, 1)

    def test_unknown_sender_skipped_not_failed(self):
        # No SSRC->user mapping (SPEAKING not yet arrived): the old code
        # called decrypt(member.id) on None -> AttributeError, counted
        # as a DAVE failure. Patched: skipped, not failed.
        dec, sink, router, vc = _build_decoder(
            _StubSession(ready=True, decrypt_fn=lambda u, m, d: self.plain), {})
        dec.push_packet(_make_rtp(100, self.ciphertext))
        out = dec.pop_data(timeout=0)
        self.assertIsNotNone(out)
        self.assertIsNone(out.source)
        _route(dec, sink, out)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_skipped, 1)
        self.assertEqual(router.reader.dave_failures, 0)

    def test_decrypt_uses_ssrc_map_id_when_member_unresolved(self):
        # Guild lookup misses but the SSRC map knows the sender: decrypt
        # must still be called with the map's user id (never member.id
        # on None), and the decrypt is counted even though the frame
        # cannot be attributed to a Member and is dropped downstream.
        seen = {}

        def ok(uid, mt, data):
            seen["uid"] = uid
            return self.plain

        dec, sink, router, vc = _build_decoder(
            _StubSession(ready=True, decrypt_fn=ok),
            {SSRC: OTHER_USER_ID}, known_users=())
        dec.push_packet(_make_rtp(100, self.ciphertext))
        out = dec.pop_data(timeout=0)
        self.assertEqual(seen.get("uid"), OTHER_USER_ID)
        self.assertEqual(router.reader.dave_ok, 1)
        self.assertIsNone(out.source)
        _route(dec, sink, out)
        self.assertEqual(sink.writes, [])

    def test_downgraded_unknown_sender_skipped(self):
        # Real session, ready, but the call downgraded (dave_ready
        # False) and this sender has no decryptor in the group, so
        # can_passthrough is False: per USAGE.md gating the packet
        # must be skipped, not failed. (A plain frame on a ready
        # E2EE call is instead attempted — and passes through, since
        # the decoder enables passthrough at __init__.)
        session = _real_active_session(passthrough=(True, 10))
        dec, sink, router, vc = _build_decoder(
            session, {SSRC: BEN_ID}, known_users=(BEN_ID,))
        vc._connection.dave_downgraded = True
        dec.push_packet(_make_rtp(100, self.plain))
        out = dec.pop_data(timeout=0)
        self.assertIsNotNone(out)
        self.assertIsNone(out.source)
        _route(dec, sink, out)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_skipped, 1)
        self.assertEqual(router.reader.dave_failures, 0)

    def test_downgraded_group_member_passthrough_delivers(self):
        # Same downgraded call, but the sender IS in the group:
        # can_passthrough is True, so decrypt is attempted and the
        # plain frame passes through unchanged (late-packet rule).
        session = _real_active_session(passthrough=(True, 10))
        dec, sink, router, vc = _build_decoder(
            session, {SSRC: OTHER_USER_ID}, known_users=(OTHER_USER_ID,))
        vc._connection.dave_downgraded = True
        dec.push_packet(_make_rtp(100, self.plain))
        out = dec.pop_data(timeout=0)
        self.assertEqual(getattr(out.source, "id", None), OTHER_USER_ID)
        self.assertEqual(len(out.pcm), 3840)
        _route(dec, sink, out)
        self.assertEqual(len(sink.writes), 1)
        self.assertEqual(router.reader.dave_ok, 1)

    def test_passthrough_on_plain_frame_delivers_real_decrypt(self):
        session = _real_active_session(passthrough=(True, 10))
        dec, sink, router, vc = _build_decoder(
            session, {SSRC: OTHER_USER_ID}, known_users=(OTHER_USER_ID,))
        dec.push_packet(_make_rtp(100, self.plain))
        out = dec.pop_data(timeout=0)
        self.assertEqual(getattr(out.source, "id", None), OTHER_USER_ID)
        self.assertEqual(len(out.pcm), 3840)
        _route(dec, sink, out)
        self.assertEqual(len(sink.writes), 1)
        self.assertEqual(router.reader.dave_ok, 1)

    def test_silence_short_circuits_dave(self):
        def boom(uid, mt, data):
            raise ValueError("boom")
        dec, sink, router, vc = _build_decoder(
            _StubSession(ready=True, decrypt_fn=boom), {SSRC: BEN_ID})
        dec.push_packet(_make_rtp(100, SILENCE_FRAME))
        out = dec.pop_data(timeout=0)
        self.assertEqual(getattr(out.source, "id", None), BEN_ID)
        self.assertEqual(len(out.pcm), 3840)
        self.assertTrue(out.pcm == b"\x00" * len(out.pcm))
        _route(dec, sink, out)
        self.assertEqual(len(sink.writes), 1)
        self.assertEqual(router.reader.dave_failures, 0)

    def test_wrong_sender_ciphertext_drops(self):
        # Real session: our own ciphertext decrypted as OTHER (wrong
        # sender key) raises DecryptionFailure -> dropped + counted.
        session = _real_active_session(passthrough=(True, 10))
        dec, sink, router, vc = _build_decoder(
            session, {SSRC: OTHER_USER_ID}, known_users=(OTHER_USER_ID,))
        dec.push_packet(_make_rtp(100, self.ciphertext))
        out = dec.pop_data(timeout=0)
        self.assertIsNotNone(out)
        self.assertIsNone(out.source)
        _route(dec, sink, out)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_failures, 1)

    def test_router_end_to_end_not_ready_e2ee_drops_all(self):
        vc = _FakeVC(_StubSession(ready=False), {SSRC: BEN_ID}, {BEN_ID})
        sink = _CollectSink(vc)
        router = _fork_router.PacketRouter.__new__(_fork_router.PacketRouter)
        _fork_router.PacketRouter.__init__(router, sink, types.SimpleNamespace())
        router.reader = _FakeReader()
        router.start()
        try:
            for i in range(10):
                router.feed_rtp(_make_rtp(200 + i, self.ciphertext, ts=(200 + i) * 960))
            time.sleep(0.5)
        finally:
            router.stop()
            router.join(timeout=2)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_skipped, 10)

    def test_router_end_to_end_decrypt_throws_drops_all(self):
        def boom(uid, mt, data):
            raise ValueError("Failed to decrypt")
        vc = _FakeVC(_StubSession(ready=True, decrypt_fn=boom), {SSRC: BEN_ID}, {BEN_ID})
        sink = _CollectSink(vc)
        router = _fork_router.PacketRouter.__new__(_fork_router.PacketRouter)
        _fork_router.PacketRouter.__init__(router, sink, types.SimpleNamespace())
        router.reader = _FakeReader()
        router.start()
        try:
            for i in range(10):
                router.feed_rtp(_make_rtp(300 + i, self.ciphertext, ts=(300 + i) * 960))
            time.sleep(0.5)
        finally:
            router.stop()
            router.join(timeout=2)
        self.assertEqual(sink.writes, [])
        self.assertEqual(router.reader.dave_failures, 10)

    def test_router_end_to_end_decrypt_ok_delivers(self):
        vc = _FakeVC(_StubSession(ready=True, decrypt_fn=lambda u, m, d: self.plain),
                     {SSRC: BEN_ID}, {BEN_ID})
        sink = _CollectSink(vc)
        router = _fork_router.PacketRouter.__new__(_fork_router.PacketRouter)
        _fork_router.PacketRouter.__init__(router, sink, types.SimpleNamespace())
        router.reader = _FakeReader()
        router.start()
        try:
            for i in range(10):
                router.feed_rtp(_make_rtp(400 + i, self.ciphertext, ts=(400 + i) * 960))
                time.sleep(0.005)
            time.sleep(0.5)
        finally:
            router.stop()
            router.join(timeout=2)
        # All but the stranded tail packet arrive (buffer keeps one back).
        self.assertIn(len(sink.writes), (9, 10))
        self.assertEqual(sink.seqs[:9], list(range(400, 409)))
        self.assertEqual(router.reader.dave_ok, len(sink.writes))

    def test_buffer_gap_flush_discards_rest(self):
        # DOCUMENTED follow-up, not part of this fix: on a sequence gap
        # the jitter buffer's flush path delivers only the first packet
        # of the buffered batch and discards the rest (up to 9 packets
        # ~ 180 ms per gap event). Pins the behaviour so a future fix
        # can change it deliberately.
        vc = _FakeVC(_StubSession(ready=False), {SSRC: BEN_ID}, {BEN_ID})
        sink = _CollectSink(vc)
        router = _FakeRouter(sink)
        dec = _fork_opus.PacketDecoder(router, SSRC)
        dec.push_packet(_make_rtp(10, self.plain, ts=10 * 960))
        first = dec.pop_data(timeout=0)
        self.assertIsNotNone(first)
        self.assertEqual(first.packet.sequence, 10)
        for seq in (12, 13, 14, 15):
            dec.push_packet(_make_rtp(seq, self.plain, ts=seq * 960))
        second = dec.pop_data(timeout=0)
        self.assertIsNotNone(second)
        self.assertEqual(second.packet.sequence, 12)
        third = dec.pop_data(timeout=0)
        self.assertIsNone(third, "13-15 were discarded by the flush, not queued")


if __name__ == "__main__":
    unittest.main(verbosity=2)
