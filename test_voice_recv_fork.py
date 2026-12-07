#!/usr/bin/env python3
"""Offline tests for the discord-ext-voice-recv fork patches (7 Dec
2026): the DAVE encrypt fallback in _get_voice_packet (item 2) and
the unknown-SSRC hold in the packet router (item 5a). The fork is
installed in this venv from the local checkout (pip install
~/workspace/discord-ext-voice-recv); these tests run against the
installed package, so reinstall after changing the fork. Stdlib
unittest only. Run: .venv/bin/python test_voice_recv_fork.py
"""
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from discord.ext.voice_recv.opus import VoiceData  # noqa: E402
from discord.ext.voice_recv.router import PacketRouter  # noqa: E402
from discord.ext.voice_recv.voice_client import VoiceRecvClient  # noqa: E402


class TestDaveEncryptFallback(unittest.TestCase):
    """_get_voice_packet (item 2): a ValueError from davey's
    encrypt_opus (NotReady in the prepare-before-execute window)
    must fall back to an unencrypted packet, never kill the
    audio-player thread."""

    def _client(self, dave_session=None, can_encrypt=False):
        client = object.__new__(VoiceRecvClient)
        client._connection = SimpleNamespace(
            dave_session=dave_session, can_encrypt=can_encrypt,
            ssrc=1234, mode="testmode")
        client.sequence = 7
        client.timestamp = 960
        # Transport encrypt: identity, so the test sees the payload.
        client._encrypt_testmode = lambda header, packet: bytes(header) + packet
        client._dave_encrypt_fallback_logged = False
        return client

    def test_encrypt_failure_falls_back_unencrypted(self):
        class FlakyDave:
            def __init__(self):
                self.calls = 0

            def encrypt_opus(self, data):
                self.calls += 1
                if self.calls == 1:
                    raise ValueError("Failed to encrypt: NotReady")
                return b"ENCRYPTED:" + data

        client = self._client(FlakyDave(), can_encrypt=True)
        with self.assertLogs("discord.ext.voice_recv.voice_client",
                             level="WARNING") as logs:
            first = client._get_voice_packet(b"opus-frame-1")
        # Unencrypted payload, valid RTP header (0x80/0x78, seq/ts/ssrc).
        self.assertEqual(first[:2], b"\x80\x78")
        self.assertEqual(struct.unpack(">H", first[2:4])[0], 7)
        self.assertEqual(struct.unpack(">I", first[4:8])[0], 960)
        self.assertEqual(struct.unpack(">I", first[8:12])[0], 1234)
        self.assertEqual(first[12:], b"opus-frame-1")
        self.assertTrue(any("DAVE encrypt not ready" in line
                            for line in logs.output))
        # The next packet encrypts normally — the thread survived.
        second = client._get_voice_packet(b"opus-frame-2")
        self.assertEqual(second[12:], b"ENCRYPTED:opus-frame-2")
        # The fallback warning is logged once per client.
        with self.assertLogs("discord.ext.voice_recv.voice_client",
                             level="WARNING") as logs2:
            client._dave_encrypt_fallback_logged = False
            client._connection.dave_session = FlakyDave()
            client._get_voice_packet(b"opus-frame-3")
        self.assertEqual(len([l for l in logs2.output
                              if "DAVE encrypt not ready" in l]), 1)

    def test_normal_encrypt_path_unchanged(self):
        class GoodDave:
            def encrypt_opus(self, data):
                return b"ENCRYPTED:" + data

        client = self._client(GoodDave(), can_encrypt=True)
        packet = client._get_voice_packet(b"opus-frame")
        self.assertEqual(packet[12:], b"ENCRYPTED:opus-frame")

    def test_no_dave_session_passes_through(self):
        client = self._client(None, can_encrypt=False)
        packet = client._get_voice_packet(b"opus-frame")
        self.assertEqual(packet[12:], b"opus-frame")

    def test_can_encrypt_false_passes_through(self):
        class GoodDave:
            def encrypt_opus(self, data):
                raise AssertionError("must not be called")

        client = self._client(GoodDave(), can_encrypt=False)
        packet = client._get_voice_packet(b"opus-frame")
        self.assertEqual(packet[12:], b"opus-frame")


class TestUnknownSsrcHold(unittest.TestCase):
    """PacketRouter unknown-SSRC hold (item 5a): decoded frames
    whose SSRC is not yet mapped are held ~200 ms and flushed to
    the speaker once the mapping arrives, instead of being
    dropped (which clipped the leading name off Ben's first
    sentence)."""

    def _router(self):
        self.written = []
        self.ben = SimpleNamespace(id=999, name="Ben")
        sink = SimpleNamespace(
            voice_client=SimpleNamespace(
                guild=SimpleNamespace(
                    get_member=lambda uid: self.ben if uid == 999 else None),
                client=SimpleNamespace(get_user=lambda uid: None)),
            write=lambda user, data: self.written.append((user, data)))
        return PacketRouter(sink, SimpleNamespace())

    def _data(self, ssrc, source=None, pcm=b"pcm"):
        return VoiceData(SimpleNamespace(ssrc=ssrc), source, pcm=pcm)

    def test_unknown_frames_flush_on_first_known_frame(self):
        router = self._router()
        for i in range(3):
            router._route_data(self._data(111, None, pcm=f"pcm-{i}".encode()))
        self.assertEqual(self.written, [])  # held, not dropped
        router._route_data(self._data(111, self.ben, pcm=b"pcm-3"))
        self.assertEqual([d.pcm for _, d in self.written],
                         [b"pcm-0", b"pcm-1", b"pcm-2", b"pcm-3"])
        self.assertTrue(all(u is self.ben for u, _ in self.written))

    def test_set_user_id_flushes_held_frames(self):
        router = self._router()
        for i in range(2):
            router._route_data(self._data(222, None, pcm=f"pcm-{i}".encode()))
        self.assertEqual(self.written, [])
        router.set_user_id(222, 999)
        self.assertEqual([d.pcm for _, d in self.written],
                         [b"pcm-0", b"pcm-1"])
        self.assertTrue(all(u is self.ben for u, _ in self.written))

    def test_empty_pcm_frames_are_never_held(self):
        # A DAVE packet whose sender is unknown is undecryptable and
        # arrives with empty PCM — holding it would feed noise.
        router = self._router()
        router._route_data(self._data(333, None, pcm=b""))
        self.assertEqual(len(router._unknown_buffer), 0)
        self.assertEqual(self.written, [])

    def test_other_ssrc_frames_stay_held(self):
        router = self._router()
        router._route_data(self._data(111, None, pcm=b"pcm-a"))
        router._route_data(self._data(222, self.ben, pcm=b"pcm-b"))
        self.assertEqual([d.pcm for _, d in self.written], [b"pcm-b"])
        self.assertEqual(len(router._unknown_buffer), 1)
        router.set_user_id(111, 999)
        self.assertEqual([d.pcm for _, d in self.written],
                         [b"pcm-b", b"pcm-a"])

    def test_hold_is_capped_at_ten_frames(self):
        router = self._router()
        for i in range(12):
            router._route_data(self._data(444, None,
                                          pcm=f"pcm-{i}".encode()))
        self.assertEqual(len(router._unknown_buffer), 10)
        self.assertEqual(router._unknown_buffer[0].pcm, b"pcm-2")
        router.set_user_id(444, 999)
        self.assertEqual(len(self.written), 10)
        self.assertEqual(self.written[0][1].pcm, b"pcm-2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
