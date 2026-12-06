#!/usr/bin/env python3
"""Offline tests for presence + server-members features (phase 3).

Covers activity descriptions, member snapshots, server-question
detection/answering from fake guild data, the presence greeter's
cooldown rules, the intents being on in code, and the on_message /
on_presence_update wiring with fake Discord objects. No network, no
tokens. Run: .venv/bin/python test_presence.py
"""

import asyncio
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discord  # noqa: E402

import bot  # noqa: E402
import botchat  # noqa: E402
import presence  # noqa: E402


class FakeSpotify:
    """Spotify-shaped activity (real discord.Spotify needs gateway data)."""
    def __init__(self, title, artist):
        self.title = title
        self.artist = artist


def fake_member(member_id, name, status="online", activities=(), is_bot=False):
    return SimpleNamespace(
        id=member_id, name=name, display_name=name, status=status,
        activities=list(activities), activity=(activities[0] if activities else None),
        bot=is_bot, guild=None,
    )


def fake_guild(name, members):
    return SimpleNamespace(name=name, members=list(members),
                            fetch_members=None)


def main() -> int:
    failures = 0

    def check(label, cond, extra=""):
        nonlocal failures
        if cond:
            print(f"ok: {label}")
        else:
            failures += 1
            print(f"FAIL: {label} {extra}")

    # --- 1. describe_activity -------------------------------------------
    check("activity: Game", presence.describe_activity(
        fake_member(1, "Ben", activities=[discord.Game(name="Green Hell VR")]))
        == "playing Green Hell VR")
    check("activity: Streaming", presence.describe_activity(
        fake_member(1, "Ben", activities=[discord.Streaming(name="My Stream", url="https://x")]))
        == "streaming My Stream")
    check("activity: Spotify", presence.describe_activity(
        fake_member(1, "Ben", activities=[FakeSpotify("Song", "Artist")]))
        == "listening to Song by Artist")
    check("activity: CustomActivity", presence.describe_activity(
        fake_member(1, "Ben", activities=[discord.CustomActivity(name="Custom Status", state="vibing")]))
        == "vibing")
    check("activity: generic playing", presence.describe_activity(
        fake_member(1, "Ben", activities=[discord.Activity(name="Chess", type=discord.ActivityType.playing)]))
        == "playing Chess")
    check("activity: none", presence.describe_activity(
        fake_member(1, "Ben")) is None)

    # --- 2. member snapshot ----------------------------------------------
    members = [
        fake_member(999, "Ben", "online", [discord.Game(name="Green Hell VR")]),
        fake_member(2, "Gareth", "online"),
        fake_member(3, "Harry", "idle"),
        fake_member(4, "Ashley", "offline"),
        fake_member(5, "HelperBot", "online", is_bot=True),
    ]
    snap = presence.member_snapshot(members, "TestServer")
    check("snapshot: counts", snap["total"] == 5 and snap["humans"] == 4
          and snap["bots"] == 1 and snap["online_count"] == 3, repr(snap))
    check("snapshot: Ben carries activity",
          any("Ben (playing Green Hell VR)" in n for n in snap["online"]), repr(snap["online"]))

    # --- 3. question detection --------------------------------------------
    cases = [
        ("how many people are on the server?", ("count", None)),
        ("how many members does this server have?", ("count", None)),
        ("who's online?", ("who_online", None)),
        ("who is on the server?", ("who_online", None)),
        ("is anyone online?", ("who_online", None)),
        ("is Gareth online?", ("is_online", "gareth")),
        ("what is Gareth playing?", ("what_playing", "gareth")),
        ("what's Ben playing?", ("what_playing", "ben")),
        ("list the server members", ("list_members", None)),
        ("hello bot", None),
        ("what's the weather?", None),
        # 6 Dec 2026 gaps: "i am online", "what game ... on", and the
        # combined question Ben actually asked.
        ("am I online?", ("is_online", "am i")),
        ("do you know if I am online?", ("is_online", "am i")),
        ("what game am I on?", ("what_playing", "am i")),
        ("what game is Gareth on?", ("what_playing", "gareth")),
        ("Do you know if I am online and what game I am on if any",
         ("is_online", "am i")),
        ("list everyone on the server", ("list_members", None)),
        ("show all", ("list_members", None)),
        ("list all members", ("list_members", None)),
    ]
    for text, expected in cases:
        got = presence.detect_server_question(text)
        check(f"detect: {text!r}", got == expected, f"got {got!r}, want {expected!r}")

    # --- 4. answers from real member data ----------------------------------
    check("answer: count", presence.answer_server_question(
        members, "TestServer", "how many people are on the server?")
        == "There are 5 people on TestServer — 4 humans and 1 bot. 3 online right now.")
    who = presence.answer_server_question(members, "TestServer", "who's online?")
    check("answer: who's online (short summary, no dump)", who is not None
          and "3 online on TestServer" in who
          and "Ben (playing Green Hell VR)" in who
          and "Gareth" in who and "Harry" in who
          and "Ashley" not in who  # offline is never listed
          and "HelperBot" not in who  # bots are a count, not names
          and "1 bot online" in who
          and "list everyone" in who, repr(who))
    check("answer: list everyone (full list)", presence.answer_server_question(
        members, "TestServer", "list everyone on the server")
        == "Members of TestServer (5): Ben (playing Green Hell VR), Gareth, "
           "HelperBot, Harry, Ashley.")
    check("answer: combined question (online + game)", presence.answer_server_question(
        members, "TestServer",
        "Do you know if I am online and what game I am on if any")
        == "Ben is online, playing Green Hell VR.")
    check("answer: what game am I on", presence.answer_server_question(
        members, "TestServer", "what game am I on?")
        == "Ben is playing Green Hell VR.")
    check("answer: what game is Gareth on", presence.answer_server_question(
        members, "TestServer", "what game is Gareth on?")
        == "Gareth isn't playing anything right now.")

    # --- 4b. voice channels in the snapshot + summary ----------------------
    ben_voice = fake_member(999, "Ben", "online",
                            [discord.Game(name="Green Hell VR")])
    ben_voice.voice = SimpleNamespace(
        channel=SimpleNamespace(name="General"))
    members_voice = [ben_voice, fake_member(2, "Gareth", "online")]
    snap_voice = presence.member_snapshot(members_voice, "TestServer")
    check("snapshot: in voice", snap_voice["in_voice"] == ["Ben (in General)"],
          repr(snap_voice["in_voice"]))
    who_voice = presence.answer_server_question(
        members_voice, "TestServer", "who's online?")
    check("answer: who's online names the voice channel",
          who_voice is not None and "In voice: Ben (in General)." in who_voice,
          repr(who_voice))
    check("answer: is Gareth online", presence.answer_server_question(
        members, "TestServer", "is Gareth online?") == "Gareth is online.")
    check("answer: is Ashley online", presence.answer_server_question(
        members, "TestServer", "is Ashley online?") == "Ashley is offline right now.")
    check("answer: what is Ben playing", presence.answer_server_question(
        members, "TestServer", "what is Ben playing?")
        == "Ben is playing Green Hell VR.")
    check("answer: what is Gareth playing", presence.answer_server_question(
        members, "TestServer", "what is Gareth playing?")
        == "Gareth isn't playing anything right now.")
    check("answer: unknown person", presence.answer_server_question(
        members, "TestServer", "is Zorp online?")
        == "I don't see anyone called zorp on TestServer.")
    check("answer: not a question", presence.answer_server_question(
        members, "TestServer", "hello bot") is None)
    check("answer: me resolves to Ben", presence.answer_server_question(
        members, "TestServer", "what am i playing?", ben_display_name="Ben")
        == "Ben is playing Green Hell VR.")

    # --- 4c. "am I" resolves by the author's own record, never a name
    # search (6 Dec 2026, #bots-chat incident: "the one I am on" was
    # answered with "More than one match for Ben: Ben's Bot
    # (OpenClaw), Ben - VR and more Group Admin, Ender-3 Manager —
    # which one?"). With the author's member record passed in, the
    # question is answered about them directly.
    ben_admin = fake_member(999, "Ben - VR and more Group Admin", "online",
                            [discord.Game(name="Green Hell VR")])
    ben_bot = fake_member(11, "Ben's Bot (OpenClaw)", "online", is_bot=True)
    ender = fake_member(12, "Ender-3 Manager (Currently)", "online")
    ender.name = "ben_ender"  # username matches "ben" too, like live
    incident_members = [ben_admin, ben_bot, ender,
                        fake_member(2, "Gareth", "online")]
    check("answer: 'am I online' with author record answers about the author",
          presence.answer_server_question(
              incident_members, "TestServer", "am I online?",
              author_member=ben_admin)
          == "Ben - VR and more Group Admin is online, playing Green Hell VR.")
    check("answer: 'what game am I on' with author record answers about the author",
          presence.answer_server_question(
              incident_members, "TestServer", "what game am I on?",
              author_member=ben_admin)
          == "Ben - VR and more Group Admin is playing Green Hell VR.")
    check("answer: 'am I online' with an offline author says offline",
          presence.answer_server_question(
              incident_members, "TestServer", "am I online?",
              author_member=fake_member(999, "Ben - VR and more Group Admin",
                                        "offline"))
          == "Ben - VR and more Group Admin is offline right now.")
    check("answer: other people still resolve by name when author passed",
          presence.answer_server_question(
              incident_members, "TestServer", "is Gareth online?",
              author_member=ben_admin) == "Gareth is online.")
    check("answer: without the author record the ambiguous name still asks",
          presence.answer_server_question(
              incident_members, "TestServer", "am I online?")
          == "More than one match for Ben: Ben - VR and more Group Admin, "
             "Ben's Bot (OpenClaw), Ender-3 Manager (Currently) — which one?")

    # --- 5. greeter cooldown rules -----------------------------------------
    greeter = presence.PresenceGreeter(cooldown_seconds=3600)
    ben_off = fake_member(999, "Ben", "offline")
    ben_on = fake_member(999, "Ben", "online")
    ben_game = fake_member(999, "Ben", "online", [discord.Game(name="Green Hell VR")])
    ben_game2 = fake_member(999, "Ben", "online", [discord.Game(name="Beat Saber")])
    other_on = fake_member(2, "Gareth", "online")
    other_off = fake_member(2, "Gareth", "offline")

    check("greeter: offline->online greets",
          greeter.check(ben_off, ben_on, "999", now=1000.0) == ("online", None))
    check("greeter: same online event within cooldown -> none",
          greeter.check(ben_off, ben_on, "999", now=1100.0) is None)
    check("greeter: new game greets",
          greeter.check(ben_on, ben_game, "999", now=1200.0)
          == ("game", "playing Green Hell VR"))
    check("greeter: same game again within cooldown -> none",
          greeter.check(ben_on, ben_game, "999", now=1300.0) is None)
    check("greeter: different game greets",
          greeter.check(ben_game, ben_game2, "999", now=1400.0)
          == ("game", "playing Beat Saber"))
    check("greeter: online again after cooldown -> greets",
          greeter.check(ben_off, ben_on, "999", now=1000.0 + 3600.0) == ("online", None))
    check("greeter: non-Ben never greets",
          greeter.check(other_off, other_on, "999", now=2000.0) is None)
    check("greeter: going offline never greets",
          greeter.check(ben_on, ben_off, "999", now=2000.0) is None)
    check("greeter: OtherBot line", "playing Green Hell VR" in
          presence.PresenceGreeter.greet_line("otherbot", "game", "playing Green Hell VR"))
    check("greeter: Jarvis line calls Ben sir",
          "sir" in presence.PresenceGreeter.greet_line("jarvis", "game", "playing Green Hell VR"))

    # --- 5b. game_description: only a REAL game counts ------------------
    # (Custom Status is never a game, however it arrives; neither is
    # listening / watching / streaming / competing.)
    check("game_description: Game", presence.game_description(
        fake_member(1, "Ben", activities=[discord.Game(name="Green Hell VR")]))
        == "playing Green Hell VR")
    check("game_description: generic playing", presence.game_description(
        fake_member(1, "Ben", activities=[discord.Activity(name="Chess", type=discord.ActivityType.playing)]))
        == "playing Chess")
    check("game_description: CustomActivity with state is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[discord.CustomActivity(name="Custom Status", state="vibing")])) is None)
    check("game_description: CustomActivity without state is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[discord.CustomActivity(name="Custom Status")])) is None)
    check("game_description: activity NAMED Custom Status is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[discord.Activity(name="Custom Status", type=discord.ActivityType.playing)])) is None)
    check("game_description: activity named custom status (lowercase) is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[discord.Game(name="custom status")])) is None)
    check("game_description: listening is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[discord.Activity(name="Chess", type=discord.ActivityType.listening)])) is None)
    check("game_description: streaming is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[discord.Streaming(name="My Stream", url="https://x")])) is None)
    check("game_description: Spotify is not a game",
          presence.game_description(
              fake_member(1, "Ben", activities=[FakeSpotify("Song", "Artist")])) is None)
    check("game_description: none", presence.game_description(
        fake_member(1, "Ben")) is None)

    # --- 5c. greeter: Custom Status / non-games never greet; coming
    # online with a game active gets ONE greeting, not two.
    greeter2 = presence.PresenceGreeter(cooldown_seconds=3600)
    ben_custom = fake_member(999, "Ben", "online",
                             [discord.CustomActivity(name="Custom Status", state="vibing")])
    ben_listening = fake_member(999, "Ben", "online",
                                [discord.Activity(name="Music", type=discord.ActivityType.listening)])
    ben_on_game = fake_member(999, "Ben", "online", [discord.Game(name="Green Hell VR")])
    check("greeter: Custom Status never greets",
          greeter2.check(ben_on, ben_custom, "999", now=3000.0) is None)
    check("greeter: listening never greets",
          greeter2.check(ben_on, ben_listening, "999", now=3100.0) is None)
    check("greeter: online with a game active greets once (online)",
          greeter2.check(ben_off, ben_on_game, "999", now=3200.0) == ("online", None))
    check("greeter: same arrival's game update does not greet again",
          greeter2.check(ben_on, ben_on_game, "999", now=3230.0) is None)
    check("greeter: a different game later still greets",
          greeter2.check(ben_on_game, ben_game2, "999", now=3400.0)
          == ("game", "playing Beat Saber"))
    cfg = bot.load_config()
    cfg["ben_discord_id"] = "999"
    client = bot.BridgeBot(cfg, "otherbot")
    check("intents: presences on", client.intents.presences is True)
    check("intents: members on", client.intents.members is True)
    check("intents: message_content on", client.intents.message_content is True)

    # --- 7. on_message answers a server question (no Gemini). Server
    # questions need addressing too (6 Dec 2026 rule): "OtherBot, how
    # many ..." works, the bare question is ignored.
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("otherbot")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-otherbot.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-otherbot.md"
        bot.PATHS["state"] = Path(tmp) / "state-otherbot.json"
        client = bot.BridgeBot(cfg, "otherbot")
        client.gemini_key = ""
        client._connection.user = SimpleNamespace(id=12345)
        sent = []

        async def _send(text, _store=sent):
            _store.append(text)

        guild = fake_guild("TestServer", members)
        msg = SimpleNamespace(
            id=1001,
            author=SimpleNamespace(bot=False, id=999, voice=None),
            guild=guild, channel=SimpleNamespace(name="general", id=123, send=_send),
            content="OtherBot, how many people are on the server?",
            mentions=[], attachments=[],
            add_reaction=lambda emoji: asyncio.sleep(0),
        )
        asyncio.run(client.on_message(msg))
        check("on_message: server count answered from live data",
              sent and "There are 5 people on TestServer" in sent[0], repr(sent))
        inbox = bot.PATHS["inbox"].read_text() if bot.PATHS["inbox"].exists() else ""
        check("on_message: question + reply logged in inbox",
              "how many people are on the server?" in inbox and "There are 5 people" in inbox)
        before = inbox
        sent.clear()
        msg2 = SimpleNamespace(
            id=1002,
            author=SimpleNamespace(bot=False, id=999, voice=None),
            guild=guild, channel=SimpleNamespace(name="general", id=123, send=_send),
            content="how many people are on the server?",
            mentions=[], attachments=[],
            add_reaction=lambda emoji: asyncio.sleep(0),
        )
        asyncio.run(client.on_message(msg2))
        inbox = bot.PATHS["inbox"].read_text() if bot.PATHS["inbox"].exists() else ""
        check("on_message: bare server question ignored (no addressing)",
              sent == [] and inbox == before, repr(sent))

    # --- 8. on_presence_update greets Ben by DM, once ------------------------
    # Greetings are OFF by default: nothing is sent until /greetings
    # turns them on (botchat state, per bot).
    with tempfile.TemporaryDirectory() as tmp:
        bot.init_paths("jarvis")
        bot.PATHS["inbox"] = Path(tmp) / "inbox-jarvis.md"
        bot.PATHS["outbox"] = Path(tmp) / "outbox-jarvis.md"
        bot.PATHS["state"] = Path(tmp) / "state-jarvis.json"
        client = bot.BridgeBot(cfg, "jarvis")
        client.gemini_key = ""
        client._connection.user = SimpleNamespace(id=12345)
        dms = []

        async def _fetch_user(uid):
            class _U:
                async def send(self, text):
                    dms.append(text)
            return _U()

        client.fetch_user = _fetch_user
        asyncio.run(client.on_presence_update(ben_off, ben_on))
        check("presence_update: greetings off by default -> no DM", len(dms) == 0, repr(dms))
        botchat.set_greetings(bot.bridge_dir(), True)
        asyncio.run(client.on_presence_update(ben_off, ben_on))
        check("presence_update: Ben back online -> DM greeting, Jarvis in character",
              len(dms) == 1 and "sir" in dms[0], repr(dms))
        # The game update arriving moments after coming online is the
        # SAME arrival — one greeting, not two.
        asyncio.run(client.on_presence_update(ben_on, ben_game))
        check("presence_update: game with the same arrival -> no second DM",
              len(dms) == 1, repr(dms))
        # A game started later (fresh greeter, so the arrival window
        # is past) still greets about the game.
        client.presence_greeter = presence.PresenceGreeter()
        asyncio.run(client.on_presence_update(ben_on, ben_game))
        check("presence_update: Ben starts game -> DM greeting about the game",
              len(dms) == 2 and "Green Hell VR" in dms[1], repr(dms))
        asyncio.run(client.on_presence_update(ben_on, ben_game))
        check("presence_update: same game again -> no second DM", len(dms) == 2)
        asyncio.run(client.on_presence_update(other_off, other_on))
        check("presence_update: non-Ben -> no DM", len(dms) == 2)
        inbox = bot.PATHS["inbox"].read_text() if bot.PATHS["inbox"].exists() else ""
        check("presence_update: greeting logged in inbox",
              "[presence]" in inbox and "Green Hell VR" in inbox)

    # --- 9. per-bot status line (on_ready via change_presence) --------------
    check("status: playing maps to Game",
          isinstance(bot.status_activity({"status_activity": {"type": "playing", "name": "in VR worlds"}}),
                       discord.Game))
    _act = bot.status_activity({"status_activity": {"type": "playing", "name": "in VR worlds"}})
    check("status: playing name kept", _act is not None and _act.name == "in VR worlds"
          and str(_act.type) == "ActivityType.playing")
    _act = bot.status_activity({"status_activity": {"type": "listening", "name": "sir"}})
    check("status: listening reads as Listening to sir", _act is not None
          and _act.name == "sir" and str(_act.type) == "ActivityType.listening")
    check("status: watching works",
          str(bot.status_activity({"status_activity": {"type": "watching", "name": "the server"}}).type)
          == "ActivityType.watching")
    check("status: unknown type -> None",
          bot.status_activity({"status_activity": {"type": "dancing", "name": "x"}}) is None)
    check("status: missing name -> None",
          bot.status_activity({"status_activity": {"type": "playing", "name": "  "}}) is None)
    check("status: no status_activity key -> None",
          bot.status_activity({}) is None)

    async def _on_ready_case(bot_name, want_type, want_name):
        cfg2 = bot.load_config()
        cfg2["ben_discord_id"] = "999"
        client2 = bot.BridgeBot(cfg2, bot_name)
        client2._connection.user = SimpleNamespace(id=12345)
        seen = {}

        async def _change_presence(*, activity=None, **_kw):
            seen["activity"] = activity

        client2.change_presence = _change_presence
        await client2.on_ready()
        act = seen.get("activity")
        return (act is not None and str(act.type) == want_type
                and act.name == want_name)

    check("status: OtherBot on_ready sets Playing in VR worlds",
          asyncio.run(_on_ready_case("otherbot", "ActivityType.playing", "in VR worlds")))
    check("status: Jarvis on_ready sets Listening to sir",
          asyncio.run(_on_ready_case("jarvis", "ActivityType.listening", "sir")))

    print(f"{'ALL TESTS PASSED' if failures == 0 else 'FAILURES: ' + str(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
