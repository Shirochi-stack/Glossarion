"""authgem/ on the Gemini app (gemini.google.com), sent from inside a signed-in page.

Response frames below are trimmed copies of what gemini.google.com sent on 2026-11-23."""
import base64
import json
import re
from contextlib import contextmanager

import pytest

import authgem_auth as auth
import settings_rules
import unified_api_client as api


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    for name in ("TRANSLATION_CANCELLED", "ENABLE_IMAGE_OUTPUT_MODE", "BATCH_TRANSLATION", "LOG_STREAM_CHUNKS",
                 "STREAM_THINKING_LOGS", "ALLOW_AUTHGPT_BATCH_STREAM_LOGS"):
        monkeypatch.delenv(name, raising=False)
    auth._cancel_event.clear()
    monkeypatch.setattr(api, "_save_outgoing_request", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(api, "_save_incoming_response", lambda *a, **kw: None, raising=False)
    auth.reset_web_session()
    yield
    auth._cancel_event.clear()
    auth.set_web_session_probe(None)
    auth.reset_web_session()


COMPACT = (",", ":")  # the Gemini app sends compact JSON


def answer_frame(text, chat_id="c_f25d9ecb07f4bcdd", model_id="56fdd199312815e2", label="4 Hydrogen",
                 thoughts=None):
    candidate = ["rc_1", [text], None, None, None, None, None, None, None, None, None, None, None, None,
                 None, None, model_id, None, None, label, True]
    if thoughts is not None:  # the thought summary rides in slot 37, as the Gemini app sends it
        candidate += [None] * (38 - len(candidate))
        candidate[37] = [thoughts, [[thoughts, "", "", ""]]]
    inner = [None, [chat_id, "r_1"], None, None, [candidate]]
    return json.dumps([["wrb.fr", None, json.dumps(inner, separators=COMPACT)]], separators=COMPACT)


KEEPALIVE = '[["wrb.fr",null,"[{\\"37\\":[0]}]"]]'
HEADLINE = ('[["wrb.fr",null,"[null,[\\"c_1\\",\\"r_1\\"],{\\"7\\":[null,null,null,null,null,'
            '[\\"Translating Korean to English\\"]],\\"44\\":true}]"]]')


# ---------------------------------------------------------------- parsing

def test_model_names_come_from_picker_labels():
    assert auth.web_model_name("4 Neon") == "gemini-4-neon"
    assert auth.web_model_name("Auto") == "auto"
    assert auth.web_model_name("gemini-4-carbon") == "gemini-4-carbon"


def test_picker_rpc_payload_lists_every_model():
    caps = [2, 140, 3]
    payload = [1, [False], False, None, None, None, True, None, None, None, None, None, False, False, None, [
        ["8c46e95b1a07cecc", "Auto", "Adapts to your needs", caps, 2, None, [], False, "", 1, "Auto"],
        ["56fdd199312815e2", "4 Hydrogen", "4 Hydrogen", caps, 2, None, [], False, "", 20, "4 Hydrogen"],
        ["e6fa609c3fa255c0", "Neon", "4 Neon", caps, 2, None, [], True, "Neon4p0", 4, "4 Neon"],
        ["95a4c0abcba24364", "Carbon", "4 Carbon", caps, 2, None, None, False, "", 4, "4 Carbon"],
    ]]
    assert auth._parse_web_models(payload) == {
        "auto": ("8c46e95b1a07cecc", "Auto"),
        "gemini-4-hydrogen": ("56fdd199312815e2", "4 Hydrogen"),
        "gemini-4-neon": ("e6fa609c3fa255c0", "4 Neon"),
        "gemini-4-carbon": ("95a4c0abcba24364", "4 Carbon"),
    }


def test_poll_marks_every_selectable_picker_row_and_not_the_locked_one(monkeypatch):
    """The picker list of an account without 4 Carbon (2026-12-12): Auto, 4 Hydrogen and 4 Neon (a mode,
    "Neon4p0") are rows; locked Carbon is not in the list; the Thinking level and tool menus are no rows."""
    caps = [2, 140, 3]
    payload = [1, [False], False, None, None, None, True, None, None, None, None, None, False, False, None, [
        ["8c46e95b1a07cecc", "Auto", "Adapts to your needs", caps, 2, None, [], False, "", 1, "Auto", "Auto",
         "Adapts to your needs", None, None, False, "", 6, [], "Auto"],
        ["56fdd199312815e2", "4 Hydrogen", "4 Hydrogen", caps, 2, None, [], False, "", 20, "4 Hydrogen",
         "Everyday help", "4 Hydrogen", None, None, False, "", 1, [], "4 Hydrogen"],
        ["e6fa609c3fa255c0", "Neon", "4 Neon", caps, 2, None, ["95a4c0abcba24364"], True, "Neon4p0", 4, "Neon",
         "Deeper analysis", "4 Neon", None, None, True, "Neon4p0", 3, [], "4 Neon"],
    ], [8, 0, 38], caps, "", [
        [14, 248, 1, "Thinking level", "Thinking level", None, "Thinking level",
         [[1, 248, True, "Low", "Fast and efficient"], [2, 248, None, "Medium", "Balanced depth"],
          [3, 248, None, "High", "Extra thorough"]]],
    ]]

    @contextmanager
    def open_page(cancel_check=None):
        yield object()

    monkeypatch.setattr(auth, "_open_web_page", open_page)
    monkeypatch.setattr(auth, "_web_rpc", lambda page, rpcid, body, timeout=30.0: payload)
    assert auth.fetch_web_models() == ["auto", "gemini-4-hydrogen", "gemini-4-neon"]


def test_answer_frames_arrive_in_pieces_and_keep_text_chat_and_served_model():
    reader = auth._WebAnswer()
    stream = "\n".join([")]}'", "", "5470", answer_frame("o"), "120", answer_frame("ok"),
                        '[["di",294],["af.httprm",294,"-1",22]]'])
    for start in range(0, len(stream), 7):  # the page hands over arbitrary slices
        reader.feed(stream[start:start + 7])
    reader.close()
    assert reader.text == "ok"
    assert reader.chat_id == "c_f25d9ecb07f4bcdd"
    assert reader.served == "4 Hydrogen"


@pytest.mark.parametrize("joined, kept", [
    # chapter 49 of a real run: the first copy stops mid-sentence, the whole answer follows
    ("<html><body><h1>Blooming Feelings</h1><p>An overwhelming score.<br/></p>"
     "<p> Moyong Un was utterly flustered<html><body><h1>Blooming Emotions</h1><p>A score.</p></body></html>",
     "<html><body><h1>Blooming Emotions</h1><p>A score.</p></body></html>"),
    # cut inside a tag, and the restart opens with <body> only
    ("<html><body><h1>A</h1><p>The next evening.<br/></p><p>​<br<html><body><h1>A</h1><p>Done.</p>",
     "<html><body><h1>A</h1><p>Done.</p>"),
    ("<body><h1>B</h1><p>Thank you!!<br/></p><p> ​<br/><body><h1>B</h1><p>Done.</p>",
     "<body><h1>B</h1><p>Done.</p>"),
])
def test_an_answer_started_over_keeps_only_the_last_copy(joined, kept):
    assert auth._drop_restarted_answer(joined) == (kept, True)


@pytest.mark.parametrize("answer", [
    "<html><body><h1>A</h1><p>Text.</p></body></html>",
    "```html\n<html>\n<body>\n<h1>A</h1><p>Text.</p></body></html>\n```",
    "Plain text with no markup.",
    "<p>One</p><h1>Two headers</h1><p>are not a restart.</p>",
])
def test_a_single_answer_is_kept_whole(answer):
    assert auth._drop_restarted_answer(answer) == (answer, False)


def test_empty_answer_frame_keeps_its_error_codes():
    reader = auth._WebAnswer()
    reader.feed(json.dumps([["wrb.fr", None, None, None, None, [8, None, None, [[1, [1037]]]]]]) + "\n")
    assert reader.text == "" and 1037 in reader.codes


# ---------------------------------------------------------------- the live log

def run_log(lines, **toggles):
    seen = []
    log = auth._WebStreamLog(seen.append, log_stream=toggles.get("log_stream", True),
                             stream_thinking=toggles.get("stream_thinking", True))
    reader = auth._WebAnswer(log)
    for line in lines:
        reader.feed(line + "\n")
    reader.close()
    return seen


def test_thinking_keepalives_and_headline_then_the_answer_line_by_line():
    seen = run_log([KEEPALIVE, KEEPALIVE, HEADLINE, answer_frame("<p>One.</p><p>Tw"),
                    answer_frame("<p>One.</p><p>Two.</p>\n<p>Three")])
    assert seen[0] == "🧠 [authgem] Thinking..."
    assert sum("still thinking" in s for s in seen) == 2
    assert "    **Translating Korean to English**" in seen
    assert any(s.startswith("🧠 [authgem] Thinking complete") for s in seen)
    assert seen[-3:] == ["<p>One.</p>", "<p>Two.</p>", "<p>Three"]


def test_thought_summary_is_logged_once_before_the_answer():
    summary = "**Evaluated prime divisibility**\n\nTested division of 221 by primes up to fifteen."
    seen = run_log([HEADLINE, answer_frame("", thoughts=[summary]),
                    answer_frame("<p>Not prime.</p>", thoughts=[summary]),
                    answer_frame("<p>Not prime.</p><p>13 × 17</p>", thoughts=[summary])])
    assert seen[:4] == ["🧠 [authgem] Thinking...", "    **Translating Korean to English**",
                        "    **Evaluated prime divisibility**", "    Tested division of 221 by primes up to fifteen."]
    assert seen[4].startswith("🧠 [authgem] Thinking complete")
    assert seen[-2:] == ["<p>Not prime.</p>", "<p>13 × 17</p>"]
    assert sum("Evaluated prime divisibility" in s for s in seen) == 1


def test_thought_summary_steps_and_the_thinking_toggle():
    seen = run_log([answer_frame("", thoughts=["**One**", "**Two**"]), answer_frame("<p>A</p>")])
    assert seen[:3] == ["🧠 [authgem] Thinking...", "    **One**", "    **Two**"]
    off = run_log([answer_frame("", thoughts=["**One**"]), answer_frame("<p>A</p>")], stream_thinking=False)
    assert off == ["<p>A</p>"]


def test_thinking_toggle_off_keeps_the_answer_lines():
    seen = run_log([KEEPALIVE, answer_frame("<p>A</p><p>B</p>")], stream_thinking=False)
    assert seen == ["<p>A</p>", "<p>B</p>"]


def test_stream_log_toggle_off_logs_nothing():
    assert run_log([KEEPALIVE, answer_frame("<p>A</p>")], log_stream=False) == []


def test_batch_mode_uses_the_forced_stream_batch_toggle(monkeypatch):
    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    assert auth._web_stream_log(print).log_stream is False
    monkeypatch.setenv("ALLOW_AUTHGPT_BATCH_STREAM_LOGS", "1")
    assert auth._web_stream_log(print).log_stream is True


# ---------------------------------------------------------------- the page

class ScriptedPage:
    """``run_js`` of a gemini.google.com page: tokens, and fetch jobs whose body arrives in ``chunks``."""

    def __init__(self, chunks=(), status=200, tokens=None):
        self.chunks = list(chunks)
        self.status = status
        self.tokens = tokens if tokens is not None else {"at": "AT", "bl": "boq", "sid": "1", "push": "feeds/x",
                                                         "host": "gemini.google.com", "ready": "complete"}
        self.started = []
        self.aborted = 0

    def run_js(self, expression):
        if "WIZ_global_data" in expression:
            return json.dumps(self.tokens)
        if "AbortController" in expression:
            spec = json.loads(expression.split("const spec = ", 1)[1].split(";\n", 1)[0])
            self.started.append(spec)
            return "1"
        if ".splice(0)" in expression:
            piece = self.chunks.pop(0) if self.chunks else ""
            return json.dumps({"c": piece, "done": not self.chunks, "status": self.status, "error": ""})
        if "ctl.abort()" in expression:
            self.aborted += 1
            return True
        raise AssertionError(expression[:80])


def web_page(scripted):
    page = auth._WebPage(scripted.run_js, lambda ms: None)
    page.load_tokens()
    return page


def test_post_streams_the_job_and_sends_the_page_tokens():
    scripted = ScriptedPage(chunks=["a", "b", "c"])
    page = web_page(scripted)
    seen = []
    assert page.post("https://gemini.google.com/x?y=1", body="f=1", headers={"H": "1"}, on_text=seen.append) == "abc"
    assert seen == ["a", "b", "c"]
    (spec,) = scripted.started
    assert spec == {"url": "https://gemini.google.com/x?y=1", "body": "f=1", "headers": {"H": "1"}, "file": None}
    assert page.at == "AT" and "bl=boq" in page.query() and "f.sid=1" in page.query()


def test_post_maps_http_status_to_sign_in_and_rate_limit():
    with pytest.raises(auth.GeminiWebError) as caught:
        web_page(ScriptedPage(chunks=["x"], status=403)).post("https://gemini.google.com/x")
    assert caught.value.kind == "auth_error"
    with pytest.raises(RuntimeError, match="429"):
        web_page(ScriptedPage(chunks=["x"], status=429)).post("https://gemini.google.com/x")


def test_stop_aborts_the_job_in_the_page():
    scripted = ScriptedPage(chunks=["a", "b"])
    page = web_page(scripted)

    def stop(_chunk):
        auth.cancel_stream()

    with pytest.raises(RuntimeError, match="cancelled"):
        page.post("https://gemini.google.com/x", on_text=stop)
    assert scripted.aborted == 1


def test_a_signed_out_page_is_a_sign_in_error():
    scripted = ScriptedPage(tokens={"at": "", "bl": "boq", "host": "gemini.google.com", "ready": "complete"})
    with pytest.raises(auth.GeminiWebError) as caught:
        web_page(scripted)
    assert caught.value.kind == "auth_error"
    redirected = ScriptedPage(tokens={"at": "", "host": "accounts.google.com", "ready": "complete"})
    with pytest.raises(auth.GeminiWebError):
        web_page(redirected)


def test_the_account_chooser_token_is_not_a_gemini_session():
    # issue 319: Google's sign-in page has a WIZ token of its own; a request sent from it fails with
    # "Failed to fetch" (cross-origin), so it must read as a signed-out session
    chooser = ScriptedPage(tokens={"at": "AAlqD0I:1", "bl": "boq_identityfrontendauthuiserver", "sid": "-5",
                                   "host": "accounts.google.com", "ready": "complete"})
    with pytest.raises(auth.GeminiWebError) as caught:
        web_page(chooser)
    assert caught.value.kind == "auth_error" and chooser.started == []


class LoginWindow:
    """The visible Google Login page: cookies appear, then the pages it shows (one per evaluate)."""

    def __init__(self, states):
        self.states = list(states)
        self.navigated = []

    def call(self, method, params=None):
        if method == "Network.getCookies":
            return {"cookies": [{"name": "SID", "value": "x"}]}
        if method == "Page.navigate":
            self.navigated.append(params["url"])
        return {}

    def evaluate(self, _expression):
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        if isinstance(state, Exception):
            raise state
        return json.dumps(state)


def _login(monkeypatch, window):
    import contextlib
    import gemini_free

    @contextlib.contextmanager
    def open_interactive(_cancel_check):
        yield window

    monkeypatch.setattr(gemini_free._LEASES, "open_interactive", open_interactive)
    monkeypatch.setattr(gemini_free, "_mark_session", lambda on: None)
    monkeypatch.setattr(gemini_free.time, "sleep", lambda s: None)
    logs = []
    gemini_free.login(logs.append)
    return gemini_free, logs


def test_google_login_finishes_on_the_gemini_app_in_the_same_window(monkeypatch):
    window = LoginWindow([{"host": "accounts.google.com", "ready": "loading"},
                          {"host": "www.google.com", "ready": "complete"},
                          {"host": "accounts.google.com", "ready": "complete"},  # account chooser: user picks
                          {"host": "gemini.google.com", "ready": "complete", "at": True, "app": True}])
    gemini_free, logs = _login(monkeypatch, window)
    assert window.navigated[-1] == gemini_free.GEMINI_APP_URL
    assert window.states == [window.states[-1]] and logs[-1] == "Gemini Free: Google session saved."
    assert not any("did not open signed in" in line for line in logs)


def test_google_login_still_saves_when_the_gemini_app_stays_signed_out(monkeypatch):
    clock = iter(range(0, 10_000, 1))
    window = LoginWindow([{"host": "www.google.com", "ready": "complete"},
                          {"host": "gemini.google.com", "ready": "complete", "at": False, "app": True}])
    import gemini_free
    monkeypatch.setattr(gemini_free.time, "monotonic", lambda: float(next(clock)))
    gemini_free, logs = _login(monkeypatch, window)
    assert any("did not open signed in" in line for line in logs) and logs[-1].endswith("session saved.")


def test_login_waits_for_another_program_and_logout_does_not(monkeypatch, tmp_path):
    import cdp_browser
    import gemini_free

    marks, launches, told = [], [], []
    monkeypatch.setattr(gemini_free, "profile_dir", lambda: tmp_path)
    monkeypatch.setattr(gemini_free, "_mark_session", marks.append)
    monkeypatch.setattr(gemini_free, "_browser_binary", lambda: "chrome")
    monkeypatch.setattr(cdp_browser, "profile_in_use", lambda profile: True)
    monkeypatch.setattr(cdp_browser, "profile_user", lambda profile: "python.exe (draw.py)")

    class HandedOver:   # Chrome gives its page to the browser that holds the profile and ends
        def __init__(self, *args, **kwargs):
            launches.append(args)

        def poll(self):
            return 0

        def __getattr__(self, name):
            return lambda *args, **kwargs: 0

    monkeypatch.setattr(cdp_browser.subprocess, "Popen", HandedOver)
    with pytest.raises(gemini_free.AIModeError) as error:
        gemini_free.login(print, cancel_check=lambda: bool(told), on_wait=told.append)
    assert error.value.kind == gemini_free.KIND_CANCELLED
    assert len(told) == len(launches) == 1 and "python.exe (draw.py) is using" in told[0]
    warning = gemini_free.logout_warning()
    assert warning.startswith("python.exe (draw.py) is using") and "close that program first" in warning
    monkeypatch.setattr(cdp_browser, "profile_user", lambda profile: "")
    assert gemini_free.logout_warning().startswith("Another program is using")
    with pytest.raises(gemini_free.AIModeError, match="removed at your next sign-in"):
        gemini_free.logout()
    assert marks == [False] and len(launches) == 1
    monkeypatch.setattr(cdp_browser, "profile_in_use", lambda profile: False)
    assert gemini_free.logout_warning() == ""
    monkeypatch.setattr(cdp_browser, "profile_in_use", lambda profile: True)
    # a request that waits for that program ends when the user logs out
    signed_in = [True, True, False]
    monkeypatch.setattr(gemini_free, "has_session", lambda: signed_in.pop(0) if len(signed_in) > 1 else signed_in[0])
    with pytest.raises(gemini_free.AIModeError) as error:
        with gemini_free.signed_in_tab("https://gemini.google.com/app"):
            pass
    assert error.value.kind == gemini_free.KIND_SIGN_IN


def _closed_browser(monkeypatch, in_use):
    import contextlib
    import gemini_free

    @contextlib.contextmanager
    def closed(*_a, **_kw):
        exc = gemini_free.AIModeError("The Gemini Free browser closed.", gemini_free.KIND_BROWSER)
        if in_use:
            exc.profile_in_use = True
        raise exc
        yield

    monkeypatch.setattr(gemini_free, "signed_in_tab", closed)
    with pytest.raises(auth.GeminiWebError) as caught:
        with auth._open_web_page():
            pass
    return caught.value


def test_a_browser_held_by_another_glossarion_is_an_authgem_error_that_is_not_retried(monkeypatch):
    error = _closed_browser(monkeypatch, in_use=True)
    assert error.kind == "browser_error"
    assert "authgem/" in str(error) and "Gemini Free" not in str(error)


def test_any_other_browser_failure_is_retried(monkeypatch):
    error = _closed_browser(monkeypatch, in_use=False)
    assert error.kind == "api_error" and "another Glossarion" not in str(error)


def test_image_upload_sends_the_file_from_the_page():
    scripted = ScriptedPage(chunks=["/contrib_service/ttl_1d/abc"])
    page = web_page(scripted)
    part = auth._upload_web_image(page, {"b64": "AAAA", "mime": "image/png", "name": "image1.png"}, 30)
    assert part == [["/contrib_service/ttl_1d/abc", 1], "image1.png"]
    spec = scripted.started[0]
    assert spec["file"] == {"b64": "AAAA", "mime": "image/png", "name": "image1.png"}
    assert spec["headers"]["Push-ID"] == "feeds/x"


# ---------------------------------------------------------------- sending

@pytest.fixture
def fake_app(monkeypatch):
    state = {"frames": [], "sent": [], "deleted": []}
    page = object()

    @contextmanager
    def open_page(cancel_check=None):
        yield page

    def generate(pg, prompt, images, model_id, timeout, log, thinking="high", expect="", on_served=None):
        state["sent"].append({"prompt": prompt, "model_id": model_id, "images": images, "thinking": thinking,
                              "expect": expect})
        reader = auth._WebAnswer(on_served=on_served)
        for frame in state["frames"]:
            reader.feed(frame + "\n")
        reader.close()
        return reader

    monkeypatch.setattr(auth, "_open_web_page", open_page)
    monkeypatch.setattr(auth, "_web_models", lambda pg: dict(auth.GEMINI_WEB_KNOWN_MODELS))
    monkeypatch.setattr(auth, "_web_generate", generate)
    monkeypatch.setattr(auth, "_delete_web_chat", lambda pg, chat_id: state["deleted"].append(chat_id))
    return state


def test_send_flattens_messages_picks_the_model_and_deletes_the_chat(fake_app):
    fake_app["frames"] = [answer_frame("The weather is nice today.", model_id="95a4c0abcba24364", label="4 Carbon")]
    reply = auth.send_chat_completion_web(
        [{"role": "system", "content": "You are a translator."}, {"role": "user", "content": "오늘은 날씨가 좋네요."}],
        model="gemini-4-carbon")
    assert reply["content"] == "The weather is nice today." and reply["model"] == "4 Carbon"
    assert fake_app["sent"][0]["model_id"] == "95a4c0abcba24364"
    assert fake_app["sent"][0]["prompt"] == "[system]\nYou are a translator.\n\n[user]\n오늘은 날씨가 좋네요."
    assert fake_app["deleted"] == ["c_f25d9ecb07f4bcdd"]


@pytest.mark.parametrize("env,expected", [
    ({}, "high"),  # the Gemini thinking level's default
    ({"GEMINI_THINKING_LEVEL": "medium"}, "medium"),
    ({"GEMINI_THINKING_LEVEL": "low"}, "low"),
    ({"GEMINI_THINKING_LEVEL": "minimal"}, "low"),  # the app has no minimal
    ({"ENABLE_GEMINI_THINKING": "0", "GEMINI_THINKING_LEVEL": "high"}, "low"),  # no off: its lightest level
    ({"THINKING_BUDGET": "0", "GEMINI_THINKING_LEVEL": "high"}, "high"),  # a budget is for Gemini 2.5
    ({"GEMINI_THINKING_LEVEL": "nonsense"}, "high"),
])
def test_the_gemini_thinking_settings_pick_the_app_thinking_level(monkeypatch, fake_app, env, expected):
    for name in ("ENABLE_GEMINI_THINKING", "THINKING_BUDGET", "GEMINI_THINKING_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    fake_app["frames"] = [answer_frame("ok", model_id="95a4c0abcba24364", label="4 Carbon")]
    auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-carbon")
    assert fake_app["sent"][-1]["thinking"] == expected


# ---------------------------------------------------------------- 4 Neon and failed answers

NEON_ID = "e6fa609c3fa255c0"


def test_4_neon_goes_through_streamgenerate_like_hydrogen(fake_app):
    """4 Neon is one more picker row: the same StreamGenerate request as 4 Hydrogen, with its own model id."""
    fake_app["frames"] = [answer_frame("<p>Hello.</p>", model_id=NEON_ID, label="4 Neon")]
    reply = auth.send_chat_completion_web(
        [{"role": "system", "content": "You are a translator."}, {"role": "user", "content": "<p>안녕하세요.</p>"}],
        model="gemini-4-neon")
    assert reply["content"] == "<p>Hello.</p>" and reply["model"] == "4 Neon"
    sent = fake_app["sent"][0]
    assert sent["model_id"] == NEON_ID and sent["expect"] == "4 Neon"
    assert sent["prompt"] == "[system]\nYou are a translator.\n\n[user]\n<p>안녕하세요.</p>"
    assert fake_app["deleted"] == ["c_f25d9ecb07f4bcdd"]


def failed_frame(text, language="en"):
    """The final answer frame of a failed answer, trimmed from what gemini.google.com sent on 2026-12-13:
    a bare candidate (text, language) and slot 31 set."""
    candidate = ["rc_902012d9a3da11c8", [text], None, None, None, None, None, None, [2], language, None, None,
                 [None, None, None, None, None, None, None, []]]
    inner = [None, ["c_0ca388f8cfaa3987", "r_fbe3bdc38e9ffbdf"], None, None, [candidate]]
    inner += [None] * (68 - len(inner))
    inner[31] = True
    inner[39], inner[42] = NEON_ID, "4 Neon"
    return json.dumps([["wrb.fr", None, json.dumps(inner, separators=COMPACT)]], separators=COMPACT)


@pytest.mark.parametrize("model", ["gemini-4-neon", "gemini-4-hydrogen", "auto"])
@pytest.mark.parametrize("reply", [
    "I encountered an error doing what you asked. Could you try again?",
    "오류가 발생한 것 같습니다. 다른 작업을 도와드릴까요?",  # the reply comes in the prompt's language
])
def test_the_canned_error_reply_is_an_error_not_a_translation(fake_app, model, reply):
    fake_app["frames"] = [failed_frame(reply)]
    with pytest.raises(RuntimeError, match="error reply instead of a translation") as caught:
        auth.send_chat_completion_web([{"role": "user", "content": "<p>번역</p>"}], model=model)
    assert reply in str(caught.value)
    assert fake_app["deleted"] == ["c_0ca388f8cfaa3987"]


def test_an_answer_the_app_stopped_part_way_is_an_error(fake_app):
    partial = "\n".join(f"<p>{i}. He walked slowly toward the castle gate. The wind was cold.</p>" for i in range(14))
    fake_app["frames"] = [answer_frame(partial, model_id=NEON_ID, label="4 Neon"), failed_frame(partial)]
    with pytest.raises(RuntimeError, match="stopped 4 Neon's answer part way") as caught:
        auth.send_chat_completion_web([{"role": "user", "content": "<p>번역</p>"}], model="gemini-4-neon")
    assert "He walked" not in str(caught.value)


def test_failed_answer_errors_do_not_read_as_http_codes(fake_app):
    """The retry loop treats 400 / 429 in a message as HTTP codes."""
    for text in ("I encountered an error doing what you asked. Could you try again?", "x" * 4290):
        fake_app["frames"] = [failed_frame(text)]
        with pytest.raises(RuntimeError) as caught:
            auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-neon")
        assert "400" not in str(caught.value) and "429" not in str(caught.value)


@pytest.mark.parametrize("text", ["Hi!", "<p>Minseo stood alone in the alley, where the dawn mist had yet to clear.</p>",
                                  "x" * 20000])
def test_finished_answers_short_or_long_are_kept(fake_app, text):
    fake_app["frames"] = [answer_frame(text, model_id=NEON_ID, label="4 Neon")]
    assert auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-neon")["content"] == text


@pytest.mark.parametrize("level, model, served, line", [
    ("high", "gemini-4-carbon", "4 Carbon", "🧠 AuthGem: 4 Carbon · thinking level High"),
    ("high", "gemini-4-hydrogen", "4 Hydrogen", "🧠 AuthGem: 4 Hydrogen · thinking level High"),
    ("high", "auto", "4 Hydrogen", "🧠 AuthGem: Auto · thinking level High (when Auto picks a thinking model)"),
    # the app's picker stops at High
    ("xhigh", "gemini-4-hydrogen", "4 Hydrogen", "🧠 AuthGem: 4 Hydrogen · thinking level High, lowered from xhigh"),
])
def test_the_request_line_says_whether_the_model_thinks(monkeypatch, fake_app, level, model, served, line):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", level)
    monkeypatch.delenv("ENABLE_GEMINI_THINKING", raising=False)
    monkeypatch.delenv("THINKING_BUDGET", raising=False)
    fake_app["frames"] = [answer_frame("ok", label=served)]
    seen = []
    auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model=model, log_fn=seen.append)
    assert seen[0] == line


SWAP_LINE = ("⚠️ AuthGem: the Gemini app swapped 4 Carbon for 3.5 Flash-Lite (this Google account cannot "
             "use 4 Carbon right now); the answer comes from 3.5 Flash-Lite")


def test_a_swapped_model_is_logged_once_on_its_first_frame_and_its_answer_kept():
    seen = []
    log = auth._WebStreamLog(seen.append, log_stream=True, stream_thinking=True)
    reader = auth._WebAnswer(log, expect="4 Carbon", log=seen.append)
    reader.feed(answer_frame("<p>A</p>", label="3.5 Flash-Lite") + "\n")
    reader.feed(answer_frame("<p>A</p><p>B</p>", label="3.5 Flash-Lite") + "\n")
    reader.close()
    assert seen == [SWAP_LINE, "<p>A</p>", "<p>B</p>"]
    assert reader.text == "<p>A</p><p>B</p>" and reader.served == "3.5 Flash-Lite"


def test_thinking_is_shown_as_soon_as_the_request_is_sent():
    seen = []

    class Watched(ScriptedPage):
        def run_js(self, expression):
            if "fetch(" in expression:
                seen.append("<sent>")
            return super().run_js(expression)

    auth._web_generate(web_page(Watched(chunks=[answer_frame("<p>A</p>")])), "hi", [], "e6fa609c3fa255c0",
                       60, seen.append, "high", expect="4 Hydrogen")
    assert seen[:2] == ["🧠 [authgem] Thinking...", "<sent>"]
    assert seen[2].startswith("🧠 [authgem] Thinking complete") and seen[-1] == "<p>A</p>"


def test_the_model_asked_for_logs_no_swap():
    seen = []
    reader = auth._web_generate(web_page(ScriptedPage(chunks=[answer_frame("ok", label="4 Carbon")])),
                                "hi", [], "95a4c0abcba24364", 60, seen.append, "high", expect="4 Carbon")
    assert reader.text == "ok" and not any("swapped" in s for s in seen)


@pytest.mark.parametrize("config, expected", [
    ({}, "high"),  # nothing saved (Glossarion Mobile writes only changed settings): Settings shows on · high
    ({"thinking_level": "medium"}, "medium"),
    ({"enable_gemini_thinking": True, "thinking_level": "high", "thinking_budget": -1}, "high"),
    ({"enable_gemini_thinking": False, "thinking_level": "high"}, "low"),  # switched off: the app's lightest
])
def test_the_glossary_step_keeps_the_saved_or_default_thinking_level(monkeypatch, config, expected):
    import extract_glossary_from_epub as glossary
    for name in ("ENABLE_GEMINI_THINKING", "THINKING_BUDGET", "GEMINI_THINKING_LEVEL", "MODEL"):
        monkeypatch.delenv(name, raising=False)
    glossary._apply_gemini_thinking_env(dict(config, model="authgem/gemini-4-hydrogen"))
    assert auth.web_thinking_level() == expected


def test_the_thinking_level_goes_to_the_request_slot_the_app_uses():
    scripted = ScriptedPage(chunks=[answer_frame("ok")])
    page = web_page(scripted)
    for level, code in (("low", 1), ("medium", 4), ("high", 2)):
        scripted.chunks = [answer_frame("ok")]
        auth._web_generate(page, "hi", [], "e6fa609c3fa255c0", 60, lambda m: None, level)
        body = scripted.started[-1]["body"]
        from urllib.parse import parse_qs
        inner = json.loads(json.loads(parse_qs(body)["f.req"][0])[1])
        assert len(inner) == 81 and inner[80] == code


def test_a_swapped_answer_is_returned_under_the_model_that_wrote_it(fake_app):
    fake_app["frames"] = [answer_frame("Hi!", label="3.5 Flash-Lite")]
    seen = []
    reply = auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-carbon",
                                          log_fn=seen.append)
    assert reply["content"] == "Hi!" and reply["model"] == "3.5 Flash-Lite"
    assert fake_app["sent"][0]["expect"] == "4 Carbon"
    assert seen[-1].startswith("📡 AuthGem: 3.5 Flash-Lite answered")


def test_auto_accepts_whatever_model_answered(fake_app):
    fake_app["frames"] = [answer_frame("pong")]
    assert auth.send_chat_completion_web([{"role": "user", "content": "ping"}], model="")["content"] == "pong"


def test_cite_markers_are_removed(fake_app):
    fake_app["frames"] = [answer_frame("Red[cite: 1] and [cite_start]blue")]
    assert auth.send_chat_completion_web([{"role": "user", "content": "colors?"}], model="auto")["content"] == "Red and blue"


# The placeholder line the Gemini app wrote under a live answer that came with a web picture.
PICTURE_LINK = "http://googleusercontent.com/lmdx_content/IATxvJNMUtJWkvqLsvRbZefniEIbJzgGciAJPYiXx72812"


@pytest.mark.parametrize("text, expected", [
    (f"<p>One.</p>\n\n{PICTURE_LINK}", "<p>One.</p>"),
    (f"First.\n\n{PICTURE_LINK}\n\nSecond.", "First.\n\nSecond."),
    (f"{PICTURE_LINK}\n\nFirst.", "First."),
    (f"See {PICTURE_LINK} here.", "See  here."),
    ("A real picture: https://lh3.googleusercontent.com/abc123", "A real picture: https://lh3.googleusercontent.com/abc123"),
])
def test_attachment_placeholder_links_are_removed(fake_app, text, expected):
    fake_app["frames"] = [answer_frame(text)]
    assert auth.send_chat_completion_web([{"role": "user", "content": "translate"}], model="auto")["content"] == expected


def test_attachment_placeholder_links_are_not_logged():
    seen = run_log([answer_frame(f"<p>One.</p>\n{PICTURE_LINK}\n<p>Two.</p>\n")])
    assert seen[-2:] == ["<p>One.</p>", "<p>Two.</p>"]
    assert not any("googleusercontent" in s for s in seen)


def test_a_card_answer_reads_its_text_from_slot_22():
    inner = json.loads(json.loads(answer_frame("http://googleusercontent.com/card_content/0"))[0][2])
    inner[4][0] += [None] * (23 - len(inner[4][0]))
    inner[4][0][22] = ["The card's text."]
    reader = auth._WebAnswer()
    reader.feed(json.dumps([["wrb.fr", None, json.dumps(inner)]]) + "\n")
    assert reader.text == "The card's text."


def test_usage_limit_reads_as_a_rate_limit(fake_app):
    fake_app["frames"] = [json.dumps([["wrb.fr", None, None, None, None, [8, None, None, [[1, [1037]]]]]])]
    with pytest.raises(RuntimeError, match="429"):
        auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-carbon")


def test_unknown_model_lists_the_available_ones(fake_app):
    with pytest.raises(auth.GeminiWebError) as caught:
        auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-9-xenon")
    assert caught.value.kind == "config_error" and "authgem/gemini-4-carbon" in str(caught.value)
    assert "authgem/gemini-4-neon" in str(caught.value)


def test_registered_probe_answers_has_session():
    auth.set_web_session_probe(lambda: False)
    assert auth.has_web_session() is False
    auth.set_web_session_probe(lambda: True)
    assert auth.has_web_session() is True


# ---------------------------------------------------------------- client side

def make_client(monkeypatch, tmp_path, model):
    client = api.UnifiedClient("", model, str(tmp_path))
    monkeypatch.setattr(client, "_get_max_retries", lambda: 3)
    monkeypatch.setattr(client, "_is_stop_requested", lambda: False)
    monkeypatch.setattr(client, "_get_active_request_model", lambda: model)
    return client


def test_client_sends_the_picker_name(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path, "authgem/gemini-4-neon")
    sent = {}
    monkeypatch.setattr(api, "_authgem_send_web",
                        lambda **kw: sent.update(kw) or {"content": "done", "finish_reason": "stop", "usage": None})
    response = client._send_authgem([{"role": "user", "content": "x"}], 0.3, 4096, None)
    assert response.content == "done" and sent["model"] == "gemini-4-neon"


def test_client_empty_model_name_means_auto(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path, "authgem/")
    sent = {}
    monkeypatch.setattr(api, "_authgem_send_web",
                        lambda **kw: sent.update(kw) or {"content": "done", "finish_reason": "stop", "usage": None})
    client._send_authgem([{"role": "user", "content": "x"}], None, None, None)
    assert sent["model"] == "auto"


@pytest.mark.parametrize("kind", ["auth_error", "model_unavailable", "config_error", "browser_error"])
def test_errors_a_retry_cannot_fix_stop_at_once(monkeypatch, tmp_path, kind):
    client = make_client(monkeypatch, tmp_path, "authgem/gemini-4-carbon")
    calls = []

    def fail(**kw):
        calls.append(1)
        raise auth.GeminiWebError("nope", kind)

    monkeypatch.setattr(api, "_authgem_send_web", fail)
    with pytest.raises(api.UnifiedClientError) as caught:
        client._send_authgem([{"role": "user", "content": "x"}], None, None, None)
    assert caught.value.error_type == kind and len(calls) == 1


def _image_client(monkeypatch, tmp_path, model="authgem/auto", context=""):
    client = make_client(monkeypatch, tmp_path, model)
    monkeypatch.setattr(api, "current_key_context", lambda: context)
    monkeypatch.setattr(client, "_save_web_chat_image", lambda image, name: "C:/out/picture.png")
    sent = {}

    def send(**kw):
        sent.update(kw)
        reply = {"content": "", "finish_reason": "stop", "usage": None}
        if kw["image_output"]:
            reply["images"] = [{"mime": "image/png", "data": b"\x89PNG"}]
        else:
            reply["content"] = "text"
        return reply

    monkeypatch.setattr(api, "_authgem_send_web", send)
    return client, sent


def test_an_image_request_returns_the_picture(monkeypatch, tmp_path):
    client, sent = _image_client(monkeypatch, tmp_path)
    monkeypatch.setenv("ENABLE_IMAGE_OUTPUT_MODE", "1")
    response = client._send_authgem([{"role": "user", "content": "draw"}], None, None, None)
    assert sent["image_output"] is True and response.content == "[GENERATED_IMAGE:C:/out/picture.png]"


def test_text_requests_and_text_steps_of_an_image_run_stay_text(monkeypatch, tmp_path):
    client, sent = _image_client(monkeypatch, tmp_path)
    assert client._send_authgem([{"role": "user", "content": "x"}], None, None, None).content == "text"
    assert sent["image_output"] is False
    client, sent = _image_client(monkeypatch, tmp_path, context="glossary")
    monkeypatch.setenv("ENABLE_IMAGE_OUTPUT_MODE", "1")
    assert client._send_authgem([{"role": "user", "content": "x"}], None, None, None).content == "text"
    assert sent["image_output"] is False


# ---------------------------------------------------------------- pictures the app draws

DRAWN = "http://googleusercontent.com/image_generation_content/0_1177"


def picture_frame(address, carded=False, text=None):
    """An answer with a drawn picture (sent 2026-12-24, made-up address); ``carded``: a later frame's place."""
    entry = [[None, None, None, [None, 1, "watermarked_img_1.png", address]], [DRAWN, 0]]
    slot = [{"8": [[entry]]}] if carded else [None] * 7 + [[[entry]]]
    candidate = ["rc_1", [text if text is not None else "\n\n" + DRAWN]] + [None] * 10 + [slot]
    inner = [None, ["c_1", "r_1"], None, None, [candidate]]
    return json.dumps([["wrb.fr", None, json.dumps(inner, separators=COMPACT)]], separators=COMPACT)


class PicturePage:
    """The page while a picture's address is open: ``data`` is what it reads, ``fails`` failed reads first."""
    at = push_id = "x"

    def __init__(self, data=b"\x89PNG-picture", fails=0):
        self.url = "data:image/png;base64," + base64.b64encode(data).decode()
        self.opened, self.fails, self.started, self.back = [], fails, False, 0

    def open_url(self, url):
        self.opened.append(url)
        self.started = False

    def load_tokens(self):
        self.back += 1

    def wait(self, ms):
        pass

    def js(self, script):
        if script == auth._JS_PICTURE_START:
            self.started = True
            return True
        if script == auth._JS_PICTURE_STATE:
            error = ""
            if self.started and self.fails:
                self.fails -= 1
                error = "HTTP 503"
            return {"host": "lh3.googleusercontent.com", "ready": "complete", "started": self.started,
                    "done": self.started, "error": error, "size": len(self.url)}
        start, stop = re.search(r"slice\((\d+), (\d+)\)", script).groups()
        return {"d": self.url[int(start):int(stop)]}


@pytest.fixture
def picture_app(monkeypatch, fake_app):
    page = PicturePage()

    @contextmanager
    def open_page(cancel_check=None):
        yield page

    monkeypatch.setattr(auth, "_open_web_page", open_page)
    monkeypatch.setattr(auth, "_PICTURE_CHUNK", 7)  # read in pieces
    fake_app["page"] = page
    return fake_app


ASK = [{"role": "user", "content": "draw"}]


@pytest.mark.parametrize("carded", [False, True])
def test_a_drawn_picture_comes_back_in_full_size_and_the_chat_is_deleted(picture_app, carded):
    picture_app["frames"] = [picture_frame("https://lh3.googleusercontent.com/gg-dl/AAA=s1024-rj", carded)]
    reply = auth.send_chat_completion_web(ASK, model="auto", image_output=True)
    assert reply["images"] == [{"mime": "image/png", "data": b"\x89PNG-picture"}] and reply["content"] == ""
    assert picture_app["page"].opened == ["https://lh3.googleusercontent.com/gg-dl/AAA=s0", auth.GEMINI_WEB_APP_URL]
    assert picture_app["deleted"] == ["c_1"]


def test_a_failed_download_is_tried_again_without_drawing_again(picture_app):
    picture_app["page"].fails = 2
    picture_app["frames"] = [picture_frame("https://lh3.googleusercontent.com/gg-dl/AAA")]
    assert auth.send_chat_completion_web(ASK, model="auto", image_output=True)["images"]
    assert len(picture_app["sent"]) == 1
    picture_app["page"].fails = 3
    with pytest.raises(RuntimeError, match="drew a picture, but the picture could not be read"):
        auth.send_chat_completion_web(ASK, model="auto", image_output=True)
    assert picture_app["deleted"] == ["c_1", "c_1"]


def test_a_text_request_keeps_its_text_and_opens_no_picture(picture_app):
    picture_app["frames"] = [picture_frame("https://lh3.googleusercontent.com/gg-dl/AAA", text="Hello\n\n" + DRAWN)]
    reply = auth.send_chat_completion_web(ASK, model="auto")
    assert reply["content"] == "Hello" and "images" not in reply and picture_app["page"].opened == []


def test_an_image_request_answered_in_text_says_so(picture_app):
    picture_app["frames"] = [answer_frame("I cannot draw that.")]
    lines = []
    reply = auth.send_chat_completion_web(ASK, model="auto", image_output=True, log_fn=lines.append)
    assert reply["content"] == "I cannot draw that." and "images" not in reply
    assert any("answered in text" in line for line in lines)


def test_only_googles_picture_host_is_opened():
    frame = json.loads(json.loads(picture_frame("https://example.com/a.png"))[0][2])
    assert auth._web_drawn_pictures(frame) == {}


def test_an_image_model_the_app_does_not_list_is_sent_as_auto(picture_app):
    picture_app["frames"] = [picture_frame("https://lh3.googleusercontent.com/gg-dl/AAA")]
    assert auth.send_chat_completion_web(ASK, model="gemini-nano-banana-3", image_output=True)["images"]
    assert picture_app["sent"][0]["model_id"] == auth.GEMINI_WEB_KNOWN_MODELS["auto"][0]
    with pytest.raises(auth.GeminiWebError):
        auth.send_chat_completion_web(ASK, model="gemini-nano-banana-3")


# ---------------------------------------------------------------- login controls

def test_authgem_uses_the_google_login_and_vertex_keeps_oauth():
    assert settings_rules.google_login_needed("authgem/gemini-4-neon")
    assert settings_rules.google_login_needed("authgem2/auto")
    assert settings_rules.google_login_needed("search/gemini")
    assert not settings_rules.google_login_needed("authgem-vertex/gemini-2.5-pro")
    assert settings_rules.authgem_login_needed("authgem/gemini-4-neon", {}) == (False, False)
    assert settings_rules.authgem_login_needed("authgem-vertex/gemini-2.5-pro", {}) == (True, True)


def test_route_controls_name_the_google_login():
    assert "google" in settings_rules.route_controls("authgem/gemini-4-neon", {}).logins
    assert "authgem" not in settings_rules.route_controls("authgem/gemini-4-neon", {}).logins
    assert "authgem" in settings_rules.route_controls("authgem-vertex/gemini-2.5-pro", {}).logins


def test_enabled_pool_entry_shows_the_google_login():
    pool_key, toggle = next(iter(settings_rules.LOGIN_KEY_POOL_TOGGLES.items()))
    config = {toggle: True, pool_key: [{"model": "authgem/gemini-4-neon", "enabled": True}]}
    assert settings_rules.google_login_needed("gpt-5", config)
