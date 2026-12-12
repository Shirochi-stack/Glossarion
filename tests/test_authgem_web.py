"""authgem/ on the Gemini app (gemini.google.com), sent from inside a signed-in page.

Response frames below are trimmed copies of what gemini.google.com sent on 2026-11-23."""
import json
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

    def generate(pg, prompt, images, model_id, timeout, log, thinking="high", expect=""):
        state["sent"].append({"prompt": prompt, "model_id": model_id, "images": images, "thinking": thinking,
                              "expect": expect})
        reader = auth._WebAnswer()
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
    ({"THINKING_BUDGET": "0", "GEMINI_THINKING_LEVEL": "high"}, "low"),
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


# ---------------------------------------------------------------- modes (4 Neon): the page's own composer

NEON_ID = "e6fa609c3fa255c0"


def chat_read_payload(text, label="4 Neon", model_id=NEON_ID, thoughts="**Translated**\n\nKept the tags."):
    """The chat-read RPC (hNvQHb) answer, trimmed from what gemini.google.com sent on 2026-12-12."""
    candidate = ["rc_907bd04a2cea8fab", [text]] + [None] * 36
    candidate[8] = [2]
    candidate[37] = [[thoughts]] if thoughts else None
    candidate += [None, None, "rc_907bd04a2cea8fab", None, "AE", True, None, [[]], None, model_id, None, None,
                  model_id, None, None, None, label, None, None, 3, 1, None, "gemini-4-neon"]
    turn = [["c_fe6089c33c7da316", "r_c843239992db3125"], None, [["the prompt"], 2, None, 1, model_id],
            [[candidate]], [1797099419, 868697000]]
    return [[turn], None, None, []]


class Composer:
    """``run_js`` of a gemini.google.com page driven through its picker and composer: the model picker
    (``options``: the model ids the account can pick), its Thinking level submenu, the composer, Send,
    and the new chat the page opens (it answers after a few reads)."""

    def __init__(self, options=(NEON_ID,), level="Low"):
        self.options = options
        self.level = level
        self.menu = self.sub = False
        self.picked = None
        self.editor = ""
        self.sent = None
        self.stopped = False
        self.polls = 0

    @staticmethod
    def _arg(expression, template, marker):
        head, tail = template.split(marker)
        if expression.startswith(head) and expression.endswith(tail):
            return json.loads(expression[len(head):len(expression) - len(tail)])
        return None

    def run_js(self, e):
        if e == auth._JS_MODE_STATE:
            if self.sent is None:
                return {"path": "/app", "stop": False, "answers": 0}
            self.polls += 1
            if self.polls < 2:
                return {"path": "/app", "stop": True, "answers": 0}
            return {"path": "/app/fe6089c33c7da316", "stop": self.polls < 4, "answers": 1}
        if e == auth._JS_TYPED:
            return len("".join(self.editor.split()))
        if e == auth._JS_CHECKED_LEVEL:
            return self.level if self.sub else ""
        if e == auth._JS_CLOSE_MENUS:
            self.menu = self.sub = False
            return True
        text = self._arg(e, auth._JS_TYPE, "__TEXT__")
        if text is not None:
            self.editor = text
            return True
        selector = self._arg(e, auth._JS_CLICK, "__SEL__")
        if selector is not None:
            return self._click(selector)
        pattern = self._arg(e, auth._JS_CLICK_MENU_ITEM, "__RE__")
        if pattern is not None:
            if pattern.startswith("^Thinking level") and self.menu:
                self.sub = True
                return True
            if self.sub:
                self.level = pattern[1:].split("\\")[0]
                self.menu = self.sub = False
                return True
            return False
        if "bard-mode-option-" in e:
            return self.menu and any(option in e for option in self.options)
        if e == "!document.querySelector('gem-menu-item')":
            return not self.menu
        if "Thinking level" in e and ".some(" in e:
            return self.menu
        if "(Low|Medium|High)" in e and ".some(" in e:
            return self.sub
        if "bard-mode-menu-button" in e and "ql-editor" in e:
            return True
        raise AssertionError(f"unexpected page script: {e[:120]}")

    def _click(self, selector):
        if selector == auth._MODE_BUTTON:
            self.menu, self.sub = not self.menu, False
            return True
        if selector.startswith("[data-test-id=bard-mode-option-"):
            option = selector.split("bard-mode-option-")[1].rstrip("]")
            if self.menu and option in self.options:
                self.picked, self.menu = option, False
                return True
            return False
        if selector == auth._SEND_BUTTON:
            if not self.editor:
                return False
            self.sent = self.editor
            return True
        if selector == auth._STOP_BUTTON:
            self.stopped = True
            return True
        raise AssertionError(f"unexpected click: {selector}")


@pytest.fixture
def composer_app(monkeypatch):
    composer = Composer()
    state = {"composer": composer, "deleted": [], "reads": [], "payload": chat_read_payload("<p>Hello.</p>")}

    @contextmanager
    def open_page(cancel_check=None):
        yield auth._WebPage(composer.run_js, lambda ms: None)

    def rpc(page, rpcid, payload, timeout=30.0):
        assert rpcid == auth._RPC_READ_CHAT
        state["reads"].append(payload[0])
        return state["payload"]

    monkeypatch.setattr(auth, "_open_web_page", open_page)
    monkeypatch.setattr(auth, "_web_models", lambda pg: dict(auth.GEMINI_WEB_KNOWN_MODELS))
    monkeypatch.setattr(auth, "_web_rpc", rpc)
    monkeypatch.setattr(auth, "_web_generate", lambda *a, **kw: pytest.fail("a mode went to StreamGenerate"))
    monkeypatch.setattr(auth, "_delete_web_chat", lambda pg, chat_id: state["deleted"].append(chat_id))
    return state


def test_4_neon_is_sent_by_the_page_composer_and_read_back_from_its_chat(monkeypatch, composer_app):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "medium")
    seen = []
    reply = auth.send_chat_completion_web(
        [{"role": "system", "content": "You are a translator."}, {"role": "user", "content": "<p>안녕하세요.</p>"}],
        model="gemini-4-neon", log_fn=seen.append)
    composer = composer_app["composer"]
    assert reply["content"] == "<p>Hello.</p>" and reply["model"] == "4 Neon"
    assert composer.picked == NEON_ID and composer.level == "Medium"
    assert composer.sent == "[system]\nYou are a translator.\n\n[user]\n<p>안녕하세요.</p>"
    assert set(composer_app["reads"]) == {"c_fe6089c33c7da316"}
    assert composer_app["deleted"] == ["c_fe6089c33c7da316"]
    assert seen[0] == "🧠 AuthGem: 4 Neon · thinking level Medium"
    assert "    **Translated**" in seen and "<p>Hello.</p>" in seen
    assert seen[-1].startswith("📡 AuthGem: 4 Neon answered")
    assert not any("swapped" in line or "did not take" in line for line in seen)


@pytest.mark.parametrize("setting, level", [("low", "Low"), ("medium", "Medium"), ("high", "High"),
                                            ("minimal", "Low")])
def test_the_thinking_level_is_picked_in_the_page_for_a_mode(monkeypatch, composer_app, setting, level):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", setting)
    composer_app["composer"].level = "Medium" if level != "Medium" else "Low"
    auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-neon")
    assert composer_app["composer"].level == level


def test_a_mode_another_model_answered_is_logged_as_a_swap(composer_app):
    composer_app["payload"] = chat_read_payload("ok", label="4 Hydrogen", model_id="56fdd199312815e2")
    seen = []
    reply = auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-neon",
                                          log_fn=seen.append)
    assert reply["model"] == "4 Hydrogen"
    assert any("swapped 4 Neon for 4 Hydrogen" in line for line in seen)


def test_a_mode_the_account_cannot_pick_is_unavailable(composer_app):
    composer_app["composer"].options = ()
    with pytest.raises(auth.GeminiWebError) as caught:
        auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-neon")
    assert caught.value.kind == "model_unavailable" and "4 Neon" in str(caught.value)
    assert composer_app["composer"].sent is None


def test_a_mode_takes_text_prompts_only(monkeypatch, composer_app):
    import authds_auth

    def build_prompt(messages, *, error, label, images):
        images.append({"b64": "AAAA", "mime": "image/png", "name": "p.png"})
        return "describe"

    monkeypatch.setattr(authds_auth, "build_prompt", build_prompt)
    with pytest.raises(auth.GeminiWebError) as caught:
        auth.send_chat_completion_web([{"role": "user", "content": "hi"}], model="gemini-4-neon")
    assert caught.value.kind == "config_error"
    assert composer_app["composer"].sent is None


def test_chat_read_candidate_text_thoughts_and_model():
    candidate = auth._web_chat_candidate(chat_read_payload("<p>A</p>"))
    assert auth._web_candidate_text(candidate) == "<p>A</p>"
    assert auth._web_candidate_thoughts(candidate) == "**Translated**\n\nKept the tags."
    assert auth._web_candidate_model(candidate) == "4 Neon"
    assert auth._web_chat_candidate([[None, ["x"]]]) is None


@pytest.mark.parametrize("model, served, line", [
    ("gemini-4-carbon", "4 Carbon", "🧠 AuthGem: 4 Carbon · thinking level High"),
    ("gemini-4-hydrogen", "4 Hydrogen", "🧠 AuthGem: 4 Hydrogen · thinking level High"),
    ("auto", "4 Hydrogen", "🧠 AuthGem: Auto · thinking level High (when Auto picks a thinking model)"),
])
def test_the_request_line_says_whether_the_model_thinks(monkeypatch, fake_app, model, served, line):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "high")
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
    assert "authgem/gemini-4-neon" in str(caught.value)  # a mode: sent through the page's composer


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


def test_image_output_is_refused_on_the_text_route(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path, "authgem/gemini-4-hydrogen")
    monkeypatch.setattr(client, "_authgem_image_output", lambda model: {"size": "1K", "aspect_ratio": "auto"})
    with pytest.raises(api.UnifiedClientError) as caught:
        client._send_authgem([{"role": "user", "content": "x"}], None, None, None)
    assert caught.value.error_type == "config_error"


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
