"""AI image QA review (``qa_image_review_core``, GUI-free): the JSON verdicts, the context that goes with each
picture, the QA failed status in the Interactive Images progress, the single redo, the QA Scanner settings keys
(desktop dialog and the schema mobile builds its settings from) and the shared prompt editor.
"""
import json
import os
import sys
import threading
from io import BytesIO
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults  # noqa: E402
import qa_image_review_core as qir  # noqa: E402
# the autouse fixture that closes and deletes every window a test built (Linux CI crashes at exit otherwise)
from test_interactive_images_characters_gui import delete_widgets_after_test  # noqa: E402,F401

CONFIG = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview'}
CHAPTER = 'response_001_c.html'
PICS = ('Glossarion_ch001_1.png', 'Glossarion_ch001_2.png')
PARAGRAPHS = ['One.', 'Two.', 'Mira cut her hair short.', 'Four.', 'Five.', 'Six.', 'Seven.']


def _picture(color=(10, 20, 30), size=(60, 90)):
    from PIL import Image
    buffer = BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return buffer.getvalue()


def _html():
    body = ''
    for number, text in enumerate(PARAGRAPHS, 1):
        body += f'<p>{text}</p>'
        if number in (3, 6):   # the pictures Interactive Images placed after paragraphs 3 and 6
            body += core.figure_html(core.image_src(PICS[0 if number == 3 else 1]))
    return f'<html><head><title>The Gate</title></head><body><h1>The Gate</h1>{body}</body></html>'


@pytest.fixture
def book(tmp_path):
    out = tmp_path / 'book'
    out.mkdir()
    folder = out / core.INTERACTIVE_FOLDER
    (folder / 'refs').mkdir(parents=True)
    html = _html()
    (out / CHAPTER).write_text(html, encoding='utf-8')
    for name in PICS:
        (folder / name).write_bytes(_picture())
    (folder / 'refs' / 'mira.png').write_bytes(_picture((200, 0, 0), (8, 8)))
    (folder / 'refs' / 'style.png').write_bytes(_picture((0, 200, 0), (8, 8)))
    refs = core.empty_references()
    refs['characters'] = {'Mira': ['refs/mira.png']}
    refs['style'] = ['refs/style.png']
    core.set_profile(refs, 'Mira', 'Tall, long silver hair.', 'auto')
    core.save_references(str(out), refs)
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': {
        '1': {'actual_num': 1, 'output_file': CHAPTER, 'status': 'completed'}}}), encoding='utf-8')
    (out / 'glossary.csv').write_text(
        'type,raw_name,translated_name,description\ncharacter,mira,Mira,a young mage\n', encoding='utf-8')
    ipc.set_entry(core.progress_path(str(out)), CHAPTER, {
        'chapter': 1, 'status': 'completed', 'source_hash': core.visible_text_hash(html), 'classes': [],
        'images': [
            {'file': PICS[0], 'status': 'completed', 'characters': ['Mira'], 'scene': ['Mira'],
             'prompt': 'Mira at the gate', 'after_paragraph': 3, 'quote': 'Mira cut', 'refs': ['refs/mira.png',
                                                                                                'refs/style.png']},
            {'file': PICS[1], 'status': 'completed', 'characters': ['Mira'], 'scene': ['Mira'],
             'prompt': 'Mira by the river', 'after_paragraph': 6, 'quote': 'Six', 'refs': ['refs/mira.png']}]})
    return out


def _entry(book):
    return ipc.read_progress_file(core.progress_path(str(book)))['chapters'][CHAPTER]


class Reviewer:
    """A recording text client: answers the review request with ``reply`` (a callable of the request text)."""

    def __init__(self, reply):
        self.reply = reply
        self.sent = []
        self.tls = threading.local()

    def _get_thread_local_client(self):
        return self.tls

    def send(self, messages, temperature=None, max_tokens=None, context=None):
        self.sent.append({'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens,
                          'context': context})
        content = messages[-1]['content']
        return self.reply(content[0]['text'] if isinstance(content, list) else content), 'stop'


class Painter:
    """A recording image client for the redo (``fix_image``'s client_factory)."""

    def __init__(self, error=None):
        self.sent = []
        self.error = error

    def factory(self, kind, model, config, output_dir):
        painter = self

        class Client:
            def __init__(self):
                self.tls = threading.local()

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, temperature=None, max_tokens=None, context=None):
                painter.sent.append({'kind': kind, 'context': context, 'messages': messages})
                if painter.error is not None:
                    raise painter.error
                self.tls._last_generated_image_bytes = _picture((250, 250, 250))
                return '', 'stop'
        return Client()


def _verdicts(*rows):
    return json.dumps({'results': [{'file': f, 'passed': ok, 'issues': issues} for f, ok, issues in rows]})


# ---------------------------------------------------------------------------------------------
# The reply: one verdict per picture, JSON in a code block or bare
# ---------------------------------------------------------------------------------------------

def test_a_json_code_block_gives_one_verdict_per_picture():
    reply = ('Here is my review.\n```json\n{"results":[{"file":"a.png","passed":true,"issues":[]},'
             '{"file":"b.png","passed":false,"issues":["six fingers","hair is short"]}]}\n```\nDone.')
    found = qir.parse_verdicts(reply, ['a.png', 'b.png'])
    assert found['a.png'].passed and found['a.png'].issues == []
    assert not found['b.png'].passed and found['b.png'].issues == ['six fingers', 'hair is short']


def test_bare_json_a_bare_list_and_prose_around_it_parse_too():
    assert qir.parse_verdicts('{"results":[{"file":"a.png","passed":false,"issues":["x"]}]}', ['a.png'])['a.png'].issues == ['x']
    assert not qir.parse_verdicts('[{"file":"a.png","passed":false,"issues":"one extra knee"}]',
                                  ['a.png'])['a.png'].passed
    wrapped = 'Verdict: {"file": "a.png", "passed": true} and that is all'
    assert qir.parse_verdicts(wrapped, ['a.png'])['a.png'].passed


def test_file_names_match_in_any_case_with_a_folder_or_by_number_and_unknown_ones_are_ignored():
    reply = json.dumps({'pictures': [{'file': 'Interactive_Images/A.PNG', 'passed': True},
                                     {'n': 2, 'passed': False, 'issues': ['broken arm']},
                                     {'file': 'other.png', 'passed': False, 'issues': ['x']}]})
    found = qir.parse_verdicts(reply, ['a.png', 'b.png'])
    assert set(found) == {'a.png', 'b.png'} and found['a.png'].passed and found['b.png'].issues == ['broken arm']


def test_passed_is_read_from_text_and_a_verdict_without_it_fails_when_it_lists_issues():
    reply = json.dumps({'results': [{'file': 'a.png', 'passed': 'false', 'issues': ['x']},
                                    {'file': 'b.png', 'issues': ['merged fingers']},
                                    {'file': 'c.png', 'passed': 'yes'},
                                    {'file': 'd.png', 'passed': False}]})
    found = qir.parse_verdicts(reply, ['a.png', 'b.png', 'c.png', 'd.png'])
    assert not found['a.png'].passed and not found['b.png'].passed and found['c.png'].passed
    # no fixed note is added (its issues go into the redo request: no hidden prompt text)
    assert not found['d.png'].passed and found['d.png'].issues == []


def test_a_reply_that_is_not_json_gives_no_verdict():
    assert qir.parse_verdicts('I could not look at the pictures.', ['a.png']) == {}
    assert qir.parse_verdicts('', ['a.png']) == {}
    assert qir.parse_verdicts('{"results": "none"}', ['a.png']) == {}


# ---------------------------------------------------------------------------------------------
# The context that goes with each picture
# ---------------------------------------------------------------------------------------------

def _request(book, settings=None, pictures=None):
    settings = settings or qir.review_settings({})
    chapters = dict(qir.pending_pictures(str(book)))
    return qir.build_request(str(book), dict(CONFIG), settings, CHAPTER, pictures or chapters[CHAPTER])


def test_the_request_carries_the_scene_the_paragraphs_the_glossary_the_profile_and_the_references(book):
    request = _request(book)
    content = request.messages[-1]['content']
    text = content[0]['text']
    assert 'The Gate' in text                                            # {chapter_title}
    assert 'Mira at the gate' in text and 'Mira by the river' in text    # the planner's scene prompts
    assert 'Mira cut her hair short.' in text                            # the paragraphs around picture 1
    assert 'Two.' in text and 'Five.' in text and 'Seven.' not in text.split('Picture 1')[1].split('Picture 2')[0]
    assert 'Mira: a young mage' in text                                  # the glossary line
    assert 'Mira: Tall, long silver hair.' in text                       # the profile
    assert PICS[0] in text and PICS[1] in text
    import re
    assert not re.findall(r'\{[A-Za-z_]+\}', text)                       # no placeholder is left over
    # the two references (Mira's art, the style image) first, then the two pictures, in the listed order
    images = [part for part in content if part['type'] == 'image_url']
    assert len(images) == 4 and request.references == 2
    assert [p.file for p in request.pictures] == list(PICS)


def test_a_picture_reviewed_by_number_gets_only_the_paragraphs_around_its_own_place(book):
    settings = qir.review_settings({})
    chapters = dict(qir.pending_pictures(str(book)))
    second = [p for p in chapters[CHAPTER] if p.file == PICS[1]]
    text = _request(book, settings, second).messages[-1]['content'][0]['text']
    assert 'Four.' in text and 'Seven.' in text and 'One.' not in text and 'Mira cut' not in text


def test_every_word_of_the_request_is_the_prompts_or_the_book(book):
    custom = {qir.PROMPT_KEY: 'T={chapter_title}\nR={reference_list}\nG={glossary_entries}\nP={character_profiles}\n{pictures}',
              qir.PICTURE_PROMPT_KEY: '#{n} {file} | {scene_prompt} | {characters} | {context}'}
    text = _request(book, qir.review_settings(custom)).messages[-1]['content'][0]['text']
    lines = text.split('\n')
    assert lines[0] == 'T=The Gate'
    assert lines[1].startswith('R=') and 'Mira' in lines[1]
    assert any(line.startswith('#1 Glossarion_ch001_1.png | Mira at the gate | Mira | ') for line in lines)
    assert text.count('#') == 2


def test_a_line_with_nothing_to_say_is_removed(book):
    refs = core.empty_references()
    core.save_references(str(book), refs)           # no references, no profiles
    ipc.mutate(core.progress_path(str(book)), lambda data: [r.update(refs=[]) for r in data['chapters'][CHAPTER]['images']])
    (book / 'glossary.csv').write_text('type,raw_name,translated_name\n', encoding='utf-8')
    custom = {qir.PROMPT_KEY: 'A\nR={reference_list}\nG={glossary_entries}\nP={character_profiles}\n{pictures}'}
    request = _request(book, qir.review_settings(custom))
    lines = request.messages[-1]['content'][0]['text'].split('\n')
    assert lines[0] == 'A' and not any(line.startswith(('R=', 'G=', 'P=')) for line in lines)
    assert request.references == 0


def test_the_redo_text_names_the_issues_and_leaves_the_reference_list_for_fix_image(book):
    picture = dict(qir.pending_pictures(str(book)))[CHAPTER][0]
    text = qir.redo_text(qir.review_settings({}), picture, ['six fingers', 'hair is short'])
    assert 'six fingers; hair is short' in text and '{reference_list}' in text
    assert '{issues}' not in text


# ---------------------------------------------------------------------------------------------
# The progress: QA failed, with the issues as the error text
# ---------------------------------------------------------------------------------------------

def test_a_failed_picture_marks_the_chapter_qa_failed_with_the_issues_and_a_pass_keeps_it(book):
    pictures = dict(qir.pending_pictures(str(book)))[CHAPTER]
    qir.record_results(str(book), [(pictures[0], {'status': qir.FAILED, 'issues': ['six fingers']}),
                                   (pictures[1], {'status': qir.PASSED, 'issues': []})])
    entry = _entry(book)
    assert entry['status'] == 'qa_failed' and entry['qa_previous_status'] == 'completed'
    assert entry['error'] == f'{PICS[0]}: six fingers'
    assert entry['images'][0]['qa']['status'] == 'failed' and entry['images'][1]['qa']['status'] == 'passed'
    # the Progress Manager tab and the mobile Images tab read it
    model = ipc.open_progress(str(book), None)
    row = [r for r in ipc.image_rows(model) if r.key == CHAPTER][0]
    assert row.status == 'qa_failed' and 'six fingers' in row.error
    assert ipc.STATUS_LABELS['qa_failed'] == 'QA failed' and ipc.image_stats(model)['qa_failed'] == 1
    assert 'qa_failed' in ipc.STORED_STATUSES and row in ipc.retry_rows([row])


def test_when_no_picture_fails_any_more_the_chapter_has_its_earlier_status_again(book):
    path = core.progress_path(str(book))
    ipc.mutate(path, lambda data: data['chapters'][CHAPTER].update(status='partial'))
    pictures = dict(qir.pending_pictures(str(book)))[CHAPTER]
    qir.record_results(str(book), [(pictures[0], {'status': qir.FAILED, 'issues': ['x']})])
    assert _entry(book)['status'] == 'qa_failed' and _entry(book)['qa_previous_status'] == 'partial'
    qir.record_results(str(book), [(pictures[0], {'status': qir.FIXED, 'issues': ['x']})])
    entry = _entry(book)
    assert entry['status'] == 'partial' and entry['error'] == '' and 'qa_previous_status' not in entry
    assert entry['images'][0]['qa']['status'] == 'fixed'


# ---------------------------------------------------------------------------------------------
# The step: one request per chapter, one redo per failed picture, no loop
# ---------------------------------------------------------------------------------------------

def test_a_failed_picture_is_redone_once_and_the_chapter_is_whole_again(book):
    reviewer = Reviewer(lambda _t: _verdicts((PICS[0], False, ['hair is short, the profile says long']),
                                             (PICS[1], True, [])))
    painter, logs = Painter(), []
    result = qir.review_book(str(book), dict(CONFIG), {qir.ENABLED_KEY: True}, reviewer, log=logs.append,
                             fix_client_factory=painter.factory)
    assert (result.checked, result.passed, result.failed, result.redone, result.redo_failed) == (2, 1, 1, 1, 0)
    assert len(reviewer.sent) == 1 and reviewer.sent[0]['context'] == 'qa_truncation'   # the checker's key route
    assert len(painter.sent) == 1                                                       # redone ONCE
    request = painter.sent[0]['messages'][-1]['content']
    assert 'hair is short, the profile says long' in request[0]['text']
    assert [part['type'] for part in request] == ['text', 'image_url', 'image_url', 'image_url']   # 2 refs + the picture
    entry = _entry(book)
    assert entry['status'] == 'completed' and entry['error'] == ''
    assert entry['images'][0]['qa']['status'] == 'fixed' and entry['images'][1]['qa']['status'] == 'passed'
    assert (book / core.INTERACTIVE_FOLDER / PICS[0]).read_bytes() != _picture()      # the new picture is in place


def test_a_redo_that_fails_leaves_the_chapter_qa_failed_with_the_reason_and_is_not_tried_again(book):
    reviewer = Reviewer(lambda _t: _verdicts((PICS[0], False, ['extra knee']), (PICS[1], True, [])))
    painter = Painter(error=RuntimeError('the image model is down'))
    result = qir.review_book(str(book), dict(CONFIG), {}, reviewer, log=lambda _m: None,
                             fix_client_factory=painter.factory)
    assert result.redo_failed == 1 and result.redone == 0 and len(painter.sent) == 1
    entry = _entry(book)
    assert entry['status'] == 'qa_failed' and 'extra knee' in entry['error'] and 'the image model is down' in entry['error']
    assert entry['images'][0]['qa']['status'] == 'redo_failed'


def test_with_the_redo_off_the_picture_stays_qa_failed_and_no_image_request_is_sent(book):
    reviewer = Reviewer(lambda _t: _verdicts((PICS[0], False, ['extra knee']), (PICS[1], False, ['broken arm'])))
    painter = Painter()
    result = qir.review_book(str(book), dict(CONFIG), {qir.REDO_KEY: False}, reviewer, log=lambda _m: None,
                             fix_client_factory=painter.factory)
    assert result.failed == 2 and result.redone == 0 and painter.sent == []
    assert _entry(book)['status'] == 'qa_failed' and 'broken arm' in _entry(book)['error']


def test_pictures_that_passed_are_not_asked_again_until_they_change(book):
    reviewer = Reviewer(lambda _t: _verdicts((PICS[0], True, []), (PICS[1], True, [])))
    qir.review_book(str(book), dict(CONFIG), {}, reviewer, log=lambda _m: None)
    assert len(reviewer.sent) == 1
    again = qir.review_book(str(book), dict(CONFIG), {}, reviewer, log=lambda _m: None)
    assert len(reviewer.sent) == 1 and again.chapters == 0           # nothing to review
    path = book / core.INTERACTIVE_FOLDER / PICS[0]
    stat = path.stat()
    path.write_bytes(_picture((1, 2, 3), (61, 90)))                   # a new picture under the same name
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    qir.review_book(str(book), dict(CONFIG), {}, reviewer, log=lambda _m: None)
    assert len(reviewer.sent) == 2
    assert PICS[0] in reviewer.sent[1]['messages'][-1]['content'][0]['text']
    assert PICS[1] not in reviewer.sent[1]['messages'][-1]['content'][0]['text']


def test_a_picture_the_reply_does_not_name_is_left_unreviewed_and_a_failing_request_is_logged_not_retried(book):
    logs = []
    reviewer = Reviewer(lambda _t: _verdicts((PICS[0], True, [])))
    result = qir.review_book(str(book), dict(CONFIG), {}, reviewer, log=logs.append)
    assert result.unanswered == 1 and any('no verdict' in line for line in logs)
    assert 'qa' not in _entry(book)['images'][1]

    class Down(Reviewer):
        def send(self, *args, **kwargs):
            self.sent.append(1)
            raise RuntimeError('503')
    down = Down(None)
    failed = qir.review_book(str(book), dict(CONFIG), {}, down, log=logs.append)
    assert failed.errors == 1 and len(down.sent) == 1


def test_stop_ends_the_review_before_the_next_request(book):
    stop = threading.Event()
    stop.set()
    reviewer = Reviewer(lambda _t: '')
    result = qir.review_book(str(book), dict(CONFIG), {}, reviewer, log=lambda _m: None, stop=stop)
    assert result.stopped and reviewer.sent == []


def test_a_book_without_interactive_images_reviews_nothing(tmp_path):
    logs = []
    assert qir.run_scan_step(str(tmp_path), {qir.ENABLED_KEY: True}, logs.append) is None
    assert any('no Interactive Images' in line for line in logs)
    assert qir.run_scan_step(str(tmp_path), {qir.ENABLED_KEY: False}, logs.append) is None


# ---------------------------------------------------------------------------------------------
# The settings: keys, defaults, placeholders, the schema mobile builds its settings from
# ---------------------------------------------------------------------------------------------

def test_the_review_settings_default_to_off_with_the_draft_prompts_and_a_blank_prompt_is_the_default():
    settings = qir.review_settings({})
    assert not settings.enabled and settings.redo
    assert settings.prompt == prompt_defaults.DEFAULT_QA_IMAGE_REVIEW_PROMPT
    assert settings.picture_prompt == prompt_defaults.DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT
    assert settings.redo_prompt == prompt_defaults.DEFAULT_QA_IMAGE_REDO_PROMPT
    blank = qir.review_settings({qir.PROMPT_KEY: '  ', qir.REDO_PROMPT_KEY: '', qir.ENABLED_KEY: 1, qir.REDO_KEY: 0})
    assert blank.enabled and not blank.redo and blank.prompt == settings.prompt and blank.redo_prompt == settings.redo_prompt
    assert qir.review_settings({qir.PROMPT_KEY: 'mine {pictures}'}).prompt == 'mine {pictures}'


def test_the_default_prompts_are_marked_as_drafts_and_use_only_listed_placeholders():
    import re
    source = (SRC / 'prompt_defaults.py').read_text(encoding='utf-8')
    assert "DRAFT wording, pending the owner's approval" in source.split('DEFAULT_QA_IMAGE_REVIEW_PROMPT')[0][-600:]
    for key, text in qir.PROMPT_DEFAULTS.items():
        listed = prompt_defaults.PROMPT_INPUT_PLACEHOLDERS['qa_scanner_settings.' + key]
        assert set(re.findall(r'\{([A-Za-z_]+)\}', text)) <= set(listed), key
    # the placeholders of the first prompt that the chapter fills are all described
    assert {'pictures', 'chapter_title', 'glossary_entries', 'character_profiles', 'reference_list'} == set(
        prompt_defaults.PROMPT_INPUT_PLACEHOLDERS['qa_scanner_settings.ai_image_review_prompt'])


def test_the_qa_scan_defaults_declare_the_new_keys():
    import qa_scan_runtime
    defaults = qa_scan_runtime.default_qa_scan_settings()
    assert defaults['check_ai_image_review'] is False and defaults['ai_image_review_redo'] is True


def test_the_schema_has_the_keys_with_the_prompt_defaults_and_they_reuse_the_truncation_key_settings():
    import settings_schema as schema
    keys = {f'qa_scanner_settings.{name}' for name in (
        'check_ai_image_review', 'ai_image_review_redo', 'ai_image_review_prompt',
        'ai_image_review_picture_prompt', 'ai_image_redo_prompt')}
    specs = {spec.key: spec for spec in schema.all_settings()} if hasattr(schema, 'all_settings') else None
    data = __import__('settings_schema_data').SETTINGS
    assert keys <= set(data)
    # no second set of key settings: nothing like ai_image_review_api_key / _model exists
    assert not [k for k in data if 'image_review' in k and k.rsplit('.', 1)[-1] not in
                {name.split('.', 1)[1] for name in keys}]
    assert specs is None or keys <= set(specs)


def test_the_new_step_is_wired_into_the_scan_after_the_ai_truncation_check():
    source = (SRC / 'scan_html_folder.py').read_text(encoding='utf-8')
    assert source.index("AI Truncation Detection (uses API, threaded)") < source.index("check_ai_image_review")
    assert source.index("check_ai_image_review") < source.index("run_glossary_name_check(folder_path, results, qa_settings, log, epub_path")
    assert "from qa_image_review_core import run_scan_step" in source


def test_the_truncation_checker_and_the_review_build_their_client_with_one_shared_function():
    # qa_scan_client holds the setup (key priority, key pool, QA scan keys, endpoint); neither caller keeps a copy
    scan = (SRC / 'scan_html_folder.py').read_text(encoding='utf-8')
    review = (SRC / 'qa_image_review_core.py').read_text(encoding='utf-8')
    for source in (scan, review):
        assert "from qa_scan_client import build_ai_truncation_client" in source
        assert "ai_truncation_send_params" in source
        for copy_marker in ("ai_truncation_detection_keys', [])", "set_in_memory_qa_scan_keys",
                            "os.getenv('API_KEY'", "create_client_with_multi_key_support("):
            assert copy_marker not in source
    assert qir.CONTEXT == 'qa_truncation'


class _MadeClient:
    def __init__(self, api_key, model, output_dir, config):
        self.api_key, self.model, self.output_dir, self.config = api_key, model, output_dir, config


@pytest.fixture
def made_clients(monkeypatch):
    import extract_glossary_from_epub
    import unified_api_client

    made = []

    def create(api_key, model, output_dir, config):
        made.append(_MadeClient(api_key, model, output_dir, config))
        return made[-1]

    monkeypatch.setattr(extract_glossary_from_epub, 'create_client_with_multi_key_support', create)
    monkeypatch.setattr(unified_api_client.UnifiedClient, 'set_in_memory_qa_scan_keys',
                        staticmethod(lambda *a, **k: made.append(('qa_keys', a, k))), raising=False)
    for name in ('USE_AI_TRUNCATION_DETECTION_KEYS', 'AI_TRUNCATION_DETECTION_API_KEYS', 'USE_QA_SCAN_KEYS',
                 'QA_SCAN_API_KEYS'):
        monkeypatch.delenv(name, raising=False)
    return made


def test_the_review_client_uses_the_dedicated_key_model_and_endpoint_and_keeps_the_live_config(made_clients):
    live = {'api_key': 'main-key', 'model': 'main-model', 'openai_base_url': ''}
    qa = {'_live_config': live, '_live_api_key': 'gui-key', '_live_model': 'gui-model',
          'ai_truncation_api_key': ' qa-key ', 'ai_truncation_model': 'qa-model',
          'ai_truncation_endpoint_url': 'http://local:1234/v1'}
    stop = lambda: False  # noqa: E731
    client, config = qir.build_scan_client(qa, 'C:/book', lambda _m: None, stop)
    assert (client.api_key, client.model, client.output_dir) == ('qa-key', 'qa-model', 'C:/book')
    assert client.config['use_custom_openai_endpoint'] is True
    assert client.config['openai_base_url'] == 'http://local:1234/v1'
    assert client.context == 'qa_truncation' and client._stop_callback is stop
    # the config the review (and its redo image client) use is the live one, without the review's endpoint
    assert config == live and 'use_custom_openai_endpoint' not in config
    assert os.environ['USE_AI_TRUNCATION_DETECTION_KEYS'] == '0' and os.environ['USE_QA_SCAN_KEYS'] == '0'


def test_the_review_client_falls_back_to_the_gui_key_and_uses_the_key_pool_and_qa_scan_keys(made_clients):
    import qa_scan_client

    pool = [{'api_key': 'pool-key', 'model': 'pool-model', 'enabled': True}]
    live = {'use_ai_truncation_detection_keys': True, 'ai_truncation_detection_keys': pool,
            'use_qa_scan_keys': True, 'qa_scan_keys': [{'api_key': 'scan'}], 'use_multi_api_keys': True}
    built = qa_scan_client.build_ai_truncation_client({'_live_config': live, '_live_api_key': 'gui-key'}, 'out',
                                                      lambda _m: None)
    assert (built.client.api_key, built.client.model) == ('pool-key', 'pool-model')
    assert built.client.config['use_multi_api_keys'] is False and built.client.config['multi_api_keys'] == []
    assert os.environ['USE_AI_TRUNCATION_DETECTION_KEYS'] == '1'
    assert json.loads(os.environ['AI_TRUNCATION_DETECTION_API_KEYS']) == pool
    assert os.environ['USE_QA_SCAN_KEYS'] == '1' and json.loads(os.environ['QA_SCAN_API_KEYS']) == [{'api_key': 'scan'}]
    assert any(isinstance(m, tuple) and m[0] == 'qa_keys' for m in made_clients)
    worker = built.new_client()
    assert worker is not built.client and (worker.api_key, worker.model) == ('pool-key', 'pool-model')
    # without a pool: the live main GUI key and model
    built = qa_scan_client.build_ai_truncation_client(
        {'_live_config': {'model': 'cfg-model'}, '_live_api_key': 'gui-key', '_live_model': 'gui-model'}, 'out',
        lambda _m: None)
    assert (built.client.api_key, built.client.model) == ('gui-key', 'gui-model')
    with pytest.raises(RuntimeError):
        qa_scan_client.build_ai_truncation_client(
            {'_live_config': {'use_ai_truncation_detection_keys': True, 'ai_truncation_detection_keys': [
                {'api_key': 'x', 'enabled': False, 'model': 'm'}]}}, 'out', lambda _m: None)


@pytest.mark.parametrize('qa, config, expected', [
    ({'ai_truncation_temperature': 0, 'ai_truncation_max_tokens': 2000}, {}, (0.0, 2000)),
    ({'ai_truncation_temperature': 0.0}, {'translation_temperature': 0.9}, (0.0, 2000)),
    ({'ai_truncation_temperature': -1, 'ai_truncation_max_tokens': -1},
     {'translation_temperature': 0.7, 'max_output_tokens': 64000}, (0.7, 64000)),
    ({'ai_truncation_temperature': 0.4, 'ai_truncation_max_tokens': 0}, {}, (0.4, 2000)),
])
def test_the_review_reads_the_truncation_checkers_temperature_and_token_settings(qa, config, expected):
    import qa_scan_client

    assert qa_scan_client.ai_truncation_send_params(qa, config) == expected
    assert qir._send_params(qa, config) == (expected[0], max(expected[1], 1000))


def test_a_truncation_temperature_of_zero_is_sent_as_zero(book):
    reviewer = Reviewer(lambda _t: _verdicts((PICS[0], True, []), (PICS[1], True, [])))
    config = dict(CONFIG, translation_temperature=0.8)
    qir.review_book(str(book), config, {qir.ENABLED_KEY: True, 'ai_truncation_temperature': 0}, reviewer,
                    log=lambda _m: None)
    assert reviewer.sent and all(sent['temperature'] == 0.0 for sent in reviewer.sent)


@pytest.mark.parametrize('value, expected', [(0, 0.0), (0.0, 0.0), ('0', 0.0), (0.5, 0.5), (None, 0.3), ('', 0.3),
                                             ('missing', 0.3)])
def test_the_runner_sends_an_explicit_temperature_of_zero_and_falls_back_only_when_it_is_missing(value, expected):
    reviewer = Reviewer(lambda _t: 'ok')
    config = {} if value == 'missing' else {'temperature': value}
    assert runner._send(reviewer, [{'role': 'user', 'content': 'hi'}], config, 'ctx') == 'ok'
    assert reviewer.sent[0]['temperature'] == expected

# ---------------------------------------------------------------------------------------------
# The desktop prompt editor (the dialog the AI truncation prompt had, now shared)
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_prompt_editor_saves_the_text_with_or_without_a_role_and_resets_to_the_default(qapp, monkeypatch):
    import qt_widget_helpers as helpers
    from PySide6.QtWidgets import QMessageBox, QTextEdit, QRadioButton
    monkeypatch.setattr(helpers, 'saved_beep', lambda: None)
    saved = []
    dialog = helpers.open_qa_prompt_editor(None, 'Title', 'Label', 'my text {issues}', 'the default',
                                           lambda text, role: saved.append((text, role)),
                                           placeholders={'issues': 'what is wrong'})
    try:
        assert dialog.findChildren(QRadioButton) == []                    # no role row without a role
        edit = dialog.findChild(QTextEdit)
        assert edit.toPlainText() == 'my text {issues}'
        edit.setPlainText('  new text  ')
        save = [b for b in dialog.findChildren(helpers.QPushButton) if 'Save' in b.text()][0]
        save.click()
        assert saved == [('new text', None)]
        monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.Yes)
        reset = [b for b in dialog.findChildren(helpers.QPushButton) if 'Reset' in b.text()][0]
        reset.click()
        assert edit.toPlainText() == 'the default'
    finally:
        dialog.close()
        dialog.deleteLater()

    saved.clear()
    dialog = helpers.open_qa_prompt_editor(None, 'T', 'L', 'p', 'd', lambda text, role: saved.append((text, role)),
                                           role='user')
    try:
        radios = dialog.findChildren(QRadioButton)
        assert [r.isChecked() for r in radios] == [False, True]          # System, User: the saved role is User
        [b for b in dialog.findChildren(helpers.QPushButton) if 'Save' in b.text()][0].click()
        assert saved == [('p', 'user')]
    finally:
        dialog.close()
        dialog.deleteLater()

    saved.clear()   # a system prompt with its user prompt
    dialog = helpers.open_qa_prompt_editor(None, 'T', 'System', 's', 'sd', lambda *texts: saved.append(texts),
                                           second=('User', 'u', 'ud'), about='What they are for')
    try:
        system, user = dialog.findChildren(QTextEdit)
        assert (system.toPlainText(), user.toPlainText()) == ('s', 'u')
        user.setPlainText(' mine ')
        [b for b in dialog.findChildren(helpers.QPushButton) if 'Save' in b.text()][0].click()
        assert saved == [('s', 'mine')]
        [b for b in dialog.findChildren(helpers.QPushButton) if 'Reset' in b.text()][0].click()
        assert (system.toPlainText(), user.toPlainText()) == ('sd', 'ud')
    finally:
        dialog.close()
        dialog.deleteLater()


class _QaOwner:
    """The QA Scanner settings dialog's owner: the mixin over a recording config (every other attribute a mock)."""

    def __new__(cls):
        from unittest.mock import MagicMock
        import QA_Scanner_GUI as gui

        class Owner(gui.QAScannerMixin):
            def __init__(self):
                self.config = {'qa_scanner_settings': {}}

            def __getattr__(self, name):
                if name == '_qa_settings_dialog' or name.startswith('__'):
                    raise AttributeError(name)
                value = MagicMock()
                object.__setattr__(self, name, value)
                return value

            def append_log(self, message):
                pass

            def save_config(self, show_message=False):
                pass

            def _create_styled_checkbox(self, text):
                from PySide6.QtWidgets import QCheckBox
                return QCheckBox(text)

        return Owner()


def test_the_qa_scanner_settings_dialog_has_the_review_widgets_and_saves_the_new_keys(qapp, monkeypatch):
    """The real dialog (offscreen): the toggle, the redo box and the three prompt buttons; an edited prompt and
    the toggle are in the saved settings, the AI truncation prompt is edited by the same shared dialog."""
    import qt_widget_helpers as helpers
    from PySide6.QtWidgets import QCheckBox, QDialog, QPushButton, QTextEdit
    monkeypatch.setattr(helpers, 'saved_beep', lambda: None)
    owner, parent, saved = _QaOwner(), QDialog(), {}
    owner.show_qa_scanner_settings(parent, saved, show=False)
    for _ in range(300):
        qapp.processEvents()
    dialog = owner._qa_settings_dialog
    try:
        buttons = {b.text().strip(): b for b in dialog.findChildren(QPushButton)}
        for name in ('Edit Prompt', 'Review Prompt', 'Picture Prompt', 'Redo Prompt'):
            assert any(text.endswith(name) for text in buttons), name
        toggle = [c for c in dialog.findChildren(QCheckBox) if c.text().startswith('AI Image Review')][0]
        redo = [c for c in dialog.findChildren(QCheckBox) if c.text().startswith('Redo failed pictures')][0]
        assert not toggle.isChecked() and redo.isChecked()
        review = [b for t, b in buttons.items() if t.endswith('Review Prompt')][0]
        assert not review.isEnabled()                          # off with the toggle
        toggle.setChecked(True)
        assert review.isEnabled()
        assert owner.config['qa_scanner_settings']['check_ai_image_review'] is True   # persisted on click
        review.click()
        editor = [d for d in dialog.findChildren(QDialog) if 'Edit Review Prompt' in d.windowTitle()][0]
        assert editor.findChild(QTextEdit).toPlainText() == prompt_defaults.DEFAULT_QA_IMAGE_REVIEW_PROMPT
        editor.findChild(QTextEdit).setPlainText('my review {pictures}')
        [b for b in editor.findChildren(QPushButton) if 'Save' in b.text()][0].click()
        [b for b in dialog.findChildren(QPushButton) if b.text() == 'Save Settings'][0].click()
        for _ in range(50):
            qapp.processEvents()
        stored = owner.config['qa_scanner_settings']
        assert stored['check_ai_image_review'] is True and stored['ai_image_review_redo'] is True
        assert stored['ai_image_review_prompt'] == 'my review {pictures}'
        assert stored['ai_image_review_picture_prompt'] == prompt_defaults.DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT
        assert stored['ai_image_redo_prompt'] == prompt_defaults.DEFAULT_QA_IMAGE_REDO_PROMPT
        # the AI truncation prompt editor is the same dialog (with its System / User role row)
        [b for t, b in buttons.items() if t.endswith('Edit Prompt')][0].setEnabled(True)
        [b for t, b in buttons.items() if t.endswith('Edit Prompt')][0].click()
        truncation = [d for d in dialog.findChildren(QDialog) if 'AI Truncation Detection' in d.windowTitle()][0]
        assert truncation.findChild(QTextEdit).toPlainText().startswith('You are a strict translation quality analyst')
    finally:
        dialog.close()
        dialog.deleteLater()
        parent.deleteLater()
        owner._qa_settings_dialog = None