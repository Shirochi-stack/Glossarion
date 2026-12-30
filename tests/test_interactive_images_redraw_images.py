"""Interactive Images, Gallery › Fix selected / Regenerate selected: several pictures in one job, in parallel
(``interactive_images_runner.redraw_images``)."""
import sys
import threading
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(TESTS_DIR), str(TESTS_DIR.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_fix import CONFIG, IMAGE, _picture, _pixel, book  # noqa: E402,F401

NEW = (250, 250, 250)
NAMES = [IMAGE] + [f'Glossarion_ch001_{n}.png' for n in (2, 3, 4)]


def _four(book):
    """The fixture's book with four pictures in its chapter."""
    folder = Path(core.interactive_dir(str(book)))
    path = core.progress_path(str(book))
    entry = dict(ipc.read_progress_file(path)['chapters']['response_001_c.html'])
    entry['images'] = [dict(entry['images'][0], file=name) for name in NAMES]
    for name in NAMES:
        (folder / name).write_bytes(_picture())
    ipc.set_entry(path, 'response_001_c.html', entry)
    return folder


class Clients:
    """Image clients that count how many requests are open at once; the first ``meet`` of them wait for each other."""

    def __init__(self, meet=1, fail=None):
        self.barrier = threading.Barrier(meet)
        self.fail = fail
        self.lock = threading.Lock()
        self.open = self.most = self.calls = 0

    def factory(self, kind, model, config, output_dir):
        outer = self

        class Client:
            def __init__(self):
                self.tls = threading.local()

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, *args, **kwargs):
                with outer.lock:
                    outer.calls += 1
                    call = outer.calls
                    outer.open += 1
                    outer.most = max(outer.most, outer.open)
                try:
                    outer.barrier.wait(10)
                    if outer.fail == call:
                        raise RuntimeError('refused')
                    self.tls._last_generated_image_bytes = _picture(NEW)
                    return '', 'stop'
                finally:
                    with outer.lock:
                        outer.open -= 1
        return Client()


def _run(book, clients, prompt=None, config=CONFIG, **kwargs):
    seen = []
    result = runner.redraw_images(dict(config), str(book), NAMES, prompt, client_factory=clients.factory,
                                  log=lambda _m: None, glossary_path='', on_result=seen.append, **kwargs)
    return result, seen


def test_regenerate_selected_runs_in_parallel_and_keeps_every_old_picture(book):
    folder = _four(book)
    clients = Clients(meet=4)   # passes only when all four requests are open together
    compiled = []
    (book / 'book.epub').write_bytes(b'x')
    result, seen = _run(book, clients, recompile=compiled.append)
    assert result.ok and result.done == 4 and clients.most == 4
    assert [one.file for one in result.results] == NAMES and {one.file for one in seen} == set(NAMES)
    assert all(_pixel(folder / name)[2] == NEW for name in NAMES)
    records = ipc.read_progress_file(core.progress_path(str(book)))['chapters']['response_001_c.html']['images']
    assert all(len(ipc.picture_versions(record)) == 2 for record in records)   # no version lost to the overlap
    assert compiled == [str(book)]   # once, not per picture


def test_fix_selected_sends_the_same_text_for_each_and_one_failure_does_not_end_the_rest(book):
    folder = _four(book)
    result, seen = _run(book, Clients(meet=4, fail=2), 'Fix the hands')
    assert result.fix and result.done == 3 and len(result.failed) == 1 and len(seen) == 4
    assert sum(_pixel(folder / name)[2] == NEW for name in NAMES) == 3
    assert '3 of 4 pictures fixed' in result.summary() and 'refused' in result.summary()


def test_the_parallel_image_requests_setting_bounds_it_and_a_stop_leaves_pictures_alone(book):
    folder = _four(book)
    clients = Clients()
    result, _seen = _run(book, clients, config=dict(CONFIG, interactive_images_image_workers=1))
    assert result.done == 4 and clients.most == 1
    stop = threading.Event()
    stop.set()
    clients = Clients()
    before = [(folder / name).read_bytes() for name in NAMES]
    result, _seen = _run(book, clients, stop_event=stop)
    assert result.stopped and not result.done and clients.calls == 0
    assert before == [(folder / name).read_bytes() for name in NAMES]
