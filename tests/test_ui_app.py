from pathlib import Path

from streamlit.navigation.page import calc_hash
from streamlit.testing.v1 import AppTest

from huntfacts_core import HuntFactsEngine
from ui.components import _safe_link
from ui import runtime


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
VIEWS = [
    "home.py",
    "search.py",
    "evaluation.py",
    "summary.py",
    "about.py",
]


def load_page(name: str) -> AppTest:
    return AppTest.from_file(ROOT / "views" / name, default_timeout=30).run()


def load_app_page(url_path: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30).run()
    app._page_hash = calc_hash(url_path)
    return app.run()


def test_each_view_loads_without_exception():
    for name in VIEWS:
        app = load_page(name)
        assert not app.exception, name


def test_all_pages_load_through_app_entrypoint():
    for url_path in ("", "cari", "evaluasi", "ringkasan", "tentang"):
        app = load_app_page(url_path)
        assert not app.exception, url_path


def test_search_examples_clear_and_submit_without_exception():
    app = load_page("search.py")
    examples = app.button
    assert len(examples) >= 5

    for index in range(3):
        app.button[index].click().run()
        assert not app.exception
        assert app.text_area[0].value

    app.text_area[0].set_value(
        "info relawan nakes pasien covid wisma atlet jakarta"
    ).run()
    app.button[3].click().run()
    assert not app.exception

    app.button[4].click().run()
    assert not app.exception
    assert app.text_area[0].value == ""


def test_search_query_script_is_escaped():
    app = load_app_page("cari")
    app.text_area[0].set_value('<script>alert("x")</script>').run()
    app.button[3].click().run()

    markdown = "\n".join(element.value for element in app.markdown)
    assert "<script>" not in markdown
    assert "&lt;script&gt;" in markdown
    assert not app.exception


def test_query_over_5000_characters_is_rejected():
    assert runtime.validate_query("x" * 5001) == (
        "Pesan terlalu panjang. Maksimal 5.000 karakter. Persingkat lalu coba lagi."
    )


def test_external_links_are_not_rendered():
    assert _safe_link("https://evil.example/article") is None
    assert _safe_link("http://turnbackhoax.id/article") is None
    assert _safe_link("https://turnbackhoax.id/article") == (
        "https://turnbackhoax.id/article"
    )


def test_search_error_is_friendly_without_technical_trace(monkeypatch):
    def raise_search_error(*args, **kwargs):
        raise RuntimeError("SECRET_TRACE")

    monkeypatch.setattr(HuntFactsEngine, "search", raise_search_error)
    app = load_app_page("cari")
    app.text_area[0].set_value("query").run()
    app.button[3].click().run()

    errors = "\n".join(element.value for element in app.error)
    assert "Pencarian belum dapat dilakukan" in errors
    assert "SECRET_TRACE" not in errors
    assert not app.exception


def test_dense_failure_falls_back_to_bm25(monkeypatch):
    class FakeEngine:
        def search(self, *args, **kwargs):
            return ["term"], [{"doc_id": 1, "score": 1.0}]

    monkeypatch.setattr(runtime, "load_dense_runtime", lambda engine: None)
    outcome = runtime.search_with_fallback(
        FakeEngine(),
        "query",
        method="hybrid",
        top_k=10,
        weights=(1.0, 0.0),
        reduce_k=None,
    )

    assert outcome.rows == [{"doc_id": 1, "score": 1.0}]
    assert outcome.notice == (
        "Mode hybrid belum tersedia. Pencarian dilanjutkan memakai BM25."
    )
