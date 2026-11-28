"""Headless smoke test of the Streamlit UI (needs econ_data/ built)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
HAVE_DATA = (Path(APP).parent / "econ_data" / "earnings_profile.csv").exists()


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
@pytest.mark.parametrize(
    "country",
    [
        "Netherlands",
        "United States",
        "Switzerland",
        "Portugal",
        "United Kingdom",
        "Canada",
        "Liechtenstein",
    ],
)
def test_app_runs_for_country(country):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value(country).run()
    assert not at.exception, at.exception
    assert any(country in t.value for t in at.title)
    assert len(at.metric) == 5 + 10  # headline row + job market (2 partners x 5)


def _widget(at, kind, label):
    return next(widget for widget in getattr(at.sidebar, kind) if widget.label.startswith(label))


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
def test_app_toggles():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    _widget(at, "radio", "Tenure").set_value("Rent forever").run()
    _widget(at, "toggle", "Show in today").set_value(False).run()
    _widget(at, "radio", "Currency").set_value("USD").run()
    _widget(at, "checkbox", "Simulate a job loss").set_value(True).run()
    _widget(at, "selectbox", "Child 1").set_value("none").run()
    _widget(at, "radio", "Main parental leave").set_value("Partner 1").run()
    _widget(at, "number_input", "Cars owned").set_value(0).run()
    _widget(at, "checkbox", "Use the country's lending rules").set_value(False).run()
    assert not at.exception, at.exception


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
def test_app_us_state():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value("United States").run()
    _widget(at, "selectbox", "US state").set_value("CA").run()
    assert not at.exception, at.exception
    assert any("California" in t.value for t in at.title)


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
@pytest.mark.parametrize("country", ["Sweden", "United States", "United Kingdom", "Canada"])
def test_app_degrees(country):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value(country).run()
    _widget(at, "selectbox", "P1 highest degree").set_value("bachelor").run()
    _widget(at, "selectbox", "P2 highest degree").set_value("upper_secondary").run()
    assert not at.exception, at.exception
    metrics = {x.label: x.value for x in at.metric}
    if (Path(APP).parent / "econ_data" / "labour_market.csv").exists():
        assert metrics["Functional unemployment"] not in ("—", None)
        assert metrics["Underemployed"] not in ("—", None)
    _widget(at, "checkbox", "Pay follows the degree").set_value(False).run()
    assert not at.exception, at.exception


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
@pytest.mark.parametrize("country", ["Germany", "United States", "Iceland"])
def test_app_outlook_and_life_factors(country):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value(country).run()
    _widget(at, "radio", "House prices & rents").set_value("Recent trend (10 yrs)").run()
    _widget(at, "radio", "After the fixed period").set_value("20-year average").run()
    _widget(at, "number_input", "Gift from family").set_value(30000.0).run()
    _widget(at, "number_input", "Inheritance (").set_value(100000.0).run()
    _widget(at, "slider", "Parents pay this share").set_value(50).run()
    _widget(at, "slider", "Main parent's lasting pay").set_value(7).run()
    _widget(at, "number_input", "Years of paid long-term care").set_value(3).run()
    _widget(at, "radio", "In retirement we spend").set_value("Only the pension").run()
    _widget(at, "radio", "How we hold our savings").set_value("Custom").run()
    _widget(at, "slider", "% kept in bank deposits").set_value(30).run()
    _widget(at, "slider", "% of investments in shares").set_value(80).run()
    _widget(at, "number_input", "Student debt at the start").set_value(40000.0).run()
    _widget(at, "number_input", "Interest %/yr").set_value(5.0).run()
    _widget(at, "number_input", "Repaid over").set_value(20).run()
    _widget(at, "radio", "How we hold our savings").set_value("Invest everything").run()
    if country == "United States":
        _widget(at, "selectbox", "P1 now").set_value("PT").run()
        _widget(at, "number_input", "P1 gross pay now").set_value(1200.0).run()
        _widget(at, "selectbox", "P2 now").set_value("FT_nongrad").run()
        _widget(at, "number_input", "P2 gross pay now").set_value(3000.0).run()
        _widget(at, "radio", "Job market ahead").set_value(
            "Keeps changing as in the last year (5 more years)"
        ).run()
        _widget(at, "radio", "Costs ahead").set_value("All rise with prices").run()
        _widget(at, "checkbox", "Careers follow today's job market").set_value(False).run()
    assert not at.exception, at.exception
    assert any(metric.label.startswith("Net worth at retirement") for metric in at.metric)


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
@pytest.mark.parametrize("country", ["United States", "Germany"])
def test_app_generations_wealth_and_own_inflation(country):
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    at.sidebar.selectbox[0].set_value(country).run()
    _widget(at, "selectbox", "P1 now").set_value("PT").run()
    _widget(at, "radio", "How far our generation").set_value("full").run()
    _widget(at, "radio", "Today's money means").set_value("own").run()
    _widget(at, "number_input", "Partner 1 age").set_value(45).run()
    _widget(at, "checkbox", "We already own our home").set_value(True).run()
    assert not at.exception


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
def test_app_compares_us_states():
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    at.sidebar.selectbox[0].set_value("United States").run()
    months = _widget(at, "multiselect", "Compare with")
    assert "United States – California" in months.options and "United States" not in months.options
    months.set_value(["United States – California", "United States – Mississippi"]).run()
    assert not at.exception, at.exception
    t = next(frame.value for frame in at.dataframe if "country" in frame.value.columns)
    assert list(t["country"]) == [
        "United States",
        "United States – California",
        "United States – Mississippi",
    ]
    income_ratio = t.set_index("country")["net income /mo"]
    # state pay, taxes and prices differ (careers follow state earnings too)
    assert (
        income_ratio["United States – California"]
        > income_ratio["United States"]
        > income_ratio["United States – Mississippi"]
    )
    # choosing a state as the main place removes it from the comparison
    _widget(at, "selectbox", "US state").set_value("CA").run()
    assert not at.exception, at.exception
    assert "United States – California" not in _widget(at, "multiselect", "Compare with").value


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
def test_app_restores_saved_settings():
    """What the browser saved (localStorage) is put back into the widgets."""
    at = AppTest.from_file(APP, default_timeout=90)
    for k, value in {
        "w:country": "United States",
        "w:us_state": "NY",
        "w:p1_age": 31,
        "w:p2_age": 33,
        "w:compare_with": ["United States – Ohio"],
        "_restored": True,
    }.items():
        at.session_state[k] = value
    at.run()
    assert not at.exception, at.exception
    assert any("New York" in t.value for t in at.title)
    assert _widget(at, "number_input", "Partner 1 age").value == 31
    assert _widget(at, "multiselect", "Compare with").value == ["United States – Ohio"]
    # every setting has a key that can be saved
    import ast

    tree = ast.parse(Path(APP).read_text())
    widgets = {
        "selectbox",
        "radio",
        "multiselect",
        "slider",
        "number_input",
        "checkbox",
        "toggle",
        "text_input",
        "select_slider",
    }
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in widgets
        ):
            assert any(k.arg == "key" for k in n.keywords), n.lineno
    # reset: back to the defaults
    _widget(at, "button", "↺ Reset").click().run()
    assert not at.exception, at.exception
    assert _widget(at, "number_input", "Partner 1 age").value == 23


def _share_code(version: int, settings: dict) -> str:
    """The link format: compact JSON {"v": version, "s": settings}, zlib, URL-safe base64."""
    import base64
    import json
    import zlib

    raw = json.dumps({"v": version, "s": settings}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode().rstrip("=")


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
@pytest.mark.parametrize(
    "version,settings",
    [
        (
            2,
            {
                "w:country": "United States",
                "w:us_state": "NY",
                "w:p1_age": 31,
                "w:compare_with": ["Germany"],
                "w:marriage_age": 33,
            },
        ),
        (
            1,
            {
                "w:cname": "United States",
                "w:state": "NY",
                "w:a1": 31,  # a v0.8 link
                "w:cmp_names": ["Germany"],
                "w:m_age31": 33,
                "w:m_age23": 40,
            },
        ),
    ],
)
def test_app_opens_a_shared_link(version, settings):
    """?plan=... loads every setting in it, and the page offers a link for its own."""
    at = AppTest.from_file(APP, default_timeout=90)
    at.query_params["plan"] = _share_code(version, settings)
    at.run()
    assert not at.exception, at.exception
    assert any("New York" in t.value for t in at.title)
    assert _widget(at, "number_input", "Partner 1 age").value == 31
    assert _widget(at, "multiselect", "Compare with").value == ["Germany"]
    assert _widget(at, "number_input", "Marriage at P1 age").value == 33
    assert "plan" not in at.query_params  # later edits are the viewer's own
    assert any("shared plan" in i.value for i in at.sidebar.info)
    # the page's own link carries the same settings
    import base64
    import json
    import zlib

    link = at.code[0].value
    code = link.split("?plan=")[1]
    decoded = json.loads(zlib.decompress(base64.urlsafe_b64decode(code + "=" * (-len(code) % 4))))
    assert (
        decoded["v"] == 2 and decoded["s"]["w:p1_age"] == 31 and decoded["s"]["w:us_state"] == "NY"
    )
    assert decoded["s"]["w:marriage_age"] == 33
    assert len(link) < 4000  # comfortably within URL limits


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
def test_app_rejects_a_broken_link():
    at = AppTest.from_file(APP, default_timeout=90)
    at.query_params["plan"] = _share_code(2, {"w:p1_age": 31})[:-12]  # cut short
    at.run()
    assert not at.exception, at.exception
    assert any("could not be read" in warning.value for warning in at.sidebar.warning)
    assert _widget(at, "number_input", "Partner 1 age").value == 23


@pytest.mark.skipif(not HAVE_DATA, reason="run build_econ_dataset.py first")
def test_compare_tab_charts_wages_prices_and_house_purchases():
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["w:compare_with"] = ["Germany", "Spain"]
    at.run()
    assert not at.exception, at.exception
    import plotly.io

    figures = [plotly.io.from_json(e.proto.spec) for e in at.get("plotly_chart")]
    titles = {figure.layout.title.text: figure for figure in figures if figure.layout.title.text}
    assert "Wages over time (household, before tax)" in titles
    assert "Consumer prices over time" in titles
    prices = [t for t in titles["Consumer prices over time"].data if t.name]
    import base64

    import numpy as np

    def array_of(value):  # plotly 6 sends arrays as {"dtype", "bdata"}
        return (
            np.frombuffer(base64.b64decode(value["bdata"]), value["dtype"])
            if isinstance(value, dict)
            else np.asarray(value)
        )

    assert len(prices) == 3 and all(abs(array_of(t.y)[0] - 100) < 1e-6 for t in prices)
    houses = [
        t
        for t in titles["Net worth over life"].data
        if t.text is not None and "🏠" in list(t.text)
    ]
    assert houses, "no house-purchase markers"
