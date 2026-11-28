from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_and_reacts():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 4
    assert app.title[0].value == "FulfillmentLab"
    app.sidebar.selectbox[0].set_value("peak")
    app.sidebar.slider[0].set_value(60)
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 4
