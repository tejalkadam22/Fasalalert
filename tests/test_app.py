from streamlit.testing.v1 import AppTest

def test_loads_in_each_language_and_simulates():
    a=AppTest.from_file("../dashboard/app.py",default_timeout=90).run()
    assert not a.exception
    for lang in ["हिन्दी","मराठी"]:
        a.sidebar.radio[0].set_value(lang).run(); assert not a.exception
    next(s for s in a.slider if "production" in s.label).set_value(-40).run()
    assert not a.exception
