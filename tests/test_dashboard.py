import json
from unittest.mock import patch

from web.dashboard import Dashboard, comparison_rows, ranking_rows


def test_views_and_downloads_never_rescreen():
    session = Dashboard()
    session.send("React 3 years preferred AWS")
    with patch.object(session.agent, "chat") as chat:
        report = session.state["report_data"]
        for _ in range(2):
            assert ranking_rows(report)[0]["Candidate"] == "Jane"
            assert len(ranking_rows(report)) == 10
            comparison = comparison_rows(report["candidates"][:2])
            assert comparison[0]["Jane"] == "100/100"
            assert comparison[0]["John"] == "90/100"
            markdown, data = session.downloads()
            assert json.loads(data) == report
            assert "Interview questions" in markdown
        chat.assert_not_called()


def test_dashboard_approval_and_isolation():
    desk = Dashboard()
    desk.send("React 3 years")
    desk.send("approve")
    assert not desk.complete
    desk.send("no")
    desk.send("Increase to 5 years")
    assert desk.state["report_data"]["changes"]
    desk.send("approve")
    assert desk.state["pending_ids"] == ["John"]
    desk.send("yes")
    assert desk.complete
    assert desk.state["approved_ids"] == ["John"]
    desk.send("find python")
    assert desk.state["approved_ids"] == ["John"]
    assert Dashboard().state == {}


def test_block_server_files_and_hide_provider_errors():
    desk = Dashboard()
    with patch.object(
        desk.agent, "chat", side_effect=RuntimeError("secret provider error")
    ) as chat:
        desk.send("  /delete result.md")
        desk.send("/export report.json")
        chat.assert_not_called()
        desk.send("React")
        assert desk.failed
        assert "secret" not in str(desk.messages)


def test_streamlit_session():
    from streamlit.testing import v1 as testing

    app = testing.AppTest.from_file("../app.py", default_timeout=30).run()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    assert not app.exception
    click("Run example search")
    assert len(app.dataframe) == 2
    assert len(app.get("download_button")) == 2
    desk = app.session_state["desk"]
    with patch.object(desk.agent, "chat", wraps=desk.agent.chat) as chat:
        app.selectbox[0].select("John").run()
        assert not app.exception
        chat.assert_not_called()
    app.chat_input[0].set_value("Increase minimum experience to 5 years").run()
    assert not app.exception
    assert app.session_state["desk"].state["requirements"]["years"] == 5
    click("Review shortlist for approval")
    click("Cancel approval")
    click("Review shortlist for approval")
    click("Confirm approval")
    assert app.session_state["desk"].state["approved_ids"] == ["John"]
    click("Reset session")
    assert app.text_area and not app.chat_input


def test_job_form_and_unmatched_search():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.text_area[0].set_value("Rust with 15 years of experience")
    next(b for b in app.button if b.label == "Screen candidates").click().run()
    assert not app.exception
    assert app.session_state["desk"].state["requirements"]["must"] == ["rust"]
    assert any("No finalist" in warning.value for warning in app.warning)
    assert not any("approval" in b.label.lower() for b in app.button)
