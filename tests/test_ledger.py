import json

from ce.ledger.ledger import Ledger


def _lg(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    for i in range(5):
        lg.append("prediction", {"symbol": f"S{i}", "prob": 0.5})
    return lg


def test_chain_verifies(tmp_path):
    lg = _lg(tmp_path)
    assert lg.verify().ok
    assert len(list(lg.events("prediction"))) == 5


def _rewrite(lg, f):
    lines = lg.path.read_text().splitlines()
    lg.path.write_text("\n".join(f(lines)) + "\n")


def test_edit_detected(tmp_path):
    lg = _lg(tmp_path)

    def edit(lines):
        e = json.loads(lines[2]); e["payload"]["prob"] = 0.9; lines[2] = json.dumps(e)
        return lines
    _rewrite(lg, edit)
    assert not lg.verify().ok


def test_delete_and_reorder_detected(tmp_path):
    lg = _lg(tmp_path)
    _rewrite(lg, lambda ls: ls[:2] + ls[3:])
    assert not lg.verify().ok
    lg2 = _lg(tmp_path / "b")
    _rewrite(lg2, lambda ls: [ls[1], ls[0]] + ls[2:])
    assert not lg2.verify().ok


def test_outcome_links_prediction(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    h = lg.record_prediction({"symbol": "X", "date": "2020-01-01", "prob": 0.6})
    assert len(lg.open_predictions()) == 1
    lg.record_outcome(h, {"label": 1})
    assert len(lg.open_predictions()) == 0 and lg.verify().ok
