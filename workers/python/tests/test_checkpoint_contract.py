from pathlib import Path

import pytest

from tempera_worker.llm.finetune import FinetuneManifest, ManifestError, check_resume


def test_checkpoint_contract_ignores_held_out_data(tmp_path: Path) -> None:
    model = tmp_path / "base"
    model.mkdir()
    config = model / "config.json"
    config.write_text("{}")
    train = tmp_path / "train"
    train.write_text("a")
    valid = tmp_path / "valid"
    valid.write_text("b")
    m = FinetuneManifest(str(model), train, tmp_path, tmp_path, valid, tmp_path / "unreadable-test")
    marker = tmp_path / "training.sha256"
    signature = check_resume(m)
    marker.write_text(signature)
    m.resume_from = tmp_path
    assert check_resume(m) == signature
    for path in (train, valid, config):
        old = path.read_text()
        path.write_text("changed")
        with pytest.raises(ManifestError):
            check_resume(m)
        path.write_text(old)
    m.params["max_len"] = 512
    with pytest.raises(ManifestError):
        check_resume(m)
    m.params.clear()
    m.seed += 1
    with pytest.raises(ManifestError):
        check_resume(m)
    m.seed -= 1
    marker.write_text("incomplete")
    with pytest.raises(ManifestError):
        check_resume(m)
