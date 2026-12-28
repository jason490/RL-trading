import hashlib
import io
import json
import tarfile

import pytest

from rl_stocks.runtime.colab.supervised_cleanup import verify_upload


def test_upload_requires_retained_git_bytes_and_verified_payload(tmp_path, monkeypatch):
    payload = b'{"sample":true}'
    sha = hashlib.sha256(payload).hexdigest()
    data = tmp_path / "data/datasets" / sha
    data.mkdir(parents=True)
    (data / "dataset.json").write_bytes(payload)
    source = dict(revision="a" * 40, dirty="")
    raw = json.dumps(source).encode()
    (tmp_path / "source-git.json").write_bytes(raw)
    blob = hashlib.sha1(b"blob 4\0lock").hexdigest()
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw:
                        f"100644 blob {blob}\trequirements.lock\n".encode())
    path = tmp_path / "upload.tar.gz"

    def package(lock):
        with tarfile.open(path, "w:gz") as archive:
            for name, value in [("source-git.json", raw), ("dataset.json", payload),
                                ("requirements.lock", lock)]:
                member = tarfile.TarInfo(name)
                member.size = len(value)
                archive.addfile(member, io.BytesIO(value))
        return dict(source=source, dataset=sha, upload_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    assert verify_upload(tmp_path, tmp_path, package(b"lock")) == 3
    with pytest.raises(ValueError, match="retained source"):
        verify_upload(tmp_path, tmp_path, package(b"drift"))
    binding = package(b"lock")
    (data / "dataset.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="immutable input"):
        verify_upload(tmp_path, tmp_path, binding)
    assert path.exists()


def test_cleanup_requires_verified_shutdown_and_superseded_log(tmp_path, monkeypatch):
    from rl_stocks.runtime.colab import supervised_cleanup as cleanup

    sid = "rl-stocks-cpu-example"
    folder = tmp_path / "artifacts/colab" / sid
    retained = folder / "retrieved/artifacts"
    (retained / "downside").mkdir(parents=True)
    runtime = tmp_path / ".runtime" / sid
    runtime.mkdir(parents=True)
    progress = runtime / "bootstrap-progress.txt"
    progress.write_bytes(b"first")
    (retained / "bootstrap-log.txt").write_bytes(b"second")
    upload = folder / "upload.tar.gz"
    upload.write_bytes(b"copy")
    archive = folder / "artifacts.tar.gz"
    archive.write_bytes(b"keep")
    model = retained / "downside/model.json"
    model.write_bytes(b"weights")
    models = {model.name: cleanup.checksum(model)}
    binding = dict(dataset="payload", runtime_sha256="study")
    common = dict(session=sid, cleanup_verified=True)
    summary = dict(**common, binding=binding, training_verified=True, artifacts_verified=True)
    (folder / "summary.json").write_text(json.dumps(summary))
    accepted = folder / "acceptance.json"
    accepted.write_text(json.dumps(dict(**common, archive_sha256=cleanup.checksum(archive),
                                        completion=dict(files=models))))
    report = tmp_path / "evaluation.json"
    report.write_text(json.dumps(dict(**common, model_files=models, protocol_sha256="study",
                                      payload="payload", acceptance_sha256=cleanup.checksum(accepted))))
    row = dict(session=sid, training_verified=True, artifacts_verified=True,
               protocol=binding, kind="downside-risk", status="running")
    ledger = runtime.parent / "usage-ledger.json"
    ledger.write_text(json.dumps(dict(attempts=[row])))
    monkeypatch.setattr(cleanup, "verify_upload", lambda *args: 3)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["cleanup", str(report), "--remove"])
    with pytest.raises(ValueError, match="shutdown"):
        cleanup.main()
    row["status"] = "stopped"
    ledger.write_text(json.dumps(dict(attempts=[row])))
    with pytest.raises(ValueError, match="superseded"):
        cleanup.main()
    (retained / "bootstrap-log.txt").write_bytes(b"first and second")
    model.write_bytes(b"modified")
    with pytest.raises(ValueError, match="model verification"):
        cleanup.main()
    model.write_bytes(b"weights")
    monkeypatch.setattr("sys.argv", ["cleanup", str(report)])
    cleanup.main()
    assert upload.exists() and progress.exists()
    monkeypatch.setattr("sys.argv", ["cleanup", str(report), "--remove"])
    cleanup.main()
    assert not upload.exists() and not progress.exists()
    assert model.exists() and archive.exists()
    assert json.loads((tmp_path / "cleanup.json").read_text())["logical_bytes"] == 9


def test_checkpoint_needs_only_confirmed_models_and_retained_log(tmp_path):
    from rl_stocks.runtime.colab.supervised_cleanup import verify_checkpoint

    retained = tmp_path / "artifacts"
    (retained/"example").mkdir(parents=True)
    (retained/"example/model.json").write_bytes(b"weights")
    (retained/"bootstrap-log.txt").write_bytes(b"first second")
    file = tmp_path/"checkpoint-000.tar.gz"
    models = {"model.json": hashlib.sha256(b"weights").hexdigest()}

    def verify(weights=b"weights", log=b"first", extra=False):
        with tarfile.open(file, "w:gz") as archive:
            entries = [("artifacts/example/model.json", weights), ("artifacts/bootstrap-log.txt", log)]
            if extra:
                entries.append(("artifacts/unique", b"record"))
            for name, raw in entries:
                member = tarfile.TarInfo(name)
                member.size = len(raw)
                archive.addfile(member, io.BytesIO(raw))
        verify_checkpoint(file, retained, "example", models)

    verify()
    for change in (dict(weights=b"drift"), dict(log=b"other"), dict(extra=True)):
        with pytest.raises(ValueError):
            verify(**change)
    assert file.exists()
