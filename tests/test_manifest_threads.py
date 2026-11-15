from concurrent.futures import ThreadPoolExecutor

from transitlens.data import manifest


def test_concurrent_writers_and_readers_never_see_a_broken_line(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "version", lambda name: "test")
    path = tmp_path / "manifest.jsonl"
    fits_file = tmp_path / "a.fits"
    fits_file.write_bytes(b"abc")

    def writer(block):
        for i in range(25):
            manifest.record_download(block * 100 + i, "query", [fits_file], manifest_path=path)

    def reader():
        for _ in range(40):
            manifest.read_manifest(path)

    with ThreadPoolExecutor(max_workers=11) as pool:
        futures = [pool.submit(writer, k) for k in range(8)]
        futures += [pool.submit(reader) for _ in range(3)]
        for future in futures:
            future.result()  # re-raises any error from a worker thread

    entries = manifest.read_manifest(path)
    assert len(entries) == 200
    assert len({entry["tic_id"] for entry in entries}) == 200