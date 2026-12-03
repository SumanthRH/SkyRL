"""``publish_device="cuda"`` must produce the same delta as the CPU path.

uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/test_delta_checkpoint_gpu_publish.py
"""

import json

import torch
from safetensors.torch import save_file

from skyrl.backends.skyrl_train.weight_sync.delta.checkpoint import (
    CheckpointIndex,
    DeltaCheckpointPublisher,
    LocalCheckpointStore,
    _count_nonzero_chunked,
    _PinnedSlabAllocator,
)


def _write_checkpoint(path, tensors):
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    with (path / "config.json").open("w", encoding="utf-8") as f:
        json.dump({"model_type": "qwen2"}, f)


def _sparse_update(t: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    mask = torch.rand(t.shape, generator=g) < frac
    return torch.where(mask, t + torch.randn(t.shape, generator=g).to(t.dtype) * 1e-2, t)


def _publish_versions(tmp_path, base_dir, versions, device):
    publisher = DeltaCheckpointPublisher(
        base_model_path=str(base_dir),
        sync_dir=str(tmp_path / f"sync_{device}"),
        publish_staging_dir=str(tmp_path / f"staging_{device}"),
        max_file_size_in_gb=0.01,
        publish_num_workers=4,
        publish_device=device,
    )
    infos, results = [], []
    for tensors in versions:
        result = publisher.create_delta_files([(name, t.cuda()) for name, t in tensors.items()])
        results.append(result)
        infos.append(publisher.publish(result))
    return publisher, infos, results


def test_gpu_publish_matches_cpu_and_roundtrips(tmp_path):
    base = {
        "embed.weight": torch.randn(4096, 1024).to(torch.bfloat16),
        "layers.0.q.weight": torch.randn(512, 512).to(torch.bfloat16),
        "layers.0.norm.weight": torch.randn(512).to(torch.bfloat16),
        "layers.0.f32.weight": torch.randn(333, 7, dtype=torch.float32),
        "unchanged.weight": torch.randn(64, 64).to(torch.bfloat16),
    }
    base_dir = tmp_path / "base"
    _write_checkpoint(base_dir, base)

    versions, cur = [], dict(base)
    for v in range(3):
        cur = {
            name: (t if name == "unchanged.weight" else _sparse_update(t, 0.04, seed=100 * v + i))
            for i, (name, t) in enumerate(cur.items())
        }
        versions.append(cur)

    _, cpu_infos, cpu_results = _publish_versions(tmp_path, base_dir, versions, "cpu")
    gpu_pub, gpu_infos, gpu_results = _publish_versions(tmp_path, base_dir, versions, "cuda")

    for cpu_r, gpu_r in zip(cpu_results, gpu_results):
        assert cpu_r.stats["gpu_tensors"] == 0
        assert gpu_r.stats["gpu_tensors"] == len(base)
        cpu_records = {r.name: r for r in cpu_r.records}
        gpu_records = {r.name: r for r in gpu_r.records}
        assert set(cpu_records) == set(gpu_records)
        assert "unchanged.weight" not in gpu_records
        for name, cr in cpu_records.items():
            gr = gpu_records[name]
            assert gr.checksum == cr.checksum, name
            assert gr.compressed_num_bytes == cr.compressed_num_bytes, name
            assert (gr.dtype, gr.shape, gr.uncompressed_num_bytes) == (cr.dtype, cr.shape, cr.uncompressed_num_bytes)
        assert gpu_r.stats["changed_bytes"] == cpu_r.stats["changed_bytes"]

    # The pinned snapshot holds the latest weights.
    for name, t in versions[-1].items():
        assert gpu_pub.snapshot[name].tobytes() == t.contiguous().view(torch.uint8).numpy().tobytes(), name
    assert gpu_pub._snapshot_allocator is not None
    snapshot_nbytes = sum(t.nbytes for t in base.values())
    assert gpu_pub._snapshot_allocator.requested_nbytes == snapshot_nbytes
    # A snapshot smaller than 8 GiB fits one power-of-two slab.
    assert len(gpu_pub._snapshot_allocator.slabs) == 1
    assert gpu_pub._snapshot_allocator.slab_nbytes == 1 << (snapshot_nbytes - 1).bit_length()

    # A receiver replaying the GPU-published deltas reconstructs the final weights.
    store = LocalCheckpointStore(base_model_path=str(base_dir), local_checkpoint_dir=str(tmp_path / "receiver"))
    store.fetch(target_version=3, sync_dir=gpu_infos[-1]["sync_dir"])
    store.validate_ready(3)
    received = dict(CheckpointIndex(store._current_checkpoint_dir()).iter_tensors())
    for name, t in versions[-1].items():
        assert torch.equal(received[name], t), name

    assert [i["target_version"] for i in cpu_infos] == [i["target_version"] for i in gpu_infos] == [1, 2, 3]


def test_gpu_publish_waits_when_inflight_cap_is_reached(tmp_path, monkeypatch):
    # A cap below one tensor's footprint makes every enqueue wait for the previous tensor.
    monkeypatch.setattr("skyrl.backends.skyrl_train.weight_sync.delta.checkpoint._MAX_GPU_DELTA_INFLIGHT_BYTES", 1024)
    base = {f"layers.{i}.weight": torch.randn(256, 256).to(torch.bfloat16) for i in range(6)}
    base_dir = tmp_path / "base"
    _write_checkpoint(base_dir, base)
    updated = {name: _sparse_update(t, 0.05, seed=i) for i, (name, t) in enumerate(base.items())}
    publisher, infos, results = _publish_versions(tmp_path, base_dir, [updated], "cuda")
    assert results[0].stats["gpu_tensors"] == len(base)
    assert not publisher._gpu_inflight
    # One tensor at a time: the peak is that tensor's input plus its patch.
    assert publisher._gpu_inflight_peak_nbytes == 2 * 256 * 256 * 2
    store = LocalCheckpointStore(base_model_path=str(base_dir), local_checkpoint_dir=str(tmp_path / "receiver"))
    store.fetch(target_version=1, sync_dir=infos[0]["sync_dir"])
    received = dict(CheckpointIndex(store._current_checkpoint_dir()).iter_tensors())
    for name, t in updated.items():
        assert torch.equal(received[name], t), name


def test_count_nonzero_chunked_matches_count_nonzero(monkeypatch):
    monkeypatch.setattr("skyrl.backends.skyrl_train.weight_sync.delta.checkpoint._GPU_COUNT_NONZERO_CHUNK", 1000)
    for n in (999, 1000, 1001, 12345):
        t = torch.randint(0, 4, (n,), dtype=torch.uint8, device="cuda")
        assert int(_count_nonzero_chunked(t)) == int(torch.count_nonzero(t)), n


def test_gpu_publish_converts_dtype_on_device(tmp_path):
    base = {"w": torch.randn(256, 256).to(torch.bfloat16)}
    base_dir = tmp_path / "base"
    _write_checkpoint(base_dir, base)
    # The trainer hands fp32 tensors; the publisher diffs in the checkpoint dtype.
    v1_fp32 = {"w": _sparse_update(base["w"], 0.1, seed=7).float()}
    _, infos, results = _publish_versions(tmp_path, base_dir, [v1_fp32], "cuda")
    assert results[0].stats["gpu_tensors"] == 1
    store = LocalCheckpointStore(base_model_path=str(base_dir), local_checkpoint_dir=str(tmp_path / "receiver"))
    store.fetch(target_version=1, sync_dir=infos[0]["sync_dir"])
    received = dict(CheckpointIndex(store._current_checkpoint_dir()).iter_tensors())
    assert torch.equal(received["w"], v1_fp32["w"].to(torch.bfloat16))


def test_gpu_publish_falls_back_to_cpu_for_host_tensors(tmp_path):
    base = {"w": torch.randn(128, 128).to(torch.bfloat16)}
    base_dir = tmp_path / "base"
    _write_checkpoint(base_dir, base)
    updated = {"w": _sparse_update(base["w"], 0.1, seed=3)}
    publisher = DeltaCheckpointPublisher(
        base_model_path=str(base_dir),
        sync_dir=str(tmp_path / "sync"),
        publish_staging_dir=str(tmp_path / "staging"),
        publish_device="cuda",
    )
    result = publisher.create_delta_files(list(updated.items()))
    assert result.stats["gpu_tensors"] == 0
    assert result.stats["records"] == 1
    assert publisher.snapshot["w"].tobytes() == updated["w"].view(torch.uint8).numpy().tobytes()


def test_pinned_slab_allocator_packs_aligned_slices():
    alloc = _PinnedSlabAllocator(slab_nbytes=4096)
    a = alloc.alloc(1000)
    b = alloc.alloc(1000)
    assert a.is_pinned() and b.is_pinned()
    assert b.data_ptr() - a.data_ptr() == 1024
    c = alloc.alloc(3000)  # does not fit the rest of the first slab
    assert len(alloc.slabs) == 2 and c.data_ptr() == alloc.slabs[1].data_ptr()
    big = alloc.alloc(5000)  # larger than a slab: its own allocation
    assert big.numel() == 5000 and len(alloc.slabs) == 2
    assert alloc.requested_nbytes == 1000 + 1000 + 3000 + 5000
    assert alloc.pinned_nbytes == 2 * 4096 + 8192
