import json

from scripts.pilot_multi_model import main, select_stratified_dev_chunks


def test_pilot_chunk_selection_is_deterministic_and_stratified():
    chunks = [
        {"chunk_id": "a-short", "topic_cluster": "networks", "approx_tokens": 40, "text": "a"},
        {"chunk_id": "a-long", "topic_cluster": "networks", "approx_tokens": 200, "text": "b"},
        {"chunk_id": "b-short", "topic_cluster": "security", "approx_tokens": 20, "text": "c"},
        {"chunk_id": "b-medium", "topic_cluster": "security", "approx_tokens": 120, "text": "d"},
    ]

    selected_a = select_stratified_dev_chunks(chunks, limit=3, seed=42)
    selected_b = select_stratified_dev_chunks(chunks, limit=3, seed=42)

    assert [chunk["chunk_id"] for chunk in selected_a] == [chunk["chunk_id"] for chunk in selected_b]
    assert len({chunk["topic_cluster"] for chunk in selected_a}) == 2


def test_offline_pilot_writes_dev_only_p_and_g_artifacts(tmp_path):
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    dev_chunk = {
        "chunk_id": "pilot-dev-1",
        "document_id": "pilot-document",
        "topic_cluster": "wireless_networks",
        "split": "dev",
        "text": (
            "WSN thu thập dữ liệu từ các nút cảm biến trong mạng không dây. "
            "Các nút chuyển thông tin đến trạm gốc để phân tích."
        ),
    }
    (splits_dir / "dev.jsonl").write_text(
        json.dumps(dev_chunk, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # The pilot must never parse or load this file.
    (splits_dir / "test.jsonl").write_text("not valid json\n", encoding="utf-8")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "seen_models": ["meta-llama/Llama-3.3-70B-Instruct"],
                "unseen_models": [],
                "p_interventions": ["p_light"],
                "include_g_independent": True,
                "length_tiers": {"short_max_tokens": 96, "medium_max_tokens": 160},
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "pilot-output"

    exit_code = main(
        [
            "--plan", str(plan_path),
            "--splits-dir", str(splits_dir),
            "--output-dir", str(output_dir),
            "--max-samples", "1",
            "--workers", "1",
            "--model-workers", "1",
            "--mock",
        ]
    )

    assert exit_code == 0
    manifest = json.loads((output_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "pilot_summary.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (output_dir / "counterfactual_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert manifest["split"] == "dev"
    assert manifest["selected_chunk_ids"] == ["pilot-dev-1"]
    assert {record["split"] for record in records} == {"dev"}
    assert {record["intervention_type"] for record in records} == {"p_light", "g_independent"}
    assert summary["records_total"] + summary["quarantined_total"] == 2
    assert (output_dir / "quarantine.jsonl").exists()
    assert (output_dir / "claim_skeletons.sqlite3").exists()
