from pathlib import Path

from claim_validator.storage import SQLiteDocumentStore


def test_sqlite_document_store_lazy_init_and_crud(tmp_path: Path) -> None:
    db_file = tmp_path / "lazy.db"
    store = SQLiteDocumentStore(db_file)
    assert not db_file.exists()

    pol_id = store.save_policy("Policy body")
    clm_id = store.save_claim("Claim body")
    assert db_file.exists()
    assert store.get_policy(pol_id) == "Policy body"
    assert store.get_claim(clm_id) == "Claim body"
    assert store.get_policy("missing") is None
    assert store.get_claim("missing") is None
