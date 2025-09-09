# Expert Sessions Directory

Place curated expert action sequence JSON files here.
Each file schema:
{
  "schema_version": "1.0",
  "session_id": "titanic_v1",
  "dataset_id": "titanic",  
  "actions": [ {"order":1, "action":"impute_missing", "target":"age", "params": {"strategy":"median"}, "rationale":"...", "source":"expert_notebook"} ],
  "hash_sha256": ""
}

Populate `corpora/expert/manifest.json` with entries referencing these files and their SHA256 hashes. Ensure deterministic (sorted keys, no whitespace) JSON prior to hashing.
