# Database

SQLite by default, via SQLAlchemy 2.0. Every column type is PostgreSQL-portable.

## Why images are BLOBs

Image bytes live in `inspection_images.image_data` rather than on disk.

On container hosts the filesystem is often ephemeral. Loose image files
desynchronise from database rows after a restart, leaving inspections whose evidence
has vanished. Keeping everything in one SQLite file makes the store self-contained,
atomically consistent and trivially backed up.

At production scale this becomes object storage — see `DEPLOYMENT.md`. The only
writers are `pipeline._persist_images` and `repository.add_manual_evidence`.

## Tables

| Table | Purpose | Key columns |
| --- | --- | --- |
| `users` | Accounts and roles | `username`, `password_hash`, `role` |
| `products` | Product identity for repeat inspections | `product_key` (SHA-256 of brand+name+manufacturer+quantity) |
| `inspections` | One analysis run | `reference`, `verdict`, the four component scores, `ruleset_version` |
| `inspection_images` | Original + processed bytes, quality metrics | `image_data`, `processed_data`, `sha256`, `quality_score` |
| `ocr_results` | One recognised text region | `text`, `confidence`, `x1..y2`, `polygon`, `char_height_px` |
| `declarations` | Extracted field values with provenance | `field`, `value`, `confidence`, `source`, `source_image_id` |
| `rules` | Mirror of the JSON ruleset | `rule_id`, `legal_reference`, `version` |
| `compliance_checks` | One rule evaluated against one inspection | `rule_id`, `applicability`, `result`, `reason` |
| `violations` | Tracked findings | `violation_ref`, `severity`, `status`, `legal_reference` |
| `evidence` | Cropped proof images | `crop_data`, `x1..y2`, `caption`, `is_user_supplied` |
| `review_decisions` | Immutable inspector judgements | `reviewer_name`, `decision`, `comment` |
| `reports` | Generated PDF/DOCX archive | `fmt`, `file_data`, `generated_by` |
| `audit_logs` | Everything that happened | `username`, `action`, `entity_type`, `entity_id` |

## Relationships

```
users ──< inspections >── products
              │
              ├──< inspection_images ──< ocr_results
              ├──< declarations
              ├──< compliance_checks
              ├──< violations ──< evidence
              │                └──< review_decisions
              └──< reports
```

All child relationships cascade on delete, so removing an inspection removes its
images, OCR rows, findings and evidence in one transaction.

## Design decisions

**Enums stored as plain strings** (`native_enum=False` semantics). Adding a new
severity or status never requires a migration.

**`ruleset_version` on every inspection.** An inspection can be joined against the
rule text that was current when it ran, which matters when rules are amended.

**`product_key` is a content hash**, so the same product photographed twice in
different shops maps to one identity and accumulates history — this is what makes
the product compliance trend chart meaningful.

**WAL journal mode** keeps readers unblocked while an inspection is being written.
`check_same_thread=False` is required because the API serves requests from a thread pool.

**Timezone-aware UTC** via `utcnow()` — `datetime.utcnow()` is deprecated in 3.12+.

## Initialisation

`init_db()` is idempotent and guarded by a lock and a module flag, so concurrent
workers cannot double-seed. It creates tables, seeds the four demo accounts,
mirrors the ruleset, and optionally seeds demo data. A demo-seed failure is logged
but never prevents startup.

## Persistence on ephemeral hosts

On a host without a persistent volume, the SQLite file does **not** survive a container restart. Demo data re-seeds
automatically; inspections recorded during a session are not guaranteed to persist.
Set `DATABASE_URL` to a managed PostgreSQL instance for durability — no model changes
are needed.
