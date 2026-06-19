# Dataset Card

## Dataset Status

Phase 1 local curation is implemented. The current dataset is a seed legal-contract dataset used to exercise the full pipeline before adding larger public corpora.

## Generated At

2026-06-19T14:25:41.086444+00:00

## Sources

- synthetic_template: 12

## Licenses

- project_seed_data: 12

## Risk-Level Coverage

- high: 5
- low: 3
- medium: 4

## Redaction Summary

- email: 1
- phone: 1

## SFT Splits

| Split | Records | Path |
|---|---:|---|
| train | 10 | data\processed\sft_train.jsonl |
| validation | 1 | data\processed\sft_validation.jsonl |
| test | 1 | data\processed\sft_test.jsonl |

## Quality Summary

- Curated records: 12
- Average quality score: 0.8483
- Minimum quality score: 0.64
- Maximum quality score: 1.0

## Validation

The generated SFT splits are validated by `data_pipeline.validate_dataset` during curation.

## Exclusions

- Private client contracts.
- Confidential documents.
- Sources without clear permission.
- Records containing unredacted PII or secrets.

## Next Data Work

Replace or augment the seed data with documented public contract corpora, then keep the same curation, validation, and reporting flow.
