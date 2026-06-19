# Risk Register

| Risk | Impact | Mitigation | Status |
|---|---|---|---|
| Training on private or restricted data | High | Source registry, license tracking, PII redaction | Open |
| Hallucinated legal authority | High | Refusal examples, grounded evals, red-team prompts | Open |
| Overconfident legal advice | High | Policy checks, caveats, human review for high-risk outputs | Open |
| Prompt injection through contract text | Medium | Red-team suite and gateway policy checks | Open |
| Data leakage in logs | High | Log minimization and retention policy | Open |
| Quantization quality regression | Medium | Compare aligned and quantized model eval scores | Future |
