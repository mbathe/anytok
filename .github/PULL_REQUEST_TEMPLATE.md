## Summary

Describe what this PR adds or improves (e.g., new model specification in `specs/*.toml`, multimodal header parser, tokenizer optimization, or SDK binding).

## Verification

- [ ] `cargo test --workspace` passes
- [ ] If adding/updating a model in `specs/*.toml`, attach `anytok calibrate` output (or `--dry-run` output) below
- [ ] If touching `simd.rs`, `bpe.rs`, or `multimodal.rs`, paste `cargo run --release -- bench` before/after

```text
# Paste calibrate or bench output here
```
