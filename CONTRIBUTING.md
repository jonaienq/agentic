# Contributing

## Commits and pull request titles

Use [Conventional Commits](https://www.conventionalcommits.org): `<type>(<scope>): <summary>`, without emoji.

- **Types:** `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`, `chore`.
- **Scope:** optional. Use the tool name (`crg`, `cjq`), `tools`, `roles`, `workflows` or `extensions`.
- **Summary:** imperative, lower case, no final period.
- **Breaking change:** add `!` before the colon, and say in the body what users must change.

```
feat(crg): accept -E as an alias for the default regex mode
fix(csort): keep equal lines in input order with -s
```
