# DASRust

Rust implementations of [dascore](https://github.com/DASDAE/dascore)'s spool, catalog, coordinates and lazy arrays, behind thin Python wrappers.

```bash
pip install dasrust
```

```python
import dasrust as dc   # in place of: import dascore as dc
```

`dasrust` covers the API listed in [`docs/mvp_api.md`](https://github.com/DASDAE/dasrust/blob/main/docs/mvp_api.md) and takes the rest from dascore, which it depends on, pinned to the release it is tested against. Processing methods from dascore work on its patches.

The Rust API is the [`dasrust`](https://crates.io/crates/dasrust) crate: patches and memory spools read, selected and merged with no Python.

Status: early development. See [`docs/plan.md`](https://github.com/DASDAE/dasrust/blob/main/docs/plan.md) and the [changelog](https://github.com/DASDAE/dasrust/blob/main/CHANGELOG.md).
