# DASRust

Rust implementations of [dascore](https://github.com/DASDAE/dascore)'s spool, catalog, coordinates and lazy arrays, behind thin Python wrappers.

```python
import dasrust as dc   # in place of: import dascore as dc
```

`dasrust` covers the API listed in `docs/mvp_api.md` and takes the rest from dascore, which it depends on. Processing methods from dascore work on its patches.

Status: early development. See `docs/plan.md`.
