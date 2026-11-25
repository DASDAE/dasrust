# K: the daso3 array, its backend and the engine's kernels

Phase K (brief K1, 2026-11-25) makes patch data an Arrow-backed array, registers it as dascore's `daso3` array backend, and computes the common operations in Rust. dascore's `PatchProcessor` stays dascore's: `get_metadata` derives every result's metadata and the kernel's plan, and daso3 reimplements compute only (`processing-compat.md` §5).

## 1. The array (`daso3.Array`, `crates/daso3-py/src/array`)

**Layout.** One arrow-rs `Buffer` holds the bytes; a shape, byte strides and the offset of the first element lay them out, as numpy lays out an array (`daso3_core::kernels::dense::Dense`). The dtype is numpy's descriptor, so every dtype a reader makes is held as it is, records and datetimes included; object arrays are refused (their samples are references the engine does not own).

- **From numpy, no copy.** A numpy array's bytes become the buffer through `Buffer::from_custom_allocation`, the array kept alive as the allocation's owner and made read-only. Views (a `select`, a transpose) keep their strides, so nothing is copied to wrap a kernel's result or a view.
- **numpy reads it in place** through the buffer protocol (`__getbuffer__`, read-only, strided), and through `__array__` for the dtypes a buffer cannot spell (datetimes, records), which hands numpy a view with the array as its base.
- **Arrow reads it** through the PyCapsule interface (`__arrow_c_array__`): one axis is a primitive array; more axes are a fixed-shape tensor array (`arrow.fixed_shape_tensor`), one tensor of the other axes per sample of the first.

**Why a flat buffer with a shape, exported as a tensor.** The two choices were a flat buffer plus a shape, or the FixedShapeTensor extension type as the storage. The tensor type's storage is a `FixedSizeList` whose child is exactly the flat C-ordered buffer, so the export costs nothing for native C-ordered data, and it carries the shape to an Arrow reader, which a bare flat array loses. Holding the buffer flat with strides, rather than as tensor storage, keeps numpy's views: a selection or transpose stays a view, which the tensor type (C-order only) cannot express. The export lays out a copy only where Arrow needs one: strided or byte-swapped values are made C-ordered and native, and booleans are packed into Arrow's bits (numpy holds a byte each). Arrow has no complex, record or `datetime64[D]` type, so those are refused with a `TypeError` naming the dtype. The extension metadata is written by hand (`{"shape": [...]}`): the crate's `FixedShapeTensor` writes `"dim_names": null`, which readers refuse where the spec has the key absent.

**dtype coverage.** What dascore's readers make: bool, int8–64, uint8–64, float16/32/64, complex64/128, big-endian variants of those, and datetime64/timedelta64. All read through numpy; all but complex read through Arrow.

## 2. The backend (`python/daso3/backend.py`)

`Daso3Backend` is a registered `ArrayBackend` named `daso3`, `array_type` the array, `from_array` the engine's `as_array` (a daso3 array as it is; anything else through dascore's `to_numpy`, held). The `dascore.kernels` entry point `daso3` names the module, so `get_backend("daso3")` and `set_backend("daso3")` import it the first time. It is opt-in: patches and spools take it under `set_backend("daso3")`, and the default (`None`) is unchanged.

**The namespace.** `__array_namespace__` returns one object, named `daso3` (dascore names a backend by its namespace's package, `namespace_name`). Each name forwards to numpy's over views of the daso3 arrays it is given (`Forward`), and wraps the arrays numpy makes, in tuples and lists too; dtypes and constants are numpy's; `fft` and `linalg` are namespaces of their own. The array's operators, `__getitem__` and numpy's methods (`__getattr__`) do the same, so the 61 `array_namespace` sites in dascore's processing run on numpy and hand back daso3 arrays. The array has no `__array_ufunc__`: numpy's own functions given one return numpy's arrays.

**Bridges.** At load, every dascore operation that computes (`_computes`, dascore's own classes) gets a kernel registered under `daso3`. Where the engine has no kernel it is a bridge: the kernel dascore runs for numpy data (`kernel_for("numpy")`), given a view, its result wrapped. Nothing is converted, so no `NumpyFallbackWarning`; the numpy kernel's own warnings are dascore's. Bridges are registered per class, as `kernel_for` reads each class's own registrations. An operation defined later, or outside dascore, falls back as dascore's `numpy_fallback` setting says.

**No mixing.** `backend_name` of a daso3 array is `daso3`, so dascore's `_refuse_mixed` refuses to merge or concatenate it with another library's arrays (numpy's included) with `IncompatiblePatchError`, and arithmetic takes a numpy patch in, as dascore's rules say.

**Reads under other backends.** A spool whose backend (or the one a lazy backend computes on) makes its arrays its own way, overriding `from_recipe` or `from_source`, reads each file row through dascore's reader, which hands it each stored window (`reads_its_own_way`); the index merge is skipped for it, so each member is checked as dascore checks it. Every other backend, and none, reads natively as before.
