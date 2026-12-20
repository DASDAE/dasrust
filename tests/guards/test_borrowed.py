"""Every dependency on a non-public name is recorded in the borrowing table."""

import ast
import importlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _baseline(filename):
    return {
        line
        for line in Path(__file__)
        .with_name(filename)
        .read_text(encoding="utf-8")
        .splitlines()
        if line and not line.startswith("#")
    }


PUBLIC_NAMES = _baseline("dascore_public.txt")
EXTENSION_NAMES = _baseline("dascore_extensions.txt")
PUBLIC = PUBLIC_NAMES | EXTENSION_NAMES
PUBLIC |= {name.rsplit(".", 1)[0] for name in PUBLIC}
PUBLIC.add("dascore")
PRIVATE = re.compile(r"_[A-Za-z]\w*\Z")
# A member's last name, or a frame column's, as in `ChunkPlan.members[_patch_row]`.
EXTENSION_ATTRIBUTES = {
    last
    for name in EXTENSION_NAMES
    if PRIVATE.fullmatch(last := re.split(r"[.[]", name.removesuffix("]"))[-1])
}
STRINGS = re.compile(r'"([^"\n]*)"')
MACRO = re.compile(r'python!\(\s*[^,]+,\s*"([^"]+)"(?:\s*,\s*"([^"]+)")?\s*,?\s*\)')
IMPORT = re.compile(r'\.import\(\s*"([^"]+)"\s*\)')
GETATTR = re.compile(
    r'\??\s*\.(?:getattr|call_method[01]?)\(\s*(?:(?:\w+::)*intern!\(\s*[^,]+,\s*)?"([^"]+)"'
)
TRIVIA = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
SIGNATURE = re.compile(
    r"\blet\s+(\w+)\s*=\s*(?:move\s*)?\|([^|]*)\||\bfn\s+(\w+)[^(]*\(([^)]*)\)"
)


def _string(node):
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else ""
    )


def _qualified(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _qualified(node.value, aliases)
        return f"{base}.{node.attr}" if base else ""
    if isinstance(node, ast.Call) and node.args:
        function = _qualified(node.func, aliases)
        if function in {"importlib.import_module", "__import__"}:
            return _string(node.args[0])
        if function in {"getattr", "vars", "type"}:
            base = _qualified(node.args[0], aliases)
            suffix = _string(node.args[1]) if len(node.args) > 1 else ""
            return f"{base}.{suffix}" if suffix else base
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
        base, key = _qualified(node.value, aliases), _string(node.slice)
        return f"{base}.{key}" if base and key else ""
    return ""


def _module_literals(nodes, expression, seen=frozenset()):
    literals = {
        _string(node) for node in ast.walk(expression) if isinstance(node, ast.Constant)
    }
    references = {
        node.id for node in ast.walk(expression) if isinstance(node, ast.Name)
    } - seen
    for node in nodes:
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        if isinstance(node, ast.For):
            targets, value = [node.target], node.iter
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "parametrize"
            and len(node.args) > 1
        ):
            if references & set(_string(node.args[0]).replace(" ", "").split(",")):
                literals |= _module_literals(nodes, node.args[1], seen | references)
        assigned = {
            item.id
            for target in targets
            for item in ast.walk(target)
            if isinstance(item, ast.Name)
        }
        if value is not None and assigned & references:
            literals |= _module_literals(nodes, value, seen | references)
    return {value for value in literals if re.fullmatch(r"dascore(?:\.\w+)*", value)}


def _class_privates(node):
    names = {getattr(child, "name", "") for child in node.body}
    for child in node.body:
        targets = child.targets if isinstance(child, ast.Assign) else []
        if isinstance(child, (ast.AnnAssign, ast.AugAssign)):
            targets = [child.target]
        names.update(
            item.id
            for target in targets
            for item in ast.walk(target)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        )
    return {name for name in names if PRIVATE.fullmatch(name)}


def _python(text, filename="", tests=False):
    tree = ast.parse(text)
    nodes = list(ast.walk(tree))
    globals_ = [
        child
        for node in tree.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for child in ast.walk(node)
    ]
    scopes = {
        id(child): [*globals_, *ast.walk(function)]
        for function in nodes
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.walk(function)
        if isinstance(child, ast.Call)
    }
    aliases, imports = {}, set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                imports.add(item.name)
                aliases[item.asname or item.name.split(".")[0]] = (
                    item.name if item.asname else item.name.split(".")[0]
                )
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                name = f"{node.module}.{item.name}"
                imports.add(name)
                aliases[item.asname or item.name] = name
    for node in nodes:
        if isinstance(node, ast.Assign) and (name := _qualified(node.value, aliases)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = name
    paths, private, patches = set(imports), set(), set()
    for node in nodes:
        value = _string(node)
        if PRIVATE.fullmatch(value):
            private.add(value)
        if isinstance(node, ast.Attribute) and PRIVATE.fullmatch(node.attr):
            private.add(node.attr)
        if isinstance(node, ast.keyword) and PRIVATE.fullmatch(node.arg or ""):
            private.add(node.arg)
        if isinstance(node, ast.ClassDef):
            private |= _class_privates(node)
        if not tests and isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
            paths.add(_qualified(node, aliases))
        if not isinstance(node, ast.Call):
            continue
        function = _qualified(node.func, aliases)
        if function in {"importlib.import_module", "__import__"}:
            paths.add(_qualified(node, aliases))
            if node.args:
                paths |= _module_literals(scopes.get(id(node), globals_), node.args[0])
        if function not in {
            "monkeypatch.setattr",
            "monkeypatch.delattr",
            "unittest.mock.patch",
            "unittest.mock.patch.object",
        }:
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords}
        arg = node.args[0] if node.args else keywords.get("target")
        if arg is None:
            continue
        target = _string(arg) or _qualified(arg, aliases)
        member = (
            node.args[1]
            if len(node.args) > 1
            else keywords.get("attribute", keywords.get("name"))
        )
        if (
            function != "unittest.mock.patch"
            and not _string(arg)
            and member is not None
        ):
            name = _string(member) or f"[{ast.unparse(member)}]"
            target = f"{target or ast.unparse(arg)}.{name}"
        if target.startswith(("dasrust.", "sys.")):
            continue
        patches.add(
            f"patch:{target}"
            if target.startswith("dascore.")
            else f"patch:{filename}:{target}"
        )
    return (
        {p for p in paths if p.startswith(("dascore", "dasrust._borrowed"))},
        private,
        patches,
    )


def _rust(text, module_aliases=(), exemptions=()):
    paths = {
        match[1]
        for match in STRINGS.finditer(text)
        if (match[1] == "dascore" or match[1].startswith("dascore."))
        and not any(
            start <= match.start() < match.end() <= end and match[1] in names
            for start, end, names in exemptions
        )
    }
    paths.update(
        f"dasrust._borrowed.{a}"
        for a in re.findall(r'"dasrust\._borrowed"\s*,\s*"([^"\n]+)"', text)
    )
    private = {s for s in STRINGS.findall(text) if PRIVATE.fullmatch(s)}
    for pattern in (MACRO, IMPORT):
        for match in pattern.finditer(text):
            name = match[1]
            if pattern is MACRO and match[2]:
                name += f".{match[2]}"
            if not name.startswith(("dascore", "dasrust._borrowed")):
                continue
            paths.add(name)
            following = GETATTR.match(text, match.end())
            module = (
                pattern is IMPORT
                or not match[2]
                or (match[1] == "dasrust._borrowed" and match[2] in module_aliases)
            )
            if following and module:
                paths.add(f"{name}.{following[1]}")
    for function in re.split(r"\bfn\s+\w+\s*\(", text):
        for match in re.finditer(
            r"\blet\s+(?:mut\s+)?(\w+)\s*=\s*([^;]+);", function, re.S
        ):
            value = MACRO.match(match[2])
            if value:
                module = value[1]
                if value[2]:
                    if module != "dasrust._borrowed" or value[2] not in module_aliases:
                        continue
                    module += f".{value[2]}"
            else:
                value = IMPORT.search(match[2])
                if not value:
                    continue
                module = value[1]
            if not module.startswith(("dascore", "dasrust._borrowed")):
                continue
            if re.fullmatch(r"\??(?:\.clone\(\))?\s*", match[2][value.end() :]):
                access = re.compile(rf"\b{re.escape(match[1])}" + GETATTR.pattern)
                paths.update(
                    f"{module}.{m[1]}" for m in access.finditer(function, match.end())
                )
    return paths, private


def _code(text):
    """Rust source with its comments and strings blanked, offsets kept."""
    return TRIVIA.sub(lambda match: " " * len(match[0]), text)


def _body(code, start):
    """A closure's or function's body: to its closing brace, or to the `;`
    ending its statement.
    """
    depth = 0
    for at in range(start, len(code)):
        if code[at] in "([{":
            depth += 1
        elif code[at] in ")]}":
            depth -= 1
            if depth == 0 and code[at] == "}":
                return code[start : at + 1]
        elif code[at] == ";" and depth == 0:
            return code[start:at]
    return code[start:]


def _calls(readers):
    """A call of `.get_item`, or a bare call of one of these readers."""
    return "|".join([r"\.get_item", *(rf"(?<![.\w]){name}" for name in readers)])


def _plan_readers(text):
    """The closures and helpers that pass a `&str` parameter to `.get_item`,
    directly or through another of them.
    """
    code, declared = _code(text), []
    for match in SIGNATURE.finditer(code):
        name, parameters = match.group(1, 2) if match[1] else match.group(3, 4)
        body = _body(code, match.end())
        for key in re.findall(r"(\w+)\s*:\s*&str\b", parameters):
            declared.append((name, key, body))
    readers, grown = set(), True
    while grown:
        call = rf"(?:{_calls(readers)})\(\s*(?:&?\w+,\s*)?"
        found = {
            name
            for name, key, body in declared
            if re.search(rf"{call}{key}\s*\)", body)
        }
        grown, readers = not found <= readers, readers | found
    return readers


def _kernel_keys(text):
    fields = set(
        re.findall(r'processor\.(?:getattr|call_method[01]?)\(\s*"([^"\n]+)"', text)
    )
    calls = _calls(_plan_readers(text))
    plans = set(re.findall(rf'(?:{calls})\(\s*(?:&?\w+,\s*)?"([^"\n]+)"', text))
    for expression in re.findall(r"let key\s*=([^;]+);", text):
        plans.update(STRINGS.findall(expression))
    return {"processor": fields, "plans": plans}


def _table():
    return tomllib.loads(
        (ROOT / "python/dasrust/borrowed.toml").read_text(encoding="utf-8")
    )


def _names(table):
    return {
        alias: path for area in table["names"].values() for alias, path in area.items()
    }


def _destination(path):
    return path.replace(":", ".").rstrip(".")


def _declaration_span(text, name):
    code = _code(text)
    match = re.search(rf"\b(const|fn)\s+{re.escape(name)}\b", code)
    assert match, f"missing Rust declaration: {name}"
    constant = match[1] == "const"
    start = code.index("=" if constant else "{", match.end()) + constant
    depth = 0
    for at in range(start, len(code)):
        char = code[at]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if not constant and depth == 0:
                return match.start(), at + 1
        elif constant and char == ";" and depth == 0:
            return match.start(), at + 1
    raise AssertionError(f"unterminated Rust declaration: {name}")


def _table_spans(text, relative, table):
    return [
        (*_declaration_span(text, key.split(":")[1]), set(names))
        for key, names in table.get("tables", {}).items()
        if key.split(":")[0] == relative
    ]


def _runtime(table):
    names = _names(table)
    modules = {alias for alias, value in names.items() if value.endswith(":")}
    permitted = {_destination(path) for path in names.values()} | PUBLIC
    methods = {
        f"{_destination(owner)}.{method}"
        for owner, methods in table.get("methods", {}).items()
        for method in methods
    }
    permitted |= methods
    used, errors, private = set(), [], set()
    files = [*ROOT.glob("python/dasrust/**/*.py"), *ROOT.glob("crates/**/*.rs")]
    for path in files:
        if path.name == "_borrowed.py":
            continue
        relative, text = (
            path.relative_to(ROOT).as_posix(),
            path.read_text(encoding="utf-8"),
        )
        paths, attrs = (
            _python(text)[:2]
            if path.suffix == ".py"
            else _rust(text, modules, _table_spans(text, relative, table))
        )
        if path.suffix == ".rs" and '"dasrust._borrowed"' in text:
            used.update(set(STRINGS.findall(text)) & names.keys())
        if relative.startswith(("python/", "crates/dasrust-py/")):
            private |= attrs
        for name in paths:
            name = name.removesuffix(".__func__").removesuffix(".__doc__")
            if name in {
                "dasrust._borrowed",
                "dasrust._borrowed.forward",
                "dasrust._borrowed.live",
                "dasrust._borrowed.TABLE",
            }:
                continue
            if name.startswith("dasrust._borrowed."):
                alias, _, member = name.removeprefix("dasrust._borrowed.").partition(
                    "."
                )
                used.add(alias)
                target = _destination(names.get(alias, alias))
                name = f"{target}.{member}" if member else target
                if name in permitted:
                    used.update(
                        key
                        for key, value in names.items()
                        if _destination(value) == name
                    )
                    continue
            if name not in PUBLIC | methods:
                errors.append(f"{relative}: {name}")
    return used, private, errors


class TestBorrowed:
    """The table is complete, used, and resolves against the installed pin."""

    def test_public_tiers(self):
        """The frozen surface and provisional extension tier stay distinct."""
        assert len(PUBLIC_NAMES) == 413
        assert len(EXTENSION_NAMES) == 225
        assert PUBLIC_NAMES.isdisjoint(EXTENSION_NAMES)

    def test_counts_only_shrink(self):
        """Runtime borrowing, test borrowing and parity references stay within
        the recorded stage limits.
        """
        table = _table()
        assert sum(len(area) for area in table["names"].values()) <= 160
        assert list(table["attributes"].values()).count("dascore") <= 102
        assert len(table["tests"]["entries"]) <= 86
        assert len(table["tests"]["parity"]) <= 57

    def test_runtime(self):
        """Runtime modules cannot bypass the public boundary or the resolver."""
        table = _table()
        used, private, errors = _runtime(table)
        assert not errors, "\n".join(sorted(set(errors)))
        classified = (
            table["attributes"].keys()
            | table.get("foreign", {}).keys()
            | EXTENSION_ATTRIBUTES
        )
        assert private <= classified, sorted(private - classified)
        assert set(table["attributes"].values()) <= {"dascore", "dasrust", "public"}
        assert not set(_names(table)) - used, sorted(set(_names(table)) - used)

    def test_resolve(self):
        """Every named borrow still exists; method contracts are explicit."""
        table = _table()
        borrowed = importlib.import_module("dasrust._borrowed")
        for alias in _names(table):
            getattr(borrowed, alias)
        for owner, methods in table.get("methods", {}).items():
            module, _, attr = owner.partition(":")
            obj = getattr(importlib.import_module(module), attr)
            for method in methods:
                assert hasattr(obj, method), (owner, method)

    def test_tests(self, capsys):
        """Test imports and patches have their own visible allowlist: the parity
        references, and the entries, which are every other name found.
        """
        table, found = _table(), set()
        for path in ROOT.glob("tests/**/*.py"):
            paths, _, patches = _python(
                path.read_text(encoding="utf-8"),
                path.relative_to(ROOT).as_posix(),
                tests=True,
            )
            found |= {
                p for p in paths if p.startswith("dascore") and p not in PUBLIC
            } | patches
        tests = table["tests"]
        listed = [*tests["entries"], *tests["parity"]]
        assert len(listed) == len(set(listed)), "a test name is listed twice"
        entries, others = set(tests["entries"]), found - set(tests["parity"])
        assert entries == others, (sorted(others - entries), sorted(entries - others))
        with capsys.disabled():
            count = list(table["attributes"].values()).count("dascore")
            print(  # noqa: T201
                f"\nfrozen public names: {len(PUBLIC_NAMES)}; "
                f"provisional extension names: {len(EXTENSION_NAMES)}; "
                f"borrowed names: {len(_names(table))}; "
                f"dascore private attributes: {count}; "
                f"test entries: {len(entries)}; "
                f"parity references: {len(tests['parity'])}"
            )

    def test_kernel_contract(self):
        """Processor fields and plan keys remain visible borrowing."""
        table = _table()
        text = (ROOT / "crates/dasrust-py/src/array/kernels.rs").read_text(
            encoding="utf-8"
        )
        for area, names in _kernel_keys(text).items():
            assert names <= set(table[area]["names"]), (
                area,
                names - set(table[area]["names"]),
            )

    def test_resolver_is_lazy(self):
        """Loading the resolver imports no dependency and caches each lookup."""
        script = """
import importlib.util, sys
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location('borrowed_probe', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert not any(x == 'dascore' or x.startswith('dascore.') for x in sys.modules)
calls = []
value = object()
module._NAMES = {'probe': 'dascore.example:token'}
def load(name):
    calls.append(name)
    return SimpleNamespace(token=value)
module.importlib.import_module = load
assert module.probe is value and module.probe is value
assert calls == ['dascore.example'] and vars(module)['probe'] is value
"""
        subprocess.run(
            [sys.executable, "-c", script, str(ROOT / "python/dasrust/_borrowed.py")],
            check=True,
            timeout=30,
        )

    def test_tables(self):
        """Every remaining path table is allowed by its exact declaration."""
        for key, paths in _table().get("tables", {}).items():
            filename, declaration = key.split(":")
            text = (ROOT / filename).read_text(encoding="utf-8")
            start, end = _declaration_span(text, declaration)
            assert set(paths) <= set(STRINGS.findall(text[start:end])), key


class TestGuardParsers:
    """Small mutations exercise the guard's language boundaries."""

    @pytest.mark.parametrize(
        "source",
        [
            "import dascore.units as u; u._hidden()",
            "from dascore.units import _hidden as h; h()",
            "import dascore as dc; getattr(dc.units, '_hidden')()",
            "import dascore as dc; vars(dc.units)['_hidden']()",
        ],
    )
    def test_python_alias(self, source):
        """A public module does not make an unlisted attribute public."""
        paths, _, _ = _python(source)
        assert "dascore.units._hidden" in paths - PUBLIC

    @pytest.mark.parametrize(
        "source",
        [
            'python!(py, "dascore.units", "_hidden")?',
            'py.import("dascore.units")?.getattr("_hidden")?',
        ],
    )
    def test_rust_lookup(self, source):
        """Both cached and direct lookups validate the attribute."""
        paths, _ = _rust(source)
        assert "dascore.units._hidden" in paths - PUBLIC

    @pytest.mark.parametrize(
        ("source", "parser", "allowed", "unlisted"),
        [
            (
                "from dascore.extensions import BaseCoord; "
                "BaseCoord._samples_in; BaseCoord._unlisted",
                _python,
                "dascore.extensions.BaseCoord._samples_in",
                "dascore.extensions.BaseCoord._unlisted",
            ),
            (
                'python!(py, "dascore.extensions", "get_backend")?; '
                'python!(py, "dascore.extensions", "_unlisted")?',
                _rust,
                "dascore.extensions.get_backend",
                "dascore.extensions._unlisted",
            ),
        ],
    )
    def test_extension_members(self, source, parser, allowed, unlisted):
        """Publishing a contract member does not open its owner's other members."""
        paths = parser(source)[0]
        assert allowed in paths & PUBLIC
        assert unlisted in paths - PUBLIC

    def test_extension_private_contract(self):
        """Contract spellings are public; their borrowed implementations are not."""
        listed = {"_backend", "_patch_type", "_samples_in", "_patch_row"}
        assert listed <= EXTENSION_ATTRIBUTES
        assert "_unlisted" not in EXTENSION_ATTRIBUTES
        target = "dascore.core.coords._CoordModel._samples_in"
        assert target not in PUBLIC
        methods = _table()["methods"]["dascore.core.coords:_CoordModel"]
        assert "_samples_in" in methods

    def test_private_strings(self):
        """Interned and variable attribute names must be tagged."""
        assert "_unlisted" in _rust('intern!(py, "_unlisted")')[1]
        assert "_unlisted" in _python("names = ('_unlisted',); vars(obj)[names[0]]")[1]

    def test_public_monkeypatch(self):
        """Even patching a public name is an explicit test dependency."""
        _, _, patches = _python(
            "import dascore as dc; monkeypatch.setattr(dc, 'read', replacement)",
            tests=True,
        )
        assert patches == {"patch:dascore.read"}

    def test_module_members(self):
        """A lookup through a borrowed module still records its member."""
        source = (
            'let m = python!(py, "dasrust._borrowed", "core")?; m.getattr("_hidden")?;'
        )
        paths, _ = _rust(source, {"core"})
        assert "dasrust._borrowed.core._hidden" in paths

    def test_import_context(self):
        """Dynamic module tables count; unrelated filenames do not."""
        source = (
            "import importlib; modules={'x': 'dascore.private'}; "
            "filename='dascore.sqlite3'; importlib.import_module(modules[key])"
        )
        paths, _, _ = _python(source, tests=True)
        assert paths == {"dascore.private"}

    def test_kernel_mutations(self):
        """New processor fields and plan keys must be allowlisted, read directly
        or through a local closure or helper whose key reaches `.get_item`.
        """
        found = _kernel_keys(
            'processor.getattr("new_field"); plan.get_item("new_key");'
            'let get = |key: &str| plan.get_item(key); get("closure_key");'
            "fn only(plan: &Bound<'_, PyDict>, key: &str) -> usize {"
            ' plan.get_item(key)?.extract() } only(plan, "helper_key");'
            'get(&dft, "nested_key"); let cuts = |name: &str| get(name);'
            'cuts("wrapped_key"); let end = |key: &str| c.getattr(key);'
            'end("slice_end"); map.get("map_key");'
        )
        plans = {"new_key", "closure_key", "helper_key", "nested_key", "wrapped_key"}
        assert found == {"processor": {"new_field"}, "plans": plans}

    @pytest.mark.parametrize(
        "expression", ['py.import("dascore.units")?', 'python!(py, "dascore.units")?']
    )
    def test_public_module_binding(self, expression):
        """Public module aliases cannot hide non-public member lookups."""
        source = (
            f'let module = {expression}; module.getattr(pyo3::intern!(py, "gray"))?;'
        )
        paths, _ = _rust(source)
        assert "dascore.units.gray" in paths - PUBLIC

    def test_qualified_intern(self):
        """Direct imports also recognize qualified intern macros."""
        paths, _ = _rust(
            'py.import("dascore.units")?.getattr(pyo3::intern!(py, "gray"))?'
        )
        assert "dascore.units.gray" in paths - PUBLIC

    @pytest.mark.parametrize(
        "lookup", ['py.import("dascore.private")?', 'python!(py, "dascore.private")?']
    )
    def test_table_scope(self, lookup):
        """An allowed OPS entry cannot authorize another import in its file."""
        table = 'const OPS: [&str; 1] = { let note = "};"; ["dascore.private"] };'
        exemptions = [(*_declaration_span(table, "OPS"), {"dascore.private"})]
        assert "dascore.private" not in _rust(table, exemptions=exemptions)[0]
        source = table + f"fn unrelated() {{ {lookup}; }}"
        assert "dascore.private" in _rust(source, exemptions=exemptions)[0] - PUBLIC

    def test_function_scope(self):
        """Warning and ownership path exceptions stop at their function's brace."""
        source = 'fn role() { if flag { let path = "dascore.io."; } }'
        start, end = _declaration_span(source, "role")
        assert source[start:end] == source
        exemptions = [(start, end, {"dascore.io."})]
        assert "dascore.io." not in _rust(source, exemptions=exemptions)[0]
        source += ' fn other() { let path = "dascore.io."; }'
        assert "dascore.io." in _rust(source, exemptions=exemptions)[0]

    def test_import_scopes(self):
        """A different function's test data is not an import dependency."""
        source = (
            "import importlib\n"
            "name = 'dascore.kept'\n"
            "def load():\n    importlib.import_module(name)\n"
            "def unrelated():\n    name = 'dascore.synthetic'\n"
        )
        assert _python(source, tests=True)[0] == {"dascore.kept"}

    @pytest.mark.parametrize(
        "source",
        [
            "from unittest.mock import patch; patch('dascore.read', replacement)",
            "import unittest.mock as mock; mock.patch.object(dc, 'read', replacement)",
            (
                "from unittest.mock import patch as change; "
                "change.object(dc, 'read', replacement)"
            ),
            (
                "from unittest.mock import patch; "
                "patch(target='dascore.read', new=replacement)"
            ),
            (
                "from unittest.mock import patch; "
                "patch.object(target=dc, attribute='read', new=replacement)"
            ),
        ],
    )
    def test_mock_patch(self, source):
        """Mock patches are inventoried through direct and aliased imports."""
        _, _, patches = _python("import dascore as dc; " + source, tests=True)
        assert patches == {"patch:dascore.read"}

    def test_private_class_protocol(self):
        """Direct class hooks and keyword hooks require ownership tags."""
        source = """
class Derived:
    _field = None
    _annotated: object
    _left, _right = None, None
    def _hook(self):
        _local = None
        return _local
    async def _async_hook(self):
        return None
make(_keyword=True)
"""
        _, private, _ = _python(source)
        assert private == {
            "_field",
            "_annotated",
            "_left",
            "_right",
            "_hook",
            "_async_hook",
            "_keyword",
        }
