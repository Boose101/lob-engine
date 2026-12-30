"""Lists the source files and functions of a Rust crate without the mutation tool.

Takes the library target from `cargo metadata`, walks its `mod` declarations and compares them with the source
tree. This is a scanner for the item structure only (comments, literals, modules,
impls, traits and functions); it does not parse expressions.
"""
import os
import re
from dataclasses import dataclass

OPEN = {"(": ")", "[": "]", "{": "}"}
CLOSE = set(OPEN.values())
LIBRARY = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}
NOT_MUTATED = {"test", "bench", "example"}
IDENT = re.compile(r"(?:r#)?[^\W\d]\w*")
NUMBER = re.compile(r"\d(?:[\w]|\.(?=\d))*")
RAW_STRING = re.compile(r'(?:b|c)?r(#*)"')
CHAR = re.compile(r"b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^\\'])'", re.S)
LIFETIME = re.compile(r"'[^\W\d]\w*")
SPACE = re.compile(r"\s+")


class InventoryError(Exception):
    """Discovery failed, so nothing can be said about completeness."""


@dataclass(frozen=True)
class Token:
    kind: str  # ident, lifetime, literal or punct
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Function:
    file: str
    name: str
    fn_at: tuple  # (line, column) of the `fn` keyword, 1-based
    end: tuple  # (line, column) just past the closing brace
    test: bool  # compiled only for tests


def tokenize(text, where):
    tokens = []
    at = 0
    size = len(text)

    def add(kind, end):
        tokens.append(Token(kind, text[at:end], at, end))
        return end

    while at < size:
        if m := SPACE.match(text, at):
            at = m.end()
        elif text.startswith("//", at):
            end = text.find("\n", at)
            at = size if end < 0 else end
        elif text.startswith("/*", at):
            depth, i = 1, at + 2
            while depth:
                opened, closed = text.find("/*", i), text.find("*/", i)
                if closed < 0:
                    raise InventoryError(f"{where}: unterminated comment")
                if 0 <= opened < closed:
                    depth, i = depth + 1, opened + 2
                else:
                    depth, i = depth - 1, closed + 2
            at = i
        elif m := RAW_STRING.match(text, at):
            end = text.find('"' + m.group(1), m.end())
            if end < 0:
                raise InventoryError(f"{where}: unterminated raw string")
            at = add("literal", end + 1 + len(m.group(1)))
        elif text[at] == '"' or text.startswith(('b"', 'c"'), at):
            i = text.index('"', at) + 1
            while i < size and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            if i >= size:
                raise InventoryError(f"{where}: unterminated string")
            at = add("literal", i + 1)
        elif m := CHAR.match(text, at):
            at = add("literal", m.end())
        elif m := LIFETIME.match(text, at):
            at = add("lifetime", m.end())
        elif m := IDENT.match(text, at):
            at = add("ident", m.end())
        elif m := NUMBER.match(text, at):
            at = add("literal", m.end())
        else:
            at = add("punct", at + 1)
    return tokens


def match_groups(tokens, where):
    """Index of the closing token for each opening one."""
    pairs, stack = {}, []
    for i, token in enumerate(tokens):
        if token.kind != "punct":
            continue
        if token.text in OPEN:
            stack.append(i)
        elif token.text in CLOSE:
            if not stack or OPEN[tokens[stack[-1]].text] != token.text:
                raise InventoryError(f"{where}: unbalanced {token.text!r}")
            pairs[stack.pop()] = i
    if stack:
        raise InventoryError(f"{where}: unclosed {tokens[stack[-1]].text!r}")
    return pairs


def render(tokens):
    """Tokens of a type or trait path, spaced as in the names of cargo-mutants."""
    out = ""
    for i, token in enumerate(tokens):
        after = tokens[i + 1] if i + 1 < len(tokens) else None
        if token.kind != "punct":
            if out.endswith(("=", "|")):
                out += " "
            out += token.text
            if after and (
                after.kind in ("ident", "literal")
                or (after.kind == "punct" and after.text not in ",;<>:.!()[]{}")
            ):
                out += " "
        else:
            out += token.text
            if after and (token.text in ",;" or out.endswith("->")):
                out += " "
    return out


class FileScan:
    """Functions and module declarations of one source file."""

    def __init__(self, repo, file, test):
        self.file = file
        try:
            with open(os.path.join(repo, file), encoding="utf-8", newline="") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as err:
            raise InventoryError(f"cannot read {file}: {err}") from err
        self.starts = [0] + [m.end() for m in re.finditer("\n", text)]
        self.tokens = tokenize(text, file)
        self.pairs = match_groups(self.tokens, file)
        self.functions = []
        self.modules = []  # (inline parents, name, path attribute, test)
        self.walk(0, len(self.tokens), (), (), test)

    def position(self, offset):
        low, high = 0, len(self.starts)
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (mid, high) if self.starts[mid] <= offset else (low, mid)
        return low + 1, offset - self.starts[low] + 1

    def text(self, i):
        return self.tokens[i].text if i < len(self.tokens) else ""

    def find(self, i, stop, wanted):
        """First token among `wanted` from i on, outside of any group."""
        while i < stop:
            if self.text(i) in wanted and self.tokens[i].kind == "punct":
                return i
            i = self.pairs.get(i, i) + 1
        raise InventoryError(f"{self.file}: item without {' or '.join(wanted)}")

    def attribute(self, start, stop):
        """(is test-only, path attribute) of the attribute tokens in [start, stop)."""
        tokens = self.tokens[start:stop]
        texts = [t.text for t in tokens]
        if texts == ["cfg", "(", "test", ")"]:
            return True, None
        path = [t for t in texts[: texts.index("(") if "(" in texts else None] if t != ":"]
        if path and path[-1] == "test":
            return True, None
        if texts[:2] == ["path", "="] and len(texts) == 3:
            return False, texts[2].strip('"')
        return False, None

    def walk(self, i, stop, names, inline, test):
        pending_test, path = False, None
        while i < stop:
            token = self.tokens[i]
            text = token.text
            if text == "#" and self.text(i + 1) in ("[", "!"):
                inner = self.text(i + 1) == "!"
                start = i + 1 + inner
                if self.text(start) == "[":
                    is_test, new_path = self.attribute(start + 1, self.pairs[start])
                    if inner:
                        test = test or is_test
                    else:
                        pending_test, path = pending_test or is_test, new_path or path
                    i = self.pairs[start] + 1
                    continue
            if token.kind == "ident":
                following = self.tokens[i + 1] if i + 1 < stop else None
                if text in ("pub", "crate", "unsafe", "async", "const", "extern", "default") and (
                    self.qualifies(i, stop)
                ):
                    i = self.pairs.get(i + 1, i) + 1 if text == "pub" else i + 1
                    if text == "extern" and self.tokens[i].kind == "literal":
                        i += 1
                    continue
                if following and following.text == "!" and (
                    self.text(i + 2) in OPEN or (text == "macro_rules" and self.text(i + 3) in OPEN)
                ):
                    # Macro input is not source that the mutation tool looks at.
                    group = i + 2 if self.text(i + 2) in OPEN else i + 3
                    i = self.pairs[group] + 1
                    pending_test, path = False, None
                    continue
                if text == "mod" and following and following.kind == "ident":
                    name = following.text.removeprefix("r#")
                    only_test = test or pending_test
                    if self.text(i + 2) == ";":
                        self.modules.append((inline, name, path, only_test))
                        i += 3
                    else:
                        body = self.find(i + 2, stop, ("{",))
                        end = self.pairs[body]
                        self.walk(body + 1, end, (*names, name), (*inline, name), only_test)
                        i = end + 1
                    pending_test, path = False, None
                    continue
                if text in ("impl", "trait"):
                    body = self.find(i + 1, stop, ("{", ";"))
                    if self.text(body) == "{":
                        end = self.pairs[body]
                        name = (
                            self.impl_name(i + 1, body)
                            if text == "impl"
                            else following.text
                        )
                        self.walk(body + 1, end, (*names, name), inline, test or pending_test)
                        body = end
                    i = body + 1
                    pending_test, path = False, None
                    continue
                if text == "fn" and following and following.kind == "ident":
                    body = self.find(i + 2, stop, ("{", ";"))
                    if self.text(body) == "{":
                        end = self.pairs[body]
                        only_test = test or pending_test
                        inside = (*names, following.text)
                        self.functions.append(
                            Function(
                                self.file,
                                "::".join(inside),
                                self.position(token.start),
                                self.position(self.tokens[end].end),
                                only_test,
                            )
                        )
                        self.walk(body + 1, end, inside, inline, only_test)
                        body = end
                    i = body + 1
                    pending_test, path = False, None
                    continue
            if pending_test:
                # Another item, statement, field or arm under a test attribute: skip it.
                while i < stop and self.text(i) not in (";", ",", "{"):
                    i = self.pairs.get(i, i) + 1
                i = self.pairs.get(i, i) + 1
                pending_test, path = False, None
                continue
            path = None
            i += 1

    def qualifies(self, i, stop):
        """Whether the qualifiers from i on lead to an item this scanner looks into."""
        while i < stop:
            text = self.text(i)
            if text in ("fn", "mod", "impl", "trait"):
                return True
            if text not in ("pub", "unsafe", "async", "const", "extern", "default") and (
                self.tokens[i].kind != "literal"
            ):
                return False
            i = self.pairs.get(i + 1, i) + 1 if text == "pub" and self.text(i + 1) == "(" else i + 1
        return False

    def impl_name(self, i, body):
        """`Type`, or `<impl Trait for Type>`."""

        def skip_angles(i):
            depth = 0
            while i < body:
                text = self.text(i)
                if text == "<":
                    depth += 1
                elif text == ">" and self.text(i - 1) not in ("-", "="):
                    depth -= 1
                    if depth == 0:
                        return i + 1
                i += 1
            raise InventoryError(f"{self.file}: unbalanced generics in an impl")

        if self.text(i) == "<":
            i = skip_angles(i)
        trait, start = None, i
        while i < body:
            text = self.text(i)
            if text == "<":
                i = skip_angles(i)
                continue
            if text == "for" and self.text(i + 1) != "<":
                trait, start = self.tokens[start:i], i + 1
            elif text == "where":
                break
            i = self.pairs.get(i, i) + 1
        name = render(self.tokens[start:i])
        return f"<impl {render(trait)} for {name}>" if trait else name


def library_root(repo, crate_dir, metadata):
    """Root file of the library, from the output of `cargo metadata`.

    The gate knows one library per crate; any other target with code to mutate must be
    added to it first.
    """
    manifest = os.path.realpath(os.path.join(repo, crate_dir, "Cargo.toml"))
    try:
        packages = [p for p in metadata["packages"] if os.path.realpath(p["manifest_path"]) == manifest]
        targets = [(t["name"], set(t["kind"]), os.path.realpath(t["src_path"])) for p in packages for t in p["targets"]]
    except (KeyError, TypeError, AttributeError) as err:
        raise InventoryError(f"unusable cargo metadata: {type(err).__name__}: {err}") from err
    if len(packages) != 1:
        raise InventoryError(f"cargo metadata has {len(packages)} packages for {crate_dir}")
    for name, kinds, _ in targets:
        if not kinds or not kinds <= LIBRARY | NOT_MUTATED:
            raise InventoryError(f"{crate_dir} has a target that the gate does not cover: {name}")
    roots = [path for _, kinds, path in targets if kinds & LIBRARY]
    if len(roots) != 1:
        raise InventoryError(f"{crate_dir} has {len(roots)} library targets instead of one")
    if not roots[0].startswith(os.path.dirname(manifest) + os.sep):
        raise InventoryError(f"the library of {crate_dir} is outside of it: {roots[0]}")
    return os.path.relpath(roots[0], os.path.realpath(repo))


def source_files(repo, source):
    def fail(err):
        raise InventoryError(f"cannot list {source}: {err}")

    found = set()
    for base, _dirs, files in os.walk(os.path.join(repo, source), onerror=fail):
        for name in files:
            if name.endswith(".rs"):
                found.add(os.path.relpath(os.path.join(base, name), repo))
    return found


def inventory(repo, crate_dir, metadata):
    """(files, functions) of a crate: {file: only for tests}, [Function]."""
    root = library_root(repo, crate_dir, metadata)
    files, functions = {}, []
    queue = [(root, False)]
    while queue:
        file, test = queue.pop(0)
        if file in files:
            raise InventoryError(f"{file} is declared as a module more than once")
        scan = FileScan(repo, file, test)
        files[file] = test
        functions += scan.functions
        folder, name = os.path.split(file)
        own = folder if file == root or name == "mod.rs" else f"{folder}/{name[:-3]}"
        for inline, module, path, only_test in scan.modules:
            if path is not None:
                if inline:
                    raise InventoryError(f"{file}: path attribute inside an inline module")
                options = [os.path.normpath(f"{folder}/{path}")]
            else:
                base = "/".join((own, *inline, module))
                options = [f"{base}.rs", f"{base}/mod.rs"]
            there = [o for o in options if os.path.isfile(os.path.join(repo, o))]
            if len(there) != 1:
                raise InventoryError(f"{file}: no single file for module {module}")
            queue.append((there[0], only_test))
    present = source_files(repo, os.path.dirname(root))
    if os.path.isdir(os.path.join(repo, crate_dir, "src")):
        present |= source_files(repo, f"{crate_dir}/src")
    if stray := sorted(present - files.keys()):
        raise InventoryError(f"not reachable from {root}: {', '.join(stray)}")
    return files, functions
