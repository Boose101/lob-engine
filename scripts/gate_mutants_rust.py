#!/usr/bin/env python3
"""Checks cargo-mutants results for lob-core and lob-feed (RFC 0004, appendix C).

scripts/gate_mutants.sh calls this in three stages:

  preflight  the committed lists, the baseline manifest and the function inventory
             agree with the source tree (no mutation results needed)
  plan       also validates the results and prints the timeouts to retry, as lines
             of crate, index, shard and regular expression separated by tabs
  check      the full gate, with retries

For each crate, score = caught / (caught + missed). Every missed mutant must be in
ci/mutants/accepted-survivors.toml and every timeout in accepted-timeouts.toml.
Mutants are compared by identity: file, function, mutation text and occurrence.
Mutants added to or removed from the baseline population, and those with another outcome
than at the baseline, must be in rust-reviewed-population.toml.

Exit codes: 0 pass, 10 gate failed, 2 setup or report error. The interpreter itself exits
with 1 when it fails, so 1 is never a verdict here; the shell script turns 10 into 1.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import tomllib
from collections import Counter
from dataclasses import dataclass

sys.dont_write_bytecode = True
from rust_inventory import InventoryError, inventory  # noqa: E402

CRATES = {
    "lob-core": {"min_score": 0.92, "dir": "crates/lob-core"},
    "lob-feed": {"min_score": 0.90, "dir": "crates/lob-feed"},
}
SCHEMA_VERSION = 3
MANIFEST_VERSION = 1
TOOL_VERSION = "27.1.0"
REPORT = "gate-rust-report.json"
GATE_FAILED = 10  # exit status of this program; the report and the shell script say 1
# Written by the shell script when a live run starts. The token itself is only in the
# environment of the checker.
RUN_MARKER = "live-run.json"
RUN_TOKEN = "GATE_RUN_TOKEN"
LABEL = {
    "CaughtMutant": "caught",
    "MissedMutant": "missed",
    "Timeout": "timeout",
    "Unviable": "unviable",
}
EXECUTABLE = ("caught", "missed", "timeout")
NAME_RE = re.compile(r"(.+?):(\d+):(\d+): (.*)")
OPERATOR_RE = re.compile(r"replace (\S+) with |delete (\S+)")
ENTRY_FIELDS = {
    "crate": str,
    "file": str,
    "function": str,
    "mutation": str,
    "occurrence": int,
    "count": int,
    "fingerprint": str,
    "reason": str,
}
# Kinds of reviewed outcome transitions, with the outcomes at the baseline and now.
TRANSITIONS = {"reclassified": (EXECUTABLE, "unviable")} | {
    f"{before}-to-{now}": ((before,), now)
    for before in LABEL.values()
    for now in EXECUTABLE
    if before != now
}
# A mutant that timed out at the baseline and may now be caught or time out again, for
# example because the outcome depends on the load of the machine. It is never stale for
# either of those outcomes.
EITHER = "timeout-or-caught"
EITHER_NOW = ("caught", "timeout")
# Kinds of reviewed population changes, and where the mutant has to be for each.
CHANGES = {
    "added": "only in the current source",
    "added-unviable": "only in the current source",
    "removed": "only in the baseline",
    **dict.fromkeys(TRANSITIONS, "in both"),
    EITHER: "in both",
}


class ReportError(Exception):
    """The results, the lists or the setup cannot be used (exit 2)."""


def need(condition, message):
    if not condition:
        raise ReportError(message)


def field(table, key, kind, where):
    """A required field of the given type; a bool is not an int."""
    need(isinstance(table, dict), f"{where}: expected a table")
    value = table.get(key)
    need(type(value) is kind, f"{where}: {key} is missing or not of type {kind.__name__}")
    return value


# Mutants


@dataclass(frozen=True)
class Mutant:
    crate: str
    name: str
    file: str
    function: str
    mutation: str
    occurrence: int
    genre: str
    span: tuple  # of the function, or of the mutated expression outside of one
    raw: str  # everything the tool says about it except the diff

    @property
    def identity(self):
        return (self.file, self.function, self.mutation, self.occurrence)

    @property
    def key(self):
        return self.identity[:3]


def transition(before, now):
    """The kind of change between two different outcomes of a mutant."""
    return "reclassified" if now == "unviable" else f"{before}-to-{now}"


def describe(identity):
    file, function, mutation, occurrence = identity
    return f"{file}: {mutation} (function {function or 'none'}, occurrence {occurrence})"


def named(identity):
    return dict(zip(("file", "function", "mutation", "occurrence"), identity))


def read_span(table, where):
    ends = []
    for side in ("start", "end"):
        point = field(table, side, dict, where)
        ends.append((field(point, "line", int, where), field(point, "column", int, where)))
    return tuple(ends)


def parse_mutants(items, crate, where):
    """Validated mutants in the given order, with their occurrence in source order."""
    need(isinstance(items, list) and items, f"{where}: no mutants")
    parsed = []
    for item in items:
        name = field(item, "name", str, where)
        match = NAME_RE.fullmatch(name)
        need(match, f"{where}: unrecognized mutant name: {name!r}")
        file = field(item, "file", str, where)
        need(match[1] == file, f"{where}: file and name differ: {name}")
        need(field(item, "package", str, where) == crate, f"{where}: not a mutant of {crate}: {name}")
        function = item.get("function")
        if function is not None:
            function_name = field(function, "function_name", str, where)
            span = read_span(field(function, "span", dict, where), where)
        else:
            function_name = ""
            span = read_span(field(item, "span", dict, where), where)
        raw = json.dumps({k: v for k, v in item.items() if k != "diff"}, sort_keys=True)
        position = (int(match[2]), int(match[3]))
        genre = field(item, "genre", str, where)
        parsed.append((name, file, function_name, match[4], position, genre, span, raw))
    repeated = [n for n, count in Counter(p[0] for p in parsed).items() if count > 1]
    need(not repeated, f"{where}: duplicate mutants: {', '.join(repeated)}")

    positions = {}
    for name, file, function, mutation, position, *_ in parsed:
        positions.setdefault((file, function, mutation), []).append(position)
    for found in positions.values():
        found.sort()
    return [
        Mutant(crate, name, file, function, mutation, positions[file, function, mutation].index(position), *rest)
        for name, file, function, mutation, position, *rest in parsed
    ]


def family(genre, mutation):
    """The kind of mutation, with the operator that is replaced or deleted if any."""
    match = OPERATOR_RE.match(mutation) if genre in ("BinaryOperator", "UnaryOperator") else None
    return f"{genre} {match[1] or match[2]}" if match else genre


def read_source(repo, file):
    """The text of a source file with line endings normalized."""
    try:
        with open(os.path.join(repo, file), encoding="utf-8", newline="") as f:
            return f.read().replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError) as err:
        raise ReportError(f"cannot read {file}: {err}") from err


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(repo, mutant):
    """sha256 of the exact source of the function, with line endings normalized.

    For a mutant outside of any function it covers the whole lines of the expression.
    """
    lines = read_source(repo, mutant.file).split("\n")
    (line, column), (end_line, end_column) = mutant.span
    # Columns count characters from 1, and the end is exclusive.
    need(
        1 <= line <= end_line <= len(lines)
        and (line, column) < (end_line, end_column)
        and 1 <= column <= len(lines[line - 1])
        and 1 <= end_column <= len(lines[end_line - 1]) + 1,
        f"span out of bounds: {mutant.name}",
    )
    text = lines[line - 1 : end_line]
    if mutant.function:
        text[-1] = text[-1][: end_column - 1]
        text[0] = text[0][column - 1 :]
        need(text[-1].endswith("}"), f"span does not end a function: {mutant.name}")
    return sha256("\n".join(text))


def file_fingerprint(repo, file):
    """sha256 of a whole file, or of nothing if the file is gone."""
    return sha256(read_source(repo, file) if os.path.lexists(os.path.join(repo, file)) else "")


# Committed lists


def load_toml(repo, name, tables):
    """The arrays of tables of a list; a missing or misspelled one is an error."""
    path = os.path.join(repo, "ci/mutants", name)
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError) as err:
        raise ReportError(f"cannot read list {name}: {err}") from err
    unknown = data.keys() - set(tables)
    need(not unknown, f"{name}: unknown tables: {', '.join(sorted(unknown))}")
    for table in tables:
        entries = data.get(table, [])
        need(
            isinstance(entries, list) and all(isinstance(e, dict) for e in entries),
            f"{name}: {table} must be an array of tables",
        )
    return [data.get(table, []) for table in tables]


def check_fields(entry, fields, where):
    for key, kind in fields.items():
        field(entry, key, kind, where)
        if kind is str and key != "function":
            need(entry[key].strip(), f"{where}: {key} is empty")
    unknown = entry.keys() - fields.keys()
    need(not unknown, f"{where}: unknown fields: {', '.join(sorted(unknown))}")
    need(entry["crate"] in CRATES, f"{where}: unknown crate {entry['crate']!r}")


def load_entries(repo, name, table, more=(), tables=None):
    """{(crate, identity): entry} of a list of reviewed mutants, with `more` text fields."""
    entries = {}
    if tables is None and name == "accepted-survivors.toml":
        tables = ("survivor", "reviewed_exemptions")
    loaded = load_toml(repo, name, tables or (table,))
    index = list(tables).index(table) if tables else 0
    for number, entry in enumerate(loaded[index], 1):
        where = f"{name}, {table} {number}"
        check_fields(entry, ENTRY_FIELDS | dict.fromkeys(more, str), where)
        need(0 <= entry["occurrence"] < entry["count"], f"{where}: occurrence is not below count")
        need(re.fullmatch("[0-9a-f]{64}", entry["fingerprint"]), f"{where}: fingerprint is not a sha256")
        identity = (entry["file"], entry["function"], entry["mutation"], entry["occurrence"])
        need((entry["crate"], identity) not in entries, f"{where}: duplicate entry: {describe(identity)}")
        entries[entry["crate"], identity] = entry
    return entries


def load_population(repo):
    """The reviewed changes against the baseline manifest."""
    name = "rust-reviewed-population.toml"
    entries = load_entries(repo, name, "mutant", ("change",))
    for (_crate, identity), entry in entries.items():
        need(entry["change"] in CHANGES, f"{name}: unknown change {entry['change']!r}: {describe(identity)}")
    return entries


def load_no_mutants(repo):
    """{crate: {kind: {key: entry}}} for files, functions and operator families."""
    name = "rust-no-mutants.toml"
    extra = {"file": (), "function": ("function",), "family": ("family",)}
    result = {crate: {kind: {} for kind in extra} for crate in CRATES}
    for (kind, more), entries in zip(extra.items(), load_toml(repo, name, extra)):
        for number, entry in enumerate(entries, 1):
            where = f"{name}, {kind} {number}"
            check_fields(entry, dict.fromkeys(("crate", "file", *more, "reason"), str), where)
            key = (entry["file"], *(entry[m] for m in more))
            need(all(key), f"{where}: empty field")
            known = result[entry["crate"]][kind]
            need(key not in known, f"{where}: duplicate entry: {' '.join(key)}")
            known[key] = entry
    return result


@dataclass(frozen=True)
class BaselineMutant:
    identity: tuple
    current: tuple  # the identity it has in the current source
    genre: str
    outcome: str


def load_manifest(repo):
    name = "rust-baseline-manifest.json"
    data = read_json(os.path.join(repo, "ci/mutants", name))
    need(field(data, "schema_version", int, name) == MANIFEST_VERSION, f"{name}: unknown schema version")
    crates = field(data, "crates", dict, name)
    need(crates.keys() == CRATES.keys(), f"{name}: unexpected crates")
    result = {}
    for crate, content in crates.items():
        where = f"{name}, {crate}"
        mutants = []
        for item in field(content, "mutants", list, where):
            parts = [("file", str), ("function", str), ("mutation", str), ("occurrence", int)]
            identity = tuple(field(item, key, kind, where) for key, kind in parts)
            current = identity
            if "current" in item:
                moved = field(item, "current", dict, where)
                current = (identity[0], *(field(moved, key, kind, where) for key, kind in parts[1:]))
            outcome = field(item, "outcome", str, where)
            need(outcome in LABEL.values(), f"{where}: unknown outcome {outcome!r}")
            mutants.append(BaselineMutant(identity, current, field(item, "genre", str, where), outcome))
        for which in ("identity", "current"):
            unique = {getattr(m, which) for m in mutants}
            need(len(unique) == len(mutants), f"{where}: duplicate mutants")
        counts = dict(Counter(m.outcome for m in mutants))
        need(counts == field(content, "counts", dict, where), f"{where}: counts do not match the mutants")
        result[crate] = mutants
    return result


# Results


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as err:
        raise ReportError(f"cannot read {path}: {err}") from err


def read_exit(path):
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
    except (OSError, UnicodeDecodeError) as err:
        raise ReportError(f"cannot read tool exit {path}: {err}") from err
    need(re.fullmatch(r"\d{1,3}", text), f"bad tool exit in {path}: {text!r}")
    return int(text)


def parse_time(value, where):
    try:
        time = dt.datetime.fromisoformat(value)
    except (TypeError, ValueError) as err:
        raise ReportError(f"{where}: bad time {value!r}") from err
    need(time.tzinfo is not None, f"{where}: time without a zone: {value!r}")
    return time


def load_results(folder, crate, exit_path, started_at=None):
    """[(mutant, outcome)] and the tool exit of one complete run of the tool.

    `exit_path` may be None if the exit was not recorded, for replay only.
    """
    path = os.path.join(folder, "mutants.out", "outcomes.json")
    data = read_json(path)
    outcomes = field(data, "outcomes", list, path)
    need(data.get("cargo_mutants_version") == TOOL_VERSION, f"{path}: not from cargo-mutants {TOOL_VERSION}")
    need(data.get("end_time") is not None, f"partial report, the run did not end: {path}")
    start = parse_time(data.get("start_time"), path)
    need(parse_time(data["end_time"], path) >= start, f"{path}: ends before it starts")
    if started_at is not None:
        need(start.timestamp() >= started_at, f"stale report from before this run: {path}")

    baselines, items, labels = [], [], []
    for outcome in outcomes:
        summary = field(outcome, "summary", str, path)
        scenario = outcome.get("scenario")
        if scenario == "Baseline":
            baselines.append(summary)
            continue
        item = field(scenario, "Mutant", dict, path)
        need(summary in LABEL, f"{path}: no terminal outcome ({summary}): {item.get('name')}")
        items.append(item)
        labels.append(LABEL[summary])
    need(baselines == ["Success"], f"the unmutated baseline did not pass: {path}")

    mutants = parse_mutants(items, crate, path)
    generated_path = os.path.join(folder, "mutants.out", "mutants.json")
    generated = {m.name: m for m in parse_mutants(read_json(generated_path), crate, generated_path)}
    executed = {m.name: m for m in mutants}
    missing = generated.keys() - executed.keys()
    extra = executed.keys() - generated.keys()
    need(
        not missing and not extra,
        f"partial report {path}: {len(missing)} generated mutants without an outcome, "
        f"{len(extra)} outcomes of mutants that were not generated",
    )
    differ = [name for name, m in executed.items() if m != generated[name]]
    need(
        not differ,
        f"inconsistent report {path}: {len(differ)} mutants have other details in mutants.json, "
        f"the first is {differ[:1]}",
    )
    counts = {label: labels.count(label) for label in LABEL.values()}
    stated = {label: data.get(label) for label in counts}
    need(stated == counts and data.get("total_mutants") == len(mutants), f"{path}: totals do not match")

    tool_exit = None
    if exit_path is not None:
        tool_exit = read_exit(exit_path)
        expected = 3 if counts["timeout"] else 2 if counts["missed"] else 0
        need(
            tool_exit == expected,
            f"cargo-mutants exited with {tool_exit} for {crate}, but its results mean {expected}: {path}",
        )
    return list(zip(mutants, labels)), tool_exit


# The gate


class Gate:
    def __init__(self, args):
        self.repo = args.repo
        self.live = args.mode == "live"
        self.results = args.results
        self.started_at = args.started_at
        self.unreviewed = {}  # population changes that need an entry, by crate and identity
        lists = ("survivor", "reviewed_exemptions")
        self.survivors = load_entries(self.repo, "accepted-survivors.toml", "survivor", tables=lists)
        # Behavioral exemptions are reviewed survivors too, but they are counted apart.
        self.exemptions = load_entries(
            self.repo, "accepted-survivors.toml", "reviewed_exemptions", tables=lists
        )
        overlap = self.survivors.keys() & self.exemptions.keys()
        need(not overlap, f"listed both as equivalent and as exemption: {[describe(i) for _c, i in overlap]}")
        self.timeouts = load_entries(self.repo, "accepted-timeouts.toml", "timeout")
        self.population = load_population(self.repo)
        both = (self.survivors.keys() | self.exemptions.keys()) & self.timeouts.keys()
        need(not both, f"listed both as survivor and as timeout: {[describe(i) for _c, i in both]}")
        self.no_mutants = load_no_mutants(self.repo)
        self.baseline = load_manifest(self.repo)
        self.tree = {}
        for crate in CRATES:
            path = os.path.join(args.tree_lists, f"{crate}.tree.json")
            self.tree[crate] = {m.identity: m for m in parse_mutants(read_json(path), crate, path)}
        self.metadata = read_json(os.path.join(args.tree_lists, "metadata.json"))

    def entries(self, table, crate):
        return {identity: e for (c, identity), e in table.items() if c == crate}

    def static_failures(self, crate):
        """Everything that can be checked without mutation results."""
        failures = []
        tree = self.tree[crate]
        sizes = Counter(m.key for m in tree.values())
        for title, table in (
            ("accepted survivor", self.survivors),
            ("reviewed exemption", self.exemptions),
            ("accepted timeout", self.timeouts),
        ):
            for identity, entry in self.entries(table, crate).items():
                mutant = tree.get(identity)
                if mutant is None:
                    failures.append(f"stale {title} entry, no such mutant: {describe(identity)}")
                    continue
                if entry["count"] != sizes[mutant.key]:
                    failures.append(
                        f"{title} entry needs review, count is now {sizes[mutant.key]}: {describe(identity)}"
                    )
                now = fingerprint(self.repo, mutant)
                if entry["fingerprint"] != now:
                    failures.append(
                        f"{title} entry needs review, fingerprint is now {now}: {describe(identity)}"
                    )
        return failures + self.review_population(crate) + self.completeness(crate)

    def review_population(self, crate):
        """Added and removed mutants without a recorded review, and entries that are stale.

        Of an outcome transition only the baseline half is known here; reconcile does the rest.
        """
        tree = self.tree[crate].keys()
        baseline = {b.current: b.outcome for b in self.baseline[crate]}
        before = baseline.keys()
        reviewed = self.entries(self.population, crate)
        failures = []
        for change, kinds, found in (
            ("added", ("added", "added-unviable"), tree - before),
            ("removed", ("removed",), before - tree),
        ):
            for identity in sorted(found):
                if identity not in reviewed or reviewed[identity]["change"] not in kinds:
                    failures.append(self.unreviewed_change(crate, identity, change))
        for identity, entry in reviewed.items():
            place = {
                (True, False): "only in the current source",
                (False, True): "only in the baseline",
                (True, True): "in both",
            }.get((identity in tree, identity in before))
            title = f"reviewed population change ({entry['change']})"
            if place != CHANGES[entry["change"]]:
                failures.append(f"stale {title}, the mutant is {place or 'gone'}: {describe(identity)}")
                continue
            if entry["change"] in TRANSITIONS and baseline[identity] not in TRANSITIONS[entry["change"]][0]:
                failures.append(
                    f"stale {title}, the mutant was {baseline[identity]} at the baseline: {describe(identity)}"
                )
            if entry["change"] == EITHER and baseline[identity] != "timeout":
                failures.append(
                    f"stale {title}, the mutant was {baseline[identity]} at the baseline: {describe(identity)}"
                )
            now = self.suggest(crate, identity)
            for key in ("count", "fingerprint"):
                if entry[key] != now[key]:
                    failures.append(f"{title} needs review, {key} is now {now[key]}: {describe(identity)}")
        return failures

    def unreviewed_change(self, crate, identity, change):
        """Records a change for the report and returns the failure."""
        if identity in self.tree[crate] or change == "removed":
            self.unreviewed[crate, identity] = {**self.suggest(crate, identity), "change": change}
        return f"population change ({change}) needs a recorded review: {describe(identity)}"

    def completeness(self, crate):
        """Files, functions and operator families that should produce mutants, but do not."""
        files, functions = inventory(self.repo, CRATES[crate]["dir"], self.metadata)
        by_end = {(f.file, f.end): f for f in functions}
        produced = {"file": set(), "function": set(), "family": set()}
        for m in self.tree[crate].values():
            need(m.file in files, f"mutant in a file that is not part of the crate: {m.name}")
            produced["file"].add((m.file,))
            produced["family"].add((m.file, family(m.genre, m.mutation)))
            if m.function:
                found = by_end.get((m.file, m.span[1]))
                need(
                    found and found.name == m.function and not found.test and m.span[0] <= found.fn_at,
                    f"function inventory and mutation tool disagree: {m.name}",
                )
                produced["function"].add((m.file, m.function))

        before = self.baseline[crate]
        # A function that left the source is not expected once all its mutants are reviewed
        # as removed.
        reviewed = self.entries(self.population, crate)
        kept = {
            b.current[:2]
            for b in before
            if b.current[1] and reviewed.get(b.current, {}).get("change") != "removed"
        }
        in_source = {(f.file, f.name) for f in functions}
        expected = {
            "file": {(f,) for f in files} | {b.current[:1] for b in before},
            "function": {(f.file, f.name) for f in functions if not f.test}
            | {b.current[:2] for b in before if b.current[1] and b.current[:2] in kept | in_source},
            "family": {(b.current[0], family(b.genre, b.current[2])) for b in before},
        }
        failures = []
        exempt_files = self.no_mutants[crate]["file"]
        for kind, title in (
            ("file", "source file"),
            ("function", "function"),
            ("family", "operator family"),
        ):
            entries = self.no_mutants[crate][kind]
            for key in sorted(expected[kind] - produced[kind] - entries.keys()):
                if key[:1] not in exempt_files:
                    failures.append(f"{title} produces no mutants and is not listed: {' '.join(key)}")
            for key in sorted(entries):
                if key in produced[kind]:
                    failures.append(f"{title} listed as producing no mutants now does: {' '.join(key)}")
                elif key not in expected[kind]:
                    failures.append(f"stale no-mutants entry, no such {title}: {' '.join(key)}")
        return failures

    def load_run(self, crate):
        """Results of the full run of a crate, checked against the current source."""
        exit_path = os.path.join(self.results, f"{crate}.exit")
        if not self.live and not os.path.exists(exit_path):
            exit_path = None
        folder = os.path.join(self.results, crate)
        results, tool_exit = load_results(folder, crate, exit_path, self.started_at)
        same_tree = {m for m, _ in results} == set(self.tree[crate].values())
        if self.live:
            need(same_tree, f"{crate}: the mutants differ from those of the current source")
        return results, tool_exit, same_tree

    def in_current_source(self, crate, results):
        """Identity in the current source of each result, by name of the mutant.

        Only replayed results can predate a move that the manifest records.
        """
        moved = {b.identity: b.current for b in self.baseline[crate]}
        tree = self.tree[crate]
        return {
            m.name: m.identity if m.identity in tree else moved.get(m.identity, m.identity)
            for m, _ in results
        }

    def retry_folder(self, crate, index):
        return os.path.join(self.results, "retries", f"{crate}-{index}")

    def unlisted_timeouts(self, crate, results):
        """Position and mutant of each timeout that needs a retry."""
        identities = self.in_current_source(crate, results)
        return [
            (index, m)
            for index, (m, outcome) in enumerate(results)
            if outcome == "timeout" and (crate, identities[m.name]) not in self.timeouts
        ]

    def plan(self):
        lines = []
        for crate in CRATES:
            results, _exit, _same = self.load_run(crate)
            for index, m in self.unlisted_timeouts(crate, results):
                shard, regex = self.select(crate, m)
                lines.append(f"{crate}\t{index}\t{shard}\t{regex}")
        return lines

    def select(self, crate, mutant):
        """The --shard and --re that make the tool run only this mutant."""
        need(mutant.name.isprintable(), f"unprintable mutant name: {mutant.name!r}")
        # The tool does not apply --re to the deletion of struct fields, so a shard has
        # to pick the mutant among what is left. The listing has the order of the tool.
        left = [m for m in self.tree[crate].values() if m == mutant or m.genre == "StructField"]
        return f"{left.index(mutant)}/{len(left)}", f"^{escape_regex(mutant.name)}$"

    def apply_retries(self, crate, results):
        """Second observations of unlisted timeouts; replaces their outcomes."""
        retries = []
        for index, mutant in self.unlisted_timeouts(crate, results):
            folder = self.retry_folder(crate, index)
            if not self.live and not os.path.exists(folder):
                continue
            again, tool_exit = load_results(folder, crate, folder + ".exit", self.started_at)
            # Alone, a mutant is always the first occurrence, so compare the rest.
            need(
                [m.raw for m, _ in again] == [mutant.raw],
                f"the retry did not run exactly this mutant: {mutant.name}",
            )
            outcome = again[0][1]
            need(outcome != "unviable", f"unviable on retry after a timeout: {mutant.name}")
            results[index] = (mutant, outcome)
            retries.append(
                {"mutant": mutant.name, "first": "timeout", "retry": outcome, "tool_exit": tool_exit}
            )
        return retries

    def check(self, crate):
        results, tool_exit, same_tree = self.load_run(crate)
        failures = self.static_failures(crate)
        notes = []
        if not same_tree:
            failures.append("the replayed mutants differ from those of the current source")
        first_counts = Counter(outcome for _, outcome in results)
        retries = self.apply_retries(crate, results)
        counts = {label: 0 for label in LABEL.values()} | Counter(outcome for _, outcome in results)

        def ratio(good, bad):
            return good / (good + bad) if good + bad else None

        minimum = CRATES[crate]["min_score"]
        score = ratio(counts["caught"], counts["missed"])
        if score is None:
            failures.append("no score: no mutant was caught or missed")
        elif score < minimum:
            failures.append(f"score {score} is below {minimum}")

        identities = self.in_current_source(crate, results)
        by_identity = {identities[m.name]: (m, outcome) for m, outcome in results}
        need(len(by_identity) == len(results), f"{crate}: ambiguous mutants after renames")
        survivors = self.entries(self.survivors, crate)
        exemptions = self.entries(self.exemptions, crate)
        timeouts = self.entries(self.timeouts, crate)

        for title, listed in (("accepted survivor", survivors), ("reviewed exemption", exemptions)):
            for identity in listed:
                _, outcome = by_identity.get(identity, (None, None))
                if outcome not in ("missed", None):
                    failures.append(f"{title} is now {outcome}, needs review: {describe(identity)}")
        transitions = []
        for identity in timeouts:
            _, outcome = by_identity.get(identity, (None, None))
            if outcome not in ("timeout", None):
                transitions.append({**named(identity), "from": "timeout", "to": outcome})
                if outcome == "missed":
                    failures.append(f"listed timeout is now a survivor, needs review: {describe(identity)}")

        groups = {"accepted": [], "exempted": [], "unexplained": [], "listed": [], "unlisted": []}
        for identity, (m, outcome) in by_identity.items():
            if outcome == "missed":
                if identity in survivors:
                    group = "accepted"
                elif identity in exemptions:
                    group = "exempted"
                else:
                    group = "unexplained"
                groups[group].append((identity, m))
            elif outcome == "timeout":
                groups["listed" if identity in timeouts else "unlisted"].append((identity, m))
        if groups["unexplained"]:
            failures.append(f"{len(groups['unexplained'])} unexplained survivor(s)")
        if groups["unlisted"]:
            failures.append(f"{len(groups['unlisted'])} unlisted timeout(s)")

        population, more = self.reconcile(crate, by_identity)
        failures += more
        if tool_exit is None:
            notes.append("the tool exit was not recorded")
        return {
            "counts": counts,
            "counts_before_retries": {label: first_counts[label] for label in LABEL.values()},
            "total": len(results),
            "tool_exit": tool_exit,
            "score": score,
            "score_with_timeouts_as_caught": ratio(counts["caught"] + counts["timeout"], counts["missed"]),
            "min_score": minimum,
            "accepted_survivors": sorted(m.name for _, m in groups["accepted"]),
            "reviewed_exemptions": sorted(m.name for _, m in groups["exempted"]),
            "unexplained_survivors": sorted(m.name for _, m in groups["unexplained"]),
            "unexplained_entries": [
                self.suggest(crate, identity) for identity, _ in sorted(groups["unexplained"])
                if identity in self.tree[crate]
            ],
            "timeouts_listed": sorted(m.name for _, m in groups["listed"]),
            "timeouts_unlisted": sorted(m.name for _, m in groups["unlisted"]),
            "timeout_transitions": transitions,
            "retries": retries,
            "population": population,
            "notes": notes,
            "failures": failures,
        }

    def suggest(self, crate, identity):
        """The fields of a list entry for a mutant, all but the reason.

        A removed mutant has no function to look at, so its count is that of the baseline
        and its fingerprint covers the whole file.
        """
        mutant = self.tree[crate].get(identity)
        known = self.tree[crate] if mutant else [b.current for b in self.baseline[crate]]
        return {
            "crate": crate,
            **named(identity),
            "count": sum(i[:3] == identity[:3] for i in known),
            "fingerprint": (
                fingerprint(self.repo, mutant) if mutant else file_fingerprint(self.repo, identity[0])
            ),
        }

    def reconcile(self, crate, by_identity):
        """Compares the run with the committed baseline, mutant by mutant.

        That each added and removed mutant is reviewed is checked on the current source, by
        review_population. What depends on outcomes is checked here.
        """
        reviewed = {i: e["change"] for i, e in self.entries(self.population, crate).items()}
        removed, reclassified, renamed, failures = [], [], [], []
        matched = set()
        for before in self.baseline[crate]:
            identity = before.current
            if identity != before.identity:
                renamed.append({**named(identity), "baseline": named(before.identity)})
            if identity not in by_identity:
                removed.append({**named(identity), "baseline": before.outcome})
                continue
            matched.add(identity)
            outcome = by_identity[identity][1]
            recorded = reviewed.get(identity)
            if outcome != before.outcome:
                reclassified.append({**named(identity), "from": before.outcome, "to": outcome})
                change = transition(before.outcome, outcome)
                either = recorded == EITHER and before.outcome == "timeout" and outcome in EITHER_NOW
                if recorded != change and not either:
                    failures.append(self.unreviewed_change(crate, identity, change))
            # That the baseline half of a recorded transition holds is checked by review_population.
            if recorded in TRANSITIONS and outcome != TRANSITIONS[recorded][1]:
                failures.append(
                    f"stale reviewed population change ({recorded}), the mutant is now {outcome}: "
                    f"{describe(identity)}"
                )
            if recorded == EITHER and outcome not in EITHER_NOW:
                failures.append(
                    f"stale reviewed population change ({recorded}), the mutant is now {outcome}: "
                    f"{describe(identity)}"
                )
        added = []
        for identity, (_, outcome) in sorted(by_identity.items()):
            if identity not in matched:
                added.append({**named(identity), "outcome": outcome})
                if outcome == "unviable" and reviewed.get(identity) != "added-unviable":
                    failures.append(self.unreviewed_change(crate, identity, "added-unviable"))
        for identity, change in reviewed.items():
            if change == "added-unviable" and identity in by_identity:
                outcome = by_identity[identity][1]
                if outcome != "unviable":
                    failures.append(f"reviewed as unviable but is {outcome}, needs review: {describe(identity)}")
        population = {
            "baseline_total": len(self.baseline[crate]),
            "added": added,
            "removed": removed,
            "reclassified": reclassified,
            "renamed_in_manifest": renamed,
        }
        return population, failures


def escape_regex(text):
    """Escapes for the regex syntax of the tool, where an escaped < or > has a meaning."""
    return re.sub(r"[\\.+*?()|\[\]{}^$#&~-]", r"\\\g<0>", text)


# Report


def number(value):
    return "n/a" if value is None else f"{value:.4f}"


def print_crate(crate, res):
    c = res["counts"]
    print(
        f"{crate}: caught {c['caught']}, missed {c['missed']}, timeout {c['timeout']}, "
        f"unviable {c['unviable']}, total {res['total']}; score {number(res['score'])} "
        f"(minimum {res['min_score']}), with timeouts as caught "
        f"{number(res['score_with_timeouts_as_caught'])}"
    )
    print(
        f"  survivors: {len(res['accepted_survivors'])} accepted, "
        f"{len(res['reviewed_exemptions'])} reviewed exemptions, {len(res['unexplained_survivors'])} "
        f"unexplained; timeouts: {len(res['timeouts_listed'])} listed, {len(res['timeouts_unlisted'])} unlisted"
    )
    for name in res["reviewed_exemptions"]:
        print(f"  reviewed exemption: {name}")
    for name in res["unexplained_survivors"]:
        print(f"  unexplained survivor: {name}")
    for name in res["timeouts_unlisted"]:
        print(f"  unlisted timeout: {name}")
    for r in res["retries"]:
        print(f"  retried after a timeout, now {r['retry']}: {r['mutant']}")
    for t in res["timeout_transitions"]:
        print(f"  listed timeout is now {t['to']}: {t['file']}: {t['mutation']}")
    p = res["population"]
    print(
        f"  against the baseline of {p['baseline_total']}: {len(p['added'])} added, "
        f"{len(p['removed'])} removed, {len(p['reclassified'])} reclassified; "
        f"{len(p['renamed_in_manifest'])} renamed in the manifest"
    )
    for title in ("added", "removed", "reclassified"):
        for m in p[title]:
            change = m.get("outcome") or m.get("baseline") or f"{m['from']} to {m['to']}"
            print(f"    {title}, {change}: {m['file']}: {m['mutation']} (occurrence {m['occurrence']})")
    for note in res["notes"]:
        print(f"  note: {note}")


def write_report(out, report):
    handle, path = tempfile.mkstemp(prefix=REPORT + ".", suffix=".tmp", dir=out)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(path, 0o644)
        os.replace(path, os.path.join(out, REPORT))
    except BaseException:
        os.unlink(path)
        raise


def is_inside(path, folder):
    return os.path.commonpath((path, folder)) == folder


def live_start(out):
    """When the live run began, from the marker of the shell script that is running it.

    Nobody else can claim a live run by accident: the caller must be the process that wrote
    the marker, and know its token. This does not stop someone who forges both.
    """
    refusal = "live mode is only for a run of scripts/gate_mutants.sh; use --mode replay"
    token = os.environ.get(RUN_TOKEN)
    path = os.path.join(out, RUN_MARKER)
    need(token and os.path.isfile(path), refusal)
    marker = read_json(path)
    need(
        field(marker, "token_sha256", str, path) == sha256(token)
        and field(marker, "runner_pid", int, path) == os.getppid(),
        refusal,
    )
    return field(marker, "started_at", int, path)


def prepare_out(args):
    """Resolves the paths; nothing is created or removed unless they are acceptable."""
    args.repo = os.path.realpath(args.repo)
    args.out = os.path.realpath(args.out)
    args.results = os.path.realpath(args.results)
    args.started_at = None
    need(not is_inside(args.out, args.repo), f"--out must be outside the worktree: {args.out}")
    if args.mode == "live":
        need(args.results == args.out, "live results must be in --out")
        need(
            re.fullmatch("[0-9a-f]{64}", args.stamp_id or "") is not None,
            "a live run needs --stamp-id with the 64-hex id of the build stamp",
        )
        args.started_at = live_start(args.out)
    else:
        need(args.results != args.out, "a replay must not write into the results it reads")
        need(not args.stamp_id, "a replay cannot carry a stamp id")
    os.makedirs(args.out, exist_ok=True)
    if os.path.lexists(os.path.join(args.out, REPORT)):
        os.unlink(os.path.join(args.out, REPORT))


def nonempty(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def parse_args(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("stage", choices=("preflight", "plan", "check"))
    ap.add_argument("--mode", choices=("live", "replay"), required=True)
    ap.add_argument("--repo", type=nonempty, required=True)
    ap.add_argument("--results", type=nonempty, required=True)
    ap.add_argument("--tree-lists", type=nonempty, required=True, help="listings of mutants and cargo metadata")
    ap.add_argument("--out", type=nonempty, required=True)
    ap.add_argument("--stamp-id", type=nonempty)
    return ap.parse_args(argv)


def run(args, report):
    """Runs one stage and returns the exit code; fills in the report."""
    gate = Gate(args)
    if args.stage == "plan":
        for line in gate.plan():
            print(line)
        return 0
    for crate in CRATES:
        if args.stage == "preflight":
            failures = gate.static_failures(crate)
        else:
            report["crates"][crate] = result = gate.check(crate)
            failures = result["failures"]
        report["failures"] += [f"{crate}: {f}" for f in failures]
    report["unreviewed_population_changes"] = list(gate.unreviewed.values())
    return 1 if report["failures"] else 0


def main(argv=None):
    args = parse_args(argv)
    try:
        prepare_out(args)
    except (ReportError, OSError) as err:
        print(f"gate_mutants: {err}", file=sys.stderr)
        return 2
    report = {
        "schema_version": SCHEMA_VERSION,
        "language": "rust",
        "mode": args.mode,
        "stage": args.stage,
        "stamp_id": args.stamp_id,
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "results": args.results,
        "crates": {},
        "unreviewed_population_changes": [],
        "failures": [],
        "certified": False,
    }
    try:
        code = run(args, report)
    except (ReportError, InventoryError) as err:
        report["failures"].append(str(err))
        code = 2
    except Exception as err:  # Whatever goes wrong here, it must not look like a verdict.
        report["failures"].append(f"internal error: {type(err).__name__}: {err}")
        code = 2
    if args.stage != "check" and code == 0:
        return 0  # Only a full check may leave a passing report.

    report["exit_code"] = code
    status = {0: "pass", 1: "fail", 2: "error"}[code]
    report["status"] = status if args.mode == "live" else f"replay-{status}"
    try:
        write_report(args.out, report)
    except OSError as err:
        print(f"gate_mutants: cannot write the report: {err}", file=sys.stderr)
        return 2
    for crate, result in report["crates"].items():
        print_crate(crate, result)
    for failure in report["failures"]:
        print(f"FAIL: {failure}")
    if args.stamp_id:
        print(f"stamp id: {args.stamp_id}")
    print(f"rust gate ({args.mode}, {args.stage}): {report['status']}")
    return code


if __name__ == "__main__":
    status = main()
    sys.exit(GATE_FAILED if status == 1 else status)
