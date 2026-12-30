#!/usr/bin/env python3
"""Tests of the Rust mutation gate: python3 scripts/test_gate_mutants_rust.py

Most tests use a small synthetic worktree with both crates and results made up for it,
in a temporary directory. The shell script is run there with stand-ins for cargo and
rustc, so no mutation run takes place.
"""
import contextlib
import copy
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from datetime import datetime
from unittest import mock

sys.dont_write_bytecode = True
SCRIPTS = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import gate_mutants_rust as gate  # noqa: E402

# The gate refuses --out under /tmp, /var/tmp and /dev/shm, so the fixtures live beside the repo.
TEST_TMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target", "gate-tests")
os.makedirs(TEST_TMP, exist_ok=True)
STAMP_ID = "a" * 64
import rust_inventory  # noqa: E402

# Real results of the baseline run, cut down to two files of lob-feed.
SAMPLE = f"{SCRIPTS}/testdata/baseline-sample"

UTIL = '''\
//! A module.

/// Adds.
pub fn add(a: u32, b: u32) -> u32 {
    a + b
}

pub fn below(a: u32, b: u32) -> bool {
    let _label = "a  b";
    a < b
}

pub fn spin(mut n: u32) {
    while n > 0 {
        n -= 1;
    }
}

pub fn build() -> Thing {
    Thing { size: 1 * 2, ..BASE }
}

#[cfg(test)]
mod tests {
    #[test]
    fn helper() {}
}
'''
ACCEPTED = "replace < with <= in below"
SPINS = "replace -= with += in spin"
UNVIABLE = "replace build -> Thing with Default::default()"
ADD = "replace + with - in add"

STUB_CARGO = '''\
import json, os, re, subprocess, sys, tempfile, time
from datetime import datetime, timezone
STUB = os.path.dirname(os.path.realpath(__file__))
args = sys.argv[1:]
with open(STUB + "/calls", "a") as f:
    f.write(json.dumps({"args": args}) + "\\n")
# Environment checks, with the expected values baked in when the fixture is built.
# On a mismatch the stub exits 97 and names the failed checks, never a value.
EXPECT = json.load(open(STUB + "/expect.json"))
failed = [name for name in EXPECT["cleared"] if name in os.environ]
if os.environ.get("CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS") != EXPECT["resolver"]:
    failed.append("CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS")
# The version query runs before the script sets TMPDIR, so only that check is skipped for it.
if args != ["mutants", "--version"] and os.environ.get("TMPDIR") != EXPECT["tmpdir"]:
    failed.append("TMPDIR")
if failed:
    print("stub cargo: environment check failed: " + ", ".join(failed), file=sys.stderr)
    sys.exit(97)
if args == ["mutants", "--version"]:
    print("cargo-mutants " + open(STUB + "/version").read())
    sys.exit()
if args[0] == "metadata":
    print(open(STUB + "/metadata.json").read())
    sys.exit()
def option(name):
    return args[args.index(name) + 1] if name in args else None
crate = option("-p")
mutants = json.load(open(f"{STUB}/{crate}.json"))
if "--list" in args:
    print("warning: something harmless", file=sys.stderr)
    print(json.dumps(mutants))
    sys.exit()
plan = json.load(open(STUB + "/plan.json"))
tempfile.NamedTemporaryFile(delete=False).close()
def hang(phase):
    if plan.get("hang") != [crate, phase]:
        return
    # A worker in a process group of its own, as the real tool starts them.
    if os.fork() == 0:
        os.setpgid(0, 0)
    open(f"{STUB}/pid-{os.getpid()}", "w").close()
    time.sleep(600)
out = option("-o") + "/mutants.out"
os.makedirs(out)
json.dump(mutants, open(out + "/mutants.json", "w"))
hang("baseline")
if plan.get("leave"):
    left = subprocess.Popen(["sleep", "600"], stdout=subprocess.DEVNULL, process_group=0)
    open(f"{STUB}/pid-{left.pid}", "w").close()
outcomes = plan["outcomes"][crate]
if option("--re"):
    # The real tool also lets the deletion of struct fields through.
    mutants = [m for m in mutants if re.search(option("--re"), m["name"]) or m["genre"] == "StructField"]
    k, n = map(int, option("--shard").split("/"))
    mutants = mutants[k::n]
    outcomes = {**outcomes, **plan["retry"]}
start = datetime.now(timezone.utc).isoformat()
label = {"caught": "CaughtMutant", "missed": "MissedMutant", "timeout": "Timeout", "unviable": "Unviable"}
done = [outcomes[m["name"].split(": ", 1)[1]] for m in mutants]
report = {
    "outcomes": [{"scenario": "Baseline", "summary": plan.get("baseline", "Success")}]
    + [{"scenario": {"Mutant": m}, "summary": label[o]} for m, o in zip(mutants, done)],
    "total_mutants": len(mutants), "success": 0,
    **{o: done.count(o) for o in label},
    "start_time": start, "end_time": datetime.now(timezone.utc).isoformat(),
    "cargo_mutants_version": "27.1.0",
}
if plan.get("hang") == [crate, "mutants"]:
    # As after the baseline and the first mutant.
    part = {**report, "outcomes": report["outcomes"][:2], "total_mutants": 1, "end_time": None}
    json.dump(part, open(out + "/outcomes.json", "w"))
hang("mutants")
json.dump(mutants, open(out + "/mutants.json", "w"))
json.dump(report, open(out + "/outcomes.json", "w"))
if "baseline" in plan:
    sys.exit(4)
sys.exit(plan.get("exit", 3 if "timeout" in done else 2 if "missed" in done else 0))
'''

# Runs the checker, but stops it just before or just after its report gets its name.
STUB_PYTHON = '''\
import os, runpy, sys, time
STUB = os.path.dirname(os.path.realpath(__file__))
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
replace = os.replace
def slow_replace(source, target):
    if AFTER:
        replace(source, target)
    open(f"{STUB}/pid-{os.getpid()}", "w").close()
    time.sleep(600)
os.replace = slow_replace
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_json(path, data):
    write(path, json.dumps(data))


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def toml(table, entries):
    return "".join(
        f"[[{table}]]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in e.items()) for e in entries
    )


def mutants_of(crate, file, source):
    """The mutants of the functions of UTIL, in the format of the mutation tool."""

    def position(offset):
        before = source[:offset]
        return {"line": before.count("\n") + 1, "column": offset - before.rfind("\n")}

    found = []
    specs = [
        ("add", "+", ("-", "*"), "u32", ("0", "1")),
        ("below", "<", ("==", ">", "<="), "bool", ("true", "false")),
        ("spin", ">", ("==", "<", ">="), None, ()),
        ("spin", "-=", ("+=", "/="), None, ("()",)),
        ("build", "*", ("+", "/"), "Thing", ("Default::default()",)),
    ]
    for name, operator, others, returns, values in specs:
        fn = re.search(rf"(?:^///.*\n)*^pub fn {name}\(.*?^}}", source, re.M | re.S)
        if not fn:
            continue
        span = {"start": position(fn.start()), "end": position(fn.end())}
        function = {"function_name": name, "return_type": f"-> {returns}" if returns else "", "span": span}

        def add(offset, length, text, genre, replacement):
            start = position(offset)
            found.append(
                {
                    "name": f"{file}:{start['line']}:{start['column']}: {text} in {name}".replace(
                        f"{text} in {name}" if genre == "FnValue" else "\0", text
                    ),
                    "package": crate,
                    "file": file,
                    "function": function,
                    "span": {"start": start, "end": position(offset + length)},
                    "replacement": replacement,
                    "genre": genre,
                }
            )

        body = source.index("{\n", fn.start()) + 6
        if name == "build":
            add(source.index("size:"), 12, "delete field size from struct Thing expression", "StructField", "")
        for value in values:
            arrow = f" -> {returns}" if returns else ""
            add(body, 1, f"replace {name}{arrow} with {value}", "FnValue", value)
        for match in re.finditer(rf" {re.escape(operator)} ", source[fn.start() : fn.end()]):
            for other in others:
                add(
                    fn.start() + match.start() + 1,
                    len(operator),
                    f"replace {operator} with {other}",
                    "BinaryOperator",
                    other,
                )
    return found


def text_of(mutant):
    return mutant["name"].split(": ", 1)[1]


class Fixture:
    """A synthetic worktree and results for it that pass."""

    def __init__(self, base):
        self.base = os.path.realpath(base)
        self.repo = f"{self.base}/repo"
        self.out = f"{self.base}/out"
        self.lists = f"{self.repo}/ci/mutants"
        self.mutants, self.results, self.exits = {}, {}, {}
        for crate in gate.CRATES:
            source = f"{self.repo}/crates/{crate}"
            write(f"{source}/Cargo.toml", f'[package]\nname = "{crate}"\n')
            write(f"{source}/src/lib.rs", "//! The root.\npub mod util;\n")
            write(f"{source}/src/util.rs", UTIL)
            self.mutants[crate] = mutants_of(crate, f"crates/{crate}/src/util.rs", UTIL)
        self.outcomes = {c: {text_of(m): self.outcome(m) for m in ms} for c, ms in self.mutants.items()}
        self.survivors = [self.entry(c, ACCEPTED) for c in gate.CRATES]
        self.timeouts = [self.entry(c, SPINS) for c in gate.CRATES]
        self.population = []
        self.started_at = 0
        self.no_mutants = [
            {"crate": c, "file": f"crates/{c}/src/lib.rs", "reason": "Only declarations."} for c in gate.CRATES
        ]
        self.write_lists()
        self.write_manifest()

    def metadata(self):
        """What `cargo metadata` says about the two crates."""

        def package(crate):
            folder = f"{self.repo}/crates/{crate}"
            targets = [
                {"name": crate.replace("-", "_"), "kind": ["lib"], "src_path": f"{folder}/src/lib.rs"},
                {"name": "it", "kind": ["test"], "src_path": f"{folder}/tests/it.rs"},
            ]
            return {"name": crate, "manifest_path": f"{folder}/Cargo.toml", "targets": targets}

        return {"packages": [package(crate) for crate in gate.CRATES]}

    @staticmethod
    def outcome(mutant):
        special = {ACCEPTED: "missed", SPINS: "timeout", UNVIABLE: "unviable"}
        return special.get(text_of(mutant), "caught")

    def parsed(self, crate, text):
        return next(m for m in gate.parse_mutants(self.mutants[crate], crate, crate) if m.mutation == text)

    def entry(self, crate, text):
        mutant = self.parsed(crate, text)
        return {
            "crate": crate,
            **gate.named(mutant.identity),
            "count": 1,
            "fingerprint": gate.fingerprint(self.repo, mutant),
            "reason": "Reviewed.",
        }

    def write_lists(self):
        write(f"{self.lists}/accepted-survivors.toml", toml("survivor", self.survivors))
        write(f"{self.lists}/accepted-timeouts.toml", toml("timeout", self.timeouts))
        write(f"{self.lists}/rust-reviewed-population.toml", toml("mutant", self.population))
        write(f"{self.lists}/rust-no-mutants.toml", toml("file", self.no_mutants))

    def write_manifest(self):
        crates = {}
        for crate, mutants in self.mutants.items():
            rows = [
                {**gate.named(m.identity), "genre": m.genre, "outcome": self.outcomes[crate][m.mutation]}
                for m in gate.parse_mutants(mutants, crate, crate)
            ]
            outcomes = [r["outcome"] for r in rows]
            crates[crate] = {"counts": {o: outcomes.count(o) for o in set(outcomes)}, "mutants": rows}
        write_json(f"{self.lists}/rust-baseline-manifest.json", {"schema_version": 1, "crates": crates})

    def report(self, mutants, outcomes):
        """What the tool writes as outcomes.json."""
        labels = {v: k for k, v in gate.LABEL.items()}
        done = [outcomes[text_of(m)] for m in mutants]
        return {
            "outcomes": [{"scenario": "Baseline", "summary": "Success"}]
            + [{"scenario": {"Mutant": m}, "summary": labels[o]} for m, o in zip(mutants, done)],
            "total_mutants": len(mutants),
            **{o: done.count(o) for o in labels},
            "success": 0,
            "start_time": "2026-12-29T04:14:44.80801372Z",
            "end_time": "2026-12-29T04:46:28.972837243Z",
            "cargo_mutants_version": "27.1.0",
        }

    def write_run(self, folder, mutants, outcomes, change=None, tool_exit=None):
        report = self.report(mutants, outcomes)
        if tool_exit is None:
            tool_exit = 3 if report["timeout"] else 2 if report["missed"] else 0
        generated = copy.deepcopy(mutants)
        if change:
            change(report, generated)
        write_json(f"{folder}/mutants.out/outcomes.json", report)
        write_json(f"{folder}/mutants.out/mutants.json", generated)
        write(f"{folder}.exit", f"{tool_exit}\n")

    def write_results(self, change=None, tool_exit=None):
        """Results of both crates; `change` and `tool_exit` apply to lob-core."""
        for crate, mutants in self.mutants.items():
            first = crate == "lob-core"
            self.write_run(
                f"{self.out}/{crate}",
                mutants,
                self.outcomes[crate],
                change if first else None,
                tool_exit if first else None,
            )
            write_json(f"{self.out}/tree/{crate}.tree.json", mutants)
        write_json(f"{self.out}/tree/metadata.json", self.metadata())

    def write_retry(self, text, outcome, **more):
        index = [text_of(m) for m in self.mutants["lob-core"]].index(text)
        self.write_run(
            f"{self.out}/retries/lob-core-{index}",
            [self.mutants["lob-core"][index]],
            {text: outcome},
            **more,
        )

    def drop(self, crate, unwanted):
        """Removes mutants from everything but the baseline."""
        self.mutants[crate] = [m for m in self.mutants[crate] if not unwanted(m)]

    def write_marker(self, **changes):
        """What the shell script writes at the start; here the caller of the tests is the runner."""
        marker = {"runner_pid": os.getppid(), "started_at": self.started_at, "token_sha256": gate.sha256("token")}
        write_json(f"{self.out}/{gate.RUN_MARKER}", {**marker, **changes})

    def check(self, *more, stage="check", out=None, mode="live"):
        out = out or self.out
        args = [stage, "--mode", mode, "--repo", self.repo, "--results", self.out, "--out", out]
        args += ["--tree-lists", f"{self.out}/tree"]
        env = {}
        if mode == "live":
            env[gate.RUN_TOKEN] = "token"
            if "--stamp-id" not in more:
                args += ["--stamp-id", STAMP_ID]
            self.write_marker()
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ, env),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            code = gate.main([*args, *more])
        path = f"{out}/{gate.REPORT}"
        report = json.loads(read(path)) if os.path.exists(path) else None
        return code, report, output.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="gate-test-", dir=TEST_TMP)
        self.addCleanup(folder.cleanup)
        self.base = os.path.realpath(folder.name)
        self.fx = Fixture(self.base)

    def expect(self, code, text, *more, results=True, **options):
        """Checks the exit code, the message and the status of the report."""
        if results:
            self.fx.write_results()
        got, report, output = self.fx.check(*more, **options)
        self.assertEqual(got, code, output)
        self.assertIn(text, output)
        self.assertEqual(report["status"], {0: "pass", 1: "fail", 2: "error"}[code])
        self.assertEqual(report["exit_code"], code)
        return report

    def set(self, text, outcome):
        self.fx.outcomes["lob-core"][text] = outcome


class ResultsTest(Case):
    def test_complete_results_pass(self):
        report = self.expect(0, "stamp id: " + STAMP_ID, "--stamp-id", STAMP_ID)
        self.assertEqual((report["mode"], report["stamp_id"]), ("live", STAMP_ID))
        core = report["crates"]["lob-core"]
        self.assertEqual(core["counts"], {"caught": 16, "missed": 1, "timeout": 1, "unviable": 1})
        self.assertEqual(core["score"], 16 / 17)
        self.assertEqual(core["score_with_timeouts_as_caught"], 17 / 18)
        self.assertEqual((core["tool_exit"], core["failures"]), (3, []))
        self.assertEqual(
            [len(core[k]) for k in ("accepted_survivors", "timeouts_listed", "retries")], [1, 1, 0]
        )
        self.assertEqual(os.listdir(self.fx.out).count(gate.REPORT), 1)
        self.assertFalse([f for f in os.listdir(self.fx.out) if f.endswith(".tmp")])

    def broken(self, text, change=None, tool_exit=None):
        self.fx.write_results(change, tool_exit)
        self.expect(2, text, results=False)

    def test_truncated_population_is_an_error(self):
        def no_end(report, _):
            report["end_time"] = None

        def fewer(report, _):
            # The totals of the tool count what ran, so they agree with the rest.
            gone = report["outcomes"].pop(1)
            report["total_mutants"] -= 1
            report[gate.LABEL[gone["summary"]]] -= 1

        self.broken("partial report, the run did not end", no_end)
        self.broken("1 generated mutants without an outcome, 0 outcomes", fewer)

    def test_unexpected_outcome_is_an_error(self):
        self.broken("0 generated mutants without an outcome, 1 outcomes", lambda _, generated: generated.pop())

    def test_altered_mutant_is_an_error(self):
        def change(_, generated):
            generated[0]["replacement"] = "7"

        self.broken("inconsistent report", change)
        self.broken("1 mutants have other details in mutants.json", change)

    def test_duplicate_mutant_is_an_error(self):
        def in_outcomes(report, _):
            report["outcomes"].append(report["outcomes"][1])

        self.broken("duplicate mutants", in_outcomes)
        self.broken("duplicate mutants", lambda _, generated: generated.append(generated[0]))

    def test_mutant_without_terminal_outcome_is_an_error(self):
        def change(report, _):
            report["outcomes"][1]["summary"] = "Failure"

        self.broken("no terminal outcome", change)

    def test_wrong_totals_are_an_error(self):
        self.broken("totals do not match", lambda report, _: report.update(caught=1))

    def test_failed_or_missing_baseline_is_an_error(self):
        def failed(report, _):
            report["outcomes"][0]["summary"] = "Failure"

        self.broken("baseline did not pass", failed)
        self.broken("baseline did not pass", lambda report, _: report["outcomes"].pop(0))

    def test_other_tool_version_is_an_error(self):
        self.broken("not from cargo-mutants", lambda report, _: report.update(cargo_mutants_version="27.2.0"))

    def test_malformed_results_are_an_error(self):
        self.broken("bad time", lambda report, _: report.update(start_time="soon"))
        self.broken("outcomes is missing", lambda report, _: report.pop("outcomes"))
        self.fx.write_results()
        write(f"{self.fx.out}/lob-core/mutants.out/outcomes.json", '{"outcomes": [')
        self.expect(2, "cannot read", results=False)
        shutil.rmtree(f"{self.fx.out}/lob-core")
        self.expect(2, "cannot read", results=False)

    def test_tool_exit_must_match_the_results(self):
        for tool_exit in (0, 2, 1, 4):
            self.broken(f"exited with {tool_exit} for lob-core, but its results mean 3", None, tool_exit)
        self.broken("bad tool exit", None, "oops")
        self.fx.write_results()
        os.unlink(f"{self.fx.out}/lob-feed.exit")
        self.expect(2, "cannot read tool exit", results=False)

    def test_results_from_before_the_run_are_an_error(self):
        self.fx.write_results()
        start = json.loads(read(f"{self.fx.out}/lob-core/mutants.out/outcomes.json"))["start_time"]
        second = int(datetime.fromisoformat(start).timestamp())
        self.fx.started_at = second
        self.expect(0, "pass", results=False)
        self.fx.started_at = second + 1
        self.expect(2, "stale report", results=False)

    def test_results_of_another_source_are_an_error(self):
        self.fx.write_results()
        write_json(f"{self.fx.out}/tree/lob-core.tree.json", self.fx.mutants["lob-core"][:-1])
        self.expect(2, "differ from those of the current source", results=False)

    def test_unexplained_survivor_fails(self):
        self.set(ADD, "missed")
        report = self.expect(1, "1 unexplained survivor")
        # The report has all that a new entry needs but the reason.
        entry = report["crates"]["lob-core"]["unexplained_entries"][0]
        self.fx.survivors.append({**entry, "reason": "Reviewed."})
        self.fx.write_lists()
        for text in ("replace add -> u32 with 0", "replace add -> u32 with 1"):
            self.assertEqual(self.fx.outcomes["lob-core"][text], "caught")
        report = self.expect(1, "is below 0.92")
        self.assertEqual(report["crates"]["lob-core"]["unexplained_survivors"], [])

    def test_empty_score_fails_and_prints(self):
        for text in self.fx.outcomes["lob-core"]:
            self.set(text, "unviable")
        report = self.expect(1, "score n/a")
        self.assertIsNone(report["crates"]["lob-core"]["score"])


class ReplayTest(Case):
    def test_replay_never_reports_a_plain_pass(self):
        self.fx.write_results()
        out = f"{self.base}/replay"
        code, report, _ = self.fx.check(mode="replay", out=out)
        self.assertEqual((code, report["mode"], report["status"]), (0, "replay", "replay-pass"))
        self.set(ADD, "missed")
        self.fx.write_results()
        code, report, _ = self.fx.check(mode="replay", out=out)
        self.assertEqual((code, report["status"]), (1, "replay-fail"))

    def test_replay_refuses_a_stamp_and_its_own_results(self):
        self.fx.write_results()
        out = f"{self.base}/replay"
        self.assertEqual(self.fx.check("--stamp-id", "x", mode="replay", out=out)[:2], (2, None))
        self.assertEqual(self.fx.check(mode="replay")[:2], (2, None))

    def test_live_mode_needs_the_marker_and_token_of_its_caller(self):
        self.expect(0, "pass")
        before = read(f"{self.fx.out}/{gate.REPORT}")
        args = ["check", "--mode", "live", "--repo", self.fx.repo, "--results", self.fx.out]
        args += ["--out", self.fx.out, "--tree-lists", f"{self.fx.out}/tree", "--stamp-id", STAMP_ID]

        def refused(token):
            errors = io.StringIO()
            with mock.patch.dict(os.environ, {gate.RUN_TOKEN: token}), contextlib.redirect_stderr(errors):
                self.assertEqual(gate.main(args), 2)
            self.assertIn("live mode is only for a run of", errors.getvalue())
            # The report of the real run is not touched.
            self.assertEqual(read(f"{self.fx.out}/{gate.REPORT}"), before)

        refused("")
        refused("other")
        self.fx.write_marker(runner_pid=os.getpid())
        refused("token")
        os.unlink(f"{self.fx.out}/{gate.RUN_MARKER}")
        refused("token")


class ListsTest(Case):
    def test_stale_fingerprint_fails(self):
        for entries in (self.fx.survivors, self.fx.timeouts):
            good = entries[0]["fingerprint"]
            entries[0]["fingerprint"] = "0" * 64
            self.fx.write_lists()
            self.expect(1, f"fingerprint is now {good}")
            entries[0]["fingerprint"] = good

    def test_fingerprint_sees_whitespace_in_literals_but_not_line_endings(self):
        mutant = self.fx.parsed("lob-core", ACCEPTED)
        path = f"{self.fx.repo}/{mutant.file}"
        before = gate.fingerprint(self.fx.repo, mutant)
        write(path, UTIL.replace('"a  b"', '"a b"'))
        self.assertNotEqual(gate.fingerprint(self.fx.repo, mutant), before)
        write(path, UTIL.replace("\n", "\r\n"))
        self.assertEqual(gate.fingerprint(self.fx.repo, mutant), before)
        write(path, "// short\n")
        with self.assertRaisesRegex(gate.ReportError, "out of bounds"):
            gate.fingerprint(self.fx.repo, mutant)

    def test_fingerprint_outside_of_functions_covers_the_line(self):
        path = f"{self.fx.repo}/crates/lob-core/src/const.rs"
        line = "const MAX: usize = (u32::MAX as usize) & !MASK;"
        at = line.index("&") + 1
        ends = {"start": {"line": 2, "column": at}, "end": {"line": 2, "column": at + 1}}
        item = {
            "name": f"crates/lob-core/src/const.rs:2:{at}: replace & with |",
            "package": "lob-core",
            "file": "crates/lob-core/src/const.rs",
            "function": None,
            "span": ends,
            "genre": "BinaryOperator",
        }
        mutant = gate.parse_mutants([item], "lob-core", "test")[0]
        write(path, f"// One.\n{line}\n")
        before = gate.fingerprint(self.fx.repo, mutant)
        self.assertEqual(before, gate.sha256(line))
        write(path, f"// Two.\n{line}\n")
        self.assertEqual(gate.fingerprint(self.fx.repo, mutant), before)
        write(path, f"// One.\n{line.replace('!MASK', '!0')}\n")
        self.assertNotEqual(gate.fingerprint(self.fx.repo, mutant), before)

    def test_changed_count_fails(self):
        for entries in (self.fx.survivors, self.fx.timeouts):
            entries[0]["count"] = 2
            self.fx.write_lists()
            self.expect(1, "count is now 1")
            entries[0]["count"] = 1

    def test_entry_without_a_mutant_fails(self):
        self.fx.survivors[0]["mutation"] = "replace < with << in below"
        self.fx.write_lists()
        self.expect(1, "no such mutant")

    def exempt(self, entries, survivors=None):
        """Lists the given entries as reviewed exemptions, beside the accepted survivors."""
        survivors = self.fx.survivors if survivors is None else survivors
        text = toml("survivor", survivors) + "\nreviewed_exemptions = []\n" * (not entries)
        write(f"{self.fx.lists}/accepted-survivors.toml", text + toml("reviewed_exemptions", entries))

    def test_reviewed_exemption_is_counted_apart_from_equivalents(self):
        self.exempt([self.fx.survivors[0]], self.fx.survivors[1:])
        report = self.expect(0, "survivors: 0 accepted, 1 reviewed exemptions, 0 unexplained")
        core = report["crates"]["lob-core"]
        self.assertEqual((core["accepted_survivors"], len(core["reviewed_exemptions"])), ([], 1))
        self.assertIn("reviewed exemption:", self.fx.check()[2])

    def test_reviewed_exemption_that_is_caught_fails(self):
        self.exempt([self.fx.survivors[0]], self.fx.survivors[1:])
        self.set(ACCEPTED, "caught")
        self.expect(1, "reviewed exemption is now caught")

    def test_mutant_listed_as_equivalent_and_exemption_fails(self):
        self.exempt([self.fx.survivors[0]])
        self.expect(2, "listed both as equivalent and as exemption")

    def test_exemption_listed_as_timeout_fails(self):
        self.exempt([self.fx.timeouts[0]])
        self.expect(2, "listed both")

    def test_malformed_exemption_is_an_error(self):
        self.exempt([{**self.fx.survivors[0], "reason": ""}])
        self.expect(2, "reason is empty")
        self.exempt([{**self.fx.survivors[0], "note": "x"}])
        self.expect(2, "unknown fields: note")

    def test_accepted_survivor_that_is_caught_fails(self):
        self.set(ACCEPTED, "caught")
        self.expect(1, "accepted survivor is now caught")

    def test_malformed_lists_are_errors(self):
        def survivor(**changes):
            entry = {**self.fx.survivors[0], **changes}
            return toml("survivor", [{k: v for k, v in entry.items() if v is not None}])

        good = survivor()
        cases = [
            ("duplicate entry", good + good),
            ("unknown crate 'lob-coer'", survivor(crate="lob-coer")),
            ("cannot read list", "[[survivor]\n"),
            ("unknown tables: survivors", good.replace("[[survivor]]", "[[survivors]]")),
            ("must be an array of tables", "survivor = 3\n"),
            ("unknown fields: note", survivor(note="x")),
            ("count is missing or not of type int", survivor(count="1")),
            ("count is missing or not of type int", survivor(count=True)),
            ("occurrence is not below count", survivor(occurrence=1)),
            ("not a sha256", survivor(fingerprint="deadbeef")),
            ("reason is empty", survivor(reason=" ")),
        ]
        cases += [(f"{key} is missing", survivor(**{key: None})) for key in gate.ENTRY_FIELDS]
        for message, text in cases:
            with self.subTest(message):
                write(f"{self.fx.lists}/accepted-survivors.toml", text)
                self.expect(2, message)

    def test_missing_list_or_manifest_is_an_error(self):
        for name in sorted(os.listdir(self.fx.lists)):
            with self.subTest(name):
                path = f"{self.fx.lists}/{name}"
                text = read(path)
                os.unlink(path)
                self.expect(2, "cannot read")
                write(path, "{]")
                self.expect(2, "cannot read")
                write(path, text)
        self.expect(0, "pass")

    def test_mutant_in_both_lists_is_an_error(self):
        self.fx.timeouts.append(self.fx.survivors[0])
        self.fx.write_lists()
        self.expect(2, "both as survivor and as timeout")


class TimeoutTest(Case):
    def test_listed_timeout_that_is_a_miss_fails(self):
        self.set(SPINS, "missed")
        report = self.expect(1, "listed timeout is now a survivor")
        self.assertEqual(len(report["crates"]["lob-core"]["unexplained_survivors"]), 1)

    def test_listed_timeout_that_is_caught_is_reported(self):
        self.set(SPINS, "caught")
        report = self.expect(1, "listed timeout is now caught")
        self.assertEqual(report["crates"]["lob-core"]["timeout_transitions"][0]["to"], "caught")
        self.assertEqual(len(report["failures"]), 1)
        self.assertIn("population change (timeout-to-caught) needs a recorded review", report["failures"][0])

    def test_unlisted_timeout_is_planned_and_retried(self):
        self.set(ADD, "timeout")
        self.fx.write_results()
        code, report, plan = self.fx.check(stage="plan")
        self.assertEqual((code, report), (0, None))
        crate, index, shard, name = plan.rstrip("\n").split("\t")
        # The deletion of a struct field passes any --re and comes after it.
        self.assertEqual((crate, index, shard), ("lob-core", "2", "0/2"))
        mutants = [m["name"] for m in self.fx.mutants["lob-core"]]
        self.assertEqual([m for m in mutants if re.search(name, m)], [mutants[2]])

        self.expect(2, "retries/lob-core-2", results=False)
        for outcome, code, text in (
            ("caught", 0, "retried after a timeout, now caught"),
            ("missed", 1, "1 unexplained survivor"),
            ("timeout", 1, "1 unlisted timeout"),
        ):
            self.fx.write_retry(ADD, outcome)
            core = self.expect(code, text, results=False)["crates"]["lob-core"]
            retry = core["retries"][0]
            self.assertEqual((retry["first"], retry["retry"]), ("timeout", outcome))
            before = core["counts_before_retries"]
            expected = {**before, "timeout": before["timeout"] - 1}
            expected[outcome] += 1
            self.assertEqual(core["counts"], expected)

    def test_bad_retry_is_an_error(self):
        self.set(ADD, "timeout")
        self.fx.write_results()
        self.fx.write_retry(ADD, "caught", tool_exit=3)
        self.expect(2, "its results mean 0", results=False)
        self.fx.write_retry(ADD, "unviable")
        self.expect(2, "unviable on retry", results=False)
        other = self.fx.mutants["lob-core"][3]
        self.fx.write_run(f"{self.fx.out}/retries/lob-core-2", [other], {text_of(other): "caught"})
        self.expect(2, "did not run exactly this mutant", results=False)


class PopulationTest(Case):
    def review(self, entry, change, **changes):
        """Replaces the reviewed changes by one."""
        self.fx.population = [{"reason": "Reviewed.", **entry, "change": change, **changes}]
        self.fx.write_lists()

    def edit_baseline(self, edit):
        path = f"{self.fx.lists}/rust-baseline-manifest.json"
        manifest = json.loads(read(path))
        core = manifest["crates"]["lob-core"]
        self.assertEqual(core["mutants"][2]["mutation"], ADD)
        edit(core["mutants"])
        outcomes = [m["outcome"] for m in core["mutants"]]
        core["counts"] = {o: outcomes.count(o) for o in set(outcomes)}
        write_json(path, manifest)

    def unreviewed(self, report):
        return [(e["mutation"], e["change"]) for e in report["unreviewed_population_changes"]]

    def test_executable_mutant_that_is_unviable_needs_review(self):
        self.set(ADD, "unviable")
        report = self.expect(1, "population change (reclassified) needs a recorded review")
        change = report["crates"]["lob-core"]["population"]["reclassified"][0]
        self.assertEqual((change["mutation"], change["from"], change["to"]), (ADD, "caught", "unviable"))
        self.assertEqual(self.unreviewed(report), [(ADD, "reclassified")])
        self.review(report["unreviewed_population_changes"][0], "reclassified")
        self.expect(0, "reclassified, caught to unviable")
        self.set(ADD, "caught")
        self.expect(1, "stale reviewed population change (reclassified), the mutant is now caught")

    def test_every_transition_needs_its_own_review(self):
        entry = self.fx.entry("lob-core", ADD)
        survivors, timeouts = self.fx.survivors, self.fx.timeouts
        for change, (befores, now) in gate.TRANSITIONS.items():
            for before in befores:
                with self.subTest(before=before, now=now):
                    self.edit_baseline(lambda rows, outcome=before: rows[2].update(outcome=outcome))
                    self.set(ADD, now)
                    # A new miss or timeout needs its own entry besides.
                    self.fx.survivors = survivors + [entry] * (now == "missed")
                    self.fx.timeouts = timeouts + [entry] * (now == "timeout")
                    self.fx.population = []
                    self.fx.write_lists()
                    # One more miss puts the small synthetic crate below the minimum score.
                    low = [] if now != "missed" else ["is below 0.92"]

                    def failures(report, low=low):
                        found = [f for f in report["failures"] if not any(text in f for text in low)]
                        self.assertEqual(len(report["failures"]) - len(found), len(low))
                        return found

                    report = self.expect(1, f"population change ({change}) needs a recorded review")
                    self.assertEqual(len(failures(report)), 1)
                    self.assertEqual(self.unreviewed(report), [(ADD, change)])
                    self.fx.population = [
                        {**e, "reason": "Reviewed."} for e in report["unreviewed_population_changes"]
                    ]
                    self.fx.write_lists()
                    self.assertEqual(failures(self.expect(len(low), f"{before} to {now}")), [])

    def test_recorded_transition_does_not_accept_a_miss_or_a_timeout(self):
        entry = self.fx.entry("lob-core", ADD)
        self.set(ADD, "missed")
        self.review(entry, "caught-to-missed")
        self.expect(1, "1 unexplained survivor")
        self.set(ADD, "timeout")
        self.review(entry, "caught-to-timeout")
        self.fx.write_results()
        self.fx.write_retry(ADD, "timeout")
        self.expect(1, "1 unlisted timeout", results=False)

    def test_transition_that_did_not_happen_is_stale(self):
        entry = self.fx.entry("lob-core", ADD)
        # The baseline half is known before the long part of a run.
        self.review(entry, "missed-to-caught")
        stale = "stale reviewed population change (missed-to-caught), the mutant was caught at the baseline"
        self.expect(1, stale)
        self.expect(1, stale, stage="preflight")
        # Another transition than the recorded one is stale, and needs its own review.
        self.edit_baseline(lambda rows: rows[2].update(outcome="timeout"))
        report = self.expect(1, "the mutant was timeout at the baseline")
        self.assertEqual(self.unreviewed(report), [(ADD, "timeout-to-caught")])
        self.edit_baseline(lambda rows: rows[2].update(outcome="missed"))
        self.expect(0, "missed to caught")
        self.set(ADD, "unviable")
        report = self.expect(1, "(missed-to-caught), the mutant is now unviable")
        self.assertEqual(self.unreviewed(report), [(ADD, "reclassified")])

    def test_review_of_a_mutant_that_was_always_unviable_is_stale(self):
        self.review(self.fx.entry("lob-core", UNVIABLE), "reclassified")
        report = self.expect(1, "(reclassified), the mutant was unviable at the baseline")
        self.assertEqual(len(report["failures"]), 1)

    def test_added_mutant_needs_review(self):
        self.edit_baseline(lambda rows: rows.pop(2))
        report = self.expect(1, "population change (added) needs a recorded review")
        self.assertEqual(report["crates"]["lob-core"]["population"]["added"][0]["mutation"], ADD)
        entry = report["unreviewed_population_changes"][0]
        # It is known before the long part of a run.
        self.assertEqual(self.unreviewed(self.expect(1, "(added) needs", stage="preflight")), [(ADD, "added")])
        self.review(entry, "added")
        self.assertEqual(self.unreviewed(self.expect(0, "1 added, 0 removed")), [])
        for change in ("removed", "reclassified"):
            self.review(entry, change)
            self.expect(1, "the mutant is only in the current source")
        self.review(entry, "added", count=2)
        self.expect(1, "count is now 1")
        self.review(entry, "added", fingerprint="0" * 64)
        self.expect(1, f"fingerprint is now {entry['fingerprint']}")

    def test_added_mutant_that_is_unviable_needs_its_own_review(self):
        self.edit_baseline(lambda rows: rows.pop(2))
        self.set(ADD, "unviable")
        entry = self.fx.entry("lob-core", ADD)
        self.review(entry, "added")
        report = self.expect(1, "population change (added-unviable) needs a recorded review")
        self.assertEqual(self.unreviewed(report), [(ADD, "added-unviable")])
        self.review(entry, "added-unviable")
        self.expect(0, "added, unviable")
        self.set(ADD, "caught")
        self.expect(1, "reviewed as unviable but is caught")

    def test_removed_mutant_needs_review(self):
        self.fx.drop("lob-core", lambda m: text_of(m) == ADD)
        report = self.expect(1, "population change (removed) needs a recorded review")
        self.assertEqual(self.unreviewed(report), [(ADD, "removed")])
        entry = report["unreviewed_population_changes"][0]
        self.review(entry, "removed")
        self.expect(0, "0 added, 1 removed")
        # The review holds for this state of the file only.
        path = f"{self.fx.repo}/{entry['file']}"
        write(path, UTIL + "// More.\n")
        self.expect(1, "fingerprint is now")

    def test_many_removed_mutants_fail(self):
        self.fx.drop("lob-core", lambda m: "add" in text_of(m) and text_of(m) != ADD)
        self.assertEqual(len(self.unreviewed(self.expect(1, "(removed) needs"))), 3)

    def test_renamed_mutant_is_both_added_and_removed(self):
        def rename(rows):
            rows[2].update(function="sum", mutation="replace + with - in sum")

        self.edit_baseline(rename)
        for outcome in ("caught", "unviable"):
            self.set(ADD, outcome)
            report = self.expect(1, "1 added, 1 removed")
            added = "added" if outcome == "caught" else "added-unviable"
            self.assertEqual(
                self.unreviewed(report), [(ADD, added), ("replace + with - in sum", "removed")]
            )

    def test_renamed_function_passes_once_reviewed(self):
        def rename(text):
            return re.sub(r"\bbuild\b", "craft", text)

        # The new name is as long as the old one, so all positions stay the same.
        write(f"{self.fx.repo}/crates/lob-core/src/util.rs", rename(UTIL))
        self.fx.mutants["lob-core"] = json.loads(rename(json.dumps(self.fx.mutants["lob-core"])))
        outcomes = self.fx.outcomes["lob-core"]
        self.fx.outcomes["lob-core"] = {rename(text): outcome for text, outcome in outcomes.items()}
        gone = "function produces no mutants and is not listed: crates/lob-core/src/util.rs build"

        report = self.expect(1, gone, stage="preflight")
        suggested = report["unreviewed_population_changes"]
        self.assertEqual([e["change"] for e in suggested], ["added"] * 4 + ["removed"] * 4)
        entries = [{**e, "reason": "Renamed."} for e in suggested]
        # One mutant without a review is enough to miss the function.
        self.fx.population = entries[:-1]
        self.fx.write_lists()
        self.expect(1, gone)
        self.fx.population = entries
        self.fx.write_lists()
        self.fx.write_results()
        self.assertEqual(self.fx.check(stage="preflight")[:2], (0, None))

        # That one of the new mutants does not compile is only known after the run.
        report = self.expect(1, "population change (added-unviable) needs a recorded review")
        self.assertEqual(len(report["failures"]), 1)
        self.assertEqual(self.unreviewed(report), [(rename(UNVIABLE), "added-unviable")])
        for entry in entries:
            if entry["mutation"] == rename(UNVIABLE):
                entry["change"] = "added-unviable"
        self.fx.write_lists()
        self.assertEqual(self.expect(0, "4 added, 4 removed")["failures"], [])

    def test_function_that_is_still_there_is_missed_despite_reviews(self):
        self.fx.drop("lob-core", lambda m: m["function"]["function_name"] == "add")
        report = self.expect(1, "4 removed")
        self.fx.population = [{**e, "reason": "Gone."} for e in report["unreviewed_population_changes"]]
        self.fx.write_lists()
        self.expect(1, "function produces no mutants and is not listed: crates/lob-core/src/util.rs add")

    def test_stale_or_unknown_population_entry(self):
        entry = self.fx.entry("lob-core", ADD)
        self.review(entry, "added")
        self.expect(1, "stale reviewed population change (added), the mutant is in both")
        self.review(entry, "removed", mutation="replace + with ++ in add")
        self.expect(1, "stale reviewed population change (removed), the mutant is gone")
        self.review(entry, "changed")
        self.expect(2, "unknown change 'changed'")

    def test_moved_mutant_keeps_its_baseline(self):
        path = f"{self.fx.lists}/rust-baseline-manifest.json"
        manifest = json.loads(read(path))
        row = manifest["crates"]["lob-core"]["mutants"][2]
        row["current"] = {k: row[k] for k in ("function", "mutation", "occurrence")}
        row.update(function="old", mutation="replace + with - in old")
        write_json(path, manifest)
        report = self.expect(0, "0 added, 0 removed, 0 reclassified; 1 renamed in the manifest")
        renamed = report["crates"]["lob-core"]["population"]["renamed_in_manifest"][0]
        self.assertEqual((renamed["function"], renamed["baseline"]["function"]), ("add", "old"))
        row["current"] = {**row["current"], "mutation": "replace + with * in add"}
        write_json(path, manifest)
        self.expect(2, "duplicate mutants")


    def test_timeout_or_caught_accepts_a_catch_and_a_timeout(self):
        entry = self.fx.entry("lob-core", SPINS)
        self.review(entry, "timeout-or-caught")
        # Caught now: the listed timeout is reported, not failed.
        self.set(SPINS, "caught")
        self.expect(0, "listed timeout is now caught")
        # A timeout again: listed, and the entry is not stale.
        self.set(SPINS, "timeout")
        self.expect(0, "timeouts: 1 listed, 0 unlisted")
        got, _, output = self.fx.check(stage="preflight")
        self.assertEqual(got, 0, output)

    def test_timeout_or_caught_fails_for_a_miss_or_unviable(self):
        entry = self.fx.entry("lob-core", SPINS)
        self.review(entry, "timeout-or-caught")
        stale = "stale reviewed population change (timeout-or-caught), the mutant is now"
        self.set(SPINS, "missed")
        report = self.expect(1, f"{stale} missed")
        self.assertIn("listed timeout is now a survivor, needs review", " ".join(report["failures"]))
        self.set(SPINS, "unviable")
        report = self.expect(1, f"{stale} unviable")
        self.assertEqual(self.unreviewed(report), [(SPINS, "reclassified")])

    def test_timeout_or_caught_needs_a_timeout_at_the_baseline(self):
        self.review(self.fx.entry("lob-core", ADD), "timeout-or-caught")
        stale = "stale reviewed population change (timeout-or-caught), the mutant was caught at the baseline"
        self.expect(1, stale)
        self.expect(1, stale, stage="preflight")
        # Caught at the baseline and missed now: the change still needs its own review.
        self.set(ADD, "missed")
        report = self.expect(1, stale)
        self.assertEqual(self.unreviewed(report), [(ADD, "caught-to-missed")])

    def test_timeout_or_caught_does_not_accept_an_unlisted_timeout(self):
        self.review(self.fx.entry("lob-core", SPINS), "timeout-or-caught")
        self.fx.timeouts = [e for e in self.fx.timeouts if e["crate"] != "lob-core"]
        self.fx.write_lists()
        self.fx.write_results()
        self.fx.write_retry(SPINS, "timeout")
        self.expect(1, "1 unlisted timeout", results=False)

    def test_duplicate_timeout_or_caught_entry_is_rejected(self):
        entry = {**self.fx.entry("lob-core", SPINS), "change": "timeout-or-caught"}
        self.fx.population = [entry, dict(entry)]
        self.fx.write_lists()
        self.expect(2, "duplicate entry")
        self.fx.population = [entry, {**entry, "change": "timeout-to-caught"}]
        self.fx.write_lists()
        self.expect(2, "duplicate entry")


class CompletenessTest(Case):
    source = "crates/lob-core/src"

    def add_module(self, name, text):
        write(f"{self.fx.repo}/{self.source}/{name}", text)
        folder, file = os.path.split(name)
        parent = f"{self.fx.repo}/{self.source}/{folder + '.rs' if folder else 'lib.rs'}"
        write(parent, read(parent) + f"\nmod {file[:-3]};\n")

    def test_new_file_without_mutants_fails(self):
        self.add_module("extra.rs", "pub fn extra() {}\n")
        self.expect(1, f"source file produces no mutants and is not listed: {self.source}/extra.rs")

    def test_omitted_file_fails(self):
        source = UTIL.replace("n -= 1", "n -= n")
        self.fx.mutants["lob-core"] = mutants_of("lob-core", f"{self.source}/other.rs", source)
        self.set(SPINS, "caught")
        self.add_module("other.rs", source)
        self.expect(1, f"source file produces no mutants and is not listed: {self.source}/util.rs")

    def test_removed_nested_module_fails(self):
        nested = "pub fn add(a: u32, b: u32) -> u32 {\n    a + b\n}\n"
        self.add_module("util/nested.rs", nested)
        more = mutants_of("lob-core", f"{self.source}/util/nested.rs", nested)
        self.fx.mutants["lob-core"] += more
        report = self.expect(1, "4 added")
        self.fx.population = [{**e, "reason": "New."} for e in report["unreviewed_population_changes"]]
        self.fx.write_lists()
        self.expect(0, "4 added")
        # The totals per text are the same as in util.rs, so only this file is affected.
        self.fx.drop("lob-core", lambda m: "nested" in m["file"])
        self.expect(1, f"source file produces no mutants and is not listed: {self.source}/util/nested.rs")

    def test_function_without_mutants_fails(self):
        self.fx.drop("lob-core", lambda m: m["function"]["function_name"] == "build")
        self.expect(1, f"function produces no mutants and is not listed: {self.source}/util.rs build")

    def test_new_helper_without_mutants_fails(self):
        path = f"{self.fx.repo}/{self.source}/util.rs"
        write(path, UTIL + "\nfn helper(x: u32) -> u32 {\n    x + 1\n}\n")
        self.expect(1, f"function produces no mutants and is not listed: {self.source}/util.rs helper")
        entry = {"crate": "lob-core", "file": f"{self.source}/util.rs", "function": "helper", "reason": "Skipped."}
        listed = f"{self.fx.lists}/rust-no-mutants.toml"
        write(listed, read(listed) + toml("function", [entry]))
        self.expect(0, "pass")
        write(listed, read(listed) + toml("function", [{**entry, "function": "add"}]))
        self.expect(1, "function listed as producing no mutants now does")
        write(listed, read(listed).replace('"add"', '"gone"'))
        self.expect(1, "no such function")

    def test_removed_function_fails(self):
        source = re.sub(r"pub fn build.*?\n}\n", "", UTIL, flags=re.S)
        write(f"{self.fx.repo}/{self.source}/util.rs", source)
        self.fx.mutants["lob-core"] = mutants_of("lob-core", f"{self.source}/util.rs", source)
        self.expect(1, f"function produces no mutants and is not listed: {self.source}/util.rs build")

    def test_omitted_operator_family_fails(self):
        self.fx.drop("lob-core", lambda m: text_of(m).startswith("replace > with"))
        self.expect(1, f"operator family produces no mutants and is not listed: {self.source}/util.rs BinaryOperator >")

    def test_listed_file_that_produces_mutants_fails(self):
        self.fx.no_mutants[0]["file"] = f"{self.source}/util.rs"
        self.fx.write_lists()
        self.expect(1, "source file listed as producing no mutants now does")

    def test_discovery_errors(self):
        root = f"{self.fx.repo}/{self.source}"
        write(f"{root}/stray.rs", "")
        self.expect(2, "not reachable")
        os.unlink(f"{root}/stray.rs")
        write(f"{root}/lib.rs", "mod util;\nmod gone;\n")
        self.expect(2, "no single file for module gone")
        write(f"{root}/lib.rs", "mod util;\nfn f() { /* }\n")
        self.expect(2, "unterminated comment")

    def test_targets_come_from_cargo_metadata(self):
        whole = self.fx.metadata()

        def expect(code, message, edit):
            data = copy.deepcopy(whole)
            edit(data["packages"][0], data)
            with mock.patch.object(self.fx, "metadata", lambda: data):
                self.expect(code, message)

        def binary(package, _):
            package["targets"].append({"name": "tool", "kind": ["bin"], "src_path": "main.rs"})

        expect(2, "target that the gate does not cover: tool", binary)
        expect(2, "0 library targets instead of one", lambda package, _: package["targets"].pop(0))
        expect(2, "0 packages for crates/lob-core", lambda _, data: data["packages"].pop(0))
        expect(2, "unusable cargo metadata", lambda package, _: package.pop("targets"))
        expect(2, "unusable cargo metadata", lambda _, data: data.pop("packages"))
        outside = f"{self.base}/lib.rs"
        expect(2, "is outside of it", lambda package, _: package["targets"][0].update(src_path=outside))
        gone = f"{self.fx.repo}/{self.source}/gone.rs"
        expect(2, "cannot read", lambda package, _: package["targets"][0].update(src_path=gone))

        # Another name for the root file is fine.
        os.rename(f"{self.fx.repo}/{self.source}/lib.rs", f"{self.fx.repo}/{self.source}/root.rs")
        self.expect(2, "cannot read")
        self.fx.no_mutants[0]["file"] = f"{self.source}/root.rs"
        self.fx.write_lists()
        root = f"{self.fx.repo}/{self.source}/root.rs"
        expect(0, "pass", lambda package, _: package["targets"][0].update(src_path=root))

    def test_scanner(self):
        text = textwrap.dedent(
            r'''
            //! fn a() {}
            /* fn b() { /* } */ fn c() {} */
            const S: &str = "fn d() { \" }"; const R: &[u8] = br#"fn e() { " }"#;
            const C: [char; 3] = ['{', '\'', '\u{7d}'];
            impl<'a, T: Fn(u8) -> u8> fmt::Debug for &'a Wrap<'a, T> where T: Copy {
                #[inline]
                pub(crate) unsafe fn f<'b>(&'b self, x: [u8; 2]) -> impl Iterator<Item = fn(u8)> + '_ {
                    fn inner() { if '{' == 'x' {} }
                }
            }
            impl Wrap<'_> { const fn g() {} #[cfg(test)] fn only() {} #[cfg(test)] const X: u8 = 1; fn h() {} }
            pub trait T { fn declared(&self); fn defaulted(&self) {} }
            mod inline { pub(super) fn i() {} mod file; }
            macro_rules! m { () => { fn j() {} } }
            m! { fn k() {} }
            #[cfg(test)] mod tests { fn l() {} }
            #[tokio::test] async fn n() {}
            extern "C" fn o() {}
            fn r#match() {}
            '''
        )
        write(f"{self.base}/scan/x.rs", text)
        scan = rust_inventory.FileScan(f"{self.base}/scan", "x.rs", False)
        wrap = "<impl fmt::Debug for &'a Wrap<'a, T>>::f"
        self.assertEqual(
            [f.name for f in scan.functions if not f.test],
            [wrap, f"{wrap}::inner", "Wrap<'_>::g", "Wrap<'_>::h", "T::defaulted", "inline::i", "o", "r#match"],
        )
        self.assertEqual([f.name for f in scan.functions if f.test], ["Wrap<'_>::only", "tests::l", "n"])
        self.assertEqual(scan.modules, [(("inline",), "file", None, False)])


class OutputTest(Case):
    def test_out_inside_the_worktree_is_refused(self):
        self.fx.write_results()
        link = f"{self.base}/link"
        os.symlink(self.fx.repo, link)
        for out in (self.fx.repo, f"{self.fx.repo}/new", f"{link}/new", f"{self.base}/x/../repo/new"):
            with self.subTest(out):
                code, _, output = self.fx.check(out=out, mode="replay")
                self.assertEqual(code, 2)
                self.assertIn("outside the worktree", output)
                self.assertFalse(os.path.exists(f"{self.fx.repo}/new"))

    def test_error_replaces_an_old_passing_report(self):
        self.expect(0, "pass")
        write(f"{self.fx.lists}/accepted-survivors.toml", "[")
        self.expect(2, "cannot read list", results=False)

    def test_preflight_leaves_no_passing_report(self):
        self.fx.write_results()
        self.assertEqual(self.fx.check(stage="preflight")[:2], (0, None))
        self.fx.survivors[0]["count"] = 2
        self.fx.write_lists()
        self.expect(1, "count is now 1", results=False, stage="preflight")


class ShellTest(Case):
    """The shell script, in the synthetic worktree with stand-ins for the tools."""

    def setUp(self):
        super().setUp()
        self.stub = f"{self.base}/stub"
        # By its full path: python3 may be replaced as well.
        self.shebang = f"#!{os.path.realpath(sys.executable)}\n"
        write(f"{self.stub}/cargo", self.shebang + STUB_CARGO)
        cleared = (
            "RUSTC RUSTC_WRAPPER RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_DIR CARGO_BUILD_TARGET "
            "PROPTEST_CASES CARGO_MUTANTS_JOBS RUSTUP_TOOLCHAIN"
        ).split()
        write_json(
            f"{self.stub}/expect.json",
            {"cleared": cleared, "tmpdir": f"{self.fx.out}/scratch", "resolver": "fallback"},
        )
        write_json(f"{self.stub}/metadata.json", self.fx.metadata())
        write(f"{self.stub}/rustc", "#!/bin/sh\necho 'rustc 1.85.1 (4eb161250 2025-03-15)'\n")
        write(f"{self.stub}/version", "27.1.0")
        for tool in ("cargo", "rustc"):
            os.chmod(f"{self.stub}/{tool}", stat.S_IRWXU)
        for crate, mutants in self.fx.mutants.items():
            write_json(f"{self.stub}/{crate}.json", mutants)
        script = read(f"{SCRIPTS}/gate_mutants.sh")
        self.assertEqual(script.count("export PATH=/usr/bin:/bin\n"), 1)
        script = script.replace("export PATH=/usr/bin:/bin\n", f"export PATH={self.stub}:/usr/bin:/bin\n")
        self.script = f"{self.fx.repo}/scripts/gate_mutants.sh"
        write(self.script, script)
        for name in ("gate_mutants_rust.py", "rust_inventory.py"):
            shutil.copy(f"{SCRIPTS}/{name}", f"{self.fx.repo}/scripts/{name}")
        self.report = f"{self.fx.out}/{gate.REPORT}"

    def plan(self, **more):
        write_json(f"{self.stub}/plan.json", {"outcomes": self.fx.outcomes, "retry": {}, **more})

    def gate(self, *args, code, env=None):
        self.expect_out(args)
        done = subprocess.run(
            ["bash", self.script, *args],
            env={**os.environ, **(env or {})},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        return done.stdout + done.stderr

    def expect_out(self, args):
        """Bakes the scratch path of this invocation's --out directory into the stub's expectations."""
        positions = [i for i, a in enumerate(args) if a == "--out"]
        if positions and positions[-1] + 1 < len(args):
            out = args[positions[-1] + 1]
            if out:
                path = f"{self.stub}/expect.json"
                expect = json.loads(read(path))
                expect["tmpdir"] = os.path.realpath(out) + "/scratch"
                write_json(path, expect)

    def live(self, code, *args, **more):
        if "--stamp-id" not in args and "--from-results" not in args:
            args = (*args, "--stamp-id", STAMP_ID)
        return self.gate("--rust", "--out", self.fx.out, *args, code=code, **more)

    def calls(self):
        return [json.loads(line) for line in read(f"{self.stub}/calls").splitlines()]

    def runs(self):
        return [c for c in self.calls() if "-o" in c["args"]]

    def assert_stopped(self, pids):
        for pid in pids:
            if os.path.exists(f"/proc/{pid}"):
                state = read(f"/proc/{pid}/stat").rpartition(")")[2].split()[0]
                self.assertEqual(state, "Z", "a worker is still running")

    def test_live_run_needs_a_stamp_id(self):
        self.plan()
        self.assertIn("needs --stamp-id", self.gate("--rust", "--out", self.fx.out, code=2))
        for bad in ("stamp-7", "A" * 64, "a" * 63):
            with self.subTest(bad):
                self.assertIn("--stamp-id must be the 64-hex", self.live(2, "--stamp-id", bad))
        self.assertFalse(os.path.exists(self.fx.out))
        args = ["check", "--mode", "live", "--repo", self.fx.repo, "--results", self.fx.out]
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(gate.main([*args, "--out", self.fx.out, "--tree-lists", f"{self.fx.out}/tree"]), 2)
        self.assertIn("needs --stamp-id", errors.getvalue())

    def test_out_under_temporary_directories_is_refused(self):
        self.plan()
        for folder in ("/tmp", "/var/tmp", "/dev/shm"):
            with self.subTest(folder):
                out = f"{folder}/gate-test-refused-{os.getpid()}"
                self.assertIn("must not be under", self.live(2, "--out", out))
                self.assertIn("must not be under", self.live(2, "--out", f"{folder}/sub/../{out.rsplit('/', 1)[1]}"))
                self.assertFalse(os.path.exists(out))

    def test_bad_arguments_exit_2(self):
        out = self.fx.out
        for args, message in (
            (["--rust", "--out"], "--out needs a value"),
            (["--rust", "--out", ""], "--out needs a value"),
            (["--rust", "--out", "--stamp-id", "x"], "--out needs a value"),
            (["--rust", "--out", out, "--stamp-id"], "--stamp-id needs a value"),
            (["--rust", "--out", out, "--from-results"], "--from-results needs a value"),
            (["--rust", "--out", out, "--from-results", ""], "--from-results needs a value"),
            (["--rust"], "--out DIR is required"),
            (["--out", out], "Python half is not implemented"),
            (["--python", "--out", out], "Python half is not implemented"),
            (["--rust", "--python", "--out", out], "Python half is not implemented"),
            (["--rust", "--out", out, "--expected-core-sha256", "00"], "belongs to the Python half"),
            (["--rust", "--out", out, "--staging-manifest", "m"], "belongs to the Python half"),
            (["--rust", "--out", out, "--from-results", self.base, "--stamp-id", STAMP_ID], "cannot carry"),
            (["--rust", "--out", out, "--from-results", f"{out}/gone"], "no such directory"),
            (["--rust", "--out", out, "--quick"], "unknown argument"),
        ):
            with self.subTest(args):
                self.assertIn(message, self.gate(*args, code=2))
        self.assertFalse(os.path.exists(f"{self.stub}/calls"))

    def test_out_inside_the_worktree_is_refused(self):
        link = f"{self.base}/link"
        os.symlink(self.fx.repo, link)
        for out in (f"{self.fx.repo}/new", f"{link}/new", self.fx.repo):
            output = self.gate("--rust", "--out", out, code=2)
            self.assertIn("outside the worktree", output)
        self.assertFalse(os.path.exists(f"{self.fx.repo}/new"))

    def test_live_run_passes_with_pinned_settings(self):
        self.plan()
        cleared = json.loads(read(f"{self.stub}/expect.json"))["cleared"]
        output = self.live(0, "--stamp-id", STAMP_ID, env=dict.fromkeys(cleared, "bad"))
        self.assertIn("stamp id: " + STAMP_ID, output)
        report = json.loads(read(self.report))
        self.assertEqual((report["status"], report["mode"], report["stamp_id"]), ("pass", "live", STAMP_ID))
        runs = self.runs()
        self.assertEqual(
            [r["args"] for r in runs],
            [
                ["mutants", "--no-config", "--jobs", "3", "--timeout", "120", "-o", f"{self.fx.out}/{c}", "-p", c]
                for c in ("lob-core", "lob-feed")
            ],
        )
        # The stub checks the environment of every call itself and exits 97 on a mismatch,
        # so a passing exit code and the recorded arguments are the assertion.

        # The messages of the listing are kept, but not in the data.
        self.assertIn("something harmless", read(f"{self.fx.out}/tree/lob-core.tree.log"))

        # The same directory cannot be used again, and its report does not outlive the attempt.
        self.assertIn("not an empty directory", self.live(2))
        self.assertFalse(os.path.exists(self.report))
        self.assertEqual(len(self.runs()), 2)

        # Nor can its results be checked as a live run without the script.
        args = ["check", "--mode", "live", "--repo", self.fx.repo, "--results", self.fx.out]
        args += ["--out", self.fx.out, "--tree-lists", f"{self.fx.out}/tree", "--stamp-id", STAMP_ID]
        checker = f"{self.fx.repo}/scripts/gate_mutants_rust.py"
        done = subprocess.run([sys.executable, checker, *args], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("live mode is only for a run of", done.stderr)

    def expected_stub_calls(self):
        """The exact argument lists the gate passes to cargo, in order, built from the fixture."""
        out = os.path.realpath(self.fx.out)
        expected = [
            ["mutants", "--version"],
            ["metadata", "--no-deps", "--offline", "--format-version", "1"],
        ]
        for crate in ("lob-core", "lob-feed"):
            expected.append(["mutants", "--no-config", "-p", crate, "--list", "--json"])
        for crate in ("lob-core", "lob-feed"):
            expected.append(
                ["mutants", "--no-config", "--jobs", "3", "--timeout", "120", "-o", f"{out}/{crate}", "-p", crate]
            )
        return expected

    def check_calls_arguments_only(self, lines, sentinels):
        """Every calls line has only the key args and equals one expected argument list exactly."""
        expected = self.expected_stub_calls()
        self.assertTrue(lines, "no calls were logged")
        for number, line in enumerate(lines, 1):
            entry = json.loads(line)
            self.assertTrue(sorted(entry) == ["args"], f"calls line {number} has keys other than args")
            self.assertTrue(all(isinstance(a, str) for a in entry["args"]), f"calls line {number} has a non-string argument")
            # Exact match: same elements, same order, no extras. Any logged environment value,
            # of any length, or any added argument makes the list differ from every expected one.
            self.assertTrue(
                entry["args"] in expected,
                f"calls line {number} is not one of the expected argument lists",
            )
            for value in sentinels.values():
                forms = {value, json.dumps(value)[1:-1]}
                self.assertTrue(
                    not any(form in text for form in forms for text in [line, *entry["args"]]),
                    f"calls line {number} contains a sentinel value",
                )
        logged = [json.loads(line)["args"] for line in lines]
        self.assertTrue(logged == expected, "the logged calls are not exactly the expected calls, in order")

    def run_leak_gate(self, sentinels):
        # Called directly, not through live(), whose assertion message would include the output.
        self.expect_out(["--out", self.fx.out])
        done = subprocess.run(
            ["bash", self.script, "--rust", "--out", self.fx.out, "--stamp-id", STAMP_ID],
            env={**os.environ, **sentinels},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertTrue(done.returncode == 0, f"the gate exited {done.returncode}, expected 0")
        return done

    LEAK_SENTINELS = {"H3_STUB_SENTINEL_INHERITED": "sentinel-inherited-7f3a9c", "H3_STUB_SENTINEL_SECOND": "sentinel-second-2b8e1d"}

    def test_stub_logs_arguments_only(self):
        self.plan()
        # Unique values that the stand-in receives: one inherited, one set by the script's caller.
        sentinels = dict(self.LEAK_SENTINELS)
        done = self.run_leak_gate(sentinels)
        lines = read(f"{self.stub}/calls").splitlines()
        self.check_calls_arguments_only(lines, sentinels)
        printed = done.stdout + done.stderr
        self.assertTrue(not any(value in printed for value in sentinels.values()), "an environment value is printed")

    def rewrite_stub_log(self, expression):
        """Makes the stand-in log something other than its arguments, to prove the check fails."""
        path = f"{self.stub}/cargo"
        source = read(path)
        old = 'f.write(json.dumps({"args": args}) + "' + chr(92) + 'n")'
        self.assertEqual(source.count(old), 1)
        logged = 'f.write(json.dumps({"args": ' + expression + '}) + "' + chr(92) + 'n")'
        write(path, source.replace(old, logged))

    def assert_leak_check_fails(self, sentinels):
        lines = read(f"{self.stub}/calls").splitlines()
        with self.assertRaises(AssertionError):
            self.check_calls_arguments_only(lines, sentinels)

    def test_leak_check_rejects_an_extra_argument(self):
        self.plan()
        self.rewrite_stub_log('[*args, "--extra"]')
        self.run_leak_gate(dict(self.LEAK_SENTINELS))
        self.assert_leak_check_fails(dict(self.LEAK_SENTINELS))

    def test_leak_check_rejects_a_short_environment_value(self):
        self.plan()
        # Six characters: shorter than the old 8-character substring threshold.
        self.rewrite_stub_log('[*args, os.environ["H3_STUB_SHORT_VALUE"]]')
        sentinels = {**self.LEAK_SENTINELS, "H3_STUB_SHORT_VALUE": "q7z9x1"}
        self.run_leak_gate(sentinels)
        self.assert_leak_check_fails(sentinels)

    def test_leak_check_rejects_the_scratch_tmpdir(self):
        self.plan()
        # The scratch path is generated by the gate; the version query runs before TMPDIR is set,
        # so the stand-in logs the baked-in scratch path on every call.
        self.rewrite_stub_log('[*args, json.load(open(STUB + "/expect.json"))["tmpdir"]]')
        self.run_leak_gate(dict(self.LEAK_SENTINELS))
        self.assert_leak_check_fails(dict(self.LEAK_SENTINELS))

    def test_leak_check_rejects_an_environment_value_inside_an_argument(self):
        self.plan()
        self.rewrite_stub_log('[*args[:-1], args[-1] + "=" + os.environ["H3_STUB_SHORT_VALUE"]] if args else args')
        sentinels = {**self.LEAK_SENTINELS, "H3_STUB_SHORT_VALUE": "q7z9x1"}
        self.run_leak_gate(sentinels)
        self.assert_leak_check_fails(sentinels)

    def good_environment(self):
        cleared = json.loads(read(f"{self.stub}/expect.json"))["cleared"]
        env = {k: v for k, v in os.environ.items() if k not in cleared}
        env["TMPDIR"] = f"{self.fx.out}/scratch"
        env["CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS"] = "fallback"
        return env

    def stub_check(self, args, env):
        return subprocess.run([f"{self.stub}/cargo", *args], env=env, capture_output=True, text=True, check=False)

    def test_stub_accepts_the_expected_environment(self):
        done = self.stub_check(["metadata"], self.good_environment())
        self.assertEqual(done.returncode, 0)
        self.assertTrue(done.stderr == "", "the stub wrote to stderr")

    def test_stub_refuses_a_bad_environment_by_check_name(self):
        cleared = json.loads(read(f"{self.stub}/expect.json"))["cleared"]
        cases = [(name, {name: "bad"}, [name]) for name in cleared]
        cases += [
            ("TMPDIR", {"TMPDIR": f"{self.base}/tmp"}, ["TMPDIR"]),
            ("TMPDIR missing", {"TMPDIR": None}, ["TMPDIR"]),
            ("other scratch", {"TMPDIR": f"{self.base}/elsewhere/scratch"}, ["TMPDIR"]),
            ("resolver", {"CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS": "1"}, ["CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS"]),
        ]
        os.makedirs(f"{self.base}/elsewhere/scratch")
        for label, changes, names in cases:
            with self.subTest(label):
                env = self.good_environment()
                for k, v in changes.items():
                    if v is None:
                        env.pop(k, None)
                    else:
                        env[k] = v
                done = self.stub_check(["metadata"], env)
                self.assertEqual(done.returncode, 97)
                self.assertTrue(done.stdout == "", "the stub wrote to stdout")
                expected = "stub cargo: environment check failed: " + ", ".join(names) + "\n"
                self.assertTrue(done.stderr == expected, "the stub did not name exactly the failed checks")

    def test_stub_version_query_checks_all_but_tmpdir(self):
        good = self.good_environment()
        good["TMPDIR"] = f"{self.base}/tmp"
        self.assertEqual(self.stub_check(["mutants", "--version"], good).returncode, 0)
        bad = dict(good, CARGO_TARGET_DIR=f"{self.base}/target")
        done = self.stub_check(["mutants", "--version"], bad)
        self.assertEqual(done.returncode, 97)
        self.assertTrue(done.stderr == "stub cargo: environment check failed: CARGO_TARGET_DIR\n", "unexpected check names")

    def test_inherited_target_and_temporary_directories_are_not_used(self):
        self.set(ADD, "timeout")
        self.plan(retry={ADD: "caught"})
        inherited = {"CARGO_TARGET_DIR": f"{self.base}/target", "TMPDIR": f"{self.base}/tmp"}
        for folder in inherited.values():
            os.makedirs(folder)
        self.live(0, env=inherited)
        calls = [c for c in self.calls() if c["args"] != ["mutants", "--version"]]
        self.assertEqual(len(calls), 1 + 2 + 2 + 1)  # metadata, listings, runs, retry
        # The stub checks that CARGO_TARGET_DIR is absent and TMPDIR is the scratch path.
        self.assertEqual([os.listdir(folder) for folder in inherited.values()], [[], []])
        # Each run of the stand-in leaves a temporary file.
        self.assertEqual(len(os.listdir(f"{self.fx.out}/scratch")), 3)

    def test_only_a_fresh_directory_is_accepted(self):
        self.plan()
        self.fx.write_results()
        replay = ["--rust", "--out", f"{self.base}/used", "--from-results", self.fx.out]
        for name in ("lob-feed", "scratch", "tree", "note"):
            with self.subTest(name):
                shutil.rmtree(f"{self.base}/used", ignore_errors=True)
                os.makedirs(f"{self.base}/used/{name}")
                self.assertIn("not an empty directory", self.gate(*replay[:3], "--stamp-id", STAMP_ID, code=2))
                self.assertIn("not an empty directory", self.gate(*replay, code=2))
                self.assertEqual(os.listdir(f"{self.base}/used"), [name])
        self.assertFalse(os.path.exists(f"{self.stub}/calls"))

    def test_early_errors_leave_no_old_report(self):
        out = ["--rust", "--out", self.fx.out]
        for args in (
            [*out, "--quick"],
            ["--quick", *out],
            [*out, "--stamp-id"],
            [*out, "--stamp-id", ""],
            ["--stamp-id", *out],
            out[1:],
            [*out, "--python"],
            [*out, "--staging-manifest", "m"],
            [*out, "--from-results", f"{self.base}/gone"],
            out,
        ):
            with self.subTest(args):
                write(self.report, '{"status": "pass"}')
                self.gate(*args, code=2)
                self.assertFalse(os.path.exists(self.report))
        # The report counted as content above; now that it is gone, the setup goes on.
        write(self.script, read(self.script).replace("for tool in setsid", "for tool in gone setsid"))
        self.assertIn("gone is missing", self.live(2))

    def test_nothing_in_the_worktree_is_deleted(self):
        for folder in ("", "/sub"):
            report = f"{self.fx.repo}{folder}/{gate.REPORT}"
            write(report, "kept")
            self.gate("--rust", "--out", os.path.dirname(report), "--quick", code=2)
            self.assertEqual(read(report), "kept")

    def test_broken_checker_is_not_a_verdict(self):
        self.plan()
        self.fx.write_results()
        results = ["--rust", "--from-results", self.fx.out, "--out"]
        checker = f"{self.fx.repo}/scripts/gate_mutants_rust.py"
        whole = read(checker)
        broken = ("import gone\n", "def broken(:\n", "raise SystemExit(1)\n", "raise SystemExit(0)\n")
        for number, text in enumerate(broken):
            with self.subTest(text):
                write(checker, text + whole.replace("#!", "# ", 1))
                out = f"{self.base}/broken-{number}"
                self.assertIn("the checker", self.gate(*results, out, code=2))
                self.assertFalse(os.path.exists(f"{out}/{gate.REPORT}"))

    def test_processes_left_by_the_tool_are_killed(self):
        self.plan(leave=True)
        self.assertIn("killing processes that were left running", self.live(0))
        self.assertIn("sleep 600", read(f"{self.fx.out}/leftovers.log"))
        pids = [f[4:] for f in os.listdir(self.stub) if f.startswith("pid-")]
        self.assertEqual(len(pids), 2)
        self.assert_stopped(pids)

    def test_cleanup_gives_up_on_processes_that_stay(self):
        # pgrep always finds something: the script must still end.
        write(f"{self.stub}/pgrep", "#!/bin/sh\nexit 0\n")
        os.chmod(f"{self.stub}/pgrep", stat.S_IRWXU)
        self.plan()
        output = self.live(2)
        self.assertIn("could not be stopped", output)
        self.assertFalse(os.path.exists(self.report))

    def test_unlisted_timeouts_are_retried_alone(self):
        self.set(ADD, "timeout")
        for outcome, code in (("caught", 0), ("timeout", 1), ("missed", 1)):
            with self.subTest(outcome):
                shutil.rmtree(self.fx.out, ignore_errors=True)
                self.plan(retry={ADD: outcome})
                self.live(code)
                retry = self.runs()[-1]["args"]
                self.assertEqual(retry[2:4], ["--jobs", "1"])
                self.assertIn("--re", retry)
                core = json.loads(read(self.report))["crates"]["lob-core"]
                self.assertEqual([(r["first"], r["retry"]) for r in core["retries"]], [("timeout", outcome)])

    def test_failed_runs_leave_no_passing_report(self):
        for plan, code, message in (
            ({"baseline": "Failure"}, 2, "baseline failed"),
            ({"exit": 1}, 2, "failed with status 1"),
            ({"exit": 0}, 2, "its results mean 3"),
        ):
            with self.subTest(plan):
                shutil.rmtree(self.fx.out, ignore_errors=True)
                self.plan(**plan)
                self.assertIn(message, self.live(code))
                if os.path.exists(self.report):
                    self.assertEqual(json.loads(read(self.report))["status"], "error")

    def test_stale_lists_stop_before_the_long_part(self):
        self.plan()
        self.fx.survivors[0]["count"] = 2
        self.fx.write_lists()
        self.live(1)
        self.assertEqual(self.runs(), [])
        self.assertEqual(json.loads(read(self.report))["status"], "fail")

    def test_wrong_or_missing_tools_exit_2(self):
        write(f"{self.stub}/version", "27.2.0")
        self.assertIn("27.1.0 required", self.live(2))
        write(f"{self.stub}/rustc", "#!/bin/sh\necho 'rustc 1.90.0'\n")
        self.assertIn("1.85.1 required", self.live(2))
        write(f"{self.stub}/rustc", "#!/bin/sh\nexit 1\n")
        self.live(2)

    def test_unusable_out_exits_2(self):
        write(f"{self.base}/file", "")
        self.gate("--rust", "--out", f"{self.base}/file/out", code=2)
        limited = f"ulimit -v 4000000; exec bash {self.script} --rust --out {self.fx.out}"
        done = subprocess.run(["bash", "-c", limited], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 2, done.stderr)

    def interrupt(self, phase, workers=1):
        """Sends each signal while the stand-ins hang in the phase."""
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(number.name):
                shutil.rmtree(self.fx.out, ignore_errors=True)
                for name in os.listdir(self.stub):
                    if name.startswith("pid-"):
                        os.unlink(f"{self.stub}/{name}")
                self.interrupt_once(number, phase, workers)

    def interrupt_once(self, number, phase, workers):
        self.expect_out(["--out", self.fx.out])
        process = subprocess.Popen(
            ["bash", self.script, "--rust", "--out", self.fx.out, "--stamp-id", STAMP_ID],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # Whoever runs the tests may ignore SIGINT, and a shell cannot undo that.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.terminate)
        deadline = time.monotonic() + 60
        while len(pids := [f[4:] for f in os.listdir(self.stub) if f.startswith("pid-")]) < workers:
            self.assertLess(time.monotonic(), deadline, "the stand-in did not start")
            self.assertIsNone(process.poll())
            time.sleep(0.05)
        self.assertEqual(self.phase(), phase)
        process.send_signal(number)
        output, _ = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 2, output)
        self.assertIn(f"interrupted by {number.name}", output)
        self.assertEqual([f for f in os.listdir(self.fx.out) if gate.REPORT in f], [])
        self.assert_stopped(pids)

    def phase(self):
        """How far the run got, from the files it left."""
        names = os.listdir(self.fx.out)
        if gate.REPORT in names:
            return "report published"
        if any(gate.REPORT in name for name in names):
            return "report written"
        last = "lob-feed" if "lob-feed" in names else "lob-core"
        ran = os.path.exists(f"{self.fx.out}/{last}/mutants.out/outcomes.json")
        return f"{last} {'mutants' if ran else 'baseline'}"

    def test_interrupted_baseline(self):
        self.plan(hang=["lob-core", "baseline"])
        self.interrupt("lob-core baseline", workers=2)

    def test_interrupted_mutants(self):
        self.plan(hang=["lob-feed", "mutants"])
        self.interrupt("lob-feed mutants", workers=2)

    def slow_report(self, after):
        self.plan()
        write(f"{self.stub}/python3", self.shebang + STUB_PYTHON.replace("AFTER", str(after)))
        os.chmod(f"{self.stub}/python3", stat.S_IRWXU)

    def test_interrupted_report(self):
        self.slow_report(after=False)
        self.interrupt("report written")

    def test_interrupted_after_the_report(self):
        self.slow_report(after=True)
        self.interrupt("report published")

    def test_replay(self):
        self.fx.write_results()
        out = f"{self.base}/replay"
        self.gate("--rust", "--out", out, "--from-results", self.fx.out, code=0)
        report = json.loads(read(f"{out}/{gate.REPORT}"))
        self.assertEqual((report["mode"], report["status"], report["stamp_id"]), ("replay", "replay-pass", None))
        self.assertEqual(self.runs(), [])


class CommittedListsTest(unittest.TestCase):
    """The lists of this repository, and a sample of the real results behind them."""

    def test_lists_are_valid(self):
        # Not how many entries there are: reviewed ones may come and go.
        baseline = gate.load_manifest(REPO)
        population = gate.load_population(REPO)
        survivors = gate.load_entries(REPO, "accepted-survivors.toml", "survivor")
        timeouts = gate.load_entries(REPO, "accepted-timeouts.toml", "timeout")
        self.assertFalse(survivors.keys() & timeouts.keys())
        gate.load_no_mutants(REPO)
        known = {(crate, m.current): m.outcome for crate, mutants in baseline.items() for m in mutants}
        for key, entry in population.items():
            change = entry["change"]
            self.assertEqual(key in known, gate.CHANGES[change] != "only in the current source", key)
            if change in gate.TRANSITIONS:
                self.assertIn(known[key], gate.TRANSITIONS[change][0], key)
        for key in (*survivors, *timeouts):
            self.assertTrue(key in known or population[key]["change"] == "added", key)

    def test_sample_of_the_baseline_results(self):
        rows = {m.identity: (m.genre, m.outcome) for m in gate.load_manifest(REPO)["lob-feed"]}
        results, tool_exit = gate.load_results(f"{SAMPLE}/lob-feed", "lob-feed", f"{SAMPLE}/lob-feed.exit")
        self.assertEqual(tool_exit, 3)
        self.assertEqual({outcome for _, outcome in results}, set(gate.LABEL.values()))
        for m, outcome in results:
            self.assertEqual(rows[m.identity], (m.genre, outcome), m.name)
        files = {m.file for m, _ in results}
        self.assertEqual(len(results), sum(identity[0] in files for identity in rows))

    def test_truncated_sample_is_an_error(self):
        with tempfile.TemporaryDirectory(prefix="gate-test-", dir=TEST_TMP) as base:
            shutil.copytree(f"{SAMPLE}/lob-feed", f"{base}/lob-feed")
            path = f"{base}/lob-feed/mutants.out/outcomes.json"
            whole = json.loads(read(path))
            caught = [o for o in whole["outcomes"] if o["summary"] == "CaughtMutant"]
            short = {**whole, "outcomes": [o for o in whole["outcomes"] if o not in caught]}
            short.update(caught=0, total_mutants=whole["total_mutants"] - len(caught))
            for data in (short, {**whole, "end_time": None}):
                write_json(path, data)
                with self.assertRaisesRegex(gate.ReportError, "partial report"):
                    gate.load_results(f"{base}/lob-feed", "lob-feed", None)


if __name__ == "__main__":
    unittest.main()
