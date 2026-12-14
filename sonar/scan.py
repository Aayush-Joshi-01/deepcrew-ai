"""
Run tests and linters, send the results to the local SonarQube, record the totals.

    python sonar/scan.py            # reports + scan + summary
    python sonar/scan.py --summary  # just print the current server numbers

The token comes from ``SONAR_TOKEN`` or ``sonar/.env``. See sonar/README.md.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess  # nosec B404 - runs fixed developer tools, never user input
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "sonar" / "reports"
HOST = "http://127.0.0.1:9000"
PROJECT = "deepcrew-ai"
METRICS = (
    "bugs,vulnerabilities,code_smells,security_hotspots,coverage,"
    "duplicated_lines_density,cognitive_complexity,ncloc"
)


def _token() -> str:
    token = os.environ.get("SONAR_TOKEN", "")
    env_file = ROOT / "sonar" / ".env"
    if not token and env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "SONAR_TOKEN":
                token = value.strip().strip("\"'")
    if not token:
        sys.exit("No SONAR_TOKEN. Create one in SonarQube and put it in sonar/.env")
    return token


def _run(*args: str, stdout: Path | None = None) -> int:
    print("$", " ".join(args), flush=True)
    if stdout is None:
        return subprocess.call(args, cwd=ROOT)  # nosec B603
    with stdout.open("w", encoding="utf-8") as handle:
        return subprocess.call(args, cwd=ROOT, stdout=handle)  # nosec B603


def _write_reports() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    out = REPORTS.relative_to(ROOT).as_posix()
    failed = _run(
        py,
        "-m",
        "pytest",
        "-q",
        "--cov=deepcrew",
        f"--cov-report=xml:{out}/coverage.xml",
        f"--junitxml={out}/pytest.xml",
    )
    if failed:
        sys.exit("Tests failed; not scanning.")
    ruff = [py, "-m", "ruff", "check", "src", "tests", "--output-format=json", "--exit-zero"]
    _run(*ruff, f"--output-file={out}/ruff.json")
    _run(
        py,
        "-m",
        "bandit",
        "-q",
        "-r",
        "src",
        "-f",
        "json",
        "-o",
        f"{out}/bandit.json",
        "--exit-zero",
    )
    _run(
        py,
        "-m",
        "pylint",
        "src/deepcrew",
        "--output-format=parseable",
        "--exit-zero",
        stdout=REPORTS / "pylint.txt",
    )


def _get(path: str, token: str) -> dict[str, Any]:
    auth = base64.b64encode(f"{token}:".encode()).decode()
    request = urllib.request.Request(HOST + path, headers={"Authorization": f"Basic {auth}"})
    with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310 - fixed http URL
        return dict(json.load(response))


def _summary(token: str) -> dict[str, Any]:
    measures = _get(f"/api/measures/component?component={PROJECT}&metricKeys={METRICS}", token)
    gate = _get(f"/api/qualitygates/project_status?projectKey={PROJECT}", token)
    values = {m["metric"]: m.get("value") for m in measures["component"]["measures"]}
    return {"quality_gate": gate["projectStatus"]["status"], **values}


def _record(summary: dict[str, Any]) -> None:
    commit = subprocess.run(  # nosec B603 B607
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    entry = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "commit": commit, **summary}
    with (REPORTS / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="only print the server's numbers")
    args = parser.parse_args()
    token = _token()

    if not args.summary:
        _write_reports()
        os.environ["SONAR_TOKEN"] = token
        compose = ["docker", "compose", "-f", "sonar/docker-compose.yml", "--profile", "scan"]
        # qualitygate.wait makes the scanner return only once the server has
        # processed the report, so the numbers below are this scan's.
        if _run(*compose, "run", "--rm", "scanner", "-Dsonar.qualitygate.wait=true"):
            print("Scanner reported a failure or a failed quality gate.", file=sys.stderr)

    summary = _summary(token)
    if not args.summary:
        _record(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
