# Code quality: local SonarQube

## One-time setup

1. `docker compose -f sonar/docker-compose.yml up -d sonarqube`
2. Open <http://localhost:9000>, sign in (first login is `admin` / `admin`) and set a new password.
3. **My Account → Security → Generate Tokens**, type **User Token**.
4. Save it in `sonar/.env` (git-ignored) as one line: `SONAR_TOKEN=<token>`
5. `pip install -e .[dev,otel,fastapi,log]`

## Scan

```
python sonar/scan.py
```

Runs the tests with coverage, then Ruff, Bandit and Pylint (the engines Codacy uses for Python),
sends everything to SonarQube, and appends the totals to `sonar/reports/history.jsonl`.
Dashboard: <http://localhost:9000/dashboard?id=deepcrew-ai>

`python sonar/scan.py --summary` prints the current numbers without scanning.

The server uses SonarQube's embedded database, which is fine for local tracking but does not
survive a major-version upgrade. `docker compose -f sonar/docker-compose.yml down` keeps the data;
adding `-v` deletes it.

## Rules when writing code

- Black formats; Ruff and Pylint (`pylint src/deepcrew`) stay clean. A disable comment names
  one rule, sits next to the code it excuses and says why.
- Cognitive complexity of 15 or less per function; split longer ones.
- At most 7 parameters before reaching for a config dataclass (keyword-only options excepted).
- No bare or silently swallowed exceptions; raise `DeepCrewError` subclasses.
- Always re-raise `asyncio.CancelledError`; keep a reference to every created task.
- Name repeated string literals; no unused arguments or variables.
- Parameterised SQL only; no `shell=True`; no secrets in code, logs or events.
- Every new module has tests.
