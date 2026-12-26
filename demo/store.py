"""The system's database (SQLite, data/he_thong/he_thong.db, not in git): eight tables, as designed in the thesis
(Section 3.7.3). No Streamlit here, so tests can import it.

  model -< threshold_set -< run >- flight -< tile
                            run -< decision >- tile
                                   decision -< check_log >- user

A run is one flight processed with one pair of thresholds, so every decision leads back to its model and to the tau,
alpha, beta and thresholds behind it. The cross-fitted thresholds of the report are two pairs, one per location part:
such a flight is processed in two runs. The runs started by one press of the button share the flight and the start time;
together they are a job here, given as the pair (flight id, start time).

The system's decision is never changed. What a person decides is added to check_log (who, which cell, when), and the
decision in force is the last entry of the log, else the system's. The log is only ever added to.
"""
import json
import os
import sqlite3
import zipfile
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import core as C

FOLDER = Path(os.environ.get('WEEDS_SYSTEM_DIR', C.ROOT_DIR / 'data/he_thong'))  # the database and uploaded images
DATASET = 'WeedsGalore'  # tile.bands_file is 'WeedsGalore:<tile>' for a tile that is read from the dataset zip
OPERATOR, INSPECTOR, TECHNICIAN = 'operator', 'inspector', 'technician'
ROLE_VI = {OPERATOR: 'Người vận hành', INSPECTOR: 'Người kiểm tra', TECHNICIAN: 'Kỹ thuật viên'}
RUNNING, FINISHED = 'running', 'finished'
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS model (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL, weights_file TEXT NOT NULL, miou REAL,
  UNIQUE (name, version));
CREATE TABLE IF NOT EXISTS threshold_set (
  id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL REFERENCES model, tau REAL NOT NULL, alpha REAL NOT NULL,
  beta REAL NOT NULL, lambda1 REAL NOT NULL, lambda0 REAL NOT NULL, calibration_data TEXT NOT NULL,
  n_need INTEGER NOT NULL, n_no_need INTEGER NOT NULL, computed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS flight (
  id INTEGER PRIMARY KEY, field TEXT NOT NULL, flown_on TEXT, loaded_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tile (
  id INTEGER PRIMARY KEY, flight_id INTEGER NOT NULL REFERENCES flight, name TEXT NOT NULL, bands_file TEXT NOT NULL,
  UNIQUE (flight_id, name));
CREATE TABLE IF NOT EXISTS run (
  id INTEGER PRIMARY KEY, flight_id INTEGER NOT NULL REFERENCES flight,
  threshold_set_id INTEGER NOT NULL REFERENCES threshold_set, started_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('{RUNNING}', '{FINISHED}')), UNIQUE (flight_id, threshold_set_id, started_at));
CREATE TABLE IF NOT EXISTS decision (
  id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES run, tile_id INTEGER NOT NULL REFERENCES tile,
  cell INTEGER NOT NULL, score REAL NOT NULL,
  decision INTEGER NOT NULL CHECK (decision IN ({C.NO_SPRAY}, {C.SPRAY}, {C.DEFER})), explanation TEXT NOT NULL,
  UNIQUE (run_id, tile_id, cell));
CREATE TABLE IF NOT EXISTS user (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL CHECK (role IN {tuple(ROLE_VI)}), UNIQUE (name, role));
CREATE TABLE IF NOT EXISTS check_log (
  id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decision, user_id INTEGER NOT NULL REFERENCES user,
  result INTEGER NOT NULL CHECK (result IN ({C.NO_SPRAY}, {C.SPRAY})), checked_at TEXT NOT NULL, note TEXT NOT NULL);
"""
sqlite3.register_adapter(np.int64, int)  # else an id taken from a table is stored as bytes and never matches
# what the explanation of a cell is made of: columns of flight.run_tile, kept as one JSON object per decision
EXPLANATION = ('weed_cm2', 'add_to_spray_cm2', 'k_not_spray', 'removed_cm2_not_spray', 'k_no_spray',
               'removed_cm2_no_spray', 'patches', 'checked')


@contextmanager
def database():
    """A connection whose changes are kept together when the block ends, and dropped together when it fails."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(FOLDER / 'he_thong.db')) as con:
        con.execute('PRAGMA foreign_keys = ON')
        con.executescript(SCHEMA)
        with con:
            yield con


def now():
    return datetime.now().isoformat(timespec='milliseconds')


def _table(sql, args=()):
    with database() as con:
        return pd.read_sql_query(sql, con, params=args)


def _find_or_add(con, table, row, extra):
    """The id of the row with these values, added (with the extra values) when there is none."""
    found = con.execute(f'SELECT id FROM {table} WHERE ' + ' AND '.join(f'{k} IS ?' for k in row),
                        tuple(row.values())).fetchone()
    if found:
        return found[0]
    row = row | extra
    return con.execute(f'INSERT INTO {table} ({", ".join(row)}) VALUES ({", ".join("?" * len(row))})',
                       tuple(row.values())).lastrowid


# ---------------------------------------------------------------- users, models and thresholds

def add_user(name, role):
    name = ' '.join(name.split())
    if not name:
        raise ValueError('Chưa ghi họ tên.')
    with database() as con:
        return _find_or_add(con, 'user', {'name': name, 'role': role}, {})


def users():
    return _table('SELECT id, name, role FROM user ORDER BY name, role')


def add_model(name, version, weights_file, miou):
    """version: tells two files of the same name apart (calibration.version: from the file's content)."""
    with database() as con:
        return _find_or_add(con, 'model', {'name': name, 'version': version},
                            {'weights_file': str(weights_file), 'miou': miou})


def add_thresholds(model_id, t):
    """t: tau, alpha, beta, lam_lo, lam_hi (lambda1 and lambda0 of the thesis; may be infinite), calibration (which
    labelled data), n_need and n_no_need (their cells). The same thresholds from the same data are one row."""
    with database() as con:
        return _find_or_add(con, 'threshold_set', {
            'model_id': model_id, 'tau': t['tau'], 'alpha': t['alpha'], 'beta': t['beta'], 'lambda1': t['lam_lo'],
            'lambda0': t['lam_hi'], 'calibration_data': t['calibration'], 'n_need': t['n_need'],
            'n_no_need': t['n_no_need']}, {'computed_at': now()})


_SET = ('t.tau, t.alpha, t.beta, t.lambda1 AS lam_lo, t.lambda0 AS lam_hi, t.calibration_data AS calibration, t.n_need, '
        't.n_no_need, m.name AS model, m.version')


def threshold_sets():
    """Every pair of thresholds with its model, the newest first."""
    return _table(f'SELECT t.id, {_SET}, t.computed_at, m.weights_file, m.miou FROM threshold_set t '
                  'JOIN model m ON m.id = t.model_id ORDER BY t.id DESC')


# ---------------------------------------------------------------- processing a flight

def open_job(field, flown_on, same_images):
    """Start a job: (flight id, start time). same_images: a flight of the dataset, whose images never change, stays one
    flight however often it is processed; every upload is a flight of its own."""
    at = now()
    with database() as con:
        if same_images:
            flight = _find_or_add(con, 'flight', {'field': field, 'flown_on': flown_on}, {'loaded_at': at})
        else:
            flight = con.execute('INSERT INTO flight (field, flown_on, loaded_at) VALUES (?, ?, ?)',
                                 (field, flown_on, at)).lastrowid
    return flight, at


def _explanation(row):
    """The JSON kept for a cell; a number that does not exist (NaN) or has no bound (infinite) becomes null."""
    out = {}
    for k in EXPLANATION:
        v = row[k].item() if isinstance(row[k], np.generic) else row[k]
        out[k] = None if isinstance(v, float) and not np.isfinite(v) else v
    return json.dumps(out)


def save_tile(job, thresholds_id, name, cells, files=None):
    """Keep the decisions and explanations of one tile (rows of flight.run_tile). files: its band images as (name,
    bytes), copied next to the database; None: a tile of the dataset, which stays in the dataset's zip. A tile that the
    job already has stays as it is: a job that stopped between keeping a tile and showing it processes it again, with the
    same images and thresholds."""
    flight, at = job
    with database() as con:
        run = _find_or_add(con, 'run', {'flight_id': flight, 'threshold_set_id': thresholds_id, 'started_at': at},
                           {'status': RUNNING})
        known = con.execute('SELECT id FROM tile WHERE flight_id = ? AND name = ?', (flight, name)).fetchone()
        if known:
            tile, = known
        else:
            bands_file = f'{DATASET}:{name}'
            if files is not None:  # named by number: a tile's name comes from outside and may not suit the disk
                n = con.execute('SELECT COUNT(*) FROM tile WHERE flight_id = ?', (flight,)).fetchone()[0]
                bands_file = f'anh/{flight}/{n + 1}.zip'
                (FOLDER / bands_file).parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(FOLDER / bands_file, 'w') as zf:
                    for file_name, data in files:
                        zf.writestr(Path(file_name).name, data)
            tile = con.execute('INSERT INTO tile (flight_id, name, bands_file) VALUES (?, ?, ?)',
                               (flight, name, bands_file)).lastrowid
        if con.execute('SELECT 1 FROM decision WHERE run_id = ? AND tile_id = ?', (run, tile)).fetchone():
            return
        con.executemany('INSERT INTO decision (run_id, tile_id, cell, score, decision, explanation) VALUES (?, ?, ?, ?, ?, ?)',
                        [(run, tile, int(r['cell']), float(r['s']), int(r['decision']), _explanation(r))
                         for _, r in cells.iterrows()])


def finish(job):
    with database() as con:
        con.execute('UPDATE run SET status = ? WHERE flight_id = ? AND started_at = ?', (FINISHED, *job))


def jobs():
    """Every finished job, the newest first: flight, started_at, field, flown_on, and its numbers of tiles, of cells and
    of cells still to be decided by a person (DEFER and not in the log)."""
    return _table(f"""
        SELECT r.flight_id AS flight, r.started_at, f.field, f.flown_on, COUNT(DISTINCT d.tile_id) AS tiles,
               COUNT(*) AS cells,
               SUM(d.decision = {C.DEFER} AND NOT EXISTS (SELECT 1 FROM check_log c WHERE c.decision_id = d.id)) AS open
        FROM run r JOIN flight f ON f.id = r.flight_id JOIN decision d ON d.run_id = r.id
        WHERE r.status = '{FINISHED}' GROUP BY r.flight_id, r.started_at ORDER BY r.started_at DESC""")


def job_cells(job):
    """The cells of a job in the order of their tiles and numbers: the columns of flight.run_tile, the thresholds and the
    model behind each, the decision in force ('final') and who took it ('by', 'role', 'checked_at', 'note'; missing
    where the system's decision stands)."""
    t = _table(f"""
        SELECT d.id AS decision_id, tile.name AS tile, tile.bands_file, d.cell, d.score AS s, d.decision, d.explanation,
               r.threshold_set_id, {_SET}, c.result, u.name AS "by", u.role, c.checked_at, c.note
        FROM decision d JOIN run r ON r.id = d.run_id JOIN tile ON tile.id = d.tile_id
        JOIN threshold_set t ON t.id = r.threshold_set_id JOIN model m ON m.id = t.model_id
        LEFT JOIN check_log c ON c.id = (SELECT MAX(id) FROM check_log WHERE decision_id = d.id)
        LEFT JOIN user u ON u.id = c.user_id
        WHERE r.flight_id = ? AND r.started_at = ? ORDER BY tile.name, d.cell""", job)
    why = pd.DataFrame([json.loads(e) for e in t.pop('explanation')], columns=EXPLANATION, index=t.index)
    numbers = [c for c in EXPLANATION if c not in ('patches', 'checked')]
    why[numbers] = why[numbers].astype(float)
    t['final'] = t['result'].astype(float).fillna(t['decision']).astype(int)
    return pd.concat([t.drop(columns='result'), why], axis=1)


# ---------------------------------------------------------------- what people decide

def may_decide(role, decision):
    """Whether this role may decide a cell on which the system decided so: the inspector the DEFER cells, the operator
    every cell, the technician none."""
    return role == OPERATOR or (role == INSPECTOR and decision == C.DEFER)


def record(decision_id, user_id, result, note=''):
    """Add a person's decision on one cell to the log."""
    if result not in (C.SPRAY, C.NO_SPRAY):
        raise ValueError(f'Chỉ ghi {C.DECISION_VI[C.SPRAY]} hoặc {C.DECISION_VI[C.NO_SPRAY]}.')
    with database() as con:
        role, = con.execute('SELECT role FROM user WHERE id = ?', (user_id,)).fetchone()
        decision, = con.execute('SELECT decision FROM decision WHERE id = ?', (decision_id,)).fetchone()
        if not may_decide(role, decision):
            raise PermissionError(f'{ROLE_VI[role]} không quyết định được ô {C.DECISION_VI[decision]}.')
        con.execute('INSERT INTO check_log (decision_id, user_id, result, checked_at, note) VALUES (?, ?, ?, ?, ?)',
                    (decision_id, user_id, result, now(), note.strip()))


def job_log(job):
    """Every entry of the log for a job, in the order they were made."""
    return _table("""
        SELECT c.checked_at, tile.name AS tile, d.cell, d.decision, c.result, u.name AS "by", u.role, c.note
        FROM check_log c JOIN decision d ON d.id = c.decision_id JOIN run r ON r.id = d.run_id
        JOIN tile ON tile.id = d.tile_id JOIN user u ON u.id = c.user_id
        WHERE r.flight_id = ? AND r.started_at = ? ORDER BY c.id""", job)
