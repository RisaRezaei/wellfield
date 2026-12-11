"""End to end: the example configs run and give the expected answers."""
import json
import shutil
from pathlib import Path

import pytest

from wellfield.cli import run

EXAMPLES = Path(__file__).resolve().parent.parent / 'examples'


@pytest.fixture
def copy(tmp_path):
    def _copy(name):
        shutil.copytree(EXAMPLES / name, tmp_path / name)
        return tmp_path / name
    return _copy


def test_brine_case(copy):
    d = copy('brine_case')
    R = run(str(d / 'plan.toml'))
    assert R['pumping_test']['model'] == 'theis'
    assert R['connections'][0]['captured_fraction'] == 1.0
    for f in ('report.md', 'results.json', 'zones.geojson', 'flow_map.png', 'pumping_test.png', 'breakthrough.png', 'siting.png'):
        assert (d / 'out_plan' / f).exists()


def test_river_case(copy):
    d = copy('river_case')
    R = run(str(d / 'plan.toml'))
    pt, rec = R['pumping_test'], R['recovery_test']
    assert pt['model'] == 'hantush' and pt['T'] == pytest.approx(800, rel=0.03) and pt['B'] == pytest.approx(1500, rel=0.1)
    assert rec['T'] == pytest.approx(pt['T'], rel=0.03)
    rw = R['river_water']['Well 1']
    assert 0.3 < rw['share'] < 0.7 and rw['first_arrival'] < 50 < rw['median_travel_time']
    con = R['connections'][0]
    assert con['days_to_limit'] is None and con['days_to_limit_conservative'] is not None
    gj = json.loads((d / 'out_plan' / 'zones.geojson').read_text())
    assert any(f['properties'].get('kind') == 'river' for f in gj['features'])


def test_regional_flow_along_a_river_is_refused(copy):
    d = copy('river_case')
    cfg = (d / 'plan.toml').read_text().replace('flow_azimuth = 270', 'flow_azimuth = 0')
    (d / 'along.toml').write_text(cfg)
    with pytest.raises(SystemExit, match='right angles'):
        run(str(d / 'along.toml'))


def test_night_theme_and_bad_theme(copy):
    d = copy('river_case')
    run(str(d / 'plan.toml'), theme='night')
    assert (d / 'out_plan' / 'flow_map.png').exists()
    with pytest.raises(SystemExit, match='theme'):
        run(str(d / 'plan.toml'), theme='sepia')


def test_pumping_minutes_and_hours_give_same_fit(copy):
    import csv

    case = copy('brine_case')
    config = case / 'plan.toml'
    data = case / 'pumping_test.csv'

    text = config.read_text(encoding='utf-8')
    assert 'time_unit = "minutes"' in text
    minutes = run(str(config))['pumping_test']

    # Convert only the time column; keep the measured drawdown unchanged.
    with data.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    with data.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['time', 'drawdown'])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'time': float(row['time']) / 60,
                'drawdown': row['drawdown'],
            })

    config.write_text(
        text.replace('time_unit = "minutes"', 'time_unit = "hours"'),
        encoding='utf-8',
    )
    hours = run(str(config))['pumping_test']

    assert hours['model'] == minutes['model']
    for key in ('T', 'S'):
        assert hours[key] == pytest.approx(minutes[key], rel=1e-6)
