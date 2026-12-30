"""Forward journal summaries; fixed review gates only after the full horizon."""
import csv
import html
import json
from pathlib import Path
from statistics import mean
from rl_stocks.inference.shadow.journal import get, transaction, records
from rl_stocks.inference.shadow.protocol import read_protocol
from rl_stocks.reporting.shadow_accounts import summarize


def report(root, destination):
    root = Path(root)
    protocol = read_protocol(root)
    with transaction(root/'journal.sqlite3') as db:
        if get(db, 'campaign') != root.name:
            raise ValueError('journal campaign mismatch')
        journal = records(db)
    initial = protocol['simulation']['initial_equity']
    value = dict(campaign=root.name, mode='shadow-no-orders', registered_at=protocol['registered_at'],
                 review_sessions=protocol['review_sessions'], paper_eligible=False, records=journal,
                 interpretation=protocol['interpretation'], **summarize(protocol, journal))
    settled, curves = value['settled_sessions'], value['curves']
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix('.json').write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    with destination.with_suffix('.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['arm', 'session', 'return_pct'])
        writer.writeheader()
        writer.writerows(curves)
    import plotly.graph_objects as go
    figure = go.Figure()
    for arm in protocol['arms']:
        points = [r for r in curves if r['arm'] == arm['name']]
        figure.add_trace(go.Scatter(x=[r['session'] for r in points], y=[r['return_pct'] for r in points],
                                   name=arm['name']))
    dates, base_values = [], []
    for day in journal:
        if day['baselines']:
            dates.append(day['session'])
            base_values.append(mean(100*(r['equity']/initial-1) for r in day['baselines']))
    figure.add_trace(go.Scatter(x=dates, y=base_values, name='Buy and hold'))
    figure.add_trace(go.Scatter(x=dates, y=[0.]*len(dates), name='Cash'))
    figure.update_layout(title='Forward shadow returns — separate stock accounts',
                         xaxis_title='Session', yaxis_title='Net return (%)')
    text = '<!doctype html><meta charset="utf-8"><title>Forward shadow tracking</title>'
    text += '<h1>Forward shadow tracking</h1><p>No broker orders. '+str(settled)+' settled sessions. '
    text += 'Review after '+str(protocol['review_sessions'])+'. No gate before the horizon.</p>'
    if not settled:
        text += '<p>Returns are unavailable until the first matched settlement.</p>'
    text += '<p>'+html.escape(protocol['interpretation'])+'</p>'
    text += figure.to_html(full_html=False, include_plotlyjs=True)
    text += '<pre>'+html.escape(json.dumps({k: v for k, v in value.items()
                                           if k not in ('records', 'curves')}, indent=2))+'</pre>'
    destination.write_text(text)
    return value
