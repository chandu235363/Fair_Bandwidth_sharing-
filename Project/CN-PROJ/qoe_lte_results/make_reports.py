import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT / 'streaming_results.csv').open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
chunks = [int(r['chunk']) for r in rows]
actual = [float(r['actual_bandwidth_mbps']) for r in rows]
pred = [float(r['predicted_bandwidth_mbps']) for r in rows]
quality = [int(r['quality_level_0_to_7']) for r in rows]
buffer = [float(r['buffer_seconds_after_chunk']) for r in rows]
stalls = [float(r['rebuffer_seconds']) for r in rows]
count = len(rows)
mean_quality = sum(quality) / count
changes = sum(a != b for a, b in zip(quality, quality[1:]))
total_stall = sum(stalls)

# Simple dependency-free SVG chart helpers.
def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
def base(title, subtitle, w=1100, h=620):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="#fff"/>',
            f'<text x="70" y="42" font-family="Arial" font-size="25" font-weight="bold" fill="#162536">{esc(title)}</text>',
            f'<text x="70" y="68" font-family="Arial" font-size="14" fill="#526579">{esc(subtitle)}</text>']
def axis(lines, left, top, width, height, xmax, ymax, ylabel, yticks, fmt):
    lines.append(f'<path d="M {left} {top} V {top+height} H {left+width}" fill="none" stroke="#506070" stroke-width="1.5"/>')
    for v in yticks:
        y = top + height - v / ymax * height
        lines.append(f'<path d="M {left} {y:.1f} H {left+width}" stroke="#e3e8ed"/>')
        lines.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#526579">{fmt(v)}</text>')
    for i in range(6):
        v = round(xmax * i / 5)
        x = left + width * v / xmax
        lines.append(f'<path d="M {x:.1f} {top+height} v 5" stroke="#506070"/>')
        lines.append(f'<text x="{x:.1f}" y="{top+height+24}" text-anchor="middle" font-family="Arial" font-size="12" fill="#526579">{v}</text>')
    lines.append(f'<text x="{left+width/2}" y="{top+height+55}" text-anchor="middle" font-family="Arial" font-size="14" fill="#34495e">Chunk</text>')
    lines.append(f'<text transform="translate(24 {top+height/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="14" fill="#34495e">{esc(ylabel)}</text>')

def path_for(vals, left, top, width, height, ymax):
    n = len(vals)
    return ' '.join(f'{left + i * width / max(1,n-1):.2f},{top + height - v / ymax * height:.2f}' for i,v in enumerate(vals))
def save_svg(name, lines):
    lines.append('</svg>')
    (ROOT / name).write_text('\n'.join(lines), encoding='utf-8')

# Bandwidth chart.
left, top, width, height = 80, 105, 970, 420
max_bw = max(max(actual), max(pred))
ymax = max(10, int((max_bw + 9) // 10) * 10)
l = base('Actual vs predicted bandwidth', 'LTE car trace; predictions and actual values for each simulated chunk')
axis(l,left,top,width,height,count,ymax,'Bandwidth (Mbps)',list(range(0,ymax+1,max(1,ymax//5))),lambda v:str(v))
l += [f'<polyline points="{path_for(actual,left,top,width,height,ymax)}" fill="none" stroke="#087f8c" stroke-width="2.4"/>',
      f'<polyline points="{path_for(pred,left,top,width,height,ymax)}" fill="none" stroke="#e07a24" stroke-width="2.4"/>',
      '<path d="M 770 88 h 28" stroke="#087f8c" stroke-width="3"/><text x="805" y="93" font-family="Arial" font-size="13">Actual</text>',
      '<path d="M 880 88 h 28" stroke="#e07a24" stroke-width="3"/><text x="915" y="93" font-family="Arial" font-size="13">Predicted</text>']
save_svg('bandwidth_actual_vs_predicted.svg',l)

# Quality step chart.
left, top, width, height = 80, 105, 970, 420
l = base('Selected video quality by chunk', 'nABR-selected quality index; 0 is lowest and 7 is highest')
axis(l,left,top,width,height,count,7,'Quality level (0–7)',list(range(8)),lambda v:str(v))
pts=[]
for i,v in enumerate(quality):
    x=left+i*width/max(1,count-1); y=top+height-v/7*height
    pts.append(f'{x:.2f},{y:.2f}')
l.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#6b5bb5" stroke-width="3" stroke-linejoin="round"/>')
save_svg('quality_by_chunk.svg',l)

# Buffer and rebuffer plot. Stall bars are shown as red bars on a secondary scale.
left, top, width, height = 80, 105, 970, 420
max_buf=max(buffer) if buffer else 1
bufmax=max(10, int((max_buf+9)//10)*10)
max_stall=max(stalls) if stalls else 0
stallmax=max(0.1,max_stall)
l=base('Buffer level and rebuffering', 'Buffer after each chunk; red bars show stall duration for that chunk')
axis(l,left,top,width,height,count,bufmax,'Buffer after chunk (seconds)',list(range(0,bufmax+1,max(1,bufmax//5))),lambda v:str(v))
l.append(f'<polyline points="{path_for(buffer,left,top,width,height,bufmax)}" fill="none" stroke="#2774ae" stroke-width="2.7"/>')
barw=max(1,width/count*.55)
for i,v in enumerate(stalls):
    if v <= 0: continue
    x=left+i*width/max(1,count-1)-barw/2
    bh=v/stallmax*height*.24
    l.append(f'<rect x="{x:.2f}" y="{top+height-bh:.2f}" width="{barw:.2f}" height="{bh:.2f}" fill="#d94b4b" opacity="0.85"/>')
l += ['<path d="M 770 88 h 28" stroke="#2774ae" stroke-width="3"/><text x="805" y="93" font-family="Arial" font-size="13">Buffer</text>',
      '<rect x="880" y="80" width="12" height="12" fill="#d94b4b"/><text x="900" y="93" font-family="Arial" font-size="13">Rebuffer events</text>']
save_svg('buffer_and_rebuffering.svg',l)

summary = f'''# QoE streaming simulation results

**Trace source:** official Belgium 4G/LTE car trace `report_car_0001.log`, converted to `bandwidth_trace.csv` (457 valid measurements). The demo printed: “Using supplied trace: bandwidth_trace.csv (457 measurements)”. This is a simulation using a real trace, not an exact reproduction of the paper or its full testbed.

## Results

| Measure | Result | Plain meaning |
|---|---:|---|
| Bandwidth prediction MAE | 58.355 Mbps | Average absolute prediction error; lower is better. |
| Bandwidth prediction MSE | 3703.206 (Mbps)^2 | Mean squared prediction error; large misses count more. |
| Average selected quality | {mean_quality:.2f} / 7 | Mean of the selected quality indices across {count} chunks. |
| Quality changes | {changes} | Number of times the selected quality level changed between neighboring chunks. |
| Total rebuffering | {total_stall:.2f} seconds | Total simulated playback stall time. |
| Chunks simulated | {count} | Number of video chunks represented. |

## Graphs

- `bandwidth_actual_vs_predicted.svg`: measured LTE bandwidth and the GRU predictions by chunk.
- `quality_by_chunk.svg`: nABR-selected quality level for each chunk.
- `buffer_and_rebuffering.svg`: playback buffer after each chunk; red bars indicate per-chunk stalls.

The poor prediction error is reported as produced by the unchanged demo. The selected quality and rebuffering are simulation estimates, not measurements from live playback.
'''
(ROOT/'summary.md').write_text(summary,encoding='utf-8')
print(summary)
print('Wrote SVG graphs and summary to', ROOT)
