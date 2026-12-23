"""The run and the picture of "Example: training breaks" in the README.

python go_back.py run    trains a small network, breaks it, goes back and trains on; writes go-back.json
python go_back.py draw   draws go-back-light.svg and go-back-dark.svg from go-back.json
"""
import hashlib, json, math, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
GOOD, BREAK, END = 100, 110, 160


def run():
    import torch
    from mlcodec_replay import Replay
    torch.set_num_threads(2)
    torch.manual_seed(0)
    x = torch.rand(4096, 2) * 2 - 1
    y = torch.sin(3 * x[:, :1]) * torch.cos(2 * x[:, 1:])
    model = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = Replay.create(os.path.join(tempfile.mkdtemp(), 'my-run'), opt, model.named_parameters())

    def error():
        with torch.no_grad():
            return (model(x) - y).square().mean().item()

    def digest():
        h = hashlib.sha256()
        for p in model.parameters():
            for t in (p, opt.state[p]['exp_avg'], opt.state[p]['exp_avg_sq']):
                h.update(t.detach().numpy().tobytes())
        return h.hexdigest()

    def train(first, last, rate):
        errors = []
        for step in range(first, last):
            pick = torch.randint(0, 4096, (256,), generator=torch.Generator().manual_seed(step))
            for group in opt.param_groups:
                group['lr'] = rate(step)
            opt.zero_grad()
            (model(x[pick]) - y[pick]).square().mean().backward()
            history.record()
            errors.append(error())
            seen[step + 1] = digest()
        return errors

    seen, start = {}, error()
    broken = [start] + train(0, END, lambda step: 0.003 if step < BREAK else 0.3)
    before = seen[GOOD]
    history.restore(GOOD)
    after = digest()
    history.branch(name='lower-lr')
    fixed = [broken[GOOD]] + train(GOOD, END, lambda step: 0.003)
    result = dict(good=GOOD, breaks=BREAK, end=END, broken=broken, fixed=fixed, sha256_before=before, sha256_after=after,
                  parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__)
    json.dump(result, open(os.path.join(HERE, 'go-back.json'), 'w'), indent=1)
    print('same after restore:', before == after, before[:12], '| error at step %d: %.4f' % (GOOD, broken[GOOD]),
          '| broken run ends at %.3f, new branch at %.5f' % (broken[-1], fixed[-1]), '| worst %.1f' % max(broken))


FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Consolas,'Liberation Mono',monospace"
COLORS = {'light': dict(t='#1f2328', m='#59636e', bg='#ffffff', edge='#d1d9e0', line='#818b98', blue='#0969da', bf='#ddf4ff', hot='#bc4c00', green='#1a7f37', box='#f6f8fa'),
          'dark': dict(t='#f0f6fc', m='#9198a1', bg='#0d1117', edge='#3d444d', line='#9198a1', blue='#4493f8', bf='#0c2d52', hot='#db6d28', green='#3fb950', box='#151b23')}


def picture(c, r):
    """Complete at time 0; still when the reader prefers reduced motion."""
    low, high = math.log10(min(r['fixed'])) - .15, math.log10(max(r['broken'])) + .1
    X = lambda s: 72 + s * 408 / r['end']
    Y = lambda v: 306 - (math.log10(v) - low) / (high - low) * 232
    line = lambda v, s0: 'M' + 'L'.join('%.1f %.1f' % (X(s0 + i), Y(e)) for i, e in enumerate(v))
    css, o = [], []

    def draw(name, a, b):
        css.append('@keyframes %s{0%%,4%%{stroke-dashoffset:0}5%%,%d%%{stroke-dashoffset:1}%d%%,100%%{stroke-dashoffset:0}}.%s{stroke-dasharray:1;animation:%s 14s linear infinite}' % (name, a, b, name, name))

    def show(name, a):
        css.append('@keyframes %s{0%%,4%%{opacity:1}5%%,%d%%{opacity:0}%d%%,100%%{opacity:1}}.%s{animation:%s 14s infinite}' % (name, a, a + 2, name, name))

    def mark(name, a, b):
        css.append('@keyframes %s{0%%,%d%%{opacity:0}%d%%,%d%%{opacity:1}%d%%,100%%{opacity:0}}.%s{animation:%s 14s infinite}' % (name, a, a + 2, b, b + 2, name, name))
    text = lambda x, y, s, z=13, f='t', w=400, a='start', k='', font=None: o.append('<text%s x="%.1f" y="%.1f" font-size="%s" font-weight="%s" text-anchor="%s" fill="%s"%s>%s</text>' % (k and ' class="%s"' % k, x, y, z, w, a, c[f], ' font-family="%s"' % font if font else '', s))
    path = lambda d, f, w, k='', more='': o.append('<path%s d="%s" fill="none" stroke="%s" stroke-width="%s" stroke-linejoin="round" %s/>' % (k and ' class="%s"' % k, d, c[f], w, more))
    draw('p1', 6, 28); draw('p2', 28, 42); draw('p3', 48, 58); draw('p4', 66, 84); show('s2', 40); show('s3', 57); show('s4', 83)
    for i, (a, b) in enumerate(((5, 27), (28, 44), (46, 62), (64, 90))): mark('h%d' % i, a, b)
    text(24, 34, 'Training breaks. Go back and train on.', 17, 't', 600); text(72, 62, 'error on all data, logarithmic', 13, 'm')
    o.append('<rect x="72" y="74" width="408" height="232" rx="4" fill="%s" stroke="%s"/>' % (c['box'], c['edge']))
    for e in range(math.ceil(low), math.floor(high) + 1):
        path('M72 %.1fH480' % Y(10 ** e), 'edge', 1); text(64, Y(10 ** e) + 4, ('%g' % 10 ** e), 12, 'm', 400, 'end')
    for s in (0, 50, 100, 150): text(X(s), 324, s, 12, 'm', 400, 'middle')
    text(480, 340, 'training step', 12, 'm', 400, 'end')
    g, b = r['good'], r['breaks']
    path(line(r['broken'][:b + 1], 0), 'blue', 2.6, 'p1', 'pathLength="1"'); path(line(r['broken'][b:], b), 'hot', 2.6, 'p2', 'pathLength="1"')
    path(line(r['fixed'], g), 'green', 2.8, 'p4', 'pathLength="1"')
    text(X(r['end']) - 8, Y(r['broken'][-1]) - 74, 'broken run', 13, 'hot', 600, 'end', 's2'); text(X(r['end']) - 8, Y(r['fixed'][-1]) - 32, 'new branch', 13, 'green', 600, 'end', 's4')
    path('M%.1f %.1fC%.1f %.1f %.1f %.1f %.1f %.1f' % (X(b + 6), Y(max(r['broken'])) + 6, X(b - 6), Y(max(r['broken'])) + 4, X(g) - 14, Y(1), X(g) - 1, Y(r['broken'][g]) - 9), 'line', 2, 'p3', 'pathLength="1"')
    o.append('<circle class="s3" cx="%.1f" cy="%.1f" r="6" fill="%s" stroke="%s" stroke-width="2.4"/>' % (X(g), Y(r['broken'][g]), c['bg'], c['green'])); text(X(g) - 10, Y(r['broken'][g]) + 22, 'step %d' % g, 13, 't', 600, 'end', 's3')
    steps = (('Train as usual', 'run.record()', 'Replay stores every step in a small file.'), ('After step %d training breaks' % b, 'lr = 0.3', 'The learning rate is 100 times too high.'),
             ('Go back to step %d' % g, 'run.restore(%d)' % g, 'The same weights and optimizer, bit for bit.'), ('Train on with the old rate', 'run.branch(name="lower-lr")', 'Both runs stay in the history.'))
    for i, (a, code, note) in enumerate(steps):
        y = 60 + i * 72
        o.append('<rect x="504" y="%s" width="352" height="64" rx="6" fill="%s" stroke="%s"/><rect class="h%d" opacity="0" x="504" y="%s" width="352" height="64" rx="6" fill="%s" stroke="%s" stroke-width="2"/>' % (y, c['box'], c['edge'], i, y, c['bf'], c['blue']))
        text(516, y + 21, '%d. %s' % (i + 1, a), 14, 't', 600); text(516, y + 39, code, 12.5, 'blue', 400, 'start', '', MONO); text(516, y + 56, note, 12.5, 'm')
    alt = ('A real run. The error of a small network falls for %d steps, then a learning rate 100 times too high breaks the training. Replay goes back to step %d, where weights and optimizer are the same bit for bit, '
           'and a new branch trains on: its error ends at %.4f, that of the broken run at %.2f.' % (b, g, r['fixed'][-1], r['broken'][-1]))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="880" height="360" viewBox="0 0 880 360" font-family="%s" role="img" aria-label="%s"><style>@media (prefers-reduced-motion:no-preference){%s}</style>\n<rect x=".5" y=".5" width="879" height="359" rx="10" fill="%s" stroke="%s"/>\n%s\n</svg>\n'
            % (FONT, alt, ''.join(css), c['bg'], c['edge'], '\n'.join(o)))


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        run()
    else:
        r = json.load(open(os.path.join(HERE, 'go-back.json')))
        for name, c in COLORS.items():
            open(os.path.join(HERE, 'go-back-%s.svg' % name), 'w', encoding='utf-8', newline='\n').write(picture(c, r))
