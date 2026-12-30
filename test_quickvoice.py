"""Needs no graphics card, only the model folder: uv run python test_quickvoice.py
1. The fast loop picks exactly the tokens OmniVoice's own loop picks (on a miniature model). 2. The server groups takes, refuses bad requests and recovers."""
import json, os, tempfile, threading, time, urllib.error, urllib.request, uuid
from dataclasses import replace
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import quickvoice as q, omnivoice.models.omnivoice as ov, torch
from omnivoice.models.omnivoice import OmniVoice, OmniVoiceConfig, OmniVoiceGenerationConfig, RuleDurationEstimator, VoiceClonePrompt
from transformers import AutoTokenizer

j = json.load(open(q.HOME + '/model/config.json')); j['llm_config'].update(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, layer_types=['full_attention'] * 3, max_window_layers=3)
torch.manual_seed(0); m = q.model = OmniVoice(OmniVoiceConfig(**{k: v for k, v in j.items() if k not in ('architectures', 'dtype', 'model_type')})).double().eval()
m.text_tokenizer, m.duration_estimator = AutoTokenizer.from_pretrained(q.HOME + '/model'), RuleDurationEstimator()
steps_ = ov._get_time_steps
def theirs(*a, num_step, **k): return steps_(*a, num_step=num_step + 1, **k)      # see the note in tokens()
q.layers = q.weights(m)
voice = VoiceClonePrompt(torch.randint(0, 1024, (8, 60)), 'A sample of the voice.', .12)
with torch.inference_mode():
    for text, steps, speed in (('You grew more.', 32, 1.05), ('Most people rest far too little between their heavy sets, so they stop early.', 16, 1.0), ('No.', 5, 1.3)):
        c, seeds = OmniVoiceGenerationConfig(num_step=steps), [1, 2, 3, 4]
        task = m._preprocess_all(text=text, language='en', speed=speed, voice_clone_prompt=voice)
        fast = q.tokens(task, seeds, c)
        for i, s in enumerate(seeds):
            torch.manual_seed(s); ov._get_time_steps = theirs; slow = m._generate_iterative(task, c)[0]; ov._get_time_steps = steps_
            assert torch.equal(slow, fast[i]), (text, s, (slow == fast[i]).float().mean())
        assert not torch.equal(fast[0], fast[1]) and (fast < 1024).all()
print('same tokens as OmniVoice')

for text in ('One. Two! "Three?" Four', 'x' * 500, 'word ' * 200, 'Short one. ' + 'a long clause, ' * 40 + 'end. Last.', 'It costs 1.5 pounds. Really.'):
    parts = q.split(text); assert ''.join(parts).replace(' ', '') == text.replace(' ', '') and all(0 < len(p) <= q.PART for p in parts), parts
assert q.split('It costs 1.5 pounds. Really.') == ['It costs 1.5 pounds. Really.'] and len(q.split('This is a sentence of forty letters ok. ' * 12)) == 3

assert q.spell('25 people, 1.6g, 80%, 8-12 reps, 10:30, £20, 1,000 and 3.', 'en') == 'twenty-five people, 1.6g, 80%, 8-12 reps, 10:30, £20, 1,000 and three.'
assert q.spell('In 2026, 7 days', 'en') == 'In twenty twenty-six, seven days' and q.spell('25', 'xx') == '25' and q.spell('25', None) == 'twenty-five'

# the whole of make(), with a stand-in for the part that turns tokens into sound
import io, types, numpy as np, soundfile as sf
old = q.HOME; q.HOME = tempfile.mkdtemp(); os.mkdir(q.HOME + '/voices'); voice.save(q.HOME + '/voices/jo.pt'); m.sampling_rate = 24000
m.audio_tokenizer = types.SimpleNamespace(config=types.SimpleNamespace(frame_rate=25), decode=lambda t: types.SimpleNamespace(audio_values=torch.sin(torch.arange(t.shape[-1] * 960) / 20).repeat(len(t), 1, 1) * .3))
q.LONGEST = 4; short, long = (q.make('jo', t, 1.0, 2, 'en', True, [1, 2]) for t in ('Rest for 3 minutes.', 'Rest for 3 minutes. ' * 25)); q.LONGEST = 30; q.HOME = old
short, long = (sf.info(io.BytesIO(w[1])) for w in (short, long)); assert short.samplerate == 24000 and short.channels == 1 and long.duration > 5 * short.duration, (short, long)
print('make() works, short and long')

made, broken = [], []
q.HOME = tempfile.mkdtemp(); os.mkdir(q.HOME + '/voices'); open(q.HOME + '/voices/jo.pt', 'w').close()
def make(*a):
    if broken: raise RuntimeError(broken.pop())
    made.append((a[1], a[-1])); time.sleep(.3); return [b'RIFF %d' % s for s in a[-1]]
q.make = make
s4 = q.Server(('127.0.0.1', 0), q.Handler); s6 = q.Server6(('::1', s4.server_port), q.Handler)
for s in (s4, s6): threading.Thread(target=s.serve_forever, daemon=True).start()
def ask(seed, text='Hello', **k):
    b = uuid.uuid4().hex; k = dict(profile_id='jo', language='en', num_step=32, denoise='true', effect_preset='raw', text=text, speed=1.0, seed=seed) | k
    body = ''.join(f'--{b}\r\nContent-Disposition: form-data; name="{a}"\r\n\r\n{v}\r\n' for a, v in k.items()) + f'--{b}--\r\n'
    return urllib.request.urlopen(urllib.request.Request(f'http://localhost:{s4.server_port}/generate', body.encode(), {'Content-Type': 'multipart/form-data; boundary=' + b})).read()
def code(*a, **k):
    try: ask(*a, **k); return 200
    except urllib.error.HTTPError as e: return e.code
t = time.time(); assert [ask(s) for s in range(1, 9)] == [b'RIFF %d' % s for s in range(1, 9)]; assert time.time() - t < 1.5, 'slow connection'
assert made == [('Hello', [1, 2, 3, 4]), ('Hello', [5, 6, 7, 8])], made
made.clear(); ask(3, 'Rerun'); ask(1, 'Rerun'); ask(99, 'Rerun'); assert [x[1] for x in made] == [[3, 4], [1, 2], [99]], made
made.clear(); ask(1, 'Few', takes=1); [ask(s, 'Many', takes=26 - s) for s in range(20, 26)]; assert [x[1] for x in made] == [[1], [20, 21, 22, 23], [24, 25]], made
made.clear(); T = [threading.Thread(target=ask, args=(s, 'Caf\u00e9 \u2019')) for s in (1, 2, 3, 4)]; [x.start() for x in T]; [x.join() for x in T]; assert sum(len(x[1]) for x in made) == 4 and made[0][0] == 'Caf\u00e9 \u2019', made
assert [code(1, profile_id=v) for v in ('../voices/jo', 'nobody')] + [code(1, ''), code(1, speed='fast'), code(1, speed=0), code(1, num_step=999), code(1, effect_preset='broadcast'), code('x'), code(-1), code(1, takes=0)] == [400] * 10
broken.append('out of memory'); assert code(1, 'Again') == 500 and ask(1, 'Again') == b'RIFF 1'
for i in range(40): ask(1, f'line {i}')
assert len(q.takes) <= q.KEEP
try: q.Server(('127.0.0.1', s4.server_port), q.Handler); raise SystemExit('two servers on one port')
except OSError: pass
def post(headers, body=b'{"text": "By JSON", "seed": 2}'): return urllib.request.urlopen(urllib.request.Request(f'http://localhost:{s4.server_port}/generate', body, headers)).read()
assert post({'Content-Type': 'application/json'}) == b'RIFF 2'
try: post({'Content-Type': 'application/json', 'Origin': 'https://example.com'}); raise SystemExit('answered a web page')
except urllib.error.HTTPError as e: assert e.code == 403
q.PORT = s4.server_port; assert q.running()
print('server works')
