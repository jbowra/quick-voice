"""Quick Voice: a small, fast local voice generator for videos and AI agents. One file, one job: text in, cloned voice out.

  quickvoice say "Your line." out.wav        make a voiceover (add --takes 4 to choose from four)
  quickvoice serve                           keep the model loaded, so every line is quick
  quickvoice add NAME clip.wav --permission  save a voice from a clean 3-20 second clip
  quickvoice voices                          list saved voices"""
import argparse, glob, io, json, math, os, re, shutil, socket, sys, threading, time, urllib.error, urllib.request, uuid
from concurrent.futures import Future, ThreadPoolExecutor
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.environ.get('QUICKVOICE_HOME', os.path.dirname(os.path.abspath(__file__))).replace('\\', '/')
PORT = int(os.environ.get('QUICKVOICE_PORT', 3900))
os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', USE_HUB_KERNELS='NO')      # no usage reports, and no downloading of extra code while loading
if os.path.isdir(HOME + '/model') and sys.argv[1:2] != ['add']: os.environ['HF_HUB_OFFLINE'] = '1'      # only the first run and "add" may need a download
REPO, REVISION = 'k2-fsa/OmniVoice', 'c5fdb5ccb189668d56333f77ba2629f4cd7535f4'
UNUSED = 'acoustic_encoder', 'encoder_semantic', 'decoder_semantic', 'semantic_model'      # these only listen to a new voice clip
BATCH, KEEP = 4, 64      # takes made together; finished takes remembered
LONGEST, PART = 30, 220  # seconds the model can say in one go; characters in each part of anything longer
model, layers, gpu, takes, lock = None, None, ThreadPoolExecutor(1), {}, threading.Lock()


# ---- the model

def original():
    """Folder of the full model, downloaded the first time (3.3 GB)."""
    from huggingface_hub import snapshot_download
    try: return snapshot_download(REPO, revision=REVISION, local_files_only=True)
    except Exception: print('downloading the model (3.3 GB, once)', file=sys.stderr, flush=True); return snapshot_download(REPO, revision=REVISION)


def prepare(folder):
    """Once: a copy of the model at the precision it runs at, holding only the parts that make speech. Under half the size, so it loads faster."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    source, part = original(), folder + '.part'
    print('making a smaller, faster copy of the model (once, up to a few minutes)', file=sys.stderr, flush=True)
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(source, part, ignore=shutil.ignore_patterns('*.safetensors', '.gitattributes'))
    for name, half in (('model.safetensors', True), ('audio_tokenizer/model.safetensors', False)):
        with safe_open(f'{source}/{name}', 'pt') as f:
            keep = {k: f.get_tensor(k) for k in f.keys() if half or k.split('.')[0] not in UNUSED}
        save_file({k: v.half() if half and v.is_floating_point() else v for k, v in keep.items()}, f'{part}/{name}', {'format': 'pt'})
    os.replace(part, folder)


def load(keep=False):
    global model, layers
    if model: return
    if not os.path.isdir(HOME + '/model'): prepare(HOME + '/model')
    import torch
    from omnivoice.models.omnivoice import OmniVoice
    from transformers.utils import logging
    logging.set_verbosity_error(); logging.disable_progress_bar()      # it lists the parts prepare() left out
    cuda = torch.cuda.is_available()
    if not cuda: print('No NVIDIA graphics card found: this will work, but slowly.', file=sys.stderr, flush=True)
    m = OmniVoice.from_pretrained(HOME + '/model', device_map='cuda' if cuda else 'cpu', dtype=torch.float16 if cuda else torch.float32).eval()
    for part in UNUSED: setattr(m.audio_tokenizer, part, None)
    layers = weights(m)
    if not keep: m.llm.layers = None      # weights() copied them
    if cuda: torch.cuda.empty_cache()
    model = m


def weights(m):
    """Each layer's weights, with those used together joined, so the graphics card gets fewer and bigger jobs."""
    import torch
    out = []
    with torch.inference_mode():
        for l in m.llm.layers:
            a, f = l.self_attn, l.mlp
            out.append((l.input_layernorm.weight, torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]), a.q_norm.weight, a.k_norm.weight, a.o_proj.weight,
                        l.post_attention_layernorm.weight, torch.cat([f.gate_proj.weight, f.up_proj.weight]), f.down_proj.weight))
    return out


def logits(ids, audio, n):
    """The model's output for the last n tokens only. This is the Qwen3 network written out plainly: the library's version is twice as slow here,
    because without a mask it picks an attention routine that Windows only has in a slow form."""
    import torch
    from torch.nn.functional import linear, rms_norm, scaled_dot_product_attention, silu
    m, c = model, model.llm.config
    H, G, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
    norm = lambda x, w: rms_norm(x, w.shape, w, c.rms_norm_eps)
    x = m._prepare_embed_inputs(ids, audio); B, L, _ = x.shape
    cos, sin = (v[:, None] for v in m.llm.rotary_emb(x, torch.arange(L, device=x.device)[None]))
    def turn(v): a, b = v.chunk(2, -1); return v * cos + torch.cat((-b, a), -1) * sin
    for norm1, qkv, norm_q, norm_k, o, norm2, gate_up, down in layers:
        q, k, v = linear(norm(x, norm1), qkv).split((H * D, G * D, G * D), -1)
        q, k, v = turn(norm(q.view(B, L, H, D), norm_q).transpose(1, 2)), turn(norm(k.view(B, L, G, D), norm_k).transpose(1, 2)), v.view(B, L, G, D).transpose(1, 2)
        k, v = (w[:, :, None].expand(B, G, H // G, L, D).reshape(B, H, L, D) for w in (k, v))
        x = x + linear(scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, H * D), o)
        gate, up = linear(norm(x, norm2), gate_up).chunk(2, -1)
        x = x + linear(silu(gate) * up, down)
    return m.audio_heads(norm(x[:, -n:], m.llm.norm.weight)).view(B, n, m.config.num_audio_codebook, -1).permute(0, 2, 1, 3).float()


def recorded(f):
    """f() as a function that repeats it on whatever its inputs hold by then. On a graphics card the work is recorded once and replayed, which skips most of the processor's part."""
    import torch
    if model.device.type != 'cuda': return f
    f(); g = torch.cuda.CUDAGraph()      # the first call sets things up that must not be recorded
    with torch.cuda.graph(g): out = f()
    def replay(): g.replay(); return out
    return replay


def tokens(task, seeds, c):
    """OmniVoice._generate_iterative for one text and several seeds. Same steps, noise and choices, but the takes run side by side and the pass
    without the voice sample is not padded to the length of the pass with it."""
    import torch
    from omnivoice.models.omnivoice import _get_time_steps
    m, B, n, C, MASK = model, len(seeds), task.target_lens[0], model.config.num_audio_codebook, model.config.audio_mask_id
    one = m._prepare_inference_inputs(task.texts[0], n, task.ref_texts[0], task.ref_audio_tokens[0], task.langs[0], task.instructs[0], c.denoise)
    ids, audio = one['input_ids'].repeat(B, 1, 1), one['audio_mask'].repeat(B, 1)
    x = ids[..., -n:]                                  # a view, so filling it in fills ids too
    noise = [torch.Generator(m.device).manual_seed(s) for s in seeds]
    layers = torch.arange(C, device=m.device).view(1, -1, 1) * c.layer_penalty_factor
    t = _get_time_steps(0., 1., c.num_step + 1, c.t_shift).tolist()      # + 1 as in OmniVoice before 0.2 and VoiceStudio, so a seed gives the same take there
    total = left = n * C
    voiced, plain = recorded(lambda: logits(ids, audio, n)), recorded(lambda: logits(x, audio[:, -n:], n))
    for step in range(c.num_step):
        k = left if step == c.num_step - 1 else min(math.ceil(total * (t[step + 1] - t[step])), left)
        left -= k
        if not k: continue
        with_voice, without = voiced().log_softmax(-1), plain().log_softmax(-1)
        p = torch.log_softmax(with_voice + c.guidance_scale * (with_voice - without), -1)
        p[..., MASK] = -math.inf
        sure, pick = p.max(-1)
        u = torch.cat([torch.rand((1, C, n), device=m.device, generator=g) for g in noise])
        score = (sure - layers) / c.position_temperature - torch.log(-torch.log(u + 1e-10) + 1e-10)
        best = score.masked_fill(x != MASK, -math.inf).flatten(1).topk(k).indices
        x.copy_(x.flatten(1).scatter(1, best, pick.flatten(1).gather(1, best)).view_as(x))
    return x


def spell(text, language):
    """Whole numbers as words. Anything joined to one (1.6g, 80%, 8-12, 10:30) is left for the model to read."""
    from num2words import num2words
    def word(m):
        n = int(m[0])
        try: return num2words(n, lang=language or 'en', to='year' if 1900 <= n < 2100 else 'cardinal').replace(',', '')      # a comma would be read as a pause
        except (NotImplementedError, KeyError): return m[0]      # a language num2words does not know
    return re.sub(r'(?<![\w.,:/$£€+-])\d{1,9}(?![\w%:/°-]|[.,]\d)', word, text)


def split(text):
    """Sentences grouped into parts of up to PART characters; a longer sentence is cut at a comma or space."""
    parts = ['']
    for s in re.findall(r'\S.*?(?:[.!?…。！？]+["\'”’)]*(?=\s|$)|(?<=[。！？])|$)', ' '.join(text.split())):
        while len(s) > PART:
            cut = max(s.rfind(', ', 0, PART) + 1, 0) or s.rfind(' ', 0, PART)
            cut = cut if cut > 0 else PART
            parts += [s[:cut]]; s = s[cut:].strip()
        if parts[-1] and len(parts[-1]) + len(s) < PART: parts[-1] += ' ' + s
        else: parts.append(s)
    return [p for p in parts if p]


def make(voice, text, speed, steps, language, denoise, seeds):
    """WAV bytes for each seed."""
    import numpy as np, soundfile as sf, torch
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, VoiceClonePrompt
    t = time.time()
    c, prompt = OmniVoiceGenerationConfig(num_step=steps, guidance_scale=2.0, denoise=denoise), VoiceClonePrompt.load(f'{HOME}/voices/{voice}.pt')
    plan = lambda s: model._preprocess_all(text=spell(s, language), language=language, speed=speed, voice_clone_prompt=prompt)
    with torch.inference_mode():
        tasks = [plan(text)]
        if tasks[0].target_lens[0] > LONGEST * model.audio_tokenizer.config.frame_rate: tasks = [plan(s) for s in split(text)]
        parts = [[model._post_process_audio(w, prompt.ref_rms, c) for w in model.audio_tokenizer.decode(tokens(k, seeds, c)).audio_values.float().cpu().numpy()] for k in tasks]
    out = []
    for p in zip(*parts):
        b = io.BytesIO(); w = np.concatenate(p, -1); sf.write(b, w.T, model.sampling_rate, 'PCM_16', format='WAV'); out.append(b.getvalue())
    print(f'{len(seeds)} x {w.shape[-1] / model.sampling_rate:.1f}s of speech in {time.time() - t:.1f}s', file=sys.stderr, flush=True)
    return out


# ---- the server

def run(what, new):
    try:
        for f, wav in zip(new.values(), make(*what, list(new))): f.set_result(wav)
    except BaseException as e:
        with lock:
            for s in new: takes.pop((what, s), None)       # so asking again tries again
        for f in new.values(): f.set_exception(e)


def take(what, seed, wanted=None):
    """One take. A script that says how many takes it wants, from this seed on, gets up to four made together. Without that, seeds 1 to 4 and 5 to 8
    are made together, because scripts written for VoiceStudio ask for them in turn."""
    with lock:
        if (what, seed) not in takes:
            last = seed + min(wanted, BATCH) - 1 if wanted else seed + (BATCH - seed) % BATCH if 0 < seed <= 2 * BATCH else seed
            new = {s: Future() for s in range(seed, last + 1) if (what, s) not in takes}
            takes.update({(what, s): f for s, f in new.items()})
            while len(takes) > KEEP: del takes[next(iter(takes))]
            gpu.submit(run, what, new)
        f = takes[what, seed]
    return f.result()


def voices(): return sorted(os.path.basename(v)[:-3] for v in glob.glob(HOME + '/voices/*.pt'))


def pick(voice):
    have, voice = voices(), voice or os.environ.get('QUICKVOICE_VOICE')
    if not voice and len(have) == 1: return have[0]
    if voice in have: return voice
    if not have: raise ValueError('no voices saved yet: use "quickvoice add"')
    raise ValueError((f'unknown voice {voice}' if voice else 'say which voice') + f'. Saved voices: {", ".join(have)}')


def request(f):
    """Checks a request's fields and turns them into (what to make, seed, takes wanted)."""
    voice, text = pick(f.get('profile_id') or f.get('voice')), f.get('text', '').strip()
    speed, steps, seed, wanted = float(f.get('speed') or 1), int(f.get('num_step') or 32), int(f.get('seed') or 1), int(f['takes']) if f.get('takes') else None
    if not text or len(text) > 20000: raise ValueError('text must be 1-20000 characters')
    if not .25 <= speed <= 4 or not 2 <= steps <= 64: raise ValueError('speed must be 0.25-4 and num_step 2-64')
    if wanted is not None and wanted < 1 or not 0 <= seed < 2 ** 63: raise ValueError('takes must be at least 1, and seed must not be negative')
    if f.get('effect_preset', 'raw') != 'raw': raise ValueError('only effect_preset=raw is supported')
    return (voice, text, speed, steps, f.get('language') or None, f.get('denoise', 'true') == 'true'), seed, wanted


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, kind, body):
        self.send_response(code); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health': self.reply(200, 'application/json', json.dumps({'status': 'ok', 'app': 'quickvoice', 'voices': voices()}).encode())
        else: self.reply(404, 'text/plain', b'not found')

    def do_POST(self):
        if self.path != '/generate': return self.reply(404, 'text/plain', b'not found')
        if self.headers['Origin']: return self.reply(403, 'text/plain', b'not for web pages')
        try:
            body = self.rfile.read(int(self.headers['Content-Length']))
            if 'json' in self.headers['Content-Type']: f = {k: str(v) for k, v in json.loads(body).items() if v is not None}
            else:
                form = BytesParser().parsebytes(b'Content-Type: ' + self.headers['Content-Type'].encode() + b'\r\n\r\n' + body)
                f = {p.get_param('name', header='content-disposition'): p.get_payload(decode=True).decode() for p in form.get_payload()}
            wav = take(*request(f))
        except (ValueError, TypeError, AttributeError) as e: return self.reply(400, 'text/plain', str(e).encode())
        except Exception as e: print('failed:', repr(e), file=sys.stderr, flush=True); return self.reply(500, 'text/plain', repr(e).encode())
        self.reply(200, 'audio/wav', wav)

    def log_message(self, *a): pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != 'nt'      # on Windows, reuse would let two servers share the port
    daemon_threads = True

    def handle_error(self, *a):
        if not isinstance(sys.exc_info()[1], ConnectionError): super().handle_error(*a)      # someone hanging up is not worth a page of text


class Server6(Server): address_family = socket.AF_INET6      # Windows tries ::1 first for "localhost"; without this every request waits 2 seconds


def serve():
    t = time.time()
    try: main = Server(('127.0.0.1', PORT), Handler)
    except OSError: sys.exit(f'Port {PORT} is in use. Close the other program (VoiceStudio or another Quick Voice) and try again.')
    load()
    if voices(): make(voices()[0], 'Warming up.', 1.0, 4, 'en', True, [1, 2, 3, 4])
    try: threading.Thread(target=Server6(('::1', PORT), Handler).serve_forever, daemon=True).start()
    except OSError: pass      # no IPv6 on this computer
    print(f'ready in {time.time() - t:.0f}s on http://localhost:{PORT}', flush=True)
    try: main.serve_forever()
    except KeyboardInterrupt: pass


# ---- the command line

def running():
    try: return json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2)).get('app') == 'quickvoice'
    except (OSError, ValueError): return False


def say(a):
    """Uses the server when it is running, and otherwise loads the model for this one job."""
    text = sys.stdin.read() if a.text == '-' else a.text
    f = dict(voice=a.voice, text=text, speed=a.speed, num_step=a.steps, language=a.language)
    seeds = list(range(a.seed, a.seed + a.takes))
    if running():
        def ask(i, seed): return urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/generate', json.dumps(f | {'seed': seed, 'takes': len(seeds) - i}).encode(), {'Content-Type': 'application/json'})).read()
        try: wavs = [ask(*s) for s in enumerate(seeds)]
        except urllib.error.HTTPError as e: sys.exit(e.read().decode())
    else:
        what, *_ = request({k: str(v) for k, v in f.items() if v is not None}); load()
        wavs = [w for i in range(0, len(seeds), BATCH) for w in make(*what, seeds[i:i + BATCH])]
    base, ext = os.path.splitext(a.out)
    for s, wav in zip(seeds, wavs):
        path = a.out if len(seeds) == 1 else f'{base}-{s}{ext or ".wav"}'
        with open(path, 'wb') as o: o.write(wav)
        print(path)


def add(a):
    if not a.permission: sys.exit('Only save a voice that is yours, or whose owner said yes. If so, add --permission.')
    if not re.fullmatch(r'[\w-]+', a.name): sys.exit('Use only letters, numbers, - and _ in the name.')
    path = f'{HOME}/voices/{a.name}.pt'
    if os.path.exists(path): sys.exit(f'There is already a voice called {a.name}.')
    from omnivoice.utils.audio import load_audio
    import torch
    seconds = load_audio(a.clip, 24000).shape[-1] / 24000
    if not 3 <= seconds <= 20: sys.exit(f'The clip is {seconds:.1f} seconds long. Use 3-20 seconds of clear speech with no music.')
    load()
    from transformers import HiggsAudioV2TokenizerModel
    model.audio_tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(original() + '/audio_tokenizer', device_map=model.device)
    with torch.inference_mode(): prompt = model.create_voice_clone_prompt(a.clip, ref_text=a.text)
    os.makedirs(HOME + '/voices', exist_ok=True); prompt.save(path); print(f'saved {a.name}. It heard: {prompt.ref_text}')


def cli():
    p = argparse.ArgumentParser(prog='quickvoice', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest='do', required=True)
    q = s.add_parser('say'); q.add_argument('text', help='the words, or - to read them from standard input'); q.add_argument('out', help='the WAV file to write')
    q.add_argument('--voice'); q.add_argument('--speed', type=float, default=1.0); q.add_argument('--seed', type=int, default=1); q.add_argument('--takes', type=int, default=1, choices=range(1, 17), metavar='1-16')
    q.add_argument('--steps', type=int, default=32, help='16 is faster, 32 is better'); q.add_argument('--language', default='en')
    s.add_parser('serve'); s.add_parser('voices')
    q = s.add_parser('add'); q.add_argument('name'); q.add_argument('clip'); q.add_argument('--text', help='the exact words in the clip; left out, Whisper (a 1.6 GB download) writes them'); q.add_argument('--permission', action='store_true', help='the voice is yours, or its owner said yes')
    a = p.parse_args()
    try: {'say': lambda: say(a), 'serve': serve, 'voices': lambda: print('\n'.join(voices()) or 'none yet'), 'add': lambda: add(a)}[a.do]()
    except ValueError as e: sys.exit(str(e))


if __name__ == '__main__': cli()
