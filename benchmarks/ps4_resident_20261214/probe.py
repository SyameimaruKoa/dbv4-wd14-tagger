import argparse, gc, json, os, sys, time
sys.path.insert(0, '/opt/dbv4-wd14-tagger')
os.chdir('/opt/dbv4-wd14-tagger')

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['part0', 'stream128'], default='part0')
ap.add_argument('--precision', default='fp32')
ap.add_argument('--sync', choices=['on', 'off'], default='on')
ap.add_argument('--resident-force', action='store_true')
ap.add_argument('--iterations', type=int, default=2)
ap.add_argument('--output', required=True)
args = ap.parse_args()

import numpy as np
import ncnn_backend

if args.sync == 'off':
    os.environ.pop('RADV_DEBUG', None)
    ncnn_backend.configure_vulkan_environment = lambda: None
    print('[probe] syncshaders disabled: env cleared, configure patched', flush=True)

if args.resident_force:
    real = ncnn_backend.memory_budgets_mib
    def fake(ncnn=None, gpu_index=0):
        ram, gpu = real(ncnn, gpu_index)
        print(f'[probe] resident-force: ram={ram} gpu {gpu} -> 99999', flush=True)
        return ram, 99999
    ncnn_backend.memory_budgets_mib = fake

from benchmark_ncnn import ResourceMonitor, benchmark_image
from embed_tags_universal import load_runtime_model

ref = json.load(open('benchmarks/ps4_webgpu_20261209/ncnn-ultra-b4.json'))
ref_probs = np.asarray(ref['probabilities'], dtype=np.float32)

part = 0 if args.mode == 'part0' else 128
result = {'mode': args.mode, 'precision': args.precision, 'sync': args.sync,
          'resident_force': args.resident_force, 'radv_debug_env': os.environ.get('RADV_DEBUG')}
with ResourceMonitor(None) as mon:
    t0 = time.perf_counter()
    rt = load_runtime_model(True, 'ultra', provider='ncnn', gpu_index=0,
                            ncnn_precision=args.precision, ncnn_part_size_mib=part)
    result['load_seconds_incl_startup_probe'] = time.perf_counter() - t0
    print(f"[probe] loaded in {result['load_seconds_incl_startup_probe']:.2f}s class={type(rt).__name__} resident_budget={getattr(rt,'_resident_budget_mib',None)} prefetch={getattr(rt,'_prefetch_enabled',None)}", flush=True)
    result['loaded_resources'] = mon.snapshot()
    tensor = rt.preprocessor(benchmark_image())
    batch = tensor[None, ...]
    t0 = time.perf_counter(); rt.predict_preprocessed(batch)
    result['warmup_s'] = time.perf_counter() - t0
    print(f"[probe] warmup {result['warmup_s']:.2f}s", flush=True)
    result['after_warmup_resources'] = mon.snapshot()
    durations = []; out = None
    mstart = time.perf_counter()
    for i in range(args.iterations):
        t0 = time.perf_counter(); out = rt.predict_preprocessed(batch)
        durations.append((time.perf_counter()-t0)*1000)
        print(f"[probe] iter {i+1}: {durations[-1]:.2f} ms", flush=True)
    probs = np.asarray(out[0], dtype=np.float32)
    result['durations_ms'] = durations
    result['median_ms'] = float(np.median(durations))
    result['finite'] = bool(np.isfinite(probs).all())
    diff = np.abs(probs - ref_probs)
    result['vs_dec9_probs'] = {'max': float(diff.max()), 'mean': float(diff.mean())}
    tags = set(rt.metadata.decode_tags(probs)); reftags = set(ref['selected_tags'])
    result['vs_dec9_probs']['tag_symmetric_difference'] = sorted(tags ^ reftags)
    result['options'] = getattr(rt, 'options', None)
    result['probabilities'] = probs.tolist()
    measured_start = mstart
result['resources'] = mon.summary(measured_start)
json.dump(result, open(args.output, 'w'), ensure_ascii=False, indent=1)
print(f"[probe] DONE median {result['median_ms']:.2f} ms maxdiff_vs_dec9 {result['vs_dec9_probs']['max']:.3e} tagdiff {len(result['vs_dec9_probs']['tag_symmetric_difference'])}", flush=True)
