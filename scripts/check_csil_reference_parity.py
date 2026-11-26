"""Cross-framework update gate; JAX may run in a separate isolated interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from csil_reference.models import ActorSettings, ReferenceActor


def run(args):
    if args.steps < 1:
        raise ValueError('Parity steps must be positive')
    if not args.check_only and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Parity output must be a new directory')
    executable = args.jax_python or sys.executable
    probe = subprocess.run([str(executable), '-B', '-c',
        "import importlib.util,json;print(json.dumps([n for n in ('jax','haiku','optax','tensorflow_probability') if importlib.util.find_spec(n) is None]))"],
        capture_output=True, text=True, check=True)
    missing = json.loads(probe.stdout.strip())
    if missing:
        report = dict(status='not_run_missing_jax_dependencies', missing=missing, jax_python=str(executable),
                      parity_passed=False, training_dependencies_unchanged=True)
        if not args.check_only:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / 'parity_report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        return 0 if args.allow_missing_jax else 2
    if args.check_only:
        print(json.dumps(dict(status='dependencies_available_not_yet_compared', parity_passed=False, files_written=False)))
        return 0
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Parity output must be a new directory')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); torch.manual_seed(723)
    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    actor = ReferenceActor(ActorSettings(4, 2, hidden_sizes=(8, 8), bottleneck=3, stationary_features=8)).to(dtype=dtype)
    actor.set_observation_stats([1., 2., 3., 4.], [2., 1., .5, 3.])
    with torch.no_grad():
        actor.mean_weights.normal_(std=.2); actor.log_lengthscales.fill_(-1.)
        actor.cholesky_raw.normal_(std=.02)
    obs = torch.randn(32, 4, dtype=dtype)
    actions = torch.randn(32, 2, dtype=dtype).tanh()
    actions[:4] = torch.tensor([[-1., 1.], [-.9999, .9999], [-.999, .999], [-.9, .9]])
    arrays = {'p::' + n: p.detach().numpy().copy() for n, p in actor.named_parameters()}
    arrays.update(obs=obs.numpy(), actions=actions.numpy(), learning_rate=np.asarray(.001),
        observation_mean=actor.observation_mean.numpy(), observation_std=actor.observation_std.numpy(),
        settings=np.asarray(json.dumps(actor.architecture_settings())))
    fixture = args.output / 'fixture.npz'; np.savez(fixture, **arrays)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001, betas=(.9, .999), eps=1e-8)
    losses, first_gradients = [], None
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = actor.supervised_loss(obs, actions); loss.backward()
        if first_gradients is None:
            first_gradients = {n: p.grad.detach().numpy().copy() for n, p in actor.named_parameters()}
        losses.append(float(loss.detach())); optimizer.step()
    result = args.output / 'jax_result.npz'
    environment = dict(os.environ, JAX_ENABLE_X64='1', XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONDONTWRITEBYTECODE='1')
    worker = subprocess.run([str(executable), '-B', str(ROOT / 'csil_reference/jax_worker.py'), '--fixture', str(fixture.resolve()),
        '--result', str(result.resolve()), '--steps', str(args.steps)], capture_output=True, text=True, env=environment)
    (args.output / 'jax_worker.log').write_text(worker.stdout + worker.stderr, encoding='utf-8')
    if worker.returncode:
        report = dict(status='failed_jax_worker', parity_passed=False, returncode=worker.returncode)
        (args.output / 'parity_report.json').write_text(json.dumps(report, indent=2))
        raise RuntimeError('JAX parity worker failed; see jax_worker.log')
    checks = []
    actual = np.load(result)
    expected = {'g::' + n: x for n, x in first_gradients.items()}
    expected.update({'p::' + n: p.detach().numpy() for n, p in actor.named_parameters()})
    expected.update(losses=np.asarray(losses), final_mode=actor.deterministic(obs).detach().numpy(),
                    final_log_prob=actor.log_prob(obs, actions).detach().numpy())
    for name, value in expected.items():
        other = actual[name]
        rtol, atol = (2e-5, 2e-7) if args.dtype == 'float64' else (5e-4, 2e-5)
        passed = bool(np.allclose(value, other, rtol=rtol, atol=atol))
        checks.append(dict(name=name, passed=passed, max_absolute_error=float(np.max(np.abs(value - other)))))
    report = dict(status='passed' if all(x['passed'] for x in checks) else 'failed_numeric_comparison',
        parity_passed=all(x['passed'] for x in checks), checks=checks, steps=args.steps, dtype=args.dtype,
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(), jax_python=str(executable),
        scope='same weights/actions, faithful gradients and Adam updates; does not establish environment/data equivalence')
    (args.output / 'parity_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}), flush=True)
    return 0 if report['parity_passed'] else 1


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--jax-python', type=Path)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--dtype', choices=['float32', 'float64'], default='float64')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--allow-missing-jax', action='store_true', help='Reports NOT RUN; never reports parity passed')
    return p


if __name__ == '__main__':
    raise SystemExit(run(parser().parse_args()))
