import argparse
import importlib
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


TIMEF_DIM_MAP = {
    'h': 4,
    't': 5,
    's': 6,
    'm': 1,
    'a': 1,
    'w': 2,
    'd': 3,
    'b': 3,
}

CALENDAR_DIM_MAP = {
    'h': 4,
    't': 5,
    's': 5,
    'm': 1,
    'a': 1,
    'w': 2,
    'd': 3,
    'b': 3,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser():
    parser = argparse.ArgumentParser(
        description='Benchmark model parameter count and inference speed.'
    )

    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        choices=[
                            'long_term_forecast',
                            'short_term_forecast',
                            'imputation',
                            'classification',
                            'anomaly_detection',
                        ])
    parser.add_argument('--model', type=str, required=True, help='Model file name under models/.')
    parser.add_argument('--model_id', type=str, default='benchmark')
    parser.add_argument('--data', type=str, default='ETTh1')

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--num_class', type=int, default=2)
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--num_kernels', type=int, default=6)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=256)
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--distil', action='store_true', default=False)
    parser.add_argument('--expand', type=int, default=2)
    parser.add_argument('--d_conv', type=int, default=4)
    parser.add_argument('--channel_independence', type=int, default=1)
    parser.add_argument('--decomp_method', type=str, default='moving_avg')
    parser.add_argument('--use_norm', type=int, default=1)
    parser.add_argument('--down_sampling_layers', type=int, default=0)
    parser.add_argument('--down_sampling_window', type=int, default=1)
    parser.add_argument('--down_sampling_method', type=str, default=None)
    parser.add_argument('--seg_len', type=int, default=96)
    parser.add_argument('--head_type', type=str, default='distance_weighted')
    parser.add_argument('--n_experts', type=int, default=4)
    parser.add_argument('--operator_id', type=int, default=0)
    parser.add_argument('--operator_ids', type=str, default='')
    parser.add_argument('--dconv_variant', type=str, default='channel_mix')
    parser.add_argument('--v5_variant', type=str, default='a')
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly')
    parser.add_argument('--mask_rate', type=float, default=0.25)
    parser.add_argument('--anomaly_ratio', type=float, default=0.25)
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128])
    parser.add_argument('--p_hidden_layers', type=int, default=2)
    parser.add_argument('--individual', action='store_true', default=False)
    parser.add_argument('--node_dim', type=int, default=10)
    parser.add_argument('--gcn_depth', type=int, default=2)
    parser.add_argument('--gcn_dropout', type=float, default=0.3)
    parser.add_argument('--propalpha', type=float, default=0.3)
    parser.add_argument('--conv_channel', type=int, default=32)
    parser.add_argument('--skip_channel', type=int, default=32)
    parser.add_argument('--subgraph_size', type=int, default=20)
    parser.add_argument('--ratio', type=float, default=0.5)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--top_p', type=float, default=0.5)
    parser.add_argument('--pos', type=int, default=1)

    parser.add_argument('--warmup_iters', type=int, default=30)
    parser.add_argument('--bench_iters', type=int, default=200)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--use_amp', action='store_true', default=False)

    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu_type', type=str, default='cuda', choices=['cuda', 'mps'])

    parser.add_argument('--save_json', type=str, default='',
                        help='Optional path to save benchmark result as JSON.')

    return parser


def resolve_device(args):
    if args.use_gpu and args.gpu_type == 'cuda' and torch.cuda.is_available():
        return torch.device(f'cuda:{args.gpu}')

    if args.use_gpu and args.gpu_type == 'mps':
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')

    return torch.device('cpu')


def load_model_class(model_name):
    module = importlib.import_module(f'models.{model_name}')
    if hasattr(module, 'Model'):
        return module.Model
    if hasattr(module, model_name):
        return getattr(module, model_name)
    raise AttributeError(f'Module models.{model_name} has no class "Model" or "{model_name}".')


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def make_time_mark(batch_size, seq_len, args, device):
    if args.task_name == 'classification':
        return torch.ones(batch_size, seq_len, device=device)

    if args.embed == 'timeF':
        dim = TIMEF_DIM_MAP.get(args.freq, 4)
        return torch.zeros(batch_size, seq_len, dim, device=device)

    dim = CALENDAR_DIM_MAP.get(args.freq, 4)
    return torch.zeros(batch_size, seq_len, dim, device=device)


def build_inputs(args, device):
    batch_x = torch.randn(args.batch_size, args.seq_len, args.enc_in, device=device)

    if args.task_name in ('long_term_forecast', 'short_term_forecast'):
        dec_len = args.label_len + args.pred_len
        batch_x_mark = make_time_mark(args.batch_size, args.seq_len, args, device)
        batch_y = torch.randn(args.batch_size, dec_len, args.dec_in, device=device)
        batch_y_mark = make_time_mark(args.batch_size, dec_len, args, device)
        return (batch_x, batch_x_mark, batch_y, batch_y_mark), {}

    if args.task_name == 'imputation':
        batch_x_mark = make_time_mark(args.batch_size, args.seq_len, args, device)
        mask = torch.rand(args.batch_size, args.seq_len, args.enc_in, device=device)
        mask = (mask > args.mask_rate).float()
        masked_x = batch_x.masked_fill(mask == 0, 0)
        return (masked_x, batch_x_mark, None, None), {'mask': mask}

    if args.task_name == 'anomaly_detection':
        return (batch_x, None, None, None), {}

    if args.task_name == 'classification':
        padding_mask = make_time_mark(args.batch_size, args.seq_len, args, device)
        return (batch_x, padding_mask, None, None), {}

    raise NotImplementedError(f'Unsupported task_name: {args.task_name}')


def sync_device(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run_forward(model, model_inputs, extra_kwargs, args, device):
    amp_enabled = args.use_amp and device.type == 'cuda'

    with torch.no_grad():
        if amp_enabled:
            with torch.cuda.amp.autocast():
                output = model(*model_inputs, **extra_kwargs)
        else:
            output = model(*model_inputs, **extra_kwargs)

    if isinstance(output, tuple):
        output = output[0]

    return output


def benchmark(model, args, device):
    model.eval()
    model_inputs, extra_kwargs = build_inputs(args, device)

    for _ in range(args.warmup_iters):
        run_forward(model, model_inputs, extra_kwargs, args, device)
    sync_device(device)

    start = time.perf_counter()
    for _ in range(args.bench_iters):
        run_forward(model, model_inputs, extra_kwargs, args, device)
    sync_device(device)
    elapsed = time.perf_counter() - start

    latency_ms_per_batch = elapsed / args.bench_iters * 1000.0
    throughput_samples_per_s = args.batch_size * args.bench_iters / elapsed
    latency_ms_per_sample = latency_ms_per_batch / args.batch_size

    return {
        'latency_ms_per_batch': latency_ms_per_batch,
        'latency_ms_per_sample': latency_ms_per_sample,
        'throughput_samples_per_s': throughput_samples_per_s,
    }


def format_param_count(num):
    if num >= 1_000_000:
        return f'{num / 1_000_000:.3f}M'
    if num >= 1_000:
        return f'{num / 1_000:.3f}K'
    return str(num)


def main():
    parser = build_parser()
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args)

    try:
        model_class = load_model_class(args.model)
    except Exception as exc:
        raise RuntimeError(
            f'Failed to import model "{args.model}". '
            'Please check model name and optional dependencies.'
        ) from exc

    model_args = SimpleNamespace(**vars(args))
    model = model_class(model_args).float().to(device)

    total_params, trainable_params = count_parameters(model)
    speed = benchmark(model, args, device)

    result = {
        'model': args.model,
        'task_name': args.task_name,
        'device': str(device),
        'batch_size': args.batch_size,
        'seq_len': args.seq_len,
        'label_len': args.label_len,
        'pred_len': args.pred_len,
        'enc_in': args.enc_in,
        'dec_in': args.dec_in,
        'c_out': args.c_out,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'total_params_human': format_param_count(total_params),
        'trainable_params_human': format_param_count(trainable_params),
        **speed,
    }

    print('=' * 72)
    print('Model Efficiency Benchmark')
    print('=' * 72)
    print(f'Model                     : {result["model"]}')
    print(f'Task                      : {result["task_name"]}')
    print(f'Device                    : {result["device"]}')
    print(f'Batch Size                : {result["batch_size"]}')
    print(f'Input                     : seq_len={result["seq_len"]}, pred_len={result["pred_len"]}, enc_in={result["enc_in"]}')
    print(f'Total Params              : {result["total_params"]:,} ({result["total_params_human"]})')
    print(f'Trainable Params          : {result["trainable_params"]:,} ({result["trainable_params_human"]})')
    print(f'Latency                   : {result["latency_ms_per_batch"]:.3f} ms/batch')
    print(f'Latency                   : {result["latency_ms_per_sample"]:.3f} ms/sample')
    print(f'Throughput                : {result["throughput_samples_per_s"]:.3f} samples/s')
    print('=' * 72)

    if args.save_json:
        save_dir = os.path.dirname(args.save_json)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(args.save_json, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'Saved JSON                : {args.save_json}')


if __name__ == '__main__':
    main()
