#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import threading

from inference_lab.mock_server import make_server
from inference_lab.offered_load import DEFAULTS, run_offered_load


def main(argv=None):
    parser = argparse.ArgumentParser(description='Check offered-load HTTP streaming against a synthetic server.')
    parser.add_argument('--output', type=Path, default=Path('results/offered-smoke.json'))
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error('Output already exists; choose a fresh path')
    server = make_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = {**DEFAULTS, 'base_url': f'http://127.0.0.1:{server.server_port}',
                  'backend': 'mock', 'label': 'synthetic-offered-smoke',
                  'workload': str(Path(__file__).resolve().parents[1] / 'data/prompts.jsonl'),
                  'num_requests': 4, 'rate_rps': 4.0, 'max_inflight': 2,
                  'max_tokens': 4, 'timeout_s': 5.0, 'warmup_requests': 1}
        artifact = run_offered_load(config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as output:
            json.dump(artifact, output, indent=2, allow_nan=False)
            output.write('\n')
        counts = artifact['arrival_summary']
        results = [row['result'] for row in artifact['arrivals'] if row['result'] is not None]
        if (artifact['synthetic'] is not True or artifact['schema_kind'] != 'offered_load'
                or counts['scheduled'] != 4 or counts['successful'] < 1 or counts['failed'] != 0
                or sum(counts[key] for key in ('scheduler_missed', 'client_inflight_rejected', 'successful', 'failed')) != 4
                or any(row['status_code'] != 200 or row['output_tokens'] != 4 for row in results)):
            raise RuntimeError(f'Offered-load HTTP check failed; see {args.output}')
        print(f'SYNTHETIC offered-load HTTP check passed; saved {args.output}')
        print('These are protocol checks, not inference performance measurements.')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
