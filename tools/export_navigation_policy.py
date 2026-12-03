"""Export a pose-navigation diagnostic checkpoint with complete launcher metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tools.storage_guard import StorageGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    guard = StorageGuard(args.output)
    guard.check(force=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    interface = checkpoint['interface']
    configuration = checkpoint['configuration']
    environment = configuration['environment']
    if (checkpoint['format'] != 'outbreak.cleanrl.v1' or not interface.get('pose_only')
            or interface.get('observation_mode') != 'state' or interface.get('encoder') != 'legacy'
            or not environment.get('navigation_door_only')
            or len(interface['action_catalog']['actions']) != 5):
        raise ValueError('Require the known five-action pose-only navigation interface')
    for key, value in dict(action_set='semantic', observation_mode='state', history=interface['history']).items():
        if key in configuration and configuration[key] != value:
            raise ValueError('Conflicting launcher metadata: ' + key)
        configuration[key] = value
    source_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    configuration['metadata_export'] = dict(source=str(args.checkpoint), sha256=source_hash,
                                             changes='Complete launcher metadata; trained parameters unchanged')
    args.output.mkdir(parents=True, exist_ok=False)
    temporary = args.output / 'last.pt.tmp'
    destination = args.output / 'last.pt'
    torch.save(checkpoint, temporary)
    temporary.replace(destination)
    exported = torch.load(destination, map_location='cpu', weights_only=True)
    if any(not torch.equal(value, exported['agent'][key]) for key, value in checkpoint['agent'].items()):
        raise RuntimeError('Exported parameter mismatch')
    guard.check(force=True)
    report = dict(source=str(args.checkpoint), source_sha256=source_hash,
                  exported=str(destination), exported_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  trained_parameters_unchanged=True, interface_unchanged=interface == exported['interface'])
    (args.output / 'export.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
