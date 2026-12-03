"""Candidate connectivity derived only from the existing scenario JSON.

Distances are geometric measurements, never proof of a traversable path.
"""
import math

ROOM_COLORS = ('#4477aa', '#ee7733', '#228833', '#cc6677', '#aa4499', '#999933')


def transition_center(region):
    points = region['polygon_xz']
    return tuple(sum(p[i] for p in points) / len(points) for i in (0, 1))


def candidate_connections(scenario):
    rooms = scenario['rooms']
    connections = []
    visited = set()
    for source, room in rooms.items():
        for region in room['transitions']:
            target = region['candidate_target_room']
            key = (source, region['index'])
            if key in visited:
                continue
            start = transition_center(region)
            reverse_candidates = [
                r for r in rooms.get(target, {}).get('transitions', [])
                if r['candidate_target_room'] == source
                and (target, r['index']) not in visited
            ]
            reverse = min(reverse_candidates, key=lambda r: math.dist(start, transition_center(r)), default=None)
            visited.add(key)
            if reverse:
                visited.add((target, reverse['index']))
            end = transition_center(reverse) if reverse else None
            source_height = region['vertical_interval']
            target_height = reverse['vertical_interval'] if reverse else None
            connections.append(dict(
                source_room=source, target_room=target,
                source_transition_index=region['index'],
                target_transition_index=reverse['index'] if reverse else None,
                source_center_xz=list(start), target_center_xz=list(end) if end else None,
                horizontal_gap=round(math.dist(start, end), 3) if end else None,
                source_vertical_interval=source_height, target_vertical_interval=target_height,
                reciprocal_candidate=reverse is not None,
                kind_raw=region['kind_raw'],
                status='PROBABLE' if reverse else 'UNKNOWN',
                runtime_verified=False,
                interpretation='Candidate adjacency; connector is not walkable geometry',
            ))
    return connections


def height_range(room):
    heights = [p[1] for t in room['geometry']['ground_candidate']['triangles'] for p in t['vertices']]
    return min(heights), max(heights)
