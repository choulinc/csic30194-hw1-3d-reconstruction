#!/usr/bin/env python3
"""Collect a new second-floor RGB-D sequence through simulated navigation.

The route uses the scene's navigation mesh, not a supplied GT trajectory.
Official course Engine, uncertainty processing and capture I/O are retained.
Generated sensor poses are saved solely as evaluation ground truth.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packages/simulator'))


def upper_floor_points(pathfinder, seed, count=2500):
    import numpy as np
    pathfinder.seed(seed)
    samples = np.array([pathfinder.get_random_navigable_point() for _ in range(count)], dtype=float)
    samples = samples[np.isfinite(samples).all(axis=1)]
    if len(samples) < 100:
        raise RuntimeError('Navigation mesh has insufficient valid samples.')
    levels, counts = np.unique(np.round(samples[:, 1] / 0.1).astype(int), return_counts=True)
    stable = levels[counts >= max(20, int(len(samples) * 0.03))]
    if len(stable) < 2:
        raise RuntimeError('Could not identify two stable floor levels; refusing to label a first-floor capture as second floor.')
    top_y = float(stable.max() * 0.1)
    candidates = samples[np.abs(samples[:, 1] - top_y) <= 0.15]
    if len(candidates) < 30:
        raise RuntimeError('Insufficient navigable support on the upper floor.')
    histogram = [{'height_m': float(level * 0.1), 'samples': int(n)} for level, n in zip(levels, counts)]
    return candidates, top_y, histogram


def choose_goals(candidates, start, zones, goal_count):
    import numpy as np
    goals = []
    # Visit supplied spatial uncertainty regions where reachable, then add
    # spatially separated views to cover the rest of the upper floor.
    for zone in zones:
        center = np.asarray(zone['center'], dtype=float)
        distances = np.linalg.norm(candidates[:, [0, 2]] - center, axis=1)
        index = int(np.argmin(distances))
        if distances[index] < float(zone['radius']):
            goals.append((str(zone['name']), candidates[index].copy()))
    while len(goals) < goal_count:
        references = np.array([start] + [point for _, point in goals])
        distance = np.linalg.norm(candidates[:, None, [0, 2]] - references[None, :, [0, 2]], axis=2).min(axis=1)
        index = int(np.argmax(distance))
        if distance[index] < 1.0:
            break
        goals.append((f'coverage_{len(goals) + 1}', candidates[index].copy()))
    return goals[:goal_count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/second_floor.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'eval/_data/second_floor/B123245028_auto')
    parser.add_argument('--seed', type=int, default=28)
    parser.add_argument('--max-frames', type=int, default=320)
    parser.add_argument('--goal-count', type=int, default=9)
    parser.add_argument('--goal-radius', type=float, default=0.35,
                        help='Stop within this many metres of each navigation waypoint (default:0.35).')
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--software-rendering', action='store_true',
                        help='Use software Mesa EGL when no GPU device is exposed.')
    args = parser.parse_args()
    if args.max_frames < 2 or args.goal_count < 2 or args.fps <= 0 or args.goal_radius <= 0:
        parser.error('At least two frames/goals and a positive FPS are required.')
    if args.output.exists():
        raise RuntimeError('Refusing to replace an existing capture: ' + str(args.output))
    if shutil.disk_usage(ROOT).free < 512 * 1024**2:
        raise RuntimeError('At least 512 MiB free disk space is needed for capture output.')
    if args.software_rendering:
        os.environ.setdefault('HABITAT_GPU_DEVICE_ID', '-1')
        os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
        os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
        mesa = Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        if mesa.is_file():
            os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', str(mesa))
    import numpy as np
    import habitat_sim
    from habitat_sim.nav import GreedyGeodesicFollower, ShortestPath
    from simulator import Engine, ZoneScheduler, load_config, prepare_capture_dirs, save_frame, zone_frame_counts

    config = load_config(str(args.config))
    scene = Path(config['scene']['path'])
    if not scene.is_absolute():
        scene = ROOT / scene
    if not scene.is_file():
        raise FileNotFoundError('Replica scene is missing: ' + str(scene))
    config['scene']['path'] = str(scene)
    config['display']['show_birdseye'] = False  # Preview-only sensor is unused.
    config['output']['clear_existing'] = False
    config['output']['root'] = str(args.output)
    scheduler = ZoneScheduler(config['uncertainties']) if config['uncertainties'].get('enabled', True) else None
    engine = Engine(config, scheduler=scheduler, fps_nominal=args.fps)
    route, poses, planned, unreachable, reached = [], [], [], [], []
    completed = False
    try:
        pathfinder = engine.sim.pathfinder
        if not pathfinder.is_loaded:
            navmesh = scene.with_suffix('.navmesh')
            if not pathfinder.load_nav_mesh(str(navmesh)):
                raise RuntimeError('Unable to load the scene navigation mesh: ' + str(navmesh))
        candidates, upper_y, histogram = upper_floor_points(pathfinder, args.seed)
        requested = np.asarray(config['agent']['start_position'], dtype=float)
        start = candidates[np.argmin(np.linalg.norm(candidates[:, [0, 2]] - requested[[0, 2]], axis=1))].copy()
        state = habitat_sim.AgentState()
        state.position = start.astype(np.float32)
        engine.agent.set_state(state)
        goals = choose_goals(candidates, start, config['uncertainties'].get('zones', []), args.goal_count)
        for name, goal in goals:
            path = ShortestPath()
            path.requested_start, path.requested_end = start, goal
            if (pathfinder.find_path(path) and len(path.points) > 0
                    and np.max(np.abs(np.asarray(path.points)[:, 1] - upper_y)) <= 0.3):
                planned.append({'name': name, 'position': goal.tolist(), 'distance_from_start_m': float(path.geodesic_distance)})
            else:
                unreachable.append(name)
        if len(planned) < 2:
            raise RuntimeError('Upper floor does not have enough connected route goals.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prepare_capture_dirs(config, str(args.output))
        follower = GreedyGeodesicFollower(pathfinder, engine.agent, goal_radius=args.goal_radius)

        def capture(action, goal):
            index = len(poses)
            frame = engine.observe(index / args.fps)
            sensor = engine.agent.get_state().sensor_states['color_sensor']
            poses.append(save_frame(frame, sensor, str(args.output), config['output'], index))
            route.append({'frame': index, 'action': action, 'goal': goal,
                          'agent_position': [float(value) for value in engine.agent.get_state().position]})
            if index % 25 == 0:
                print(f'Captured {index + 1}/{args.max_frames} frames', flush=True)

        capture('initial', 'start')
        remaining = list(planned)
        remaining.append({'name': 'return_to_start', 'position': start.tolist()})
        action_count, rotation_count = 0, 0
        # Choose the nearest remaining waypoint to limit redundant transit.
        while remaining and len(poses) < args.max_frames:
            current = np.asarray(engine.agent.get_state().position)
            eligible = remaining[:-1] if len(remaining) > 1 and remaining[-1]['name'] == 'return_to_start' else remaining
            destination = min(eligible, key=lambda item: np.linalg.norm(np.asarray(item['position'])[[0, 2]] - current[[0, 2]]))
            remaining.remove(destination)
            leg = ShortestPath()
            leg.requested_start = current.astype(np.float32)
            leg.requested_end = np.asarray(destination['position'], dtype=np.float32)
            if (not pathfinder.find_path(leg) or len(leg.points) == 0
                    or np.max(np.abs(np.asarray(leg.points)[:, 1] - upper_y)) > 0.3):
                unreachable.append(destination['name'])
                continue
            follower.reset()
            goal_reached = False
            for _ in range(500):
                if len(poses) >= args.max_frames or action_count >= args.max_frames * 10:
                    break
                try:
                    action = follower.next_action_along(np.asarray(destination['position'], dtype=np.float32))
                except habitat_sim.errors.GreedyFollowerError:
                    unreachable.append(destination['name'])
                    break
                if action is None:
                    goal_reached = True
                    break
                before = engine.agent.get_state()
                engine.step(action)
                if abs(float(engine.agent.get_state().position[1]) - upper_y) > 0.3:
                    engine.agent.set_state(before)
                    unreachable.append(destination['name'])
                    break
                action_count += 1
                if action == 'move_forward':
                    rotation_count = 0
                    capture(action, destination['name'])
                else:
                    rotation_count += 1
                    if rotation_count % 2 == 0:
                        capture(action, destination['name'])
            if goal_reached:
                reached.append(destination['name'])
            elif destination['name'] not in unreachable:
                unreachable.append(destination['name'])
            if action_count >= args.max_frames * 10:
                break
        if len(poses) < 2:
            raise RuntimeError('Navigation produced fewer than two captured observations.')
        array = np.asarray(poses, dtype=np.float32)
        np.save(args.output / 'GT_pose.npy', array)
        coverage = zone_frame_counts(config, array)
        record = {
            'student_id': 'B123245028', 'floor': 2,
            'method': 'New automated upper-floor navigation; small configured actions and original course RGB-D uncertainty processing.',
            'capture_path': str(args.output.resolve()), 'frame_count': len(poses),
            'route': 'Nearest-waypoint route through spatial uncertainty regions and farthest-point coverage goals; return to start when frame budget permits.',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
            'navigation_seed': args.seed, 'sensor_noise_seed': config['uncertainties'].get('seed'),
            'capture_fps': args.fps, 'move_step_m': config['agent']['move_forward'],
            'goal_radius_m': args.goal_radius,
            'camera_intrinsics': {key: config['camera'][key] for key in ('width', 'height', 'hfov')},
            'turn_step_degrees': config['agent']['turn_left'],
            'upper_navmesh_height_m': upper_y, 'sampled_floor_histogram': histogram,
            'start_agent_position': start.tolist(), 'planned_waypoints': planned,
            'reached_goals': reached,
            'unreached_or_unreachable_goals': unreachable,
            'remaining_goals_at_frame_limit': [item['name'] for item in remaining],
            'zone_frame_counts': coverage, 'captured_route': route,
            'gt_usage': 'Sensor poses recorded by the simulator for subsequent evaluation only; no input GT file was read.',
        }
        (args.output / 'capture_route.json').write_text(json.dumps(record, indent=2) + '\n')
        completed = True
        print(json.dumps({key: record[key] for key in ('capture_path', 'frame_count', 'upper_navmesh_height_m', 'zone_frame_counts')}, indent=2))
    finally:
        engine.close()
        if not completed and args.output.is_dir():
            (args.output / 'CAPTURE_INCOMPLETE.txt').write_text('Collection did not finish successfully; do not use this partial capture for reconstruction.\n')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, ImportError) as error:
        print('Collection stopped: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
