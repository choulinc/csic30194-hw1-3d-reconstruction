#!/usr/bin/env python3
"""Collect targeted upper-floor views using the independent scene navmesh.

Targets are fixed from a coverage audit, before collection/reconstruction.
No saved GT trajectory is read. Simulator sensor poses are evaluation output.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'packages/simulator'))
from collect_second_floor import upper_floor_points

TARGETS = [('south_bedroom_corner', (1.9, -1.6)),
           ('bathroom_blind_spot', (3.5, 1.8)),
           ('west_bedroom_corner', (-1.4, 3.5))]


def select_software_device():
    """Find Mesa's software EGL device instead of assuming device zero."""
    import ctypes as c
    lib = c.CDLL('libEGL.so.1')
    lib.eglGetProcAddress.argtypes = [c.c_char_p]
    lib.eglGetProcAddress.restype = c.c_void_p
    query = c.CFUNCTYPE(c.c_uint, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))(
        lib.eglGetProcAddress(b'eglQueryDevicesEXT'))
    string = c.CFUNCTYPE(c.c_char_p, c.c_void_p, c.c_int)(
        lib.eglGetProcAddress(b'eglQueryDeviceStringEXT'))
    devices, count = (c.c_void_p*32)(), c.c_int()
    if query(32, devices, c.byref(count)):
        for index in range(count.value):
            extensions = string(devices[index], 0x3055) or b''
            if b'EGL_MESA_device_software' in extensions:
                os.environ.setdefault('MAGNUM_DEVICE', str(index))
                return
    raise RuntimeError('No software EGL device is available.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/second_floor_wide.yaml')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'eval/_data/second_floor/B123245028_coverage')
    parser.add_argument('--seed', type=int, default=28)
    parser.add_argument('--max-frames', type=int, default=650)
    parser.add_argument('--goal-radius', type=float, default=.25)
    parser.add_argument('--software-rendering', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError('Refusing to replace an existing capture: '+str(args.output))
    if args.max_frames < 2 or args.goal_radius <= 0:
        parser.error('Positive goal radius and at least two frames are required.')
    if args.software_rendering:
        os.environ.setdefault('HABITAT_GPU_DEVICE_ID', '-1')
        os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
        os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
        os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES',
                              '/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        select_software_device()
    import numpy as np
    import habitat_sim
    from habitat_sim.nav import GreedyGeodesicFollower, ShortestPath
    from simulator import Engine, ZoneScheduler, load_config, prepare_capture_dirs, save_frame, zone_frame_counts

    config = load_config(str(args.config))
    scene = ROOT/config['scene']['path']
    if not scene.is_file():
        raise FileNotFoundError(scene)
    config['scene']['path'] = str(scene)
    config['display']['show_birdseye'] = False
    config['output'].update(root=str(args.output), clear_existing=False)
    engine = Engine(config, scheduler=ZoneScheduler(config['uncertainties']), fps_nominal=30.)
    poses, route, planned, reached, unreachable = [], [], [], [], []
    completed = False
    try:
        pf = engine.sim.pathfinder
        if not pf.is_loaded and not pf.load_nav_mesh(str(scene.with_suffix('.navmesh'))):
            raise RuntimeError('Scene navmesh could not be loaded.')
        candidates, upper_y, histogram = upper_floor_points(pf, args.seed)
        requested = np.array(config['agent']['start_position'])
        start = candidates[np.argmin(np.linalg.norm(candidates[:, [0, 2]]-requested[[0, 2]], axis=1))]
        state = habitat_sim.AgentState()
        state.position = start.astype(np.float32)
        engine.agent.set_state(state)
        for name, xz in TARGETS:
            goal = np.asarray(pf.snap_point(np.array([xz[0], start[1], xz[1]], dtype=np.float32)))
            path = ShortestPath()
            path.requested_start, path.requested_end = start.astype(np.float32), goal.astype(np.float32)
            if (not np.isfinite(goal).all() or not pf.find_path(path) or not len(path.points)
                    or np.max(np.abs(np.asarray(path.points)[:, 1]-upper_y)) > .3):
                unreachable.append(name)
                continue
            planned.append({'name': name, 'requested_xz': list(xz), 'position': goal.tolist(),
                            'geodesic_distance_from_start_m': float(path.geodesic_distance)})
        if not planned:
            raise RuntimeError('No target is reachable without leaving the upper floor.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prepare_capture_dirs(config, str(args.output))
        follower = GreedyGeodesicFollower(pf, engine.agent, goal_radius=args.goal_radius)

        def capture(action, goal):
            if len(poses) >= args.max_frames:
                raise RuntimeError('Frame budget exhausted before targeted survey finished.')
            index = len(poses)
            frame = engine.observe(index/30.)
            sensor = engine.agent.get_state().sensor_states['color_sensor']
            poses.append(save_frame(frame, sensor, str(args.output), config['output'], index))
            route.append({'frame': index, 'action': action, 'goal': goal,
                          'agent_position': engine.agent.get_state().position.tolist()})
            if index % 25 == 0:
                print(f'Captured {index+1} frames; target {goal}', flush=True)

        def step(action, goal):
            before = engine.agent.get_state()
            engine.step(action)
            if abs(float(engine.agent.get_state().position[1])-upper_y) > .3:
                engine.agent.set_state(before)
                raise RuntimeError('Navigation attempted to leave the upper floor.')
            capture(action, goal)

        capture('initial', 'start')
        destinations = planned + [{'name': 'return_to_start', 'position': start.tolist()}]
        for destination in destinations:
            follower.reset()
            arrived = False
            for _ in range(800):
                try:
                    action = follower.next_action_along(np.asarray(destination['position'], dtype=np.float32))
                except habitat_sim.errors.GreedyFollowerError:
                    break
                if action is None:
                    arrived = True
                    reached.append(destination['name'])
                    break
                step(action, destination['name'])
            if not arrived:
                unreachable.append(destination['name'])
                continue
            if destination['name'] != 'return_to_start':
                turns = int(round(360/float(config['agent']['turn_left'])))
                for _ in range(turns):
                    step('turn_left', destination['name']+'_panorama')
        if len(poses) < 2:
            raise RuntimeError('Insufficient captured observations.')
        array = np.asarray(poses, dtype=np.float32)
        np.save(args.output/'GT_pose.npy', array)
        record = {
            'student_id': 'B123245028', 'floor': 2, 'frame_count': len(poses),
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'capture_path': str(args.output.resolve()),
            'method': 'Targeted navmesh navigation with a full yaw panorama at each reachable audit target; every movement and 6-degree turn is recorded.',
            'target_basis': 'Independent Replica navmesh and prior depth visibility audit; targets fixed before collecting this batch.',
            'gt_usage': 'No input GT trajectory read; simulator sensor poses saved solely for subsequent evaluation.',
            'navigation_seed': args.seed, 'sensor_noise_seed': config['uncertainties'].get('seed'),
            'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'move_step_m': config['agent']['move_forward'],
            'turn_step_degrees': config['agent']['turn_left'], 'capture_fps': 30.,
            'goal_radius_m': args.goal_radius, 'upper_navmesh_height_m': upper_y,
            'sampled_floor_histogram': histogram, 'start_agent_position': start.tolist(),
            'camera_intrinsics': {k: config['camera'][k] for k in ('width', 'height', 'hfov')},
            'planned_waypoints': planned, 'reached_goals': reached,
            'unreached_or_unreachable_goals': unreachable,
            'zone_frame_counts': zone_frame_counts(config, array), 'captured_route': route}
        (args.output/'capture_route.json').write_text(json.dumps(record, indent=2)+'\n')
        completed = True
        print(json.dumps({k: record[k] for k in ('frame_count', 'reached_goals', 'unreached_or_unreachable_goals')}, indent=2))
    finally:
        engine.close()
        if not completed and args.output.is_dir():
            (args.output/'CAPTURE_INCOMPLETE.txt').write_text('Incomplete capture; do not reconstruct.\n')


if __name__ == '__main__':
    main()
