#!/usr/bin/env python3
"""Render GIFs and an offline 3D viewer from saved measured registrations.

All RGB-D frames enter the replay. GT is read only to reproduce the reported
score and overlay its reference trajectory. No registration is rerun or fitted
to GT. The animation skips display instants, not reconstruction input frames.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import utils


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(capture, diagnostic, result, max_points):
    frames = list(utils._common_frame_paths(str(capture)).items())
    measured = json.loads(result.read_text())
    record = json.loads(diagnostic.read_text())
    if (not record['success'] or record['ground_truth_used_for_registration']
            or len(record['pairs']) != len(frames)-1
            or measured['processed_frames'] != [stem for stem, _ in frames]):
        raise ValueError('Only a complete measured capture can be demonstrated.')
    poses = [np.eye(4)]
    for row, (previous, current) in zip(record['pairs'], zip(frames, frames[1:])):
        if (row['previous_frame'], row['current_frame']) != (previous[0], current[0]):
            raise ValueError('Saved pair order differs from the actual capture.')
        chosen = next(c for c in row['candidates'] if c['name'] == row['selected'])
        if not chosen['eligible']:
            raise ValueError('Unsupported estimated pose in replay.')
        poses.append(poses[-1] @ utils._transform(chosen['transformation']))
    poses = np.array(poses)
    calibration = json.loads((capture/'intrinsics.json').read_text())
    points, colors, first_seen = [], [], []
    for ordinal, ((stem, paths), pose) in enumerate(zip(frames, poses)):
        rgb = utils.cv2.imread(paths[0], utils.cv2.IMREAD_COLOR)
        depth = utils.cv2.imread(paths[1], utils.cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            raise ValueError(f'Unreadable input frame {stem}')
        cloud = utils.depth_image_to_point_cloud(rgb, depth.astype(float)/calibration.get('depth_scale', 1000),
            calibration['width'], calibration['height'], calibration['hfov'])
        # Visualization reduction only; the measured trajectory is unchanged.
        cloud = cloud.voxel_down_sample(.08)
        cloud.transform(pose)
        points.append(np.asarray(cloud.points).astype(np.float32))
        colors.append(np.asarray(cloud.colors).astype(np.float32))
        first_seen.append(np.full(len(cloud.points), ordinal, dtype=np.int32))
        if ordinal % 50 == 0:
            print(f'Replaying measured poses: {ordinal}/{len(frames)}', flush=True)
    xyz, rgb, seen = np.concatenate(points), np.concatenate(colors), np.concatenate(first_seen)
    keep = xyz[:, 1] > xyz[:, 1].min()+1.0
    xyz, rgb, seen = xyz[keep], rgb[keep], seen[keep]
    # Keep the first measured representative per cell so a playback instant
    # cannot reveal geometry or colours from a future observation.
    cells = np.floor(xyz/.08).astype(np.int32)
    _, first = np.unique(cells, axis=0, return_index=True)
    reduced_xyz, reduced_rgb, reduced_seen = xyz[first], rgb[first], seen[first]
    ids = np.arange(len(first))
    if len(ids) > max_points:
        ids = np.sort(np.random.default_rng(0).choice(ids, size=max_points, replace=False))
    # Right-handed display axes: X, horizontal camera Z, vertical camera Y.
    display = (reduced_xyz[ids] @ utils.CAM_TO_GT_AXES)[:, [0, 2, 1]]
    prediction, gt, indices = utils._trajectory_data(poses[:, :3, 3], str(capture))
    if gt is None or len(indices) != len(frames):
        raise ValueError('Full GT evaluation correspondence is required for the labelled demo.')
    error = float(np.linalg.norm(prediction[indices]-gt, axis=1).mean())
    if not np.isclose(error, measured['mean_l2_m'], atol=1e-10, rtol=0):
        raise ValueError('Saved-pose replay does not reproduce the reported Mean L2.')
    return dict(points=display, colors=reduced_rgb[ids], first_seen=reduced_seen[ids],
                prediction=prediction[:, [0, 2, 1]], gt=gt[:, [0, 2, 1]],
                frame_stems=np.array([stem for stem, _ in frames]),
                mean_l2_m=np.array(error), total_runtime_s=np.array(measured['total_execution_time_s']))


def style_scene(ax, data):
    points = data['points']
    low, high = points.min(0), points.max(0)
    ax.set(xlim=(low[0]-.25, high[0]+.25), ylim=(low[1]-.25, high[1]+.25),
           zlim=(low[2]-.15, high[2]+.15), xlabel='X (m)', ylabel='Z (m)', zlabel='Height (m)')
    ax.set_box_aspect(np.maximum(high-low, .5))
    ax.set_proj_type('ortho')
    ax.view_init(elev=60, azim=-75)
    ax.set_facecolor('#f8fafc')
    ax.tick_params(labelsize=8, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis._axinfo['grid']['color'] = '#dce4ec'


def render_gifs(data, capture, out, nframes, fps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10})
    colors = np.clip(data['colors'], 0, 1)
    xyz, prediction, gt = data['points'], data['prediction'], data['gt']
    count = len(prediction)

    def frame_image(fig):
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        return Image.fromarray(rgba[:, :, :3].copy()).quantize(colors=128)

    def save_gif(images, name, duration):
        images[0].save(out/name, save_all=True, append_images=images[1:],
                       duration=duration, loop=0, disposal=2, optimize=False)

    fig = plt.figure(figsize=(9, 6.5), dpi=100, facecolor='#f8fafc')
    fig.text(.055, .945, 'SECOND FLOOR / 3D RECONSTRUCTION', fontsize=15,
             color='#17384d', weight='bold')
    fig.text(.055, .902, f'{count} RGB-D frames   |   Mean L2 {float(data["mean_l2_m"]):.3f} m',
             fontsize=11, color='#506172')
    ax = fig.add_axes([.04, .105, .92, .76], projection='3d')
    style_scene(ax, data)
    ax.scatter(*xyz.T, c=colors, s=.65, linewidths=0, depthshade=False)
    ax.plot(*prediction.T, c='#ef3846', lw=2.4, label='Estimated trajectory', zorder=10)
    ax.plot(*gt.T, c='#1b2430', lw=1.6, label='Ground truth (evaluation)', zorder=9)
    ax.legend(loc='upper left', fontsize=9, framealpha=.9)
    fig.text(.055, .040, 'Estimated-pose point cloud; ceiling removed. Display is thinned for playback.',
             fontsize=9, color='#506172')
    fig.text(.055, .018, 'Actual RGB-D observations and saved registrations; drift and missing surfaces remain.',
             fontsize=8, color='#647587')
    rotation = []
    for index in range(nframes):
        ax.view_init(elev=60, azim=-75+index*360/nframes)
        rotation.append(frame_image(fig))
        if index in (0, nframes//3, 2*nframes//3):
            fig.savefig(out/f'rotation_frame_{index:03d}.png', dpi=100)
        if index % 15 == 0:
            print(f'Rotation animation: {index}/{nframes}', flush=True)
    save_gif(rotation, 'floor2_rotation.gif', int(round(1000/fps)))
    plt.close(fig)
    del rotation

    fig = plt.figure(figsize=(10, 6.5), dpi=100, facecolor='#f8fafc')
    fig.text(.04, .945, 'RGB-D INPUT TO AN ESTIMATED MAP', fontsize=15,
             color='#17384d', weight='bold')
    progress = fig.text(.04, .902, '', fontsize=10.5, color='#506172')
    rgb_ax = fig.add_axes([.04, .47, .25, .385])
    depth_ax = fig.add_axes([.04, .10, .25, .32])
    for panel, title in ((rgb_ax, 'Recorded RGB'), (depth_ax, 'Recorded depth / 0-10 m')):
        panel.set_title(title, loc='left', fontsize=10, color='#17384d', pad=6)
        panel.axis('off')
    ax = fig.add_axes([.32, .12, .65, .73], projection='3d')
    style_scene(ax, data)
    cloud = ax.scatter([], [], [], s=.7, linewidths=0, depthshade=False)
    estimated_line, = ax.plot([], [], [], c='#ef3846', lw=2.2)
    gt_line, = ax.plot([], [], [], c='#1b2430', lw=1.5)
    current_point, = ax.plot([], [], [], 'o', c='#ef3846', ms=5)
    ax.legend(handles=[Line2D([0], [0], c='#ef3846', lw=2, label='Estimated'),
                       Line2D([0], [0], c='#1b2430', lw=1.5, label='Ground truth')],
              loc='upper left', fontsize=8)
    fig.text(.04, .041, 'Saved-pose replay, not a real-time speed benchmark. All 304 input frames enter the map.',
             color='#506172', fontsize=9)
    fig.text(.04, .018, f'Original full CLI runtime: {float(data["total_runtime_s"]):.2f} s. '
             'GT is overlaid for evaluation only.', color='#647587', fontsize=8)
    rgb_artist = depth_artist = None
    selected = np.linspace(0, count-1, nframes).round().astype(int)
    images = []
    for index, ordinal in enumerate(selected):
        stem = int(data['frame_stems'][ordinal])
        rgb = utils.cv2.imread(str(capture/'rgb'/f'{stem}.png'))[:, :, ::-1]
        depth = utils.cv2.imread(str(capture/'depth'/f'{stem}.png'), -1).astype(float)/1000
        if rgb_artist is None:
            rgb_artist = rgb_ax.imshow(rgb)
            depth_artist = depth_ax.imshow(np.ma.masked_where(depth<=0, depth), cmap='turbo', vmin=0, vmax=10)
        else:
            rgb_artist.set_data(rgb)
            depth_artist.set_data(np.ma.masked_where(depth<=0, depth))
        mask = data['first_seen'] <= ordinal
        cloud._offsets3d = tuple(xyz[mask].T)
        cloud.set_facecolors(colors[mask])
        cloud.set_edgecolors('none')
        for line, path in ((estimated_line, prediction), (gt_line, gt)):
            line.set_data_3d(*path[:ordinal+1].T)
        current_point.set_data_3d(*prediction[ordinal:ordinal+1].T)
        progress.set_text(f'Frame {ordinal+1:03d}/{count}   |   RGB-D + saved estimated poses   |   Playback accelerated')
        images.append(frame_image(fig))
        if index in (0, nframes//2, nframes-1):
            fig.savefig(out/f'pipeline_frame_{index:03d}.png', dpi=100)
        if index % 15 == 0:
            print(f'Accumulation animation: {index}/{nframes}', flush=True)
    save_gif(images, 'floor2_pipeline.gif', 160)
    plt.close(fig)


def render_interactive(data, out):
    import plotly.graph_objects as go
    import plotly.io as pio
    xyz = data['points'].round(3)
    rgb = np.rint(np.clip(data['colors'], 0, 1)*255).astype(np.uint8)
    color = [f'rgb({r},{g},{b})' for r, g, b in rgb]
    figure = go.Figure()
    figure.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode='markers', name='Estimated map', hoverinfo='skip',
        marker=dict(size=1.2, color=color, opacity=1)))
    for key, name, col in [('prediction', 'Estimated trajectory', '#ef3846'),
                           ('gt', 'Ground truth (evaluation only)', '#17212c')]:
        path = data[key].round(4)
        figure.add_trace(go.Scatter3d(x=path[:, 0], y=path[:, 1], z=path[:, 2],
            mode='lines', name=name, line=dict(color=col, width=5), hoverinfo='skip'))
    oblique = dict(eye=dict(x=1.5, y=-1.8, z=2.1), up=dict(x=0, y=0, z=1))
    top = dict(eye=dict(x=0, y=0, z=2.8), up=dict(x=0, y=1, z=0))
    figure.update_layout(template='plotly_white', paper_bgcolor='#f8fafc',
        margin=dict(l=0, r=0, b=0, t=62), height=720,
        scene=dict(aspectmode='data', camera=oblique,
                   xaxis_title='X (m)', yaxis_title='Z (m)', zaxis_title='Height (m)'),
        legend=dict(orientation='h', yanchor='top', y=1.08, x=.01),
        updatemenus=[dict(type='buttons', direction='left', x=.01, y=1.0,
            buttons=[dict(label='Oblique / 斜視', method='relayout', args=[{'scene.camera':oblique}]),
                     dict(label='Top / 俯視', method='relayout', args=[{'scene.camera':top}])])])
    div = pio.to_html(figure, include_plotlyjs=True, full_html=False,
        config=dict(responsive=True, displaylogo=False, scrollZoom=True), div_id='reconstruction')
    html = '''<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HW1 第二層 3D 重建 Demo</title><style>
body{margin:0;background:#f8fafc;color:#17384d;font:16px system-ui,sans-serif}
main{max-width:1200px;margin:28px auto;padding:0 22px}h1{margin:0 0 10px;font-size:28px}
p{line-height:1.6;margin:8px 0}.muted{color:#536577;font-size:14px}.stats{display:flex;gap:24px;flex-wrap:wrap;margin:20px 0}
.stats div{background:white;border:1px solid #dce4ec;border-radius:10px;padding:12px 20px}
.stats strong{font-size:24px;display:block}.viewer{border:1px solid #dce4ec;border-radius:12px;overflow:hidden;background:white}
</style></head><body><main><h1>第二層 3D 場景重建</h1>
<p>拖曳旋轉、滾輪縮放；點選圖例可顯示或隱藏軌跡。上方按鈕切換俯視與斜視。</p>
<div class="stats"><div><strong>304</strong>RGB-D 影像</div><div><strong>0.303 m</strong>Mean L2</div>
<div><strong>0.05 m</strong>配準 voxel size</div></div><div class="viewer">'''+div+'''</div>
<p class="muted">紅線：估計軌跡；黑線：僅供評估的 GT。這是實際 RGB-D 影像與儲存的估計姿態重播。
點雲為顯示而降採樣，並已移除天花板；仍有漂移與未觀測表面。GIF 播放速度不代表程式的實際執行速度。</p>
<p class="muted">此 HTML 已內含繪圖程式與展示資料，下載後以瀏覽器開啟即可互動，無需安裝 Python。</p>
</main></body></html>'''
    (out/'floor2_interactive.html').write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=ROOT/'eval/_data/second_floor/B123245028_wide')
    parser.add_argument('--diagnostics', type=Path, default=ROOT/'experiments/floor2_wide_rgb_guard/rgb_diagnostics_1793605593175211846.json')
    parser.add_argument('--result', type=Path, default=ROOT/'experiments/floor2_wide_rgb_guard/results_baseline_20261102T075702_169763Z.json')
    parser.add_argument('--out', type=Path, default=ROOT/'demo')
    parser.add_argument('--cache', type=Path, default=ROOT/'artifacts/demo/floor2_scene.npz')
    parser.add_argument('--max-points', type=int, default=55000)
    parser.add_argument('--animation-frames', type=int, default=60)
    parser.add_argument('--fps', type=int, default=8)
    parser.add_argument('--reuse-cache', action='store_true')
    args = parser.parse_args()
    if min(args.max_points, args.animation_frames, args.fps) < 1:
        parser.error('Positive point count, frame count and FPS are required.')
    args.out.mkdir(parents=True, exist_ok=True)
    sources = {str(p.relative_to(ROOT)):sha(p) for p in (args.diagnostics, args.result, ROOT/'utils.py')}
    manifest_path = args.cache.with_suffix('.json')
    if args.reuse_cache:
        if json.loads(manifest_path.read_text())['sources'] != sources:
            raise ValueError('Cached data comes from different measured sources.')
        data = dict(np.load(args.cache, allow_pickle=False))
    else:
        data = replay(args.capture, args.diagnostics, args.result, args.max_points)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, **data)
        manifest_path.write_text(json.dumps({'sources':sources}, indent=2)+'\n')
    render_gifs(data, args.capture, args.out, args.animation_frames, args.fps)
    render_interactive(data, args.out)
    metadata = {'source_capture_frames':len(data['prediction']), 'displayed_point_count':len(data['points']),
        'animation_frames':args.animation_frames, 'rotation_fps':args.fps,
        'mean_l2_m':float(data['mean_l2_m']), 'original_total_runtime_s':float(data['total_runtime_s']),
        'registration_rerun':False, 'all_capture_frames_replayed':True,
        'gt_used_for':'Evaluation and reference overlay only; never point-cloud placement.',
        'visualization_only_voxel_m':.08, 'ceiling_crop_margin_m':1.,
        'accumulation_display':'First observed representative per display voxel; no future point or colour is revealed early.',
        'limitations':'Playback is accelerated. Display points are thinned. The estimated map retains drift and unobserved surfaces.',
        'sources':sources, 'renderer_sha256':sha(Path(__file__)),
        'documentation':['https://plotly.com/python/3d-scatter-plots/',
            'https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html']}
    (args.out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
