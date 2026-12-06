import argparse
import os
import subprocess
import textwrap

import imageio_ffmpeg
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

SKELETONS = {
    22: dict(chains=dict(spine=[0, 3, 6, 9, 12, 15], r_arm=[9, 14, 17, 19, 21], l_arm=[9, 13, 16, 18, 20],
                         r_leg=[0, 2, 5, 8, 11], l_leg=[0, 1, 4, 7, 10]), head=15, root=0, scale=1.0),
    24: dict(chains=dict(spine=[15, 0, 1, 2, 3, 4, 5, 6], r_arm=[3, 11, 12, 13, 14], l_arm=[3, 7, 8, 9, 10],
                         r_leg=[15, 20, 21, 22, 23], l_leg=[15, 16, 17, 18, 19]), head=6, root=15,
             scale=1.62 / 84.28),
}
COLORS = dict(spine=(220, 90, 120), r_arm=(235, 120, 40), l_arm=(240, 165, 90), r_leg=(60, 120, 190),
              l_leg=(60, 165, 140))
HEAD_COLOR = (140, 90, 190)
R_JOINT, R_HEAD, R_BONE = 0.045, 0.07, 0.03
FLOOR, GRID, SHADOW = '#ececec', '#d2d2d2', (0.0, 0.0, 0.0, 0.13)
SIZE, BAND, AZIM, ELEV, DIST, FOV = 640, 88, 35.0, 20.0, 4.5, 40.0
FLOOR_HALF, GRID_STEP, TARGET_HEIGHT, SHADOW_RADIUS = 2.5, 0.5, 0.85, 0.3
FOCAL = 0.5 / np.tan(np.radians(FOV) / 2)


def rgb(c, k: float = 1.0) -> tuple:
    return tuple(np.array(c, float) / 255 * k)


def camera(target: np.ndarray) -> tuple:
    az, el = np.radians(AZIM), np.radians(ELEV)
    d = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    r = np.cross(-d, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    return target + DIST * d, r, np.cross(r, -d), -d


def project(P: np.ndarray, cam: tuple) -> tuple:
    eye, r, u, f = cam
    q = P - eye
    z = q @ f
    return np.stack([FOCAL * (q @ r) / z, FOCAL * (q @ u) / z], -1), z


def ball(patches: list, colors: list, c: np.ndarray, rad: float, color: tuple) -> None:
    for off, k, col in (((0, 0), 1.0, rgb(color, 0.78)), ((-0.07, 0.07), 0.86, rgb(color))):
        patches.append(Circle(c + rad * np.array(off), rad * k))
        colors.append(col)


def caption(text: str) -> tuple:
    for size in (14, 12, 10, 8):
        lines = textwrap.wrap(text, int(56 * 14 / size))
        if len(lines) * size * 1.2 * 100 / 72 <= BAND - 16:
            break
    return '\n'.join(lines), size


def render(joints: np.ndarray, texts: list, ends: np.ndarray, fps: int, out: str) -> None:
    sk = SKELETONS[joints.shape[1]]
    J = joints.astype(np.float64) * sk['scale']
    J[..., 1] -= J[..., 1].min()
    root = J[:, sk['root'], [0, 2]]
    w = fps // 2
    pad = np.concatenate([np.repeat(root[:1], w, 0), root, np.repeat(root[-1:], w, 0)])
    track = np.stack([pad[i:i + 2 * w + 1].mean(0) for i in range(len(J))])

    bones, jcol = [], {}
    for name, chain in sk['chains'].items():
        bones += [(i, j, rgb(COLORS[name], 0.9)) for i, j in zip(chain[:-1], chain[1:])]
        for j in chain if name == 'spine' else chain[1:]:
            jcol.setdefault(j, COLORS[name])
    jcol[sk['head']] = HEAD_COLOR

    fig = plt.figure(figsize=(SIZE / 100, (SIZE + BAND) / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, SIZE / (SIZE + BAND)])
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    title = fig.text(0.5, 1 - BAND / 2 / (SIZE + BAND), '', ha='center', va='center')
    captions = [caption(x) for x in texts]
    tmp = out + '.part'
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba',
                           '-s', f'{SIZE}x{SIZE + BAND}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '18',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-f', 'mp4', tmp], stdin=subprocess.PIPE)
    H, s = FLOOR_HALF, GRID_STEP
    ang = np.linspace(0, 2 * np.pi, 33)[:-1]
    arts = []
    for t in range(len(J)):
        for art in arts:
            art.remove()
        tx, tz = track[t]
        cam = camera(np.array([tx, TARGET_HEIGHT, tz]))
        corners = np.array([[tx - H, 0, tz - H], [tx + H, 0, tz - H], [tx + H, 0, tz + H], [tx - H, 0, tz + H]])
        grid = [np.array([[k * s, 0, tz - H], [k * s, 0, tz + H]])
                for k in np.arange(np.ceil((tx - H) / s), np.floor((tx + H) / s) + 1)]
        grid += [np.array([[tx - H, 0, k * s], [tx + H, 0, k * s]])
                 for k in np.arange(np.ceil((tz - H) / s), np.floor((tz + H) / s) + 1)]
        rx, rz = J[t, sk['root'], 0], J[t, sk['root'], 2]
        shadow = np.stack([rx + SHADOW_RADIUS * np.cos(ang), np.zeros_like(ang), rz + SHADOW_RADIUS * np.sin(ang)], -1)

        patches, colors = [Polygon(project(shadow, cam)[0])], [SHADOW]
        P2, Z = project(J[t], cam)
        items = [((Z[i] + Z[j]) / 2, 'bone', (i, j, c)) for i, j, c in bones]
        items += [(Z[j] - 1e-3, 'ball', j) for j in range(len(P2))]
        for _, kind, v in sorted(items, key=lambda x: -x[0]):
            if kind == 'bone':
                i, j, c = v
                a, b = P2[i], P2[j]
                n = np.array([a[1] - b[1], b[0] - a[0]]) / max(np.linalg.norm(b - a), 1e-9)
                wa, wb = R_BONE * FOCAL / Z[i], R_BONE * FOCAL / Z[j]
                patches.append(Polygon([a + n * wa, b + n * wb, b - n * wb, a - n * wa]))
                colors.append(c)
            else:
                r = (R_HEAD if v == sk['head'] else R_JOINT) * FOCAL / Z[v]
                ball(patches, colors, P2[v], r, jcol[v])
        arts = [ax.add_patch(Polygon(project(corners, cam)[0], color=FLOOR, zorder=0, lw=0)),
                ax.add_collection(LineCollection([project(g, cam)[0] for g in grid], colors=GRID, linewidths=0.8,
                                                 zorder=1)),
                ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors='none', linewidths=0,
                                                  zorder=2))]
        k = min(int(np.searchsorted(ends, t, side='right')), len(texts) - 1)
        title.set_text(captions[k][0])
        title.set_fontsize(captions[k][1])
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    ff.stdin.close()
    plt.close(fig)
    if ff.wait() != 0:
        raise RuntimeError(f'ffmpeg failed on {out}')
    os.replace(tmp, out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('npz', help='output .npz of generate.py or demo/offline.py')
    p.add_argument('out', help='output .mp4')
    a = p.parse_args()
    d = np.load(a.npz)
    render(d['joints'], [str(t) for t in d['texts']], d['frames'], int(d['fps']), a.out)
    print(a.out, flush=True)


if __name__ == '__main__':
    main()
